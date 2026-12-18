// NemochonkBackend implementation: serial prefill/decode with two-device
// scheduler (dense weights on target, routed experts on expert device).
#include "nemochonk_backend.h"

#include "common/peer_access.h"
#include "common/sampler.h"
#include "common/snapshot_backend.h"

#include "ggml-cuda.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace luce::common {

namespace {

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

bool backend_profile_enabled() {
    static const bool enabled = []() {
        const char * v = std::getenv("NEMOCHONK_PROFILE");
        return v && v[0] && v[0] != '0';
    }();
    return enabled;
}

bool prompt_overflows(const GenerateRequest & req, int max_ctx) {
    const int64_t prompt = (int64_t) req.prompt.size();
    const int64_t tail = req.n_gen > 1 ? (int64_t) req.n_gen - 1 : 0;
    return prompt > (int64_t) max_ctx || prompt + tail > (int64_t) max_ctx;
}

}  // namespace

NemochonkBackend::NemochonkBackend(NemochonkBackendConfig cfg)
    : cfg_(std::move(cfg)) {}

NemochonkBackend::~NemochonkBackend() { shutdown(); }

bool NemochonkBackend::create_scheduler() {
    if (!cpu_backend_) cpu_backend_ = ggml_backend_cpu_init();
    if (!cpu_backend_) return false;
    ggml_backend_t backends[3];
    int n_backends = 0;
    backends[n_backends++] = backend_;
    if (expert_backend_) backends[n_backends++] = expert_backend_;
    // The scheduler requires the last backend to be the CPU backend.
    backends[n_backends++] = cpu_backend_;
    // Serial backend: keep the parallel scheduler's per-copy events (GPU-side
    // waits for cross-backend inputs) with a single input copy, which is faster
    // and uses less graph workspace than either parallel=4 copies or serial.
    // Env NEMOCHONK_PROFILE=1 prints per-forward/decode timing breakdowns.
    sched_ = ggml_backend_sched_new(backends, nullptr, n_backends,
                                    kNemochonkGraphNodes, /*parallel=*/true, /*op_offload=*/false);
    if (!sched_) return false;
    ggml_backend_sched_set_n_copies(sched_, 1);
    ggml_backend_sched_set_late_cross_input_split(sched_, true);
    ggml_backend_cuda_set_copy_tail(backend_, true);
    if (expert_backend_) ggml_backend_cuda_set_copy_tail(expert_backend_, true);
    return true;
}

bool NemochonkBackend::init() {
    if (cfg_.model_path.empty()) {
        std::fprintf(stderr, "[nemochonk] empty model path\n");
        return false;
    }
    backend_ = ggml_backend_cuda_init(cfg_.device.gpu);
    if (!backend_) {
        std::fprintf(stderr, "[nemochonk] backend init failed for GPU %d\n", cfg_.device.gpu);
        return false;
    }
    if (cfg_.expert_device) {
        if (cfg_.expert_device->gpu == cfg_.device.gpu &&
            cfg_.expert_device->backend == cfg_.device.backend) {
            std::fprintf(stderr, "[nemochonk] expert device must differ from target device\n");
            return false;
        }
        expert_backend_ = ggml_backend_cuda_init(cfg_.expert_device->gpu);
        if (!expert_backend_) {
            std::fprintf(stderr, "[nemochonk] expert backend init failed for GPU %d\n",
                         cfg_.expert_device->gpu);
            return false;
        }
        if (!enable_peer_access_pair(cfg_.device.gpu, cfg_.expert_device->gpu)) {
            std::fprintf(stderr, "[nemochonk] peer access between GPU %d and %d unavailable; "
                         "cross-device copies stage through the host\n",
                         cfg_.device.gpu, cfg_.expert_device->gpu);
        }
    }
    // Prefix snapshots live in system RAM on discrete GPUs (CPU backend); on
    // unified memory the compute backend itself is host-accessible.
    snap_backend_ = create_snapshot_backend(backend_);
    if (!snap_backend_) {
        std::fprintf(stderr, "[nemochonk] snapshot backend init failed\n");
        return false;
    }

    // Load the vision projector first: when it lives on the target device,
    // the model loader's free-memory budget then leaves room for it instead
    // of placing expert layers over it.
    if (!cfg_.mmproj_path.empty() && !load_vision()) {
        return false;
    }

    const int max_ctx = cfg_.device.max_ctx > 0 ? cfg_.device.max_ctx : 8192;
    if (!load_nemochonk_model(cfg_.model_path, backend_, expert_backend_, max_ctx, w_)) {
        std::fprintf(stderr, "[nemochonk] model load failed: %s\n", luce_last_error());
        return false;
    }
    if (image_input_) {
        if (w_.img_id < 0 || w_.img_break_id < 0 || w_.img_end_id < 0) {
            std::fprintf(stderr, "[vision] this model's vocabulary lacks [IMG]/[IMG_BREAK]/[IMG_END]\n");
            return false;
        }
        if (w_.n_embd != vision_config_.language_dimension) {
            std::fprintf(stderr, "[vision] projector width %d does not match model width %d\n",
                         vision_config_.language_dimension, w_.n_embd);
            return false;
        }
    }

    if (!create_nemochonk_cache(backend_, w_, max_ctx, cache_)) {
        std::fprintf(stderr, "[nemochonk] cache allocation failed (max_ctx=%d)\n", max_ctx);
        return false;
    }
    chunk_ = cfg_.chunk > 0 ? cfg_.chunk : 512;
    chunk_ = std::max(1, std::min(chunk_, cache_.max_ctx));

    if (!create_scheduler()) {
        std::fprintf(stderr, "[nemochonk] scheduler creation failed\n");
        return false;
    }
    std::printf("[nemochonk] loaded %s (%d layers, hidden=%d, vocab=%d, max_ctx=%d, chunk=%d, "
                "expert=%s)\n",
                cfg_.model_path.c_str(), w_.n_layer, w_.n_embd, w_.n_vocab,
                cache_.max_ctx, chunk_,
                cfg_.expert_device ? ("gpu:" + std::to_string(cfg_.expert_device->gpu)).c_str() : "none");
    std::fflush(stdout);
    return true;
}

void NemochonkBackend::print_ready_banner() const {
    std::printf("[nemochonk-daemon] ready (layers=%d hidden=%d vocab=%d max_ctx=%d chunk=%d)\n",
                w_.n_layer, w_.n_embd, w_.n_vocab, cache_.max_ctx, chunk_);
    std::fflush(stdout);
}

bool NemochonkBackend::park(ParkTarget target) {
    if (target == ParkTarget::TargetModel || target == ParkTarget::All) {
        if (!parked_) {
            // Snapshots are allocated on the host snapshot backend, never on
            // the target device, so parking cannot leave GPU-resident ones.
            free_nemochonk_weights(w_);
            w_.backend = backend_;
            w_.expert_backend = expert_backend_;
            parked_ = true;
            std::printf("[nemochonk] target parked\n");
            std::fflush(stdout);
        }
        return true;
    }
    return false;
}

bool NemochonkBackend::unpark(ParkTarget target) {
    if (target == ParkTarget::TargetModel || target == ParkTarget::All) {
        if (parked_) {
            const int max_ctx = cfg_.device.max_ctx > 0 ? cfg_.device.max_ctx : 8192;
            if (!load_nemochonk_model(cfg_.model_path, backend_, expert_backend_, max_ctx, w_)) {
                std::fprintf(stderr, "[nemochonk] unpark reload failed: %s\n", luce_last_error());
                return false;
            }
            parked_ = false;
            std::printf("[nemochonk] target unparked\n");
            std::fflush(stdout);
        }
        return true;
    }
    return false;
}

void NemochonkBackend::reset_recurrent_state() {
    for (int il = 0; il < w_.n_layer; ++il) {
        if (cache_.state[il]) {
            ggml_backend_tensor_memset(cache_.state[il], 0, 0, ggml_nbytes(cache_.state[il]));
        }
        if (cache_.conv[il]) {
            ggml_backend_tensor_memset(cache_.conv[il], 0, 0, ggml_nbytes(cache_.conv[il]));
        }
    }
    ggml_backend_synchronize(backend_);
}

bool NemochonkBackend::forward_embed(const float * embed, int n_tokens, int pos0,
                                     std::vector<float> & logits) {
    if (!nemochonk_graph_forward(backend_, expert_backend_, sched_, w_, cache_,
                                 pos0, n_tokens, embed, logits)) {
        std::fprintf(stderr, "[nemochonk] forward failed at pos0=%d n=%d: %s\n",
                     pos0, n_tokens, luce_last_error());
        return false;
    }
    return true;
}

bool NemochonkBackend::prefill_range(const std::vector<int32_t> & tokens, int begin, int end,
                                     const std::vector<int> & restore_points,
                                     const DaemonIO & io, int snap_slot, int snap_pos,
                                     const NemochonkImageRows * images) {
    const int n_embd = w_.n_embd;
    std::vector<float> embed_buf;
    // Cold and restored prefills share boundaries: each restore point (and the
    // inline snapshot position) starts a new chunk in both. Points at or before
    // `begin` are already behind a resumed prefill; points at/past `end` add
    // nothing.
    std::vector<int> cuts;
    cuts.reserve(restore_points.size() + 1);
    for (int c : restore_points) {
        if (c > begin && c < end) cuts.push_back(c);
    }
    if (snap_slot >= 0 && snap_pos > begin && snap_pos < end) cuts.push_back(snap_pos);
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());

    int pos = begin;
    bool snap_saved = false;
    while (pos < end) {
        if (io.is_cancelled()) return false;
        int limit = end;
        for (int c : cuts) {
            if (c > pos) {
                limit = std::min(limit, c);
                break;
            }
        }
        if (limit <= pos) limit = end;
        // Shrink chunks as the KV cache grows so the per-chunk masks, indexer
        // scores and top-k workspace stay bounded; short context is unchanged.
        const int step = nemochonk_prefill_chunk_for_pos(
            pos, chunk_, cache_.max_ctx, cache_.max_ctx_pad);
        const int n = std::min(step, limit - pos);
        embed_buf.resize((size_t) n_embd * n);
        if (!w_.embedder.embed(tokens.data() + pos, n, embed_buf.data())) {
            set_last_error("nemochonk: embedding failed");
            return false;
        }
        // Image rows replace the token embeddings at [IMG]/[IMG_BREAK]
        // positions; chunk boundaries may split an image span.
        if (images) images->overwrite(embed_buf.data(), pos, n, n_embd);
        if (!forward_embed(embed_buf.data(), n, pos, last_logits_)) {
            return false;
        }
        cache_.cur_pos = pos + n;
        last_tok_ = tokens[pos + n - 1];
        pos += n;
        if (snap_slot >= 0 && !snap_saved && pos == snap_pos) {
            // save_nemochonk_snapshot builds a fresh snapshot before replacing
            // the slot, so a failure preserves the previous slot contents.
            if (save_nemochonk_snapshot(snap_backend_, cache_, snapshots_[snap_slot],
                                        snap_pos, last_tok_, last_logits_)) {
                std::printf("[snap] inline slot=%d cur_pos=%d\n", snap_slot, snap_pos);
                std::fflush(stdout);
                snap_saved = true;
            } else {
                std::fprintf(stderr, "[nemochonk] inline snapshot save failed slot=%d pos=%d\n",
                             snap_slot, snap_pos);
            }
        }
        if (io.is_cancelled()) return false;
    }
    return true;
}

bool NemochonkBackend::decode_loop(const GenerateRequest & req, const DaemonIO & io,
                                   ThinkingBudget & budget, GenerateResult & result,
                                   std::chrono::steady_clock::time_point t_decode_begin) {
    const int vocab = w_.n_vocab;
    if (last_logits_.size() != (size_t) vocab) {
        result.fail(GenerateErrorCode::DecodeFailed, "missing prefill logits");
        return false;
    }
    std::vector<float> embed_buf((size_t) w_.n_embd);
    const bool prof = backend_profile_enabled();
    double sample_ms = 0.0, embed_ms = 0.0;
    int forward_calls = 0;
    while ((int) result.tokens.size() < req.n_gen) {
        const auto t_s0 = std::chrono::steady_clock::now();
        int32_t tok = sample_logits(last_logits_.data(), vocab, sampler_,
                                    result.tokens, sampler_rng_);
        tok = budget.apply(tok).token;
        if (prof) sample_ms += seconds_since(t_s0) * 1e3;
        result.budget_forced_close = budget.forced_close();
        result.tokens.push_back(tok);
        io.emit(tok);
        if (io.is_cancelled()) {
            result.decode_s = seconds_since(t_decode_begin);
            result.fail(GenerateErrorCode::Cancelled, "cancelled during decode");
            return false;
        }
        const bool is_eos = (w_.eos_id >= 0 && tok == w_.eos_id) ||
                            (w_.eos_chat_id >= 0 && tok == w_.eos_chat_id);
        if (is_eos && !req.ignore_eos) break;
        if ((int) result.tokens.size() >= req.n_gen) break;

        if (cache_.cur_pos >= cache_.max_ctx) {
            result.decode_s = seconds_since(t_decode_begin);
            result.fail(GenerateErrorCode::ContextOverflow, "context full during decode");
            return false;
        }
        const auto t_e0 = std::chrono::steady_clock::now();
        if (!w_.embedder.embed(&tok, 1, embed_buf.data())) {
            result.decode_s = seconds_since(t_decode_begin);
            result.fail(GenerateErrorCode::DecodeFailed, "embedding failed");
            return false;
        }
        if (prof) embed_ms += seconds_since(t_e0) * 1e3;
        if (!forward_embed(embed_buf.data(), 1, cache_.cur_pos, last_logits_)) {
            result.decode_s = seconds_since(t_decode_begin);
            result.fail(GenerateErrorCode::DecodeFailed, luce_last_error());
            return false;
        }
        last_tok_ = tok;
        ++forward_calls;
        cache_.cur_pos++;
    }
    result.decode_s = seconds_since(t_decode_begin);
    if (prof && forward_calls > 0) {
        std::fprintf(stderr,
            "[nemochonk-profile] decode steps=%d wall=%.2fms/step sample=%.3fms/step embed=%.3fms/step\n",
            forward_calls, result.decode_s * 1e3 / forward_calls,
            sample_ms / forward_calls, embed_ms / forward_calls);
    }
    return true;
}

GenerateResult NemochonkBackend::generate_impl(const GenerateRequest & req,
                                               const DaemonIO & io) {
    GenerateResult result;
    ThinkingBudget budget(req.budget_hook, req.n_gen);
    DaemonIO out_io = io.with_token_callback(req.on_token);
    sampler_ = req.sampler;
    sampler_rng_.seed(request_rng_seed(sampler_));
    last_logits_.clear();
    last_tok_ = -1;

    if (req.prompt.empty()) {
        result.fail(GenerateErrorCode::PrefillFailed, "empty prompt");
        out_io.emit(-1);
        return result;
    }
    if (prompt_overflows(req, cache_.max_ctx)) {
        result.fail(GenerateErrorCode::ContextOverflow, "prompt and generation exceed context");
        out_io.emit(-1);
        return result;
    }

    NemochonkImageRows image_rows;
    const NemochonkImageRows * images = nullptr;
    if (req.images) {
        if (!image_input_ || !vision_) {
            result.fail(GenerateErrorCode::BackendSpecific, "this model was started without --mmproj");
            out_io.emit(-1);
            return result;
        }
        const auto * prompt = dynamic_cast<const NemochonkImagePrompt *>(req.images.get());
        std::string image_error = "image binding does not match the prompt";
        if (!prompt || prompt->owner != this || !prompt->matches(req.prompt) ||
            !encode_images(*prompt, image_rows, image_error)) {
            result.fail(GenerateErrorCode::BackendSpecific, image_error);
            out_io.emit(-1);
            return result;
        }
        images = &image_rows;
    }

    cache_.cur_pos = 0;
    reset_recurrent_state();
    const auto t_pre0 = std::chrono::steady_clock::now();
    if (!prefill_range(req.prompt, 0, (int) req.prompt.size(), req.restore_points, out_io,
                       images ? -1 : req.snap_slot, images ? -1 : req.snap_pos, images)) {
        result.prefill_s = seconds_since(t_pre0);
        if (out_io.is_cancelled()) {
            result.fail(GenerateErrorCode::Cancelled, "cancelled during prefill");
        } else {
            result.fail(GenerateErrorCode::PrefillFailed, luce_last_error());
        }
        out_io.emit(-1);
        return result;
    }
    result.prefill_s = seconds_since(t_pre0);
    if (req.n_gen <= 0) {
        out_io.emit(-1);
        result.succeed();
        return result;
    }

    const auto t_dec0 = std::chrono::steady_clock::now();
    const bool ok = decode_loop(req, out_io, budget, result, t_dec0);
    out_io.emit(-1);
    if (!ok) return result;
    result.succeed();
    return result;
}

GenerateResult NemochonkBackend::restore_and_generate_impl(int slot,
                                                           const GenerateRequest & req,
                                                           const DaemonIO & io) {
    GenerateResult result;
    DaemonIO out_io = io.with_token_callback(req.on_token);
    if (req.images) {
        // A snapshot is keyed by tokens, and image marker tokens do not
        // identify which image stood behind them.
        result.fail(GenerateErrorCode::BackendSpecific,
                    "image requests cannot resume from a snapshot");
        out_io.emit(-1);
        return result;
    }
    if (req.prompt.empty()) {
        result.fail(GenerateErrorCode::PrefillFailed, "empty prompt");
        out_io.emit(-1);
        return result;
    }
    if (prompt_overflows(req, cache_.max_ctx)) {
        result.fail(GenerateErrorCode::ContextOverflow, "prompt and generation exceed context");
        out_io.emit(-1);
        return result;
    }
    if (slot < 0 || slot >= PREFIX_SLOTS || !snapshots_[slot].ctx) {
        result.fail(GenerateErrorCode::InvalidSnapshotSlot);
        out_io.emit(-1);
        return result;
    }
    const NemochonkSnapshot & snap = snapshots_[slot];
    // Any unusable snapshot re-runs cold prefill; report the true cut (0) so
    // the server never logs a cache hit for work that was recomputed.
    const auto cold_fallback = [&](const char * why) {
        std::fprintf(stderr,
                     "[nemochonk] restore slot=%d fallback cold prefill: %s (snap_pos=%d prompt=%zu)\n",
                     slot, why, snap.cur_pos, req.prompt.size());
        GenerateResult cold = generate_impl(req, io);
        cold.restored_prefix_tokens = 0;
        cold.restore_cut_reported = true;
        return cold;
    };
    if (snap.cur_pos < 0 || snap.cur_pos > cache_.max_ctx) {
        return cold_fallback("snapshot position out of range");
    }
    if (snap.cur_pos > (int) req.prompt.size()) {
        return cold_fallback("snapshot longer than prompt");
    }
    const int vocab = w_.n_vocab;
    const bool have_logits = (int) snap.logits.size() == vocab;
    if (snap.cur_pos == (int) req.prompt.size() && req.n_gen > 0 && !have_logits) {
        return cold_fallback("exact-length snapshot has no logits");
    }
    if (!restore_nemochonk_snapshot(cache_, snap)) {
        return cold_fallback("snapshot does not match live cache");
    }
    cache_.cur_pos = snap.cur_pos;
    last_logits_.clear();
    if (have_logits) last_logits_ = snap.logits;
    last_tok_ = snap.last_tok;

    ThinkingBudget budget(req.budget_hook, req.n_gen);
    sampler_ = req.sampler;
    sampler_rng_.seed(request_rng_seed(sampler_));

    result.restored_prefix_tokens = snap.cur_pos;
    result.restore_cut_reported = true;

    const auto t_pre0 = std::chrono::steady_clock::now();
    if (snap.cur_pos < (int) req.prompt.size()) {
        if (!prefill_range(req.prompt, snap.cur_pos, (int) req.prompt.size(), req.restore_points,
                           out_io, req.snap_slot, req.snap_pos, nullptr)) {
            result.prefill_s = seconds_since(t_pre0);
            if (out_io.is_cancelled()) {
                result.fail(GenerateErrorCode::Cancelled, "cancelled during prefill");
            } else {
                result.fail(GenerateErrorCode::BackendSpecific, luce_last_error());
            }
            out_io.emit(-1);
            return result;
        }
    }
    result.prefill_s = seconds_since(t_pre0);
    if (req.n_gen <= 0) {
        out_io.emit(-1);
        result.succeed();
        return result;
    }

    const auto t_dec0 = std::chrono::steady_clock::now();
    const bool ok = decode_loop(req, out_io, budget, result, t_dec0);
    out_io.emit(-1);
    if (!ok) return result;
    result.succeed();
    return result;
}

bool NemochonkBackend::snapshot_save(int slot) {
    if (slot < 0 || slot >= PREFIX_SLOTS) return false;
    if (!save_nemochonk_snapshot(snap_backend_, cache_, snapshots_[slot],
                                 cache_.cur_pos, last_tok_, last_logits_)) {
        std::fprintf(stderr, "[nemochonk] snapshot save failed slot=%d pos=%d\n",
                     slot, cache_.cur_pos);
        return false;
    }
    std::printf("[nemochonk] snapshot saved slot=%d pos=%d\n", slot, cache_.cur_pos);
    std::fflush(stdout);
    return true;
}

void NemochonkBackend::snapshot_free(int slot) {
    if (slot < 0 || slot >= PREFIX_SLOTS) return;
    free_nemochonk_snapshot(snapshots_[slot]);
}

bool NemochonkBackend::snapshot_used(int slot) const {
    if (slot < 0 || slot >= PREFIX_SLOTS) return false;
    return snapshots_[slot].ctx != nullptr;
}

int NemochonkBackend::snapshot_cur_pos(int slot) const {
    if (slot < 0 || slot >= PREFIX_SLOTS) return 0;
    return snapshots_[slot].cur_pos;
}

ModelBackend::SnapshotRef NemochonkBackend::snapshot_ref(int slot) const {
    SnapshotRef ref;
    if (slot < 0 || slot >= PREFIX_SLOTS) return ref;
    const NemochonkSnapshot & snap = snapshots_[slot];
    if (!snap.ctx) return ref;
    ref.ctx = snap.ctx;
    ref.buf = snap.buf;
    ref.cur_pos = snap.cur_pos;
    ref.last_tok = snap.last_tok;
    return ref;
}

bool NemochonkBackend::snapshot_adopt(int slot, ggml_context * ctx,
                                      ggml_backend_buffer_t buf, int cur_pos,
                                      int32_t last_tok) {
    if (slot < 0 || slot >= PREFIX_SLOTS) return false;
    if (!adopt_nemochonk_snapshot(ctx, buf, cur_pos, last_tok, cache_, snapshots_[slot])) {
        return false;
    }
    std::fprintf(stderr, "[nemochonk] snapshot adopted slot=%d pos=%d last_tok=%d\n",
                 slot, cur_pos, last_tok);
    return true;
}

size_t NemochonkBackend::snapshot_bytes_estimate(int tokens) const {
    return nemochonk_snapshot_bytes_estimate(cache_, tokens);
}

ModelBackend::MemoryReport NemochonkBackend::memory_report() const {
    MemoryReport report;
    if (!cache_.buf) return report;
    report.available = true;
    report.cache.host = ggml_backend_buffer_is_host(cache_.buf);
    report.cache.capacity_tokens = cache_.max_ctx;
    report.cache.live_tokens = cache_.cur_pos;
    for (int il = 0; il < w_.n_layer; ++il) {
        if (cache_.k[il]) {
            report.cache.kv_bytes += (uint64_t) ggml_nbytes(cache_.k[il]) +
                                     (uint64_t) ggml_nbytes(cache_.v[il]) +
                                     (uint64_t) ggml_nbytes(cache_.indexer_k[il]);
        }
        if (cache_.state[il]) {
            report.cache.recurrent_bytes += (uint64_t) ggml_nbytes(cache_.state[il]) +
                                            (uint64_t) ggml_nbytes(cache_.conv[il]);
        }
    }
    const uint64_t allocated = (uint64_t) ggml_backend_buffer_get_size(cache_.buf);
    const uint64_t named = report.cache.kv_bytes + report.cache.recurrent_bytes;
    report.cache.other_bytes = allocated > named ? allocated - named : 0;
    report.cache.host_state_bytes = last_logits_.capacity() * sizeof(float);
    for (int slot = 0; slot < PREFIX_SLOTS; ++slot) {
        const NemochonkSnapshot & snap = snapshots_[slot];
        if (!snap.ctx || !snap.buf) continue;
        MemoryReport::Snapshot s;
        s.slot = slot;
        s.tokens = snap.cur_pos;
        s.bytes = (uint64_t) ggml_backend_buffer_get_size(snap.buf);
        s.host = ggml_backend_buffer_is_host(snap.buf);
        s.host_copy_bytes = snap.logits.capacity() * sizeof(float);
        report.snapshots.push_back(s);
    }
    return report;
}

bool NemochonkBackend::handle_compress(const std::string & line, const DaemonIO & io) {
    (void) line;
    io.emit(-1);
    return false;
}

void NemochonkBackend::free_drafter() {}

void NemochonkBackend::shutdown() {
    vision_.reset();  // its projector buffer lives on vision_backend_
    if (vision_backend_owned_ && vision_backend_) {
        ggml_backend_free(vision_backend_);
        vision_backend_ = nullptr;
        vision_backend_owned_ = false;
    }
    for (int i = 0; i < PREFIX_SLOTS; ++i) {
        free_nemochonk_snapshot(snapshots_[i]);
    }
    free_nemochonk_cache(cache_);
    free_nemochonk_weights(w_);
    if (sched_) {
        ggml_backend_sched_free(sched_);
        sched_ = nullptr;
    }
    free_snapshot_backend(snap_backend_, backend_);
    snap_backend_ = nullptr;
    if (cpu_backend_) {
        ggml_backend_free(cpu_backend_);
        cpu_backend_ = nullptr;
    }
    if (expert_backend_) {
        ggml_backend_free(expert_backend_);
        expert_backend_ = nullptr;
    }
    if (backend_) {
        ggml_backend_free(backend_);
        backend_ = nullptr;
    }
}

}  // namespace luce::common
