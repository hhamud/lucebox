#include "nemochonk_batch_engine.h"

#include "nemochonk_backend.h"

#include "common/sampler.h"
#include "nemochonk_graph.h"

#include "ggml-cuda-gdn-chain.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace luce::common {

NemochonkBatchEngine::NemochonkBatchEngine(NemochonkBackend & backend)
    : owner_(backend) {}

NemochonkBatchEngine::~NemochonkBatchEngine() {
    if (cache1_ready_) {
        free_nemochonk_cache(cache1_);
        cache1_ready_ = false;
    }
}

bool NemochonkBatchEngine::init() {
    const int max_ctx = owner_.cache_.max_ctx;
    if (!create_nemochonk_cache(owner_.backend_, owner_.w_, max_ctx, cache1_)) {
        std::fprintf(stderr, "[nemochonk] second slot cache allocation failed (max_ctx=%d)\n", max_ctx);
        return false;
    }
    cache1_ready_ = true;
    return true;
}

NemochonkCache & NemochonkBatchEngine::cache_of(int slot) {
    return slot == 0 ? owner_.cache_ : cache1_;
}

const NemochonkCache & NemochonkBatchEngine::cache_of(int slot) const {
    return slot == 0 ? owner_.cache_ : cache1_;
}

int NemochonkBatchEngine::max_context() const {
    return owner_.cache_.max_ctx;
}

bool NemochonkBatchEngine::supports_images() const {
    return owner_.image_input_;
}

bool NemochonkBatchEngine::token_is_eos(int32_t token) const {
    return (owner_.w_.eos_id >= 0 && token == owner_.w_.eos_id) ||
           (owner_.w_.eos_chat_id >= 0 && token == owner_.w_.eos_chat_id);
}

int NemochonkBatchEngine::max_decode_tokens() const {
    return owner_.mtp_depth_ > 0 ? owner_.mtp_depth_ + 1 : 1;
}

void NemochonkBatchEngine::reset_slot_state(int slot) {
    Slot & s = slots_[slot];
    s.request_id = 0;
    s.prompt.clear();
    s.prefill_pos = 0;
    s.history.clear();
    s.pending = -1;
    s.pending_h.clear();
    s.mtp_ok = false;
    s.image_handle.reset();
    s.image_rows = NemochonkImageRows{};
    s.has_images = false;

    NemochonkCache & cache = cache_of(slot);
    ggml_backend_buffer_clear(cache.buf, 0);
    if (cache.spec_slot0) {
        const int32_t slab = 0;
        ggml_backend_tensor_set(cache.spec_slot0, &slab, 0, sizeof slab);
    }
    cache.cur_pos = 0;
}

BatchEngine::AdmitResult NemochonkBatchEngine::admit(
        uint64_t request_id, const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler) {
    return admit_impl(request_id, prompt, sampler, {}, false);
}

BatchEngine::AdmitResult NemochonkBatchEngine::admit_bounded(
        uint64_t request_id, const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler, int max_new_tokens, const AdmitMeta & meta) {
    (void) max_new_tokens;
    (void) meta;
    return admit_impl(request_id, prompt, sampler, {}, false);
}

BatchEngine::AdmitResult NemochonkBatchEngine::admit_images(
        uint64_t request_id, const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler, const ImagePromptHandle & images,
        const PrefixStorePlan * prefix) {
    (void) prefix;
    return admit_impl(request_id, prompt, sampler, images, true);
}

BatchEngine::AdmitResult NemochonkBatchEngine::admit_impl(
        uint64_t request_id, const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler, const ImagePromptHandle & images,
        bool has_images) {
    AdmitResult result;
    int slot = -1;
    for (int i = 0; i < kSlots; ++i) {
        if (!slots_[i].occupied) { slot = i; break; }
    }
    if (slot < 0) {
        result.status = AdmitResult::Status::busy;
        result.error = "both NemoChonk slots are busy";
        return result;
    }
    if (prompt.empty()) {
        result.status = AdmitResult::Status::failed;
        result.error = "empty prompt";
        return result;
    }
    if ((int) prompt.size() > max_context()) {
        result.status = AdmitResult::Status::capacity_exceeded;
        result.error = "prompt exceeds the NemoChonk context";
        return result;
    }
    if (has_images) {
        if (!owner_.image_input_) {
            result.status = AdmitResult::Status::failed;
            result.error = "this model was started without --mmproj";
            return result;
        }
        if (!images) {
            result.status = AdmitResult::Status::failed;
            result.error = "image payload missing";
            return result;
        }
    }

    reset_slot_state(slot);
    Slot & s = slots_[slot];
    s.occupied = true;
    s.request_id = request_id;
    s.sampler = sampler;
    s.rng.seed(request_rng_seed(sampler));
    s.prompt = prompt;
    s.prefill_pos = 0;
    s.mtp_ok = owner_.w_.mtp.present && cache_of(slot).mtp_k &&
               cache_of(slot).verify_rollback_ok && owner_.mtp_depth_ > 0;

    if (has_images) {
        const NemochonkImagePrompt * img =
            static_cast<const NemochonkImagePrompt *>(images.get());
        std::string error;
        NemochonkImageRows rows;
        if (!owner_.encode_images(*img, rows, error)) {
            s.occupied = false;
            result.status = AdmitResult::Status::failed;
            result.error = error.empty() ? "image encoding failed" : error;
            return result;
        }
        s.image_handle = images;
        s.image_rows = std::move(rows);
        s.has_images = true;
    }

    result.status = AdmitResult::Status::admitted;
    result.slot = slot;
    return result;
}

void NemochonkBatchEngine::retire(int slot) {
    if (slot < 0 || slot >= kSlots) return;
    slots_[slot].occupied = false;
    slots_[slot].image_handle.reset();
    slots_[slot].image_rows = NemochonkImageRows{};
    slots_[slot].has_images = false;
}

StepPlanLimits NemochonkBatchEngine::step_plan_limits(int decode_rows) const {
    const int granule = std::max(1, owner_.chunk_);
    const int prefill_slots = kSlots - std::clamp(decode_rows, 0, kSlots);
    if (decode_rows > 0) {
        const int sequences = std::min(prefill_slots, 1);
        return {sequences, granule, sequences * granule, granule, 0.5, 2048};
    }
    return {prefill_slots, granule, prefill_slots * granule, granule};
}

bool NemochonkBatchEngine::embed_tokens(const int32_t * tokens, int n,
                                        std::vector<float> & out) {
    if (n <= 0) return false;
    out.resize((size_t) owner_.w_.n_embd * (size_t) n);
    return owner_.w_.embedder.embed(tokens, n, out.data());
}

bool NemochonkBatchEngine::rollback_slot(int slot, int total_rows, int retained_rows) {
    NemochonkCache & cache = cache_of(slot);
    if (!cache.verify_rollback_ok || retained_rows < 1 || retained_rows > total_rows) {
        return false;
    }
    const int r = owner_.w_.ssm_householder;
    std::vector<ggml_cuda_gdn_chain_commit_layer> layers;
    layers.reserve((size_t) owner_.w_.n_layer);
    for (int il = 0; il < owner_.w_.n_layer; ++il) {
        if (il < (int) cache.spec_log.size() && cache.spec_log[il] && cache.state[il]) {
            layers.push_back({(const float *) cache.spec_log[il]->data,
                              (const float *) cache.state[il]->data,
                              (float *) cache.state[il]->data});
        }
    }
    if (layers.empty()) return false;
    if (!ggml_backend_cuda_gdn_chain_commit(owner_.backend_, layers.data(),
                                            (int) layers.size(),
                                            owner_.w_.ssm_d_state, owner_.w_.ssm_n_group,
                                            (int64_t) total_rows * r, retained_rows * r)) {
        return false;
    }
    for (int il = 0; il < owner_.w_.n_layer; ++il) {
        if (il < (int) cache.spec_conv_rows.size() &&
            retained_rows - 1 < (int) cache.spec_conv_rows[il].size() &&
            cache.spec_conv_rows[il][retained_rows - 1] && cache.conv[il]) {
            ggml_backend_tensor_copy_async(owner_.backend_, owner_.backend_,
                cache.spec_conv_rows[il][retained_rows - 1], cache.conv[il]);
        }
    }
    return true;
}

BatchEngine::PrefillOutput NemochonkBatchEngine::prefill_slot(int slot, int max_tokens) {
    PrefillOutput out;
    out.slot = slot;
    if (slot < 0 || slot >= kSlots || !slots_[slot].occupied) {
        out.status = PrefillOutput::Status::failed;
        out.error = "invalid prefill slot";
        return out;
    }
    Slot & s = slots_[slot];
    NemochonkCache & cache = cache_of(slot);
    const int total = (int) s.prompt.size();
    const int pos = s.prefill_pos;
    const int n = std::min({max_tokens, owner_.chunk_, total - pos});
    if (n <= 0) {
        out.status = PrefillOutput::Status::failed;
        out.error = "empty prefill slice";
        return out;
    }
    if (pos + n > cache.max_ctx) {
        out.status = PrefillOutput::Status::failed;
        out.error = "prompt exceeds context";
        return out;
    }

    std::vector<float> embed;
    if (!embed_tokens(s.prompt.data() + pos, n, embed)) {
        out.status = PrefillOutput::Status::failed;
        out.error = "embedding failed";
        return out;
    }
    if (s.has_images && s.image_rows.prompt) {
        s.image_rows.overwrite(embed.data(), pos, n, owner_.w_.n_embd);
    }

    const bool want_hidden = s.mtp_ok;
    std::vector<float> logits;
    std::vector<float> hidden;
    if (!nemochonk_graph_forward_ex(owner_.backend_, owner_.expert_backend_,
                                    owner_.sched_, owner_.w_, cache,
                                    pos, n, embed.data(), false, want_hidden, false,
                                    logits, hidden)) {
        out.status = PrefillOutput::Status::failed;
        out.error = luce_last_error();
        return out;
    }

    if (s.mtp_ok) {
        if (pos + n > cache.mtp_max_ctx) {
            s.mtp_ok = false;
            s.pending_h.clear();
        } else {
            const int n_embd = owner_.w_.n_embd;
            std::vector<float> hidden_in((size_t) n_embd * (size_t) n, 0.0f);
            if ((int) s.pending_h.size() == n_embd) {
                std::memcpy(hidden_in.data(), s.pending_h.data(), sizeof(float) * (size_t) n_embd);
            }
            for (int j = 1; j < n; ++j) {
                std::memcpy(hidden_in.data() + (size_t) j * n_embd,
                            hidden.data() + (size_t) (j - 1) * n_embd,
                            sizeof(float) * (size_t) n_embd);
            }
            if (!nemochonk_mtp_kv_update(owner_.backend_, owner_.expert_backend_,
                                         owner_.kv_sched_, owner_.w_, cache,
                                         pos, n, embed.data(), hidden_in.data())) {
                s.mtp_ok = false;
                s.pending_h.clear();
            } else {
                s.pending_h.assign(hidden.end() - n_embd, hidden.end());
            }
        }
    }

    cache.cur_pos = pos + n;
    s.prefill_pos = pos + n;

    if (s.prefill_pos >= total) {
        if (logits.size() != (size_t) owner_.w_.n_vocab) {
            out.status = PrefillOutput::Status::failed;
            out.error = "missing prefill logits";
            return out;
        }
        const int32_t tok = sample_logits(logits.data(), owner_.w_.n_vocab,
                                          s.sampler, s.history, s.rng);
        s.history.push_back(tok);
        s.pending = tok;
        out.status = PrefillOutput::Status::completed;
        out.token = tok;
    } else {
        out.status = PrefillOutput::Status::advanced;
    }
    return out;
}

BatchEngine::DecodeOutput NemochonkBatchEngine::decode_ar(int slot, int32_t input_token) {
    DecodeOutput out;
    out.slot = slot;
    Slot & s = slots_[slot];
    NemochonkCache & cache = cache_of(slot);
    const int pos = cache.cur_pos;
    if (pos + 1 > cache.max_ctx) {
        out.failed = true;
        out.error = "context overflow";
        return out;
    }
    std::vector<float> embed;
    if (!embed_tokens(&input_token, 1, embed)) {
        out.failed = true;
        out.error = "embedding failed";
        return out;
    }
    std::vector<float> logits, hidden;
    const bool want_hidden = s.mtp_ok;
    if (!nemochonk_graph_forward_ex(owner_.backend_, owner_.expert_backend_,
                                    owner_.sched_, owner_.w_, cache,
                                    pos, 1, embed.data(), false, want_hidden, false,
                                    logits, hidden)) {
        out.failed = true;
        out.error = luce_last_error();
        return out;
    }
    if (s.mtp_ok) {
        const int n_embd = owner_.w_.n_embd;
        std::vector<float> old_hidden((size_t) n_embd, 0.0f);
        if ((int) s.pending_h.size() == n_embd) {
            std::memcpy(old_hidden.data(), s.pending_h.data(), sizeof(float) * (size_t) n_embd);
        }
        if (pos + 1 > cache.mtp_max_ctx ||
            !nemochonk_mtp_kv_update(owner_.backend_, owner_.expert_backend_,
                                     owner_.kv_sched_, owner_.w_, cache,
                                     pos, 1, embed.data(), old_hidden.data())) {
            s.mtp_ok = false;
            s.pending_h.clear();
        } else {
            s.pending_h.assign(hidden.begin(), hidden.end());
        }
    }
    cache.cur_pos = pos + 1;
    if (logits.size() != (size_t) owner_.w_.n_vocab) {
        out.failed = true;
        out.error = "missing decode logits";
        return out;
    }
    const int32_t tok = sample_logits(logits.data(), owner_.w_.n_vocab,
                                      s.sampler, s.history, s.rng);
    s.history.push_back(tok);
    s.pending = tok;
    out.token = tok;
    return out;
}

BatchEngine::DecodeOutput NemochonkBatchEngine::decode_mtp(
        int slot, int32_t input_token, int k) {
    DecodeOutput out;
    out.slot = slot;
    Slot & s = slots_[slot];
    NemochonkCache & cache = cache_of(slot);
    const int pos = cache.cur_pos;
    const int n_embd = owner_.w_.n_embd;
    const int vocab = owner_.w_.n_vocab;

    if (pos + k + 1 > cache.max_ctx || pos + k > cache.mtp_max_ctx) {
        return decode_ar(slot, input_token);
    }

    std::vector<int32_t> dr((size_t) k);
    std::vector<float> cur_hidden = s.pending_h;
    std::vector<float> d_hidden;
    std::vector<float> embed_buf;
    int32_t feed = input_token;
    for (int i = 0; i < k; ++i) {
        if (!embed_tokens(&feed, 1, embed_buf)) {
            out.failed = true;
            out.error = "embedding failed";
            return out;
        }
        int32_t best = 0;
        d_hidden.clear();
        if (!nemochonk_mtp_draft(owner_.backend_, owner_.expert_backend_,
                                 owner_.draft_sched_, owner_.w_, cache,
                                 pos + i, embed_buf.data(), cur_hidden.data(),
                                 best, d_hidden, nullptr)) {
            out.failed = true;
            out.error = luce_last_error();
            return out;
        }
        dr[(size_t) i] = best;
        feed = best;
        cur_hidden.swap(d_hidden);
    }

    const int T = k + 1;
    std::vector<int32_t> vt((size_t) T);
    vt[0] = input_token;
    for (int i = 0; i < k; ++i) vt[(size_t) (i + 1)] = dr[(size_t) i];
    std::vector<float> v_embed;
    if (!embed_tokens(vt.data(), T, v_embed)) {
        out.failed = true;
        out.error = "embedding failed";
        return out;
    }
    std::vector<float> v_logits, v_hidden;
    ggml_tensor * logits_t = nullptr;
    if (!nemochonk_graph_forward_ex(owner_.backend_, owner_.expert_backend_,
                                    owner_.sched_, owner_.w_, cache,
                                    pos, T, v_embed.data(), true, true, true,
                                    v_logits, v_hidden, true, &logits_t)) {
        out.failed = true;
        out.error = luce_last_error();
        return out;
    }

    std::vector<float> lazy_row;
    auto fetch_row = [&](int r) -> const float * {
        if (logits_t) {
            lazy_row.resize((size_t) vocab);
            ggml_backend_tensor_get(logits_t, lazy_row.data(),
                (size_t) r * (size_t) vocab * sizeof(float),
                (size_t) vocab * sizeof(float));
            return lazy_row.data();
        }
        return v_logits.data() + (size_t) r * (size_t) vocab;
    };

    std::vector<int32_t> new_tokens;
    new_tokens.reserve((size_t) T);
    int accepted = 0;
    int j = 0;
    bool broke = false;
    int32_t final_tok = -1;
    for (int i = 0; i < k; ++i) {
        const float * row = fetch_row(i);
        int32_t sampled = sample_logits(row, vocab, s.sampler, s.history, s.rng);
        s.history.push_back(sampled);
        new_tokens.push_back(sampled);
        final_tok = sampled;
        j = i;
        if (sampled == dr[(size_t) i]) {
            ++accepted;
            continue;
        }
        broke = true;
        break;
    }
    if (!broke) {
        const float * row = fetch_row(k);
        int32_t sampled = sample_logits(row, vocab, s.sampler, s.history, s.rng);
        s.history.push_back(sampled);
        new_tokens.push_back(sampled);
        final_tok = sampled;
        j = k;
    }

    const int retained = j + 1;
    if (!rollback_slot(slot, T, retained)) {
        out.failed = true;
        out.error = "MTP verify rollback failed";
        return out;
    }

    // MTP cache catch-up for the retained input prefix.
    std::vector<int32_t> ct(vt.begin(), vt.begin() + retained);
    std::vector<float> c_embed, c_hidden((size_t) n_embd * (size_t) retained, 0.0f);
    if ((int) s.pending_h.size() == n_embd) {
        std::memcpy(c_hidden.data(), s.pending_h.data(), sizeof(float) * (size_t) n_embd);
    }
    for (int r = 1; r < retained; ++r) {
        std::memcpy(c_hidden.data() + (size_t) r * n_embd,
                    v_hidden.data() + (size_t) (r - 1) * n_embd,
                    sizeof(float) * (size_t) n_embd);
    }
    bool catch_ok = embed_tokens(ct.data(), retained, c_embed);
    if (catch_ok) {
        catch_ok = nemochonk_mtp_kv_update(owner_.backend_, owner_.expert_backend_,
                                           owner_.kv_sched_, owner_.w_, cache,
                                           pos, retained, c_embed.data(), c_hidden.data());
    }
    if (!catch_ok) {
        s.mtp_ok = false;
        s.pending_h.clear();
    } else {
        s.pending_h.assign(v_hidden.begin() + (size_t) j * n_embd,
                           v_hidden.begin() + (size_t) (j + 1) * n_embd);
    }
    cache.cur_pos = pos + retained;
    s.pending = final_tok;

    out.token = new_tokens.back();
    if (new_tokens.size() > 1) {
        out.committed_tokens.assign(new_tokens.begin(), new_tokens.end() - 1);
    }
    out.spec_offered = k;
    out.spec_accepted = accepted;
    return out;
}

BatchEngine::DecodeOutput NemochonkBatchEngine::decode_slot(
        int slot, int32_t input_token, bool allow_spec) {
    DecodeOutput out;
    out.slot = slot;
    if (slot < 0 || slot >= kSlots || !slots_[slot].occupied) {
        out.failed = true;
        out.error = "invalid decode slot";
        return out;
    }
    Slot & s = slots_[slot];
    if (s.history.empty()) {
        out.failed = true;
        out.error = "decode before prefill";
        return out;
    }
    // Scheduler-side hooks (thinking budget / grammar) may override the token
    // before feeding it back; keep sampler history aligned with the token that
    // is actually processed.
    if (s.history.back() != input_token) {
        s.history.back() = input_token;
    }
    int k = allow_spec ? std::min(owner_.mtp_depth_, NEMOCHONK_MTP_MAX_DEPTH) : 0;
    if (k > 0 && s.mtp_ok && cache_of(slot).mtp_k &&
        s.pending_h.size() == (size_t) owner_.w_.n_embd) {
        return decode_mtp(slot, input_token, k);
    }
    return decode_ar(slot, input_token);
}

BatchEngine::StepResult NemochonkBatchEngine::step(const StepPlan & plan) {
    StepResult result;
    for (const PrefillSlice & slice : plan.prefills) {
        result.prefills.push_back(prefill_slot(slice.slot, slice.max_tokens));
        if (result.prefills.back().status == PrefillOutput::Status::failed) {
            result.error = result.prefills.back().error;
            result.state_clean = false;
            return result;
        }
    }
    for (const StepInput & input : plan.decode) {
        result.decode.push_back(decode_slot(input.slot, input.token, input.allow_speculation));
        if (result.decode.back().failed) {
            result.error = result.decode.back().error;
            result.state_clean = false;
            return result;
        }
    }
    return result;
}

}  // namespace luce::common
