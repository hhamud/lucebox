// Hybrid cache for NemoChonk: attention KV, indexer KV, GDN states, conv states.
#pragma once

#include "nemochonk_internal.h"

#include <cstdint>
#include <vector>

namespace luce::common {

struct NemochonkCache {
    int max_ctx = 0;
    int max_ctx_pad = 0;
    int cur_pos = 0;
    int n_layer = 0;
    int n_attn = 0;
    int n_recr = 0;
    int n_vocab = 0;

    ggml_backend_t        backend = nullptr;  // device backend owning buf
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;

    // Per-layer tensors; null for layers of the other kind.
    std::vector<ggml_tensor *> k;           // attn: F16 [256, max_ctx_pad, 1]
    std::vector<ggml_tensor *> v;           // attn: F16 [256, max_ctx_pad, 1]
    std::vector<ggml_tensor *> indexer_k;   // attn: F16 [128, max_ctx_pad]
    std::vector<ggml_tensor *> state;       // recr: F32 [128, 128, 24]
    std::vector<ggml_tensor *> conv;        // recr: F32 [3, 16896]
};

struct NemochonkSnapshot {
    int  cur_pos = 0;
    int32_t last_tok = -1;
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    std::vector<ggml_tensor *> k;
    std::vector<ggml_tensor *> v;
    std::vector<ggml_tensor *> indexer_k;
    std::vector<ggml_tensor *> state;
    std::vector<ggml_tensor *> conv;
    ggml_tensor * logits_tensor = nullptr;  // optional F32 [n_vocab] "snap_logits" in ctx
    std::vector<float> logits;  // logits after cur_pos tokens, when captured at a boundary
};

bool create_nemochonk_cache(ggml_backend_t backend, const NemoChonkWeights & w,
                            int max_ctx, NemochonkCache & out);
void free_nemochonk_cache(NemochonkCache & c);

// Snapshots are allocated on `snap_backend` (the host/CPU snapshot backend) and
// hold the full padded cache tensors plus optional next-token logits. A failed
// save leaves `snap` untouched.
bool save_nemochonk_snapshot(ggml_backend_t snap_backend, const NemochonkCache & cache,
                             NemochonkSnapshot & snap, int cur_pos, int32_t last_tok,
                             const std::vector<float> & logits);
bool restore_nemochonk_snapshot(NemochonkCache & cache, const NemochonkSnapshot & snap);
void free_nemochonk_snapshot(NemochonkSnapshot & s);
// Takes ownership of ctx/buf on success; on failure leaves `snap` empty and the
// caller still owns ctx/buf.
bool adopt_nemochonk_snapshot(ggml_context * ctx, ggml_backend_buffer_t buf,
                              int cur_pos, int32_t last_tok,
                              const NemochonkCache & cache, NemochonkSnapshot & snap);

// Full padded snapshot allocation size for an estimate at `tokens` (>0), or 0
// when nothing would be stored. Snapshots hold the full padded cache tensors so
// the cost is independent of cur_pos; the estimate exists so the prefix cache
// can budget resident snapshots.
size_t nemochonk_snapshot_bytes_estimate(const NemochonkCache & cache, int tokens);

}  // namespace luce::common
