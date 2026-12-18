// NemoChonk graph builder and forward execution (target + optional expert device).
#pragma once

#include "nemochonk_internal.h"
#include "nemochonk_cache.h"

#include <vector>

struct ggml_backend_sched;
typedef struct ggml_backend_sched * ggml_backend_sched_t;

namespace luce::common {

// Maximum graph nodes / tensors allocated per forward graph.
constexpr int kNemochonkGraphNodes = 32768;

// Build and run one forward pass of `n_tokens` tokens starting at absolute
// position `pos0`. `embed` is F32 [n_embd, n_tokens] on the host. Writes the
// logits of the last token of the chunk into `out_logits`.
bool nemochonk_graph_forward(ggml_backend_t target_backend,
                             ggml_backend_t expert_backend,
                             ggml_backend_sched_t sched,
                             const NemoChonkWeights & w,
                             NemochonkCache & cache,
                             int pos0, int n_tokens,
                             const float * embed,
                             std::vector<float> & out_logits);

}  // namespace luce::common
