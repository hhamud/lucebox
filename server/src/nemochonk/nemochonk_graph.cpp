// NemoChonk graph: hyper-connections, GDP (gated delta net), sparse DSA
// attention with lightning indexer, dense + MoE FFN, two-device placement.
#include "nemochonk_graph.h"

#include "internal.h"

#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_set>

namespace luce::common {

size_t nemochonk_prefill_mem_budget_bytes() {
    static const size_t budget = []() -> size_t {
        const char * v = std::getenv("NEMOCHONK_PREFILL_MEM_MB");
        if (v && v[0]) {
            const long long mb = std::atoll(v);
            if (mb > 0) return (size_t) mb << 20;
            if (mb == 0) return 0;
        }
        return (size_t) 768 << 20;
    }();
    return budget;
}

int nemochonk_prefill_chunk_for_pos(int pos0, int want, int max_ctx, int max_ctx_pad) {
    if (want <= 0) return 1;
    const size_t budget = nemochonk_prefill_mem_budget_bytes();
    if (budget == 0) return want;
    // Peak transient bytes per (KV position * token) in the sparse path:
    //   F32 base mask 4 + F32 indexer scores 4 + F32 masked mask 4 +
    //   F16 attention mask 2 + tiled top-k workspace ~3 = ~11-12; use 16 for
    //   headroom (attention/moe activations, alignment, pool slack).
    constexpr size_t bytes_per_kv_token = 16;
    const int ctx = max_ctx > 0 ? max_ctx : 8192;
    int64_t max_pad = max_ctx_pad > 0 ? (int64_t) max_ctx_pad
                                       : (int64_t) (((ctx + 255) / 256) * 256);
    if (max_pad <= 0) max_pad = 256;
    int64_t kv_bound = (int64_t) pos0 + std::max(1, want);
    if (kv_bound > max_pad) kv_bound = max_pad;
    kv_bound = ((kv_bound + 255) / 256) * 256;
    if (kv_bound < 256) kv_bound = 256;
    const int64_t max_tokens =
        (int64_t) (budget / (bytes_per_kv_token * (size_t) kv_bound));
    if (max_tokens <= 0) return 1;
    return (int) std::min<int64_t>((int64_t) want, max_tokens);
}

namespace {

bool nemochonk_profile_enabled() {
    static const bool enabled = []() {
        const char * v = std::getenv("NEMOCHONK_PROFILE");
        return v && v[0] && v[0] != '0';
    }();
    return enabled;
}

struct Builder {
    ggml_context * c = nullptr;
    ggml_cgraph * gf = nullptr;
    const NemoChonkWeights & w;
    NemochonkCache & cache;
    int pos0 = 0;
    int T = 0;
    int kv_len = 0;
    int kv_pad = 0;
    ggml_tensor * kq_mask_base = nullptr;
    std::vector<ggml_tensor *> expert_nodes;

    Builder(ggml_context * ctx, ggml_cgraph * graph, const NemoChonkWeights & weights,
            NemochonkCache & cache_in, int p0, int n_tokens, int mask_width)
        : c(ctx), gf(graph), w(weights), cache(cache_in), pos0(p0), T(n_tokens), kv_len(p0 + n_tokens),
          kv_pad(mask_width) {}

    ggml_tensor * mm(ggml_tensor * weight, ggml_tensor * x) const {
        return ggml_mul_mat(c, weight, x);
    }

    // tiny-K F32 matmul for the hyper-connection streams: [M, 3] x [3, n_embd*T]
    // (or [M, 1] x [1, n_embd*T] for the write outer product). On the R9700
    // (gfx1201) rocBLAS miscomputes these skinny F32 GEMMs once the column
    // count passes 524288 (prompt chunks above 170 tokens), so split the
    // columns into token-aligned blocks of at most 128 tokens. GPUs without
    // that bug pay nothing for chunks that already fit.
    ggml_tensor * hc_mul_mat(ggml_tensor * weight, ggml_tensor * x) const {
        const int64_t n = x->ne[1];
        const int64_t chunk_cols = (int64_t) 128 * w.n_embd;
        if (n <= chunk_cols) {
            return ggml_mul_mat(c, weight, x);
        }
        ggml_tensor * out = nullptr;
        for (int64_t off = 0; off < n; off += chunk_cols) {
            const int64_t cols = std::min(chunk_cols, n - off);
            ggml_tensor * view = ggml_view_2d(c, x, x->ne[0], cols, x->nb[1],
                                              (size_t) off * x->nb[1]);
            ggml_tensor * part = ggml_mul_mat(c, weight, view);
            out = out ? ggml_concat(c, out, part, 1) : part;
        }
        return out;
    }

    ggml_tensor * read_streams(ggml_tensor * streams, ggml_tensor * weight, ggml_tensor * norm) const {
        // weight [3,1] x streams [3, n_embd*T] -> [1, n_embd*T]
        ggml_tensor * sum = hc_mul_mat(weight, streams);
        ggml_tensor * x = ggml_reshape_2d(c, sum, w.n_embd, T);
        x = ggml_rms_norm(c, x, w.rms_eps);
        x = ggml_mul(c, x, norm);
        return x;
    }

    ggml_tensor * write_streams(ggml_tensor * streams, ggml_tensor * mix, ggml_tensor * write_w,
                                ggml_tensor * update) const {
        ggml_tensor * w2 = ggml_reshape_2d(c, write_w, 1, w.hc_streams);
        ggml_tensor * u = ggml_reshape_2d(c, update, 1, (int64_t) w.n_embd * T);
        ggml_tensor * mixed = hc_mul_mat(mix, streams);
        ggml_tensor * added = hc_mul_mat(w2, u);
        return ggml_add(c, mixed, added);
    }

    ggml_tensor * relu_clamp_sqr(ggml_tensor * x, bool mark_expert = false) {
        if (w.relu_clamp > 0.0f) {
            x = ggml_scale(c, x, 1.0f / w.relu_clamp);
            if (mark_expert) expert_nodes.push_back(x);
            x = ggml_tanh(c, x);
            if (mark_expert) expert_nodes.push_back(x);
            x = ggml_scale(c, x, w.relu_clamp);
            if (mark_expert) expert_nodes.push_back(x);
        }
        x = ggml_relu(c, x);
        if (mark_expert) expert_nodes.push_back(x);
        x = ggml_sqr(c, x);
        if (mark_expert) expert_nodes.push_back(x);
        return x;
    }

    ggml_tensor * build_dense(ggml_tensor * x, const NemoChonkLayer & L) {
        ggml_tensor * up = mm(L.ffn_up, x);
        ggml_tensor * act = relu_clamp_sqr(up);
        return mm(L.ffn_down, act);
    }

    ggml_tensor * build_moe(ggml_tensor * x, ggml_tensor * routed, const NemoChonkLayer & L) {
        const int n_used = w.n_expert_used;
        const int dim = w.moe_latent_size;

        ggml_tensor * logits = mm(L.ffn_gate_inp, routed);       // [n_expert, T]
        ggml_tensor * probs = ggml_sigmoid(c, logits);           // [n_expert, T]
        ggml_tensor * sel_probs = probs;
        if (L.exp_probs_b) {
            sel_probs = ggml_add(c, w.router_bias_on_logits ? logits : probs, L.exp_probs_b);
        }
        ggml_tensor * selected = ggml_argsort_top_k(c, sel_probs, n_used);  // [n_used, T] I32

        ggml_tensor * probs3 = ggml_reshape_3d(c, probs, 1, w.n_expert, T);
        ggml_tensor * weights = ggml_get_rows(c, probs3, selected);          // [1, n_used, T]
        if (w.expert_weights_norm) {
            ggml_tensor * w2d = ggml_reshape_2d(c, weights, n_used, T);
            ggml_tensor * sum = ggml_sum_rows(c, w2d);                       // [1, T]
            sum = ggml_clamp(c, sum, 6.103515625e-5f, INFINITY);
            w2d = ggml_div(c, w2d, sum);
            weights = ggml_reshape_3d(c, w2d, 1, n_used, T);
        }
        if (w.expert_weights_scale != 0.0f && w.expert_weights_scale != 1.0f) {
            weights = ggml_scale(c, weights, w.expert_weights_scale);
        }
        // Emit the router-weight branch before the routed expert branch so
        // graph node order keeps all expert-device nodes of a layer in one
        // split (otherwise DFS from the combine visits down_exps first and
        // leaves weight ops as a separate target split between two expert
        // splits, doubling cross-device transitions per MoE layer).
        if (gf) ggml_build_forward_expand(gf, weights);

        ggml_tensor * latent = mm(L.ffn_latent_down, routed);    // [dim, T]
        ggml_tensor * latent3 = ggml_reshape_3d(c, latent, dim, 1, T);
        const bool mark_expert = !L.expert_on_target;
        ggml_tensor * up = ggml_mul_mat_id(c, L.ffn_up_exps, latent3, selected);  // [ff_exp, n_used, T]
        if (mark_expert) expert_nodes.push_back(up);
        ggml_tensor * act = relu_clamp_sqr(up, /*mark_expert=*/mark_expert);
        ggml_tensor * down = ggml_mul_mat_id(c, L.ffn_down_exps, act, selected);  // [dim, n_used, T]
        if (mark_expert) expert_nodes.push_back(down);

        // Fused route-weighted sum over the n_used expert outputs (same order
        // and rounding as mul + n_used-1 adds; one kernel instead of n_used+1).
        ggml_tensor * weights2d = ggml_reshape_2d(c, weights, n_used, T);
        ggml_tensor * moe_out = ggml_ds4_moe_fused_combine_shared(
            c, down, weights2d, nullptr);
        if (mark_expert) expert_nodes.push_back(moe_out);

        ggml_tensor * normed = ggml_rms_norm(c, moe_out, w.rms_eps);
        normed = ggml_mul(c, normed, L.ffn_routed_norm);

        ggml_tensor * shared = relu_clamp_sqr(mm(L.ffn_up_shexp, x));
        shared = mm(L.ffn_down_shexp, shared);
        ggml_tensor * latent_up = mm(L.ffn_latent_up, normed);
        return ggml_add(c, shared, latent_up);
    }

    ggml_tensor * build_mqa(ggml_tensor * x, const NemoChonkLayer & L, int il) {
        const int D = w.n_embd_head_k;
        const int H = w.n_head;

        ggml_tensor * q = mm(L.wq, x);  // [H*D, T]
        ggml_tensor * q3 = ggml_reshape_3d(c, q, D, H, T);
        ggml_tensor * k = mm(L.wk, x);  // [D, T]
        ggml_tensor * v = mm(L.wv, x);  // [D, T]

        // Store K/V into the attention cache at [pos0, pos0+T).
        ggml_tensor * k_f16 = ggml_cast(c, k, GGML_TYPE_F16);
        ggml_tensor * v_f16 = ggml_cast(c, v, GGML_TYPE_F16);
        ggml_tensor * k_dst = ggml_view_2d(c, cache.k[il], D, T,
            cache.k[il]->nb[1], (size_t) pos0 * cache.k[il]->nb[1]);
        ggml_tensor * v_dst = ggml_view_2d(c, cache.v[il], D, T,
            cache.v[il]->nb[1], (size_t) pos0 * cache.v[il]->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(c, k_f16, k_dst));
        ggml_build_forward_expand(gf, ggml_cpy(c, v_f16, v_dst));

        // Indexer key: LayerNorm(indexer_attn_k * x) -> append to indexer KV cache.
        ggml_tensor * k_idx = mm(L.indexer_attn_k, x);      // [128, T]
        k_idx = ggml_norm(c, k_idx, w.norm_eps);
        k_idx = ggml_mul(c, k_idx, L.indexer_k_norm);
        k_idx = ggml_add(c, k_idx, L.indexer_k_norm_b);
        k_idx = ggml_cast(c, k_idx, GGML_TYPE_F16);
        ggml_tensor * idx_dst = ggml_view_2d(c, cache.indexer_k[il], 128, T,
            cache.indexer_k[il]->nb[1], (size_t) pos0 * cache.indexer_k[il]->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(c, k_idx, idx_dst));

        ggml_tensor * mask_f16 = nullptr;
        const int n_kv = pos0 + T;
        if (n_kv <= w.indexer_top_k) {
            mask_f16 = ggml_cast(c, kq_mask_base, GGML_TYPE_F16);
        } else {
            // Lightning indexer query and head weights.
            ggml_tensor * qn = ggml_norm(c, x, w.norm_eps);
            qn = ggml_mul(c, qn, L.indexer_q_norm);
            qn = ggml_add(c, qn, L.indexer_q_norm_b);
            ggml_tensor * qp = mm(L.indexer_attn_q_b, qn);  // [128*4, T]
            ggml_tensor * q_idx = ggml_reshape_4d(c, qp, 128, w.indexer_n_head, T, 1);

            ggml_tensor * hw = mm(L.indexer_proj, x);       // [4, T]
            hw = ggml_scale(c, hw, 1.0f / std::sqrt((float) (128 * w.indexer_n_head)));
            hw = ggml_reshape_4d(c, hw, w.indexer_n_head, T, 1, 1);

            ggml_tensor * keys = ggml_view_2d(c, cache.indexer_k[il], 128, n_kv,
                cache.indexer_k[il]->nb[1], 0);
            ggml_tensor * scores = ggml_ds4_indexer_score(c, q_idx, hw, keys, pos0, 1);
            ggml_tensor * topk = ggml_top_k(c, scores, w.indexer_top_k);
            ggml_tensor * masked = ggml_ds4_indexer_mask(c, kq_mask_base, topk, 0);
            mask_f16 = ggml_cast(c, masked, GGML_TYPE_F16);
        }

        ggml_tensor * k_view = ggml_view_3d(c, cache.k[il], D, kv_pad, 1,
            cache.k[il]->nb[1], cache.k[il]->nb[2], 0);
        ggml_tensor * v_view = ggml_view_3d(c, cache.v[il], D, kv_pad, 1,
            cache.v[il]->nb[1], cache.v[il]->nb[2], 0);
        ggml_tensor * qfa = ggml_cont(c, ggml_permute(c, q3, 0, 2, 1, 3));  // [D, T, H, 1]
        ggml_tensor * attn = ggml_flash_attn_ext(c, qfa, k_view, v_view, mask_f16,
            1.0f / std::sqrt((float) D), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(attn, GGML_PREC_F32);
        ggml_tensor * attn2d = ggml_reshape_2d(c, attn, (int64_t) D * H, T);
        return mm(L.wo, attn2d);
    }

    ggml_tensor * build_gdp(ggml_tensor * x, const NemoChonkLayer & L, int il) {
        const int h = w.ssm_n_group;
        const int d = w.ssm_d_state;
        const int v = w.ssm_d_inner / h;
        const int r = w.ssm_householder;
        const int channels = h * (d + r * (d + v));

        ggml_tensor * qp = mm(L.wq, x);  // [h*d, T]
        ggml_tensor * kp = mm(L.wk, x);  // [h*d*r, T]
        ggml_tensor * vp = mm(L.wv, x);  // [h*v*r, T]
        ggml_tensor * qkv = ggml_concat(c, ggml_concat(c, qp, kp, 0), vp, 0);  // [channels, T]

        // Conv state: [conv-1, channels] history concatenated before the new qkv.
        ggml_tensor * hist = ggml_reshape_3d(c, cache.conv[il], w.ssm_d_conv - 1, channels, 1);
        ggml_tensor * qkv_t = ggml_transpose(c, ggml_reshape_2d(c, qkv, channels, T));
        ggml_tensor * conv_input = ggml_concat(c, hist, qkv_t, 0);  // [conv-1+T, channels, 1]
        ggml_tensor * conv_op = ggml_ssm_conv(c, conv_input, L.ssm_conv1d);  // [channels, T, 1]
        ggml_tensor * mixed = ggml_silu(c, conv_op);

        ggml_tensor * new_hist = ggml_view_3d(c, conv_input, w.ssm_d_conv - 1, channels, 1,
            conv_input->nb[1], conv_input->nb[2], (size_t) T * conv_input->nb[0]);
        ggml_tensor * new_hist_cont = ggml_cont(c, new_hist);
        ggml_tensor * conv_state_dst = ggml_reshape_3d(c, cache.conv[il], w.ssm_d_conv - 1, channels, 1);
        ggml_build_forward_expand(gf, ggml_cpy(c, new_hist_cont, conv_state_dst));

        auto part = [&](int64_t offset, int64_t width, int64_t steps) {
            return ggml_view_4d(c, mixed, width, h, steps, T,
                width * mixed->nb[0], width * h * mixed->nb[0], mixed->nb[1], offset * mixed->nb[0]);
        };

        ggml_tensor * q_raw = part(0, d, 1);
        ggml_tensor * k_raw = part((int64_t) h * d, d, r);
        ggml_tensor * v_raw = part((int64_t) h * d * (1 + r), v, r);

        const float eps_l2 = 1e-6f;
        const float inv_sqrt_d = 1.0f / std::sqrt((float) d);
        ggml_tensor * q_norm = ggml_scale(c,
            ggml_rms_norm(c, q_raw, eps_l2 / (float) d), inv_sqrt_d);
        ggml_tensor * k_norm = ggml_scale(c,
            ggml_rms_norm(c, k_raw, eps_l2 / (float) d), inv_sqrt_d);
        ggml_tensor * q_pad = ggml_pad_ext(c, q_norm, 0, 0, 0, 0, r - 1, 0, 0, 0);
        ggml_tensor * v_pad = ggml_pad(c, v_raw, d - v, 0, 0, 0);

        ggml_tensor * beta = ggml_sigmoid(c, mm(L.ssm_beta, x));  // [h*r, T]
        ggml_tensor * g = mm(L.ssm_alpha, x);                     // [h, T]
        g = ggml_add(c, g, L.ssm_dt);
        g = ggml_softplus(c, g);
        g = ggml_mul(c, g, L.ssm_a);
        if (w.ssm_decay_min < 0.0f) {
            g = ggml_clamp(c, g, w.ssm_decay_min, 0.0f);
        }
        ggml_tensor * g3 = ggml_reshape_3d(c, g, h, 1, T);
        ggml_tensor * g_pad = ggml_pad_ext(c, g3, 0, 0, 0, r - 1, 0, 0, 0, 0);

        ggml_tensor * q4 = ggml_reshape_4d(c, q_pad, d, h, T * r, 1);
        ggml_tensor * k4 = ggml_reshape_4d(c, k_norm, d, h, T * r, 1);
        ggml_tensor * v4 = ggml_reshape_4d(c, v_pad, d, h, T * r, 1);
        ggml_tensor * g4 = ggml_reshape_4d(c, g_pad, 1, h, T * r, 1);
        ggml_tensor * b4 = ggml_reshape_4d(c, beta, 1, h, T * r, 1);
        ggml_tensor * state4 = ggml_reshape_4d(c, cache.state[il], d, d, h, 1);

        ggml_tensor * gdn = ggml_gated_delta_net_inplace(c, q4, k4, v4, g4, b4, state4);
        ggml_gated_delta_net_set_skip_intermediate(gdn, true);

        ggml_tensor * out_view = ggml_view_3d(c, gdn, v, h, T,
            ggml_row_size(GGML_TYPE_F32, d),
            (size_t) r * ggml_row_size(GGML_TYPE_F32, d * h),
            (size_t) (r - 1) * ggml_row_size(GGML_TYPE_F32, d * h));
        ggml_tensor * out = ggml_cont_2d(c, out_view, v * h, T);
        ggml_tensor * gate = ggml_silu(c, mm(L.wg, x));  // [v*h, T]
        out = ggml_mul(c, out, gate);
        out = ggml_rms_norm(c, ggml_reshape_3d(c, out, v, h, T), w.rms_eps);
        out = ggml_mul(c, ggml_reshape_2d(c, out, v * h, T), L.ssm_norm);
        return mm(L.wo, out);
    }

    ggml_tensor * build_trunk(ggml_tensor * embed) {
        ggml_tensor * streams = ggml_repeat_4d(c,
            ggml_reshape_2d(c, embed, 1, (int64_t) w.n_embd * T),
            w.hc_streams, (int64_t) w.n_embd * T, 1, 1);

        for (int il = 0; il < w.n_layer; ++il) {
            const NemoChonkLayer & L = w.layers[il];
            ggml_tensor * cur = read_streams(streams, L.hc_attn_read, L.attn_norm);
            ggml_tensor * shortcut = nullptr;
            if (L.hc_moe_read) {
                shortcut = read_streams(streams, L.hc_moe_read, L.ffn_pre_exp_norm);
            }
            if (L.attn_kind == NemoChonkAttnKind::Recr) {
                cur = build_gdp(cur, L, il);
            } else {
                cur = build_mqa(cur, L, il);
            }
            streams = write_streams(streams, L.hc_attn_mix, L.hc_attn_write, cur);

            if (L.ffn_kind != NemoChonkFfnKind::None) {
                cur = read_streams(streams, L.hc_ffn_read, L.ffn_norm);
                if (L.ffn_kind == NemoChonkFfnKind::Moe) {
                    cur = build_moe(cur, shortcut, L);
                } else {
                    cur = build_dense(cur, L);
                }
                streams = write_streams(streams, L.hc_ffn_mix, L.hc_ffn_write, cur);
            }
        }
        return read_streams(streams, w.hc_head_read, w.output_norm);
    }
};

// Split placement: routed expert nodes on the expert device, every other
// compute node and graph input on the target. Views follow their source.
void pin_split(ggml_backend_sched_t sched, ggml_cgraph * gf, ggml_backend_t target,
               ggml_backend_t expert, const std::vector<ggml_tensor *> & expert_nodes) {
    const std::unordered_set<const ggml_tensor *> on_expert(expert_nodes.begin(), expert_nodes.end());
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        for (ggml_tensor * src : node->src) {
            for (ggml_tensor * t = src; t; t = t->view_src) {
                if ((t->flags & GGML_TENSOR_FLAG_INPUT) && !t->buffer) {
                    ggml_backend_sched_set_tensor_backend(sched, t, target);
                }
            }
        }
        const bool view = node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE ||
                          node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE;
        if (expert && on_expert.count(node)) {
            ggml_backend_sched_set_tensor_backend(sched, node, expert);
        } else if (!view && ggml_backend_supports_op(target, node)) {
            ggml_backend_sched_set_tensor_backend(sched, node, target);
        }
    }
}

}  // namespace

bool nemochonk_graph_forward(ggml_backend_t target_backend,
                             ggml_backend_t expert_backend,
                             ggml_backend_sched_t sched,
                             const NemoChonkWeights & w,
                             NemochonkCache & cache,
                             int pos0, int n_tokens,
                             const float * embed,
                             std::vector<float> & out_logits) {
    if (n_tokens <= 0) return false;
    const int kv_len = pos0 + n_tokens;
    if (kv_len > cache.max_ctx) {
        set_last_error("nemochonk: context overflow (" + std::to_string(kv_len) +
                       " > " + std::to_string(cache.max_ctx) + ")");
        return false;
    }
    const int kv_pad = ((kv_len + 255) / 256) * 256;
    if (kv_pad > cache.max_ctx_pad) {
        set_last_error("nemochonk: padded context overflow");
        return false;
    }

    const auto t_profile0 = std::chrono::steady_clock::now();

    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * (size_t) kNemochonkGraphNodes +
                  ggml_graph_overhead_custom(kNemochonkGraphNodes, false) + (4u << 20);
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        set_last_error("nemochonk: graph context allocation failed");
        return false;
    }
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, kNemochonkGraphNodes, false);

    ggml_tensor * inp_embed = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w.n_embd, n_tokens);
    ggml_set_name(inp_embed, "inp_embed");
    ggml_set_input(inp_embed);

    ggml_tensor * kq_mask_base = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kv_pad, n_tokens, 1, 1);
    ggml_set_name(kq_mask_base, "kq_mask_base");
    ggml_set_input(kq_mask_base);

    Builder b(ctx, gf, w, cache, pos0, n_tokens, kv_pad);
    b.kq_mask_base = kq_mask_base;

    ggml_tensor * x = b.build_trunk(inp_embed);
    ggml_tensor * last = ggml_view_2d(ctx, x, w.n_embd, 1, x->nb[1],
        (size_t) (n_tokens - 1) * x->nb[1]);
    ggml_tensor * logits = ggml_mul_mat(ctx, w.output, last);
    ggml_set_name(logits, "logits");
    ggml_set_output(logits);
    ggml_build_forward_expand(gf, logits);
    const auto t_profile_build = std::chrono::steady_clock::now();

    ggml_backend_sched_reset(sched);
    pin_split(sched, gf, target_backend, expert_backend, b.expert_nodes);
    if (!ggml_backend_sched_alloc_graph(sched, gf)) {
        std::fprintf(stderr, "[nemochonk] graph alloc failed (T=%d pos0=%d kv_pad=%d nodes=%d)\n",
                     n_tokens, pos0, kv_pad, ggml_graph_n_nodes(gf));
        ggml_free(ctx);
        set_last_error("nemochonk: graph allocation failed");
        return false;
    }
    const auto t_profile_alloc = std::chrono::steady_clock::now();

    ggml_backend_tensor_set(inp_embed, embed, 0,
        sizeof(float) * (size_t) w.n_embd * n_tokens);

    std::vector<float> mask((size_t) kv_pad * n_tokens, -INFINITY);
    for (int t = 0; t < n_tokens; ++t) {
        const int visible = pos0 + t + 1;
        float * row = mask.data() + (size_t) t * kv_pad;
        for (int col = 0; col < visible; ++col) row[col] = 0.0f;
    }
    ggml_backend_tensor_set(kq_mask_base, mask.data(), 0,
        sizeof(float) * mask.size());
    const auto t_profile_upload = std::chrono::steady_clock::now();

    const ggml_status status = ggml_backend_sched_graph_compute(sched, gf);
    if (status != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "[nemochonk] graph compute failed (status=%d T=%d pos0=%d)\n",
                     (int) status, n_tokens, pos0);
        ggml_free(ctx);
        set_last_error("nemochonk: graph compute failed");
        return false;
    }
    const auto t_profile_compute = std::chrono::steady_clock::now();

    out_logits.resize((size_t) w.n_vocab);
    ggml_backend_tensor_get(logits, out_logits.data(), 0, sizeof(float) * (size_t) w.n_vocab);
    const auto t_profile_end = std::chrono::steady_clock::now();

    if (nemochonk_profile_enabled()) {
        auto ms = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        std::fprintf(stderr,
            "[nemochonk-profile] T=%d pos0=%d nodes=%d build=%.2f alloc=%.2f upload=%.2f "
            "compute=%.2f getlogits=%.2f total=%.2f ms\n",
            n_tokens, pos0, ggml_graph_n_nodes(gf),
            ms(t_profile0, t_profile_build), ms(t_profile_build, t_profile_alloc),
            ms(t_profile_alloc, t_profile_upload), ms(t_profile_upload, t_profile_compute),
            ms(t_profile_compute, t_profile_end), ms(t_profile0, t_profile_end));
    }

    ggml_free(ctx);
    return true;
}

}  // namespace luce::common
