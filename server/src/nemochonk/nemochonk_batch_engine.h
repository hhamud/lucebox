// Two-slot concurrent serving for NemoChonk. Each slot owns its own KV /
// recurrent cache and MTP state; the scheduler drives both slots through
// step(). Weights and the execution graph are shared, and the slots are
// advanced sequentially inside one step (single scheduler thread).
#pragma once

#include "common/batching/batch_engine.h"
#include "nemochonk_cache.h"
#include "nemochonk_image_prompt.h"

#include <memory>
#include <random>
#include <string>
#include <vector>

namespace luce::common {

class NemochonkBackend;

class NemochonkBatchEngine final : public BatchEngine {
public:
    static constexpr int kSlots = 2;

    explicit NemochonkBatchEngine(NemochonkBackend & backend);
    ~NemochonkBatchEngine() override;

    NemochonkBatchEngine(const NemochonkBatchEngine &) = delete;
    NemochonkBatchEngine & operator=(const NemochonkBatchEngine &) = delete;

    // Allocates the second cache. Returns false if the device is out of memory.
    bool init();

    int slot_count() const override { return kSlots; }
    int max_context() const override;

    AdmitResult admit(uint64_t request_id,
                      const std::vector<int32_t> & prompt,
                      const SamplerCfg & sampler) override;
    AdmitResult admit_bounded(uint64_t request_id,
                              const std::vector<int32_t> & prompt,
                              const SamplerCfg & sampler,
                              int max_new_tokens,
                              const AdmitMeta & meta) override;

    bool supports_images() const override;
    AdmitResult admit_images(uint64_t request_id,
                             const std::vector<int32_t> & prompt,
                             const SamplerCfg & sampler,
                             const ImagePromptHandle & images,
                             const PrefixStorePlan * prefix = nullptr) override;

    StepPlanLimits step_plan_limits(int decode_rows) const override;
    StepResult step(const StepPlan & plan) override;
    void retire(int slot) override;
    bool token_is_eos(int32_t token) const override;
    int max_decode_tokens() const override;

private:
    struct Slot {
        bool occupied = false;
        uint64_t request_id = 0;
        SamplerCfg sampler;
        std::mt19937_64 rng;
        std::vector<int32_t> prompt;
        int prefill_pos = 0;
        std::vector<int32_t> history;  // generated tokens, for sampler penalties
        int32_t pending = -1;
        std::vector<float> pending_h;
        bool mtp_ok = false;
        ImagePromptHandle image_handle;
        NemochonkImageRows image_rows;
        bool has_images = false;
    };

    NemochonkBackend & owner_;
    NemochonkCache cache1_;
    bool cache1_ready_ = false;
    Slot slots_[kSlots];

    NemochonkCache & cache_of(int slot);
    const NemochonkCache & cache_of(int slot) const;

    void reset_slot_state(int slot);
    AdmitResult admit_impl(uint64_t request_id,
                           const std::vector<int32_t> & prompt,
                           const SamplerCfg & sampler,
                           const ImagePromptHandle & images,
                           bool has_images);

    PrefillOutput prefill_slot(int slot, int max_tokens);
    DecodeOutput decode_slot(int slot, int32_t input_token, bool allow_spec);
    DecodeOutput decode_ar(int slot, int32_t input_token);
    DecodeOutput decode_mtp(int slot, int32_t input_token, int k);
    bool rollback_slot(int slot, int total_rows, int retained_rows);
    bool catchup_mtp_slot(int slot, int pos, int n_tokens,
                          const int32_t * tokens, const std::vector<float> & old_hidden,
                          const std::vector<float> & v_hidden, int retained);
    bool embed_tokens(const int32_t * tokens, int n, std::vector<float> & out);
};

}  // namespace luce::common
