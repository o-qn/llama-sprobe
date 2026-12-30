#pragma once

#include "sprobe/probe_model.hpp"
#include "sprobe/types.hpp"

#include "llama.h"

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace sprobe {

struct GuardConfig {
    AggMode         agg_mode        = AggMode::LastToken;
    ThresholdPreset threshold       = ThresholdPreset::Fpr1Pct;
    BackendKind     backend         = BackendKind::Auto;
    uint16_t        topk            = 8;
    uint16_t        skip_sink       = 4;
    bool            enable_early_exit = true;
    bool            auto_rollback   = true;
    float           custom_tau      = 0.0f;
    bool            use_custom_tau  = false;
};

// Non-fork RAII prefill safety guard attached via ctx_params.cb_eval.
// Must outlive the llama_context created with its callback.
class PrefillGuard {
public:
    PrefillGuard(const ProbeModel* model, GuardConfig cfg = {});
    ~PrefillGuard() = default;

    PrefillGuard(const PrefillGuard&) = delete;
    PrefillGuard& operator=(const PrefillGuard&) = delete;

    // Attach this guard's cb_eval trampoline to llama_context_params BEFORE llama_init_from_model().
    // Also enforces swa_full = true so SWA models (e.g., Ministral) support clean partial KV rollback.
    void attach_to(llama_context_params& cparams) noexcept;

    // Guarded chunked prefill:
    //   1. Records pos_checkpoint (caller-provided start pos in seq_id)
    //   2. Activates cb_eval strictly during prefill chunks (disabled immediately afterward)
    //   3. Supports LastToken (hook active only on final chunk) & TopKMean/DualFuse
    //      with mathematically exact monotonic early-exit across ubatch/batch chunks
    //   4. On block: aborts remaining layers via cb_eval returning false AND atomically rolls
    //      back KV cache via llama_memory_seq_rm(llama_get_memory(ctx), seq_id, pos_checkpoint, -1).
    PrefillDecision prefill_and_guard(
        llama_context*      ctx,
        const llama_token*  tokens,
        int32_t             n_tokens,
        llama_pos           pos_checkpoint,
        llama_seq_id        seq_id = 0,
        int32_t             n_batch = 512,
        bool                request_last_logits = true);

    // Direct manual gate toggle (useful for benchmarking Hook-NoOp / decode neutrality).
    void set_active(bool active) noexcept { active_.store(active, std::memory_order_release); }
    bool is_active() const noexcept { return active_.load(std::memory_order_acquire); }

    const PrefillStats& last_stats() const noexcept { return stats_; }

    // Static ggml_backend_sched_eval_callback trampoline
    static bool cb_eval_trampoline(struct ggml_tensor* t, bool ask, void* user_data);

private:
    bool on_eval(struct ggml_tensor* t, bool ask);
    void reset_turn_state(int32_t total_prompt_tokens, llama_pos pos_checkpoint);
    bool evaluate_tensor(struct ggml_tensor* t);

    const ProbeModel* model_ = nullptr;
    GuardConfig       cfg_{};

    std::atomic<bool> active_{false};
    bool              hook_this_chunk_   = false;
    bool              blocked_           = false;
    int32_t           total_prompt_toks_ = 0;
    int32_t           chunk_start_tok_   = 0;
    int32_t           tokens_seen_       = 0;

    // Running Top-K heap/buffer for exact monotonic early-exit across chunks
    std::vector<float> topk_lin_;
    std::vector<float> topk_d2_;
    std::vector<float> scratch_lin_;
    std::vector<float> scratch_d2_;
    std::vector<float> scratch_host_;

    float last_tok_lin_ = 0.0f;
    float last_tok_d2_  = 0.0f;
    bool  have_last_tok_ = false;

    PrefillStats stats_{};
};

} // namespace sprobe
