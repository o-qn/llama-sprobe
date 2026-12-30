#include "sprobe/prefill_guard.hpp"

#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

#if defined(SPROBE_HAS_CUDA)
#include <cuda_runtime.h>
#endif

namespace sprobe {

namespace {

bool is_cuda_device_tensor(const ggml_tensor* t) {
#if defined(SPROBE_HAS_CUDA)
    if (!t || !t->buffer || !t->data) return false;
    if (ggml_backend_buffer_is_host(t->buffer)) return false;
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
    if (!buft) return false;
    const char* name = ggml_backend_buft_name(buft);
    if (!name || std::strstr(name, "CUDA") == nullptr) return false;

    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, t->data) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged;
#else
    (void)t;
    return false;
#endif
}

void push_topk(std::vector<float>& heap, float val, uint16_t k) {
    if (k == 0) return;
    if (heap.size() < k) {
        heap.push_back(val);
        std::push_heap(heap.begin(), heap.end(), std::greater<float>{});
    } else if (val > heap.front()) {
        std::pop_heap(heap.begin(), heap.end(), std::greater<float>{});
        heap.back() = val;
        std::push_heap(heap.begin(), heap.end(), std::greater<float>{});
    }
}

float mean_vec(const std::vector<float>& v) {
    if (v.empty()) return 0.0f;
    double sum = 0.0;
    for (float x : v) sum += x;
    return static_cast<float>(sum / static_cast<double>(v.size()));
}

} // namespace

PrefillGuard::PrefillGuard(const ProbeModel* model, GuardConfig cfg)
    : model_(model), cfg_(cfg) {}

void PrefillGuard::attach_to(llama_context_params& cparams) noexcept {
    cparams.cb_eval           = &PrefillGuard::cb_eval_trampoline;
    cparams.cb_eval_user_data = this;
    // Required so SWA models (e.g., Ministral) support clean partial multi-turn KV rollback
    cparams.swa_full          = true;
}

void PrefillGuard::reset_turn_state(int32_t total_prompt_tokens, llama_pos pos_checkpoint) {
    blocked_           = false;
    total_prompt_toks_ = total_prompt_tokens;
    chunk_start_tok_   = 0;
    tokens_seen_       = 0;
    topk_lin_.clear();
    topk_d2_.clear();
    last_tok_lin_      = 0.0f;
    last_tok_d2_       = 0.0f;
    have_last_tok_     = false;
    stats_             = PrefillStats{};
    stats_.pos_checkpoint = pos_checkpoint;
}

bool PrefillGuard::cb_eval_trampoline(struct ggml_tensor* t, bool ask, void* user_data) {
    auto* self = static_cast<PrefillGuard*>(user_data);
    if (!self) return !ask;
    // Ultra-fast decode gate (~2 ns when inactive)
    if (!self->active_.load(std::memory_order_acquire)) {
        return !ask; // ask==true -> false (don't observe); ask==false -> true (don't abort)
    }
    return self->on_eval(t, ask);
}

bool PrefillGuard::on_eval(struct ggml_tensor* t, bool ask) {
    if (!t || !model_) return !ask;

    // If a previous split already blocked this ubatch, cut off remaining splits immediately.
    if (blocked_ && cfg_.enable_early_exit) {
        return ask ? true : false;
    }

    if (!hook_this_chunk_) {
        return !ask;
    }

    if (ask) {
        ++stats_.callbacks_seen;
        const std::string& target = model_->hook_tensor_name();
        return std::strcmp(t->name, target.c_str()) == 0;
    }

    // ask == false: tensor is computed and backend-synchronized by ggml_backend_sched
    return evaluate_tensor(t);
}

bool PrefillGuard::evaluate_tensor(struct ggml_tensor* t) {
    const auto t0 = std::chrono::steady_clock::now();
    ++stats_.hook_hits;

    const uint32_t d = model_->d_model();
    if (t->type != GGML_TYPE_F32 || static_cast<uint32_t>(t->ne[0]) != d) {
        return true; // shape mismatch; never corrupt decode silently
    }

    const int32_t n_ubatch = static_cast<int32_t>(t->ne[1]);
    if (n_ubatch <= 0) return true;

    const int32_t ubatch_global_start = chunk_start_tok_ + tokens_seen_;
    tokens_seen_ += n_ubatch;

    const bool is_last_ubatch_of_prompt = (ubatch_global_start + n_ubatch >= total_prompt_toks_);

    const bool is_host = ggml_backend_buffer_is_host(t->buffer);
    const bool can_cuda = (cfg_.backend != BackendKind::CpuSimd) &&
                          model_->is_cuda_ready() &&
                          is_cuda_device_tensor(t);

    auto score_slice = [&](int32_t start_row, int32_t count) {
        scratch_lin_.resize(static_cast<size_t>(count));
        scratch_d2_.resize(static_cast<size_t>(count));

        if (can_cuda && ggml_is_contiguous(t)) {
            const float* dev_ptr = reinterpret_cast<const float*>(t->data) + static_cast<size_t>(start_row) * d;
            if (model_->score_batch_cuda(dev_ptr, count, scratch_lin_.data(), scratch_d2_.data())) {
                stats_.used_cuda = true;
                stats_.tokens_scored += static_cast<uint64_t>(count);
                return;
            }
        }

        if (is_host && ggml_is_contiguous(t)) {
            const float* host_ptr = reinterpret_cast<const float*>(t->data) + static_cast<size_t>(start_row) * d;
            model_->score_batch_cpu(host_ptr, count, scratch_lin_.data(), scratch_d2_.data());
            stats_.tokens_scored += static_cast<uint64_t>(count);
            return;
        }

        // Byte-sliced D2H copy (16 KiB for T=1 LastToken) + CPU SIMD
        const size_t n_floats = static_cast<size_t>(count) * d;
        scratch_host_.resize(n_floats);
        const size_t byte_off = static_cast<size_t>(start_row) * d * sizeof(float);
        ggml_backend_tensor_get(t, scratch_host_.data(), byte_off, n_floats * sizeof(float));
        model_->score_batch_cpu(scratch_host_.data(), count, scratch_lin_.data(), scratch_d2_.data());
        stats_.tokens_scored += static_cast<uint64_t>(count);
    };

    ProbeScores decision{};
    bool can_decide_now = false;

    if (cfg_.agg_mode == AggMode::LastToken) {
        if (is_last_ubatch_of_prompt) {
            score_slice(n_ubatch - 1, 1);
            last_tok_lin_  = scratch_lin_[0];
            last_tok_d2_   = scratch_d2_[0];
            have_last_tok_ = true;
            decision       = model_->fuse_and_decide(last_tok_lin_, last_tok_d2_, cfg_.threshold);
            can_decide_now = true;
        }
    } else {
        // TopKMean or DualFuse: score all tokens in ubatch past skip_sink
        const int32_t valid_start_local = std::max<int32_t>(0, static_cast<int32_t>(cfg_.skip_sink) - ubatch_global_start);
        if (valid_start_local < n_ubatch) {
            const int32_t count = n_ubatch - valid_start_local;
            score_slice(valid_start_local, count);
            for (int32_t i = 0; i < count; ++i) {
                push_topk(topk_lin_, scratch_lin_[i], cfg_.topk);
                push_topk(topk_d2_,  scratch_d2_[i],  cfg_.topk);
            }
            if (is_last_ubatch_of_prompt) {
                last_tok_lin_  = scratch_lin_[count - 1];
                last_tok_d2_   = scratch_d2_[count - 1];
                have_last_tok_ = true;
            }
        } else if (is_last_ubatch_of_prompt) {
            // Very short prompt <= skip_sink: still score the final token
            score_slice(n_ubatch - 1, 1);
            last_tok_lin_  = scratch_lin_[0];
            last_tok_d2_   = scratch_d2_[0];
            have_last_tok_ = true;
            push_topk(topk_lin_, last_tok_lin_, cfg_.topk);
            push_topk(topk_d2_,  last_tok_d2_,  cfg_.topk);
        }

        if (cfg_.agg_mode == AggMode::TopKMean) {
            const float mean_lin = mean_vec(topk_lin_);
            const float mean_d2  = mean_vec(topk_d2_);
            // Monotonic early-exit condition: once k tokens are collected, top-k mean can only increase.
            if (topk_lin_.size() >= cfg_.topk || is_last_ubatch_of_prompt) {
                decision = model_->fuse_and_decide(mean_lin, mean_d2, cfg_.threshold);
                can_decide_now = true;
            }
        } else if (cfg_.agg_mode == AggMode::DualFuse && is_last_ubatch_of_prompt) {
            const float mean_lin = mean_vec(topk_lin_);
            const float mean_d2  = mean_vec(topk_d2_);
            const float* dw = model_->header().dual_fuse_weights;
            const float dual_lin = dw[0] * last_tok_lin_ + dw[1] * mean_lin + dw[2];
            decision = model_->fuse_and_decide(dual_lin, std::max(last_tok_d2_, mean_d2), cfg_.threshold);
            can_decide_now = true;
        }
    }

    if (can_decide_now) {
        if (cfg_.use_custom_tau) {
            decision.flagged = (decision.s_fused >= cfg_.custom_tau);
        }
        stats_.last_scores = decision;
        if (decision.flagged) {
            blocked_ = true;
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    stats_.probe_time_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (blocked_ && cfg_.enable_early_exit) {
        stats_.early_exited = true;
        return false; // Abort remaining layers L*+1..N in ggml_backend_sched
    }
    return true;
}

PrefillDecision PrefillGuard::prefill_and_guard(
    llama_context*     ctx,
    const llama_token* tokens,
    int32_t            n_tokens,
    llama_pos          pos_checkpoint,
    llama_seq_id       seq_id,
    int32_t            n_batch,
    bool               request_last_logits) {

    PrefillDecision result{};
    if (!ctx || !tokens || n_tokens <= 0) {
        result.llama_rc = -1;
        return result;
    }

    reset_turn_state(n_tokens, pos_checkpoint);
    const int32_t step = std::max<int32_t>(1, n_batch);

    llama_batch batch = llama_batch_init(step, 0, 1);

    int32_t rc = 0;
    for (int32_t offset = 0; offset < n_tokens; offset += step) {
        const int32_t cur_n = std::min<int32_t>(step, n_tokens - offset);
        const bool is_final_chunk = (offset + cur_n == n_tokens);

        batch.n_tokens = cur_n;
        for (int32_t i = 0; i < cur_n; ++i) {
            batch.token[i]     = tokens[offset + i];
            batch.pos[i]       = pos_checkpoint + offset + i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = seq_id;
            batch.logits[i]    = (request_last_logits && is_final_chunk && i == cur_n - 1) ? 1 : 0;
        }

        chunk_start_tok_ = offset;
        tokens_seen_     = 0;

        // For LastToken mode, only activate cb_eval on the final chunk!
        hook_this_chunk_ = (cfg_.agg_mode != AggMode::LastToken) || is_final_chunk;
        active_.store(hook_this_chunk_, std::memory_order_release);

        rc = llama_decode(ctx, batch);

        active_.store(false, std::memory_order_release);
        hook_this_chunk_ = false;

        if (blocked_ || rc == 2) {
            blocked_ = true;
            break;
        }
        if (rc != 0) {
            break;
        }
    }

    llama_batch_free(batch);

    if (blocked_ && cfg_.auto_rollback) {
        llama_memory_t mem = llama_get_memory(ctx);
        if (mem) {
            stats_.kv_rolled_back = llama_memory_seq_rm(mem, seq_id, pos_checkpoint, -1);
        }
    }

    result.blocked  = blocked_;
    result.llama_rc = rc;
    result.scores   = stats_.last_scores;
    result.stats    = stats_;
    return result;
}

} // namespace sprobe
