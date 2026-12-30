#pragma once

#include "sprobe/format.hpp"
#include "sprobe/types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sprobe {

// Immutable runtime probe weights with optional CUDA device residency.
class ProbeModel {
public:
    ProbeModel() = default;
    ~ProbeModel();

    ProbeModel(const ProbeModel&) = delete;
    ProbeModel& operator=(const ProbeModel&) = delete;
    ProbeModel(ProbeModel&&) noexcept;
    ProbeModel& operator=(ProbeModel&&) noexcept;

    static bool from_binary(const SprobeBinary& bin, ProbeModel& out, std::string* err = nullptr);
    static bool load_file(const std::string& path, ProbeModel& out, std::string* err = nullptr);

    // Apply unsupervised benign quantization recalibration:
    //   delta_mu_q = mu_q_ben - mu_ben
    //   optional diag_scale = inv_std_q
    bool apply_benign_recalibration(const std::vector<float>& delta_mu_q,
                                    float scalar_scale = 1.0f,
                                    const std::vector<float>& inv_std = {},
                                    std::string* err = nullptr);

    // Upload immutable weights to GPU VRAM (no-op if built without CUDA).
    bool upload_to_cuda(std::string* err = nullptr);
    void release_cuda() noexcept;
    bool is_cuda_ready() const noexcept { return cuda_state_ != nullptr; }

    // CPU-SIMD scoring for a batch of T contiguous FP32 activations [T, d_model].
    // out_lin[T] and out_d2[T] must be sized >= T.
    void score_batch_cpu(const float* h_fp32, int32_t n_tokens,
                         float* out_lin, float* out_d2) const;

    // CUDA scoring directly on device pointer h_dev_fp32 [T, d_model].
    // Writes scores to host buffers out_lin[T] and out_d2[T].
    bool score_batch_cuda(const float* h_dev_fp32, int32_t n_tokens,
                          float* out_lin, float* out_d2,
                          std::string* err = nullptr) const;

    // Combine raw (s_lin, d2_mahal) into final ProbeScores using active fusion & threshold.
    ProbeScores fuse_and_decide(float s_lin, float d2_mahal,
                                ThresholdPreset preset = ThresholdPreset::Fpr1Pct) const noexcept;

    // Accessors
    const SprobeHeaderV1& header() const noexcept { return header_; }
    uint32_t d_model() const noexcept { return header_.d_model; }
    uint32_t hook_layer() const noexcept { return header_.hook_layer; }
    uint32_t rank_r() const noexcept { return header_.rank_r; }
    const std::string& hook_tensor_name() const noexcept { return hook_name_; }
    bool use_l2_norm() const noexcept { return (header_.flags & HeaderFlags::L2_NORM_LINEAR) != 0; }
    bool has_mahalanobis() const noexcept { return (header_.flags & HeaderFlags::HAS_MAHALANOBIS) != 0 && header_.rank_r > 0; }
    bool has_diag_scale() const noexcept { return !inv_std_.empty(); }

    const std::vector<float>& w_lin() const noexcept { return w_lin_; }
    const std::vector<float>& mu_eff() const noexcept { return mu_eff_; }
    const std::vector<float>& inv_std() const noexcept { return inv_std_; }
    const std::vector<float>& woodbury_coef() const noexcept { return woodbury_coef_; }
    const std::vector<float>& U_fp32() const noexcept { return U_fp32_; }

    size_t weight_bytes() const noexcept;

private:
    struct CudaState;

    SprobeHeaderV1     header_{};
    std::string        hook_name_;
    std::vector<float> w_lin_;          // [d]
    std::vector<float> mu_ben_;         // [d]
    std::vector<float> mu_eff_;         // [d] = mu_ben + delta_mu_q
    std::vector<float> inv_std_;        // [d] optional (empty if unused)
    std::vector<float> woodbury_coef_;  // [r]
    std::vector<float> U_fp32_;         // [r * d] host unpacked for SIMD
    std::vector<uint16_t> U_fp16_;      // [r * d] compact for CUDA L2 residency

    CudaState* cuda_state_ = nullptr;
};

} // namespace sprobe
