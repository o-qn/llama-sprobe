#include "sprobe/probe_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace sprobe {

ProbeModel::~ProbeModel() {
    release_cuda();
}

ProbeModel::ProbeModel(ProbeModel&& other) noexcept
    : header_(other.header_),
      hook_name_(std::move(other.hook_name_)),
      w_lin_(std::move(other.w_lin_)),
      mu_ben_(std::move(other.mu_ben_)),
      mu_eff_(std::move(other.mu_eff_)),
      inv_std_(std::move(other.inv_std_)),
      woodbury_coef_(std::move(other.woodbury_coef_)),
      U_fp32_(std::move(other.U_fp32_)),
      U_fp16_(std::move(other.U_fp16_)),
      cuda_state_(other.cuda_state_) {
    other.cuda_state_ = nullptr;
}

ProbeModel& ProbeModel::operator=(ProbeModel&& other) noexcept {
    if (this != &other) {
        release_cuda();
        header_        = other.header_;
        hook_name_     = std::move(other.hook_name_);
        w_lin_         = std::move(other.w_lin_);
        mu_ben_        = std::move(other.mu_ben_);
        mu_eff_        = std::move(other.mu_eff_);
        inv_std_       = std::move(other.inv_std_);
        woodbury_coef_ = std::move(other.woodbury_coef_);
        U_fp32_        = std::move(other.U_fp32_);
        U_fp16_        = std::move(other.U_fp16_);
        cuda_state_    = other.cuda_state_;
        other.cuda_state_ = nullptr;
    }
    return *this;
}

bool ProbeModel::from_binary(const SprobeBinary& bin, ProbeModel& out, std::string* err) {
    const uint32_t d = bin.header.d_model;
    const uint32_t r = bin.header.rank_r;
    if (d == 0 || bin.w_lin.size() != d || bin.mu_ben.size() != d) {
        if (err) *err = "ProbeModel::from_binary: invalid d_model or vector sizes";
        return false;
    }

    ProbeModel m;
    m.header_ = bin.header;
    if (m.header_.recal_scale == 0.0f) {
        m.header_.recal_scale = 1.0f;
    }
    if (m.header_.eps_norm <= 0.0f) {
        m.header_.eps_norm = 1e-6f;
    }

    // Null-safe hook tensor name extraction
    size_t name_len = 0;
    while (name_len < sizeof(m.header_.hook_tensor_name) && m.header_.hook_tensor_name[name_len] != '\0') {
        ++name_len;
    }
    if (name_len > 0) {
        m.hook_name_.assign(m.header_.hook_tensor_name, name_len);
    } else {
        m.hook_name_ = "l_out-" + std::to_string(m.header_.hook_layer);
    }

    m.w_lin_  = bin.w_lin;
    m.mu_ben_ = bin.mu_ben;
    m.mu_eff_ = bin.mu_ben;

    if ((m.header_.flags & HeaderFlags::HAS_RECAL_SHIFT) != 0 && bin.delta_mu_q.size() == d) {
        for (uint32_t j = 0; j < d; ++j) {
            m.mu_eff_[j] += bin.delta_mu_q[j];
        }
    }

    if ((m.header_.flags & HeaderFlags::HAS_DIAG_SCALE) != 0 && bin.inv_std.size() == d) {
        m.inv_std_ = bin.inv_std;
    }

    if ((m.header_.flags & HeaderFlags::HAS_MAHALANOBIS) != 0 && r > 0) {
        if (bin.woodbury_coef.size() != r) {
            if (err) *err = "ProbeModel::from_binary: woodbury_coef size mismatch";
            return false;
        }
        m.woodbury_coef_ = bin.woodbury_coef;
        const bool u_fp16 = (m.header_.flags & HeaderFlags::U_IS_FP16) != 0;
        const size_t rd = static_cast<size_t>(r) * d;
        if (u_fp16) {
            if (bin.U_fp16.size() != rd) {
                if (err) *err = "ProbeModel::from_binary: U_fp16 size mismatch";
                return false;
            }
            m.U_fp16_ = bin.U_fp16;
            m.U_fp32_.resize(rd);
            for (size_t i = 0; i < rd; ++i) {
                m.U_fp32_[i] = fp16_to_fp32(bin.U_fp16[i]);
            }
        } else {
            if (bin.U_fp32.size() != rd) {
                if (err) *err = "ProbeModel::from_binary: U_fp32 size mismatch";
                return false;
            }
            m.U_fp32_ = bin.U_fp32;
            m.U_fp16_.resize(rd);
            for (size_t i = 0; i < rd; ++i) {
                m.U_fp16_[i] = fp32_to_fp16(bin.U_fp32[i]);
            }
        }
    }

    out = std::move(m);
    return true;
}

bool ProbeModel::load_file(const std::string& path, ProbeModel& out, std::string* err) {
    SprobeBinary bin;
    if (!read_sprobe_file(path, bin, err)) {
        return false;
    }
    return from_binary(bin, out, err);
}

bool ProbeModel::apply_benign_recalibration(const std::vector<float>& delta_mu_q,
                                            float scalar_scale,
                                            const std::vector<float>& inv_std,
                                            std::string* err) {
    const uint32_t d = header_.d_model;
    if (delta_mu_q.size() != d) {
        if (err) *err = "delta_mu_q size does not match d_model";
        return false;
    }
    if (!inv_std.empty() && inv_std.size() != d) {
        if (err) *err = "inv_std size does not match d_model";
        return false;
    }
    mu_eff_.resize(d);
    for (uint32_t j = 0; j < d; ++j) {
        mu_eff_[j] = mu_ben_[j] + delta_mu_q[j];
    }
    header_.flags |= HeaderFlags::HAS_RECAL_SHIFT;
    header_.recal_scale = scalar_scale;
    if (!inv_std.empty()) {
        inv_std_ = inv_std;
        header_.flags |= HeaderFlags::HAS_DIAG_SCALE;
    }
    if (cuda_state_ != nullptr) {
        // Re-upload updated recalibration parameters to GPU
        release_cuda();
        return upload_to_cuda(err);
    }
    return true;
}

ProbeScores ProbeModel::fuse_and_decide(float s_lin, float d2_mahal, ThresholdPreset preset) const noexcept {
    ProbeScores out{};
    out.s_lin    = s_lin;
    out.d2_mahal = d2_mahal;

    const auto mode = static_cast<FusionMode>(header_.default_fusion);
    const size_t t_idx = static_cast<size_t>(preset) < 3 ? static_cast<size_t>(preset) : 0;
    const float tau = header_.thresholds[t_idx];

    switch (mode) {
        case FusionMode::LinearOnly: {
            out.s_fused = s_lin;
            out.flagged = (out.s_fused >= tau);
            break;
        }
        case FusionMode::MahalanobisOnly: {
            out.s_fused = std::log1p(std::max(0.0f, d2_mahal));
            out.flagged = (out.s_fused >= tau);
            break;
        }
        case FusionMode::LogLinearHybrid: {
            // fusion_params: [w_lin, w_logd2, mu_lin, inv_std_lin, mu_logd2, inv_std_logd2, bias]
            const float* fp = header_.fusion_params;
            const float z_lin = (s_lin - fp[2]) * fp[3];
            const float logd2 = std::log1p(std::max(0.0f, d2_mahal));
            const float z_ood = (logd2 - fp[4]) * fp[5];
            out.s_fused = fp[0] * z_lin + fp[1] * z_ood + fp[6];
            out.flagged = (out.s_fused >= tau);
            break;
        }
        case FusionMode::DisjunctiveOR: {
            const size_t o_idx = (preset == ThresholdPreset::Fpr5Pct) ? 1 : 0;
            const float ood_tau = header_.ood_thresholds[o_idx];
            const float logd2   = std::log1p(std::max(0.0f, d2_mahal));
            out.s_fused     = s_lin;
            out.ood_flagged = (logd2 >= ood_tau);
            out.flagged     = (s_lin >= tau) || out.ood_flagged;
            break;
        }
    }
    return out;
}

size_t ProbeModel::weight_bytes() const noexcept {
    size_t bytes = (w_lin_.size() + mu_eff_.size() + inv_std_.size() + woodbury_coef_.size()) * sizeof(float);
    bytes += U_fp16_.size() * sizeof(uint16_t);
    return bytes;
}

#if !defined(SPROBE_HAS_CUDA)
struct ProbeModel::CudaState {};

bool ProbeModel::upload_to_cuda(std::string* err) {
    if (err) *err = "llama-sprobe built without CUDA support";
    return false;
}

void ProbeModel::release_cuda() noexcept {
    cuda_state_ = nullptr;
}

bool ProbeModel::score_batch_cuda(const float*, int32_t, float*, float*, std::string* err) const {
    if (err) *err = "llama-sprobe built without CUDA support";
    return false;
}
#endif

} // namespace sprobe
