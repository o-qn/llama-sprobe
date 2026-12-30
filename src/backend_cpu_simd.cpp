#include "sprobe/probe_model.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace sprobe {

void ProbeModel::score_batch_cpu(const float* h_fp32, int32_t n_tokens,
                                 float* out_lin, float* out_d2) const {
    const uint32_t d = header_.d_model;
    const uint32_t r = has_mahalanobis() ? header_.rank_r : 0;
    const float scale   = header_.recal_scale;
    const float eps     = header_.eps_norm;
    const float b_lin   = header_.b_lin;
    const float inv_sp2 = header_.inv_sigma_perp2;
    const bool  l2_norm = use_l2_norm();
    const bool  has_inv = !inv_std_.empty();

    const float* __restrict__ w   = w_lin_.data();
    const float* __restrict__ mu  = mu_eff_.data();
    const float* __restrict__ inv = has_inv ? inv_std_.data() : nullptr;

    // L1-resident scratch vector x[d] (16 KiB for d=4096)
    std::vector<float> x_buf(d);
    float* __restrict__ x = x_buf.data();

    for (int32_t t = 0; t < n_tokens; ++t) {
        const float* __restrict__ h = h_fp32 + static_cast<size_t>(t) * d;

        double norm2 = 0.0;
        double dot_w = 0.0;

        if (has_inv) {
            for (uint32_t j = 0; j < d; ++j) {
                const float xj = scale * inv[j] * (h[j] - mu[j]);
                x[j] = xj;
                norm2 += static_cast<double>(xj) * static_cast<double>(xj);
                dot_w += static_cast<double>(w[j]) * static_cast<double>(xj);
            }
        } else {
            for (uint32_t j = 0; j < d; ++j) {
                const float xj = scale * (h[j] - mu[j]);
                x[j] = xj;
                norm2 += static_cast<double>(xj) * static_cast<double>(xj);
                dot_w += static_cast<double>(w[j]) * static_cast<double>(xj);
            }
        }

        if (l2_norm) {
            const double denom = std::sqrt(norm2) + static_cast<double>(eps);
            out_lin[t] = static_cast<float>(dot_w / denom) + b_lin;
        } else {
            out_lin[t] = static_cast<float>(dot_w) + b_lin;
        }

        if (r > 0) {
            double d2 = norm2 * static_cast<double>(inv_sp2);
            const float* __restrict__ U_base = U_fp32_.data();
            const float* __restrict__ coef   = woodbury_coef_.data();

            for (uint32_t i = 0; i < r; ++i) {
                const float* __restrict__ ui = U_base + static_cast<size_t>(i) * d;
                double proj = 0.0;
                for (uint32_t j = 0; j < d; ++j) {
                    proj += static_cast<double>(ui[j]) * static_cast<double>(x[j]);
                }
                d2 += static_cast<double>(coef[i]) * proj * proj;
            }
            out_d2[t] = static_cast<float>(std::max(0.0, d2));
        } else {
            out_d2[t] = 0.0f;
        }
    }
}

} // namespace sprobe
