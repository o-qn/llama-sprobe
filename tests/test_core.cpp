#include "sprobe/format.hpp"
#include "sprobe/probe_model.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#if defined(SPROBE_HAS_CUDA)
#include <cuda_runtime.h>
#endif

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond, msg)                                                 \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

#define EXPECT_NEAR(a, b, tol, msg)                                            \
    do {                                                                       \
        const double diff_ = std::fabs(static_cast<double>(a) - static_cast<double>(b)); \
        if (diff_ > (tol)) {                                                   \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (got %.6g, exp %.6g, diff %.6g > %.6g)\n", \
                         __FILE__, __LINE__, msg, static_cast<double>(a), static_cast<double>(b), diff_, static_cast<double>(tol)); \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

sprobe::SprobeBinary make_synthetic_probe(uint32_t d, uint32_t r, bool u_fp16, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    sprobe::SprobeBinary bin{};
    bin.header.d_model          = d;
    bin.header.n_layers         = 28;
    bin.header.hook_layer       = 18;
    bin.header.rank_r           = r;
    bin.header.flags            = sprobe::HeaderFlags::L2_NORM_LINEAR |
                                  sprobe::HeaderFlags::HAS_MAHALANOBIS |
                                  (u_fp16 ? sprobe::HeaderFlags::U_IS_FP16 : 0u);
    bin.header.default_agg      = static_cast<uint8_t>(sprobe::AggMode::LastToken);
    bin.header.default_fusion   = static_cast<uint8_t>(sprobe::FusionMode::LogLinearHybrid);
    bin.header.default_topk     = 8;
    bin.header.skip_sink_tokens = 4;
    std::snprintf(bin.header.hook_tensor_name, sizeof(bin.header.hook_tensor_name), "l_out-18");
    std::snprintf(bin.header.arch_name, sizeof(bin.header.arch_name), "llama");
    std::snprintf(bin.header.weight_quant_tag, sizeof(bin.header.weight_quant_tag), "F16");
    std::snprintf(bin.header.kv_quant_tag, sizeof(bin.header.kv_quant_tag), "f16");
    bin.header.b_lin           = -0.15f;
    bin.header.inv_sigma_perp2 = 1.8f;
    bin.header.recal_scale     = 1.0f;
    bin.header.eps_norm        = 1e-6f;
    bin.header.fusion_params[0] = 1.2f;
    bin.header.fusion_params[1] = 0.4f;
    bin.header.fusion_params[2] = 0.0f;
    bin.header.fusion_params[3] = 1.0f;
    bin.header.fusion_params[4] = 2.0f;
    bin.header.fusion_params[5] = 0.5f;
    bin.header.fusion_params[6] = -0.1f;
    bin.header.thresholds[0]   = 1.5f;
    bin.header.thresholds[1]   = 0.8f;
    bin.header.thresholds[2]   = 1.0f;

    bin.w_lin.resize(d);
    bin.mu_ben.resize(d);
    for (uint32_t j = 0; j < d; ++j) {
        bin.w_lin[j]  = dist(rng);
        bin.mu_ben[j] = dist(rng);
    }

    bin.woodbury_coef.resize(r);
    for (uint32_t i = 0; i < r; ++i) {
        // lambda_i > sigma_perp^2 -> (1/lambda_i - 1/sigma_perp^2) is negative, keeping d2 >= 0
        const float lambda_i = 0.6f + 0.1f * static_cast<float>(i);
        bin.woodbury_coef[i] = (1.0f / lambda_i) - bin.header.inv_sigma_perp2;
    }

    std::vector<float> U_raw(static_cast<size_t>(r) * d);
    // Build orthonormal rows via normalized random + small Gram-Schmidt for first few rows
    for (uint32_t i = 0; i < r; ++i) {
        double n2 = 0.0;
        for (uint32_t j = 0; j < d; ++j) {
            float v = dist(rng);
            U_raw[static_cast<size_t>(i) * d + j] = v;
            n2 += static_cast<double>(v) * v;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(n2));
        for (uint32_t j = 0; j < d; ++j) {
            U_raw[static_cast<size_t>(i) * d + j] *= inv;
        }
    }

    if (u_fp16) {
        bin.U_fp16.resize(U_raw.size());
        for (size_t i = 0; i < U_raw.size(); ++i) {
            bin.U_fp16[i] = sprobe::fp32_to_fp16(U_raw[i]);
        }
    } else {
        bin.U_fp32 = std::move(U_raw);
    }

    bin.json_footer = R"({"trainer":"test_core","split":"synthetic"})";
    return bin;
}

void test_format_roundtrip() {
    auto bin = make_synthetic_probe(256, 16, true, 42);
    const std::string tmp_path = (std::filesystem::temp_directory_path() / "sprobe_test_roundtrip.sprobe").string();

    std::string err;
    EXPECT_TRUE(sprobe::write_sprobe_file(tmp_path, bin, &err), err.c_str());

    sprobe::SprobeBinary loaded{};
    EXPECT_TRUE(sprobe::read_sprobe_file(tmp_path, loaded, &err), err.c_str());
    EXPECT_TRUE(loaded.header.d_model == 256, "d_model mismatch");
    EXPECT_TRUE(loaded.header.rank_r == 16, "rank_r mismatch");
    EXPECT_TRUE(loaded.w_lin == bin.w_lin, "w_lin mismatch");
    EXPECT_TRUE(loaded.U_fp16 == bin.U_fp16, "U_fp16 mismatch");
    EXPECT_TRUE(loaded.json_footer == bin.json_footer, "json_footer mismatch");

    // Corrupt a payload byte and verify CRC32 catches it
    {
        FILE* fp = std::fopen(tmp_path.c_str(), "r+b");
        EXPECT_TRUE(fp != nullptr, "reopen for corruption");
        std::fseek(fp, 260, SEEK_SET);
        uint8_t b = 0;
        std::fread(&b, 1, 1, fp);
        b ^= 0xFFu;
        std::fseek(fp, 260, SEEK_SET);
        std::fwrite(&b, 1, 1, fp);
        std::fclose(fp);
    }
    sprobe::SprobeBinary bad{};
    EXPECT_TRUE(!sprobe::read_sprobe_file(tmp_path, bad, &err), "corrupted CRC32 must fail");
    std::filesystem::remove(tmp_path);
}

void test_math_fp64_parity() {
    constexpr uint32_t d = 512;
    constexpr uint32_t r = 32;
    constexpr int32_t  T = 8;

    auto bin = make_synthetic_probe(d, r, false, 7);
    sprobe::ProbeModel model;
    std::string err;
    EXPECT_TRUE(sprobe::ProbeModel::from_binary(bin, model, &err), err.c_str());

    std::mt19937 rng(123);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> H(static_cast<size_t>(T) * d);
    for (float& v : H) v = dist(rng);

    std::vector<float> lin(T), d2(T);
    model.score_batch_cpu(H.data(), T, lin.data(), d2.data());

    // Reference FP64 computation
    for (int32_t t = 0; t < T; ++t) {
        double norm2 = 0.0;
        double dot   = 0.0;
        std::vector<double> x(d);
        for (uint32_t j = 0; j < d; ++j) {
            x[j] = static_cast<double>(H[t * d + j]) - static_cast<double>(bin.mu_ben[j]);
            norm2 += x[j] * x[j];
            dot   += static_cast<double>(bin.w_lin[j]) * x[j];
        }
        const double ref_lin = dot / (std::sqrt(norm2) + 1e-6) + static_cast<double>(bin.header.b_lin);
        double ref_d2 = norm2 * static_cast<double>(bin.header.inv_sigma_perp2);
        for (uint32_t i = 0; i < r; ++i) {
            double proj = 0.0;
            for (uint32_t j = 0; j < d; ++j) {
                proj += static_cast<double>(bin.U_fp32[i * d + j]) * x[j];
            }
            ref_d2 += static_cast<double>(bin.woodbury_coef[i]) * proj * proj;
        }
        ref_d2 = std::max(0.0, ref_d2);
        EXPECT_NEAR(lin[t], ref_lin, 1e-5, "CPU s_lin FP64 parity");
        EXPECT_NEAR(d2[t],  ref_d2,  1e-3, "CPU d2_mahal FP64 parity");
    }
}

void test_cuda_parity_and_latency() {
#if defined(SPROBE_HAS_CUDA)
    constexpr uint32_t d = 3072;
    constexpr uint32_t r = 64;
    auto bin = make_synthetic_probe(d, r, true, 99);
    sprobe::ProbeModel model;
    std::string err;
    EXPECT_TRUE(sprobe::ProbeModel::from_binary(bin, model, &err), err.c_str());
    EXPECT_TRUE(model.upload_to_cuda(&err), err.c_str());

    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    for (int32_t T : {1, 512}) {
        std::vector<float> H(static_cast<size_t>(T) * d);
        for (float& v : H) v = dist(rng);

        std::vector<float> cpu_lin(T), cpu_d2(T);
        std::vector<float> gpu_lin(T), gpu_d2(T);
        model.score_batch_cpu(H.data(), T, cpu_lin.data(), cpu_d2.data());

        float* d_H = nullptr;
        EXPECT_TRUE(cudaMalloc(&d_H, H.size() * sizeof(float)) == cudaSuccess, "cudaMalloc d_H");
        EXPECT_TRUE(cudaMemcpy(d_H, H.data(), H.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D d_H");

        // Warmup
        EXPECT_TRUE(model.score_batch_cuda(d_H, T, gpu_lin.data(), gpu_d2.data(), &err), err.c_str());

        double max_lin_err = 0.0;
        double max_d2_rel  = 0.0;
        for (int32_t t = 0; t < T; ++t) {
            max_lin_err = std::max(max_lin_err, std::fabs(static_cast<double>(cpu_lin[t]) - gpu_lin[t]));
            const double denom = std::max(1.0, std::fabs(static_cast<double>(cpu_d2[t])));
            max_d2_rel = std::max(max_d2_rel, std::fabs(static_cast<double>(cpu_d2[t]) - gpu_d2[t]) / denom);
        }
        EXPECT_TRUE(max_lin_err < 1e-4, "CUDA vs CPU s_lin parity < 1e-4");
        EXPECT_TRUE(max_d2_rel  < 2e-3, "CUDA vs CPU d2_mahal FP16 rel parity < 2e-3");

        // Microbenchmark latency (100 iterations)
        const int iters = 100;
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            model.score_batch_cuda(d_H, T, gpu_lin.data(), gpu_d2.data(), &err);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double avg_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        std::printf("[CUDA BENCH] d=%u r=%u T=%d | weights=%.3f MiB | avg=%.4f ms | max_lin_err=%.2e | max_d2_rel=%.2e\n",
                    d, r, T, static_cast<double>(model.weight_bytes()) / (1024.0 * 1024.0),
                    avg_ms, max_lin_err, max_d2_rel);

        cudaFree(d_H);
    }
#else
    std::printf("[SKIP] CUDA tests skipped (SPROBE_HAS_CUDA not enabled)\n");
#endif
}

} // namespace

int main() {
    test_format_roundtrip();
    test_math_fp64_parity();
    test_cuda_parity_and_latency();

    if (g_failures == 0) {
        std::printf("[PASS] All sprobe core tests passed!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] %d test assertion(s) failed.\n", g_failures);
    return 1;
}
