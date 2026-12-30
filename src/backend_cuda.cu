#include "sprobe/probe_model.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <string>

namespace sprobe {

namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    const int n_warps = blockDim.x >> 5;
    v = (threadIdx.x < n_warps) ? smem[lane] : 0.0f;
    if (warp == 0) v = warp_reduce_sum(v);
    return v;
}

// Kernel 1: Center/scale activations h[T, d] -> x_fp16[T, d], compute norm2[T] & s_lin[T].
// One block per token (gridDim.x = T, blockDim.x = 256).
__global__ void kernel_center_linear_batch(
    const float* __restrict__ h,
    const float* __restrict__ w_lin,
    const float* __restrict__ mu_eff,
    const float* __restrict__ inv_std, // nullable
    __half* __restrict__      x_fp16,  // nullable if !has_mahal
    float* __restrict__       out_lin,
    float* __restrict__       out_norm2,
    uint32_t d,
    float    scale,
    float    b_lin,
    float    eps_norm,
    bool     use_l2_norm) {

    const int t = blockIdx.x;
    const float* h_row = h + static_cast<size_t>(t) * d;
    __half* x_row = x_fp16 ? (x_fp16 + static_cast<size_t>(t) * d) : nullptr;

    float local_norm2 = 0.0f;
    float local_dot   = 0.0f;

    for (uint32_t j = threadIdx.x; j < d; j += blockDim.x) {
        float xj = (h_row[j] - mu_eff[j]) * scale;
        if (inv_std) xj *= inv_std[j];
        if (x_row) x_row[j] = __float2half(xj);
        local_norm2 += xj * xj;
        local_dot   += w_lin[j] * xj;
    }

    __shared__ float smem_n[8];
    __shared__ float smem_d[8];
    const float total_norm2 = block_reduce_sum(local_norm2, smem_n);
    const float total_dot   = block_reduce_sum(local_dot, smem_d);

    if (threadIdx.x == 0) {
        out_norm2[t] = total_norm2;
        if (use_l2_norm) {
            out_lin[t] = total_dot / (sqrtf(total_norm2) + eps_norm) + b_lin;
        } else {
            out_lin[t] = total_dot + b_lin;
        }
    }
}

// Fast T=1 Woodbury projection kernel across r blocks in parallel (maximizes SM 8.6 occupancy).
// gridDim.x = r, blockDim.x = 256. Accumulates into out_d2[0] via atomicAdd.
__global__ void kernel_woodbury_t1(
    const float* __restrict__  h,
    const float* __restrict__  mu_eff,
    const float* __restrict__  inv_std,
    const __half* __restrict__ U_fp16,
    const float* __restrict__  woodbury_coef,
    float* __restrict__        out_d2,
    uint32_t d,
    float    scale) {

    const uint32_t i = blockIdx.x;
    const __half* ui = U_fp16 + static_cast<size_t>(i) * d;

    float local_proj = 0.0f;
    for (uint32_t j = threadIdx.x; j < d; j += blockDim.x) {
        float xj = (h[j] - mu_eff[j]) * scale;
        if (inv_std) xj *= inv_std[j];
        local_proj += __half2float(ui[j]) * xj;
    }

    __shared__ float smem[8];
    const float proj = block_reduce_sum(local_proj, smem);
    if (threadIdx.x == 0) {
        atomicAdd(out_d2, woodbury_coef[i] * proj * proj);
    }
}

__global__ void kernel_init_d2_t1(const float* norm2, float inv_sigma_perp2, float* out_d2) {
    out_d2[0] = norm2[0] * inv_sigma_perp2;
}

__global__ void kernel_clamp_d2_t1(float* out_d2) {
    if (out_d2[0] < 0.0f) out_d2[0] = 0.0f;
}

// Batch T>1 Woodbury reduction over cuBLAS output P_cm[r, T] (row-major [T, r]):
// P[t * r + i] = u_i . x_t
__global__ void kernel_woodbury_reduce_batch(
    const float* __restrict__ norm2,
    const float* __restrict__ P,
    const float* __restrict__ woodbury_coef,
    float* __restrict__       out_d2,
    int32_t  n_tokens,
    uint32_t r,
    float    inv_sigma_perp2) {

    const int32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tokens) return;

    float d2 = norm2[t] * inv_sigma_perp2;
    const float* p_row = P + static_cast<size_t>(t) * r;
    for (uint32_t i = 0; i < r; ++i) {
        const float p = p_row[i];
        d2 += woodbury_coef[i] * p * p;
    }
    out_d2[t] = fmaxf(0.0f, d2);
}

static bool cuda_ok(cudaError_t e, std::string* err, const char* what) {
    if (e == cudaSuccess) return true;
    if (err) {
        *err = std::string(what) + ": " + cudaGetErrorString(e);
    }
    return false;
}

} // namespace

struct ProbeModel::CudaState {
    cudaStream_t   stream = nullptr;
    cublasHandle_t cublas = nullptr;

    float*  d_w_lin   = nullptr;
    float*  d_mu_eff  = nullptr;
    float*  d_inv_std = nullptr;
    float*  d_coef    = nullptr;
    __half* d_U_fp16  = nullptr;

    // Reusable dynamic scratch buffers (no cudaMalloc on steady-state calls)
    int32_t cap_tokens = 0;
    __half* d_x_fp16   = nullptr;
    float*  d_P        = nullptr;
    float*  d_norm2    = nullptr;
    float*  d_out_lin  = nullptr;
    float*  d_out_d2   = nullptr;

    bool ensure_scratch(int32_t n_tokens, uint32_t d, uint32_t r, std::string* err) {
        if (n_tokens <= cap_tokens) return true;
        free_scratch();
        const int32_t alloc_t = std::max(n_tokens, 512);
        if (!cuda_ok(cudaMalloc(&d_norm2,   static_cast<size_t>(alloc_t) * sizeof(float)), err, "cudaMalloc d_norm2")) return false;
        if (!cuda_ok(cudaMalloc(&d_out_lin, static_cast<size_t>(alloc_t) * sizeof(float)), err, "cudaMalloc d_out_lin")) return false;
        if (!cuda_ok(cudaMalloc(&d_out_d2,  static_cast<size_t>(alloc_t) * sizeof(float)), err, "cudaMalloc d_out_d2")) return false;
        if (r > 0) {
            if (!cuda_ok(cudaMalloc(&d_x_fp16, static_cast<size_t>(alloc_t) * d * sizeof(__half)), err, "cudaMalloc d_x_fp16")) return false;
            if (!cuda_ok(cudaMalloc(&d_P,      static_cast<size_t>(alloc_t) * r * sizeof(float)),  err, "cudaMalloc d_P")) return false;
        }
        cap_tokens = alloc_t;
        return true;
    }

    void free_scratch() noexcept {
        if (d_x_fp16)  { cudaFree(d_x_fp16);  d_x_fp16  = nullptr; }
        if (d_P)       { cudaFree(d_P);       d_P       = nullptr; }
        if (d_norm2)   { cudaFree(d_norm2);   d_norm2   = nullptr; }
        if (d_out_lin) { cudaFree(d_out_lin); d_out_lin = nullptr; }
        if (d_out_d2)  { cudaFree(d_out_d2);  d_out_d2  = nullptr; }
        cap_tokens = 0;
    }

    ~CudaState() {
        free_scratch();
        if (d_w_lin)   cudaFree(d_w_lin);
        if (d_mu_eff)  cudaFree(d_mu_eff);
        if (d_inv_std) cudaFree(d_inv_std);
        if (d_coef)    cudaFree(d_coef);
        if (d_U_fp16)  cudaFree(d_U_fp16);
        if (cublas)    cublasDestroy(cublas);
        if (stream)    cudaStreamDestroy(stream);
    }
};

bool ProbeModel::upload_to_cuda(std::string* err) {
    release_cuda();
    const uint32_t d = header_.d_model;
    const uint32_t r = has_mahalanobis() ? header_.rank_r : 0;
    if (d == 0) {
        if (err) *err = "Cannot upload empty ProbeModel to CUDA";
        return false;
    }

    auto* st = new CudaState();
    auto fail = [&]() {
        delete st;
        return false;
    };

    if (!cuda_ok(cudaStreamCreateWithFlags(&st->stream, cudaStreamNonBlocking), err, "cudaStreamCreate")) return fail();
    if (cublasCreate(&st->cublas) != CUBLAS_STATUS_SUCCESS) {
        if (err) *err = "cublasCreate failed";
        return fail();
    }
    cublasSetStream(st->cublas, st->stream);

    if (!cuda_ok(cudaMalloc(&st->d_w_lin,  d * sizeof(float)), err, "cudaMalloc d_w_lin"))  return fail();
    if (!cuda_ok(cudaMalloc(&st->d_mu_eff, d * sizeof(float)), err, "cudaMalloc d_mu_eff")) return fail();
    if (!cuda_ok(cudaMemcpy(st->d_w_lin,  w_lin_.data(),  d * sizeof(float), cudaMemcpyHostToDevice), err, "H2D w_lin"))  return fail();
    if (!cuda_ok(cudaMemcpy(st->d_mu_eff, mu_eff_.data(), d * sizeof(float), cudaMemcpyHostToDevice), err, "H2D mu_eff")) return fail();

    if (!inv_std_.empty()) {
        if (!cuda_ok(cudaMalloc(&st->d_inv_std, d * sizeof(float)), err, "cudaMalloc d_inv_std")) return fail();
        if (!cuda_ok(cudaMemcpy(st->d_inv_std, inv_std_.data(), d * sizeof(float), cudaMemcpyHostToDevice), err, "H2D inv_std")) return fail();
    }

    if (r > 0) {
        const size_t rd = static_cast<size_t>(r) * d;
        if (!cuda_ok(cudaMalloc(&st->d_coef,   r * sizeof(float)),   err, "cudaMalloc d_coef"))   return fail();
        if (!cuda_ok(cudaMalloc(&st->d_U_fp16, rd * sizeof(__half)), err, "cudaMalloc d_U_fp16")) return fail();
        if (!cuda_ok(cudaMemcpy(st->d_coef, woodbury_coef_.data(), r * sizeof(float), cudaMemcpyHostToDevice), err, "H2D coef")) return fail();
        if (!cuda_ok(cudaMemcpy(st->d_U_fp16, U_fp16_.data(), rd * sizeof(uint16_t), cudaMemcpyHostToDevice), err, "H2D U_fp16")) return fail();
    }

    // Pre-allocate small scratch for T=512 (stays well within <4.56 MiB budget)
    if (!st->ensure_scratch(512, d, r, err)) return fail();

    cuda_state_ = st;
    return true;
}

void ProbeModel::release_cuda() noexcept {
    if (cuda_state_) {
        delete cuda_state_;
        cuda_state_ = nullptr;
    }
}

bool ProbeModel::score_batch_cuda(const float* h_dev_fp32, int32_t n_tokens,
                                  float* out_lin, float* out_d2,
                                  std::string* err) const {
    if (!cuda_state_) {
        if (err) *err = "ProbeModel CUDA state not initialized; call upload_to_cuda() first";
        return false;
    }
    if (n_tokens <= 0) return true;

    const uint32_t d = header_.d_model;
    const uint32_t r = has_mahalanobis() ? header_.rank_r : 0;
    auto* st = cuda_state_;

    if (!st->ensure_scratch(n_tokens, d, r, err)) return false;

    const bool write_x_fp16 = (r > 0 && n_tokens > 1);
    kernel_center_linear_batch<<<n_tokens, kThreads, 0, st->stream>>>(
        h_dev_fp32,
        st->d_w_lin,
        st->d_mu_eff,
        st->d_inv_std,
        write_x_fp16 ? st->d_x_fp16 : nullptr,
        st->d_out_lin,
        st->d_norm2,
        d,
        header_.recal_scale,
        header_.b_lin,
        header_.eps_norm,
        use_l2_norm());

    if (r > 0) {
        if (n_tokens == 1) {
            kernel_init_d2_t1<<<1, 1, 0, st->stream>>>(st->d_norm2, header_.inv_sigma_perp2, st->d_out_d2);
            kernel_woodbury_t1<<<r, kThreads, 0, st->stream>>>(
                h_dev_fp32,
                st->d_mu_eff,
                st->d_inv_std,
                st->d_U_fp16,
                st->d_coef,
                st->d_out_d2,
                d,
                header_.recal_scale);
            kernel_clamp_d2_t1<<<1, 1, 0, st->stream>>>(st->d_out_d2);
        } else {
            // cuBLAS FP16 Tensor Core GEMM: P_cm[r, T] = U_cm^T[r, d] * X_cm[d, T]
            const float alpha = 1.0f;
            const float beta  = 0.0f;
            cublasStatus_t cb_rc = cublasGemmEx(
                st->cublas,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                static_cast<int>(r),
                static_cast<int>(n_tokens),
                static_cast<int>(d),
                &alpha,
                st->d_U_fp16, CUDA_R_16F, static_cast<int>(d),
                st->d_x_fp16, CUDA_R_16F, static_cast<int>(d),
                &beta,
                st->d_P, CUDA_R_32F, static_cast<int>(r),
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (cb_rc != CUBLAS_STATUS_SUCCESS) {
                if (err) *err = "cublasGemmEx failed with status " + std::to_string(static_cast<int>(cb_rc));
                return false;
            }
            const int blocks = (n_tokens + kThreads - 1) / kThreads;
            kernel_woodbury_reduce_batch<<<blocks, kThreads, 0, st->stream>>>(
                st->d_norm2,
                st->d_P,
                st->d_coef,
                st->d_out_d2,
                n_tokens,
                r,
                header_.inv_sigma_perp2);
        }
    } else {
        if (!cuda_ok(cudaMemsetAsync(st->d_out_d2, 0, static_cast<size_t>(n_tokens) * sizeof(float), st->stream), err, "cudaMemsetAsync d_out_d2")) {
            return false;
        }
    }

    if (!cuda_ok(cudaMemcpyAsync(out_lin, st->d_out_lin, static_cast<size_t>(n_tokens) * sizeof(float), cudaMemcpyDeviceToHost, st->stream), err, "D2H out_lin")) return false;
    if (!cuda_ok(cudaMemcpyAsync(out_d2,  st->d_out_d2,  static_cast<size_t>(n_tokens) * sizeof(float), cudaMemcpyDeviceToHost, st->stream), err, "D2H out_d2"))  return false;
    if (!cuda_ok(cudaStreamSynchronize(st->stream), err, "cudaStreamSynchronize")) return false;
    return true;
}

} // namespace sprobe
