// mg_nvfp4.cuh - NVFP4 (GGUF type 40) matrix kernels for the Muse-Glimmer engine. W is a matrix of N rows of K
// weights, NVFP4, in the fragment order mg_nvfp4_to_fragment_order writes (see mg_nvfp4.cu); row_scale (device,
// N floats) is each row's matrix scale (the GGUF `.scale`).
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::muse_glimmer {

/// Shapes these kernels take: N a multiple of 16, K of 512.
bool mg_nvfp4_rows_ok(int N, int K);

/// GGUF NVFP4 rows (N x K) -> fragment order, src and dst distinct.
void mg_nvfp4_to_fragment_order(const uint8_t* src, uint8_t* dst, int N, int K, cudaStream_t s);

/// W4A16: y[m][n] = row_scale[n] * sum_k W[n][k] * a[m][k] for 1 <= M <= 16 rows of BF16 activations (a [M][K],
/// y [M][N] FP32). The weights are converted to BF16 exactly and multiplied on the BF16 tensor cores, summed in an
/// order that depends on N and K only; a row's result is the same whatever M is.
void mg_nvfp4_rows_f32(const uint8_t* W, const float* row_scale, const __nv_bfloat16* a, float* y, int M, int N, int K,
                       cudaStream_t s);

/// The same for a gate | up matrix whose rows were interleaved by mg_interleave8_rows (N = 2 F): writes
/// h[m][f] = BF16(silu(gate) * up) for f < F instead of the product.
void mg_nvfp4_rows_swiglu(const uint8_t* W, const float* row_scale, const __nv_bfloat16* a, __nv_bfloat16* h, int M,
                          int N, int K, cudaStream_t s);

/// Rows (row_bytes each, a multiple of 4; rows a multiple of 16) of a two-part matrix, interleaved by 8: in each 16
/// rows, rows 8 q .. 8 q + 7 of the first half, then the same of the second half. src and dst distinct.
void mg_interleave8_rows(const uint8_t* src, uint8_t* dst, int rows, size_t row_bytes, cudaStream_t s);

/// SwiGLU of an interleaved gate | up product c [M][N] -> BF16 h [M][N / 2].
void mg_swiglu_interleaved(const float* c, __nv_bfloat16* h, int M, int N, cudaStream_t s);

/// The weights as BF16 [N][K] (exact), without the matrix scale.
void mg_nvfp4_to_bf16(const uint8_t* W, __nv_bfloat16* out, int N, int K, cudaStream_t s);

/// out[i] = BF16(x[i]) for i < n.
void mg_f32_to_bf16(const float* x, __nv_bfloat16* out, long long n, cudaStream_t s);

/// c[m][n] *= row_scale[n] for an [M][N] product.
void mg_scale_cols(float* c, const float* row_scale, int M, int N, cudaStream_t s);

/// A Q8_0 copy of the matrix, matrix scale included (for the drafter, which reads the head as Q8_0).
void mg_nvfp4_to_q8_0(const uint8_t* W, const float* row_scale, uint8_t* out, int N, int K, cudaStream_t s);

}  // namespace strata::muse_glimmer
