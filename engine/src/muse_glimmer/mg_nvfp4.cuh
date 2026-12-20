// mg_nvfp4.cuh - NVFP4 (GGUF type 40) matrix kernels for the Muse-Glimmer engine. W is a matrix of N rows of K
// weights in GGUF NVFP4 blocks; row_scale (device, N floats) is each row's matrix scale (the GGUF `.scale`).
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::muse_glimmer {

/// Shapes mg_nvfp4_rows_f32 takes: N a multiple of 64, K of 256.
bool mg_nvfp4_rows_ok(int N, int K);

/// Floats of `part` scratch mg_nvfp4_rows_f32 needs for an N x K matrix.
size_t mg_nvfp4_rows_scratch(int N, int K);

/// W4A16: y[m][n] = row_scale[n] * sum_k W[n][k] * a[m][k] for 1 <= M <= 16 rows of BF16 activations (a [M][K],
/// y [M][N] FP32). The weights are converted to BF16 exactly and multiplied on the BF16 tensor cores, K split in a
/// way that depends on N and K only; a row's result is the same whatever M is.
void mg_nvfp4_rows_f32(const uint8_t* W, const float* row_scale, const __nv_bfloat16* a, float* y, int M, int N, int K,
                       float* part, cudaStream_t s);

/// The weights as BF16 [N][K] (exact), without the matrix scale.
void mg_nvfp4_to_bf16(const uint8_t* W, __nv_bfloat16* out, int N, int K, cudaStream_t s);

/// c[m][n] *= row_scale[n] for an [M][N] product.
void mg_scale_cols(float* c, const float* row_scale, int M, int N, cudaStream_t s);

/// A Q8_0 copy of the matrix, matrix scale included (for the drafter, which reads the head as Q8_0).
void mg_nvfp4_to_q8_0(const uint8_t* W, const float* row_scale, uint8_t* out, int N, int K, cudaStream_t s);

}  // namespace strata::muse_glimmer
