// engine/src/muse_glimmer/mg_fp4_gemm.cuh - W4A4 products for prompt batches on the sm_120a FP4 tensor cores.
//
// The weights stay in this engine's fragment order (mg_nvfp4.cuh). Activations are rounded to NVFP4 with a static
// global scale (the release's `.input_scale`): per 16 values a UE4M3 scale of amax / (6 * input_scale), the codes
// E2M1 of x / (scale * input_scale), bytes in the weights' order (byte j of a group: value j low, value j + 8 high).
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace strata::muse_glimmer {

/// True when this build has the sm_120a kernels and the current device runs them.
bool mg_fp4_gemm_available();
/// Shapes the product takes: N a multiple of 128, K a multiple of 512.
inline bool mg_fp4_gemm_shape_ok(int N, int K) { return N % 128 == 0 && K % 512 == 0; }

/// x [M][K] BF16 -> q [M][K / 2] E2M1 codes and sc [M][K / 16] UE4M3 scales, global scale input_scale.
void mg_quant_act_nvfp4(const __nv_bfloat16* x, int M, int K, float input_scale, uint8_t* q, uint8_t* sc, cudaStream_t s);

/// The same with a global scale per row of x (for inputs with no static scale): token_scale[m] = amax_m / (6 * 448).
void mg_quant_act_nvfp4_rows(const __nv_bfloat16* x, int M, int K, uint8_t* q, uint8_t* sc, float* token_scale, cudaStream_t s);

/// y[m][n] = row_scale[n] * input_scale * sum_k W[n][k] a[m][k], W NVFP4 in fragment order, a from mg_quant_act_nvfp4
/// (or, token_scale given, from mg_quant_act_nvfp4_rows: token_scale[m] in place of input_scale).
void mg_fp4_gemm_f32(const uint8_t* W, const float* row_scale, float input_scale, const uint8_t* q, const uint8_t* sc,
                     float* y, int M, int N, int K, cudaStream_t s, const float* token_scale = nullptr);

/// The same over gate | up with rows interleaved by 8 (mg_interleave8_rows): h[m][N / 2] = BF16(silu(gate) * up).
void mg_fp4_gemm_swiglu(const uint8_t* W, const float* row_scale, float input_scale, const uint8_t* q, const uint8_t* sc,
                        __nv_bfloat16* h, int M, int N, int K, cudaStream_t s);

}  // namespace strata::muse_glimmer
