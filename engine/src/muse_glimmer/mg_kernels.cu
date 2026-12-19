// mg_kernels.cu - see mg_kernels.cuh.
#include "mg_kernels.cuh"

#include "nc_kernels.cuh"

#include <cmath>

namespace strata::muse_glimmer {

namespace {

// Sum of one float per thread over the block. Leaves the total in sh[0]; every thread returns it.
__device__ __forceinline__ float block_sum(float v, float* sh) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    if (warp == 0) {
        const int nw = (blockDim.x + 31) >> 5;
        float t = lane < nw ? sh[lane] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffffu, t, o);
        if (lane == 0) sh[0] = t;
    }
    __syncthreads();
    const float r = sh[0];
    __syncthreads();
    return r;
}

__device__ __forceinline__ float block_max(float v, float* sh) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    if (warp == 0) {
        const int nw = (blockDim.x + 31) >> 5;
        float t = lane < nw ? sh[lane] : -INFINITY;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) t = fmaxf(t, __shfl_down_sync(0xffffffffu, t, o));
        if (lane == 0) sh[0] = t;
    }
    __syncthreads();
    const float r = sh[0];
    __syncthreads();
    return r;
}

__global__ void k_embed_q8(const uint8_t* table, const int32_t* toks, float* out, int K) {
    const int m = blockIdx.x;
    const uint8_t* row = table + (size_t)toks[m] * (size_t)(K >> 5) * 34u;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        const uint8_t* p = row + (size_t)(i >> 5) * 34u;
        const unsigned short hb = (unsigned short)(p[0] | (p[1] << 8));
        const float d = __half2float(__ushort_as_half(hb));
        out[(size_t)m * K + i] = d * (float)(signed char)p[2 + (i & 31)];
    }
}

__global__ void k_embed_f32(const float* table, const int32_t* toks, float* out, int K) {
    const int m = blockIdx.x;
    const float* row = table + (size_t)toks[m] * K;
    for (int i = threadIdx.x; i < K; i += blockDim.x) out[(size_t)m * K + i] = row[i];
}

__global__ void k_rmsnorm(const float* x, const float* w, float eps, const float* add, float* out_f32,
                          __nv_bfloat16* out_bf16, int N) {
    __shared__ float sh[32];
    const size_t base = (size_t)blockIdx.x * N;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float v = x[base + i];
        ss = fmaf(v, v, ss);
    }
    const float tot = block_sum(ss, sh);
    const float rs = rsqrtf(tot / (float)N + eps);
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float y = x[base + i] * rs;
        if (w != nullptr) y *= w[i];
        if (out_bf16 != nullptr) out_bf16[base + i] = __float2bfloat16(y);
        if (out_f32 != nullptr) out_f32[base + i] = add != nullptr ? add[base + i] + y : y;
    }
}

// One block per (row, head); blockDim.x == D (a multiple of 32, at most 256).
__global__ void k_head_norm_rope(const float* x, const float* w, float eps, int rope, float base, long long pos0,
                                 float* out_f32, __half* out_h, int H, int D, int cap) {
    __shared__ float sh[32];
    __shared__ float val[256];
    const int m = blockIdx.x / H;
    const size_t off = (size_t)blockIdx.x * D;
    const int i = threadIdx.x;
    const float v = x[off + i];
    const float tot = block_sum(v * v, sh);
    const float rs = rsqrtf(tot / (float)D + eps);
    val[i] = v * rs * w[i];
    __syncthreads();
    float y = val[i];
    if (rope) {
        const int j = i >> 1;
        const float theta = (float)(pos0 + m) * powf(base, -2.0f * (float)j / (float)D);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        const float x0 = val[i & ~1], x1 = val[i | 1];
        y = (i & 1) ? fmaf(x0, sn, x1 * cs) : fmaf(-x1, sn, x0 * cs);
    }
    if (out_f32 != nullptr) out_f32[off + i] = y;
    if (out_h != nullptr) out_h[(size_t)((pos0 + m) % cap) * H * D + (size_t)(blockIdx.x % H) * D + i] = __float2half(y);
}

// Row m of x [M][N] goes to cache slot (pos0 + m) % cap.
__global__ void k_store_half(const float* x, __half* dst, long long pos0, int N, int cap, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const long long m = i / N;
        dst[(size_t)((pos0 + m) % cap) * N + (size_t)(i - m * N)] = __float2half(x[i]);
    }
}

// One block per (row, head): score of every visible key. scores row stride = max_keys.
__global__ void k_attn_scores(const float* q, const __half* kc, float* scores, int H, int HKV, int D,
                              long long pos0, int window, int max_keys, float scale, int cap) {
    __shared__ float qs[256];
    const int m = blockIdx.x / H, h = blockIdx.x % H;
    const int kvh = h / (H / HKV);
    for (int i = threadIdx.x; i < D; i += blockDim.x) qs[i] = q[(size_t)blockIdx.x * D + i];
    __syncthreads();
    const long long p = pos0 + m;
    const long long j0 = window > 0 ? (p - window + 1 > 0 ? p - window + 1 : 0) : 0;
    const int n = (int)(p - j0 + 1);
    float* srow = scores + (size_t)blockIdx.x * max_keys;
    const int s0 = (int)(j0 % cap);
    for (int t = threadIdx.x; t < n; t += blockDim.x) {
        int slot = s0 + t;
        if (slot >= cap) slot -= cap;
        const __half* k = kc + ((size_t)slot * HKV + kvh) * D;
        float acc = 0.0f;
        for (int i = 0; i < D; ++i) acc = fmaf(qs[i], __half2float(k[i]), acc);
        srow[t] = acc * scale;
    }
}

// One block per (row, head), blockDim.x == D: softmax over the scores, then the weighted sum of values.
__global__ void k_attn_out(const float* scores, const __half* vc, float* out, int H, int HKV, int D,
                           long long pos0, int window, int max_keys, int cap) {
    __shared__ float sh[32];
    const int m = blockIdx.x / H, h = blockIdx.x % H;
    const int kvh = h / (H / HKV);
    const long long p = pos0 + m;
    const long long j0 = window > 0 ? (p - window + 1 > 0 ? p - window + 1 : 0) : 0;
    const int n = (int)(p - j0 + 1);
    const float* srow = scores + (size_t)blockIdx.x * max_keys;
    float mx = -INFINITY;
    for (int t = threadIdx.x; t < n; t += blockDim.x) mx = fmaxf(mx, srow[t]);
    mx = block_max(mx, sh);
    float sm = 0.0f;
    for (int t = threadIdx.x; t < n; t += blockDim.x) sm += expf(srow[t] - mx);
    sm = block_sum(sm, sh);
    const float inv = 1.0f / sm;
    const int d = threadIdx.x;
    float acc = 0.0f;
    int slot = (int)(j0 % cap);
    for (int t = 0; t < n; ++t) {
        const float pr = expf(srow[t] - mx);
        acc = fmaf(pr, __half2float(vc[((size_t)slot * HKV + kvh) * D + d]), acc);
        if (++slot == cap) slot = 0;
    }
    out[(size_t)blockIdx.x * D + d] = acc * inv;
}

__global__ void k_gate_bf16(const float* a, const float* g, __nv_bfloat16* out, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16(a[i] / (1.0f + expf(-g[i])));
}

__global__ void k_swiglu_bf16(const float* gate, const float* up, __nv_bfloat16* out, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] = __float2bfloat16(g / (1.0f + expf(-g)) * up[i]);
    }
}

__global__ void k_logit_finish(float* x, float scale, float softcap, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = x[i] * scale;
        x[i] = softcap > 0.0f ? softcap * tanhf(v / softcap) : v;
    }
}

// A Q8_0 block is 34 bytes (fp16 scale, 32 int8), so its words sit on 2-byte boundaries.
__device__ __forceinline__ int ld_i32_a2(const uint8_t* p) {
    const unsigned short* q = reinterpret_cast<const unsigned short*>(p);
    return (int)((unsigned)__ldg(q) | ((unsigned)__ldg(q + 1) << 16));
}

// One warp takes WR weight rows; a lane takes half a block (16 weights) of 16 blocks per step and multiplies it
// with the same half block of each of the NC activation rows.
template <int NC, int WR>
__global__ void __launch_bounds__(128) k_q8_0_rows(const uint8_t* __restrict__ W, const uint8_t* __restrict__ act,
                                                   float* __restrict__ C, int M, int N, int K, size_t cs) {
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * WR;
    if (row0 >= N) return;
    const int nb = K >> 5;
    const size_t rb = (size_t)nb * 34u;
    const int bl = lane >> 1, hf = lane & 1;
    float acc[WR][NC];
    #pragma unroll
    for (int r = 0; r < WR; ++r) {
        #pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;
    }
    #pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int b = b0 + bl;
        if (b < nb) {
            int w[WR][4];
            float dw[WR];
            #pragma unroll
            for (int r = 0; r < WR; ++r) {
                const int rr = row0 + r < N ? row0 + r : N - 1;
                const uint8_t* p = W + (size_t)rr * rb + (size_t)34 * b;
                dw[r] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(p))));
                const uint8_t* q = p + 2 + 16 * hf;
                w[r][0] = ld_i32_a2(q);
                w[r][1] = ld_i32_a2(q + 4);
                w[r][2] = ld_i32_a2(q + 8);
                w[r][3] = ld_i32_a2(q + 12);
            }
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < M) {
                    const uint8_t* xc = act + (size_t)j * cs;
                    const float da = __ldg(reinterpret_cast<const float*>(xc + K + 4 * b));
                    const int4 a4 = __ldg(reinterpret_cast<const int4*>(xc + 32 * b + 16 * hf));
                    #pragma unroll
                    for (int r = 0; r < WR; ++r) {
                        int sum = __dp4a(w[r][0], a4.x, 0);
                        sum = __dp4a(w[r][1], a4.y, sum);
                        sum = __dp4a(w[r][2], a4.z, sum);
                        sum = __dp4a(w[r][3], a4.w, sum);
                        acc[r][j] = fmaf((float)sum, dw[r] * da, acc[r][j]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < WR; ++r) {
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < M) {
                float v = acc[r][j];
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0 && row0 + r < N) C[(size_t)j * N + row0 + r] = v;
            }
        }
    }
}

template <int NC, int WR>
void launch_q8_0_rows(const uint8_t* W, const uint8_t* act, float* C, int M, int N, int K, cudaStream_t s) {
    k_q8_0_rows<NC, WR><<<(unsigned)((N + 4 * WR - 1) / (4 * WR)), 128, 0, s>>>(
        W, act, C, M, N, K, strata::nemochonk::nc_act_img_col_bytes(K));
}

inline unsigned grid_for(long long n, int bs) { return (unsigned)((n + bs - 1) / bs); }

}  // namespace

void mg_embed(const uint8_t* table, bool q8_0, const int32_t* toks, float* out, int M, int K, cudaStream_t s) {
    if (q8_0) k_embed_q8<<<M, 256, 0, s>>>(table, toks, out, K);
    else k_embed_f32<<<M, 256, 0, s>>>(reinterpret_cast<const float*>(table), toks, out, K);
}

void mg_rmsnorm(const float* x, const float* w, float eps, const float* add, float* out_f32, __nv_bfloat16* out_bf16,
                int M, int N, cudaStream_t s) {
    k_rmsnorm<<<M, 256, 0, s>>>(x, w, eps, add, out_f32, out_bf16, N);
}

void mg_head_norm_rope(const float* x, const float* w, float eps, bool rope, float base, int64_t pos0,
                       float* out_f32, __half* out_h, int cap, int M, int H, int D, cudaStream_t s) {
    k_head_norm_rope<<<M * H, D, 0, s>>>(x, w, eps, rope ? 1 : 0, base, (long long)pos0, out_f32, out_h, H, D,
                                         cap > 0 ? cap : 1);
}

void mg_store_half(const float* x, __half* dst, int64_t pos0, int cap, int M, int N, cudaStream_t s) {
    const long long n = (long long)M * N;
    k_store_half<<<grid_for(n, 256), 256, 0, s>>>(x, dst, (long long)pos0, N, cap, n);
}

void mg_attention(const float* q, const __half* kc, const __half* vc, int cap, float* out, float* scores,
                  int M, int H, int HKV, int D, int64_t pos0, int window, float scale, cudaStream_t s) {
    const long long last = pos0 + M - 1;
    const int max_keys = (int)(window > 0 ? (last + 1 < window ? last + 1 : window) : last + 1);
    k_attn_scores<<<M * H, 256, 0, s>>>(q, kc, scores, H, HKV, D, (long long)pos0, window, max_keys, scale, cap);
    k_attn_out<<<M * H, D, 0, s>>>(scores, vc, out, H, HKV, D, (long long)pos0, window, max_keys, cap);
}

void mg_gate_bf16(const float* a, const float* g, __nv_bfloat16* out, int64_t n, cudaStream_t s) {
    k_gate_bf16<<<grid_for(n, 256), 256, 0, s>>>(a, g, out, (long long)n);
}

void mg_swiglu_bf16(const float* gate, const float* up, __nv_bfloat16* out, int64_t n, cudaStream_t s) {
    k_swiglu_bf16<<<grid_for(n, 256), 256, 0, s>>>(gate, up, out, (long long)n);
}

void mg_q8_0_rows_f32(const uint8_t* W, const uint8_t* act_img, float* C, int M, int N, int K, cudaStream_t s) {
    // Two weight rows per warp pay off while the activation image is small; measured on sm_120 (RTX PRO 5000):
    // K 6656: 1 row 1069 / 876 / 661 GB/s at 8 / 12 / 16 rows, 2 rows 1093 / 941 / 683; K 19968: 1 row is faster.
    const bool two = K <= 8192;
    if (M <= 8) { if (two) launch_q8_0_rows<8, 2>(W, act_img, C, M, N, K, s); else launch_q8_0_rows<8, 1>(W, act_img, C, M, N, K, s); }
    else if (M <= 12) { if (two) launch_q8_0_rows<12, 2>(W, act_img, C, M, N, K, s); else launch_q8_0_rows<12, 1>(W, act_img, C, M, N, K, s); }
    else { if (two) launch_q8_0_rows<16, 2>(W, act_img, C, M, N, K, s); else launch_q8_0_rows<16, 1>(W, act_img, C, M, N, K, s); }
}

void mg_logit_finish(float* x, float scale, float softcap, int64_t n, cudaStream_t s) {
    k_logit_finish<<<grid_for(n, 256), 256, 0, s>>>(x, scale, softcap, (long long)n);
}

}  // namespace strata::muse_glimmer
