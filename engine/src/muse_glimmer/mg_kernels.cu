// mg_kernels.cu - see mg_kernels.cuh.
#include "mg_kernels.cuh"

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
                                 float* out_f32, __half* out_h, int H, int D) {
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
    if (out_h != nullptr) out_h[(size_t)(pos0 + m) * H * D + (size_t)(blockIdx.x % H) * D + i] = __float2half(y);
}

__global__ void k_store_half(const float* x, __half* dst, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(x[i]);
}

// One block per (row, head): score of every visible key. scores row stride = max_keys.
__global__ void k_attn_scores(const float* q, const __half* kc, float* scores, int H, int HKV, int D,
                              long long pos0, int window, int max_keys, float scale) {
    __shared__ float qs[256];
    const int m = blockIdx.x / H, h = blockIdx.x % H;
    const int kvh = h / (H / HKV);
    for (int i = threadIdx.x; i < D; i += blockDim.x) qs[i] = q[(size_t)blockIdx.x * D + i];
    __syncthreads();
    const long long p = pos0 + m;
    const long long j0 = window > 0 ? (p - window + 1 > 0 ? p - window + 1 : 0) : 0;
    const int n = (int)(p - j0 + 1);
    float* srow = scores + (size_t)blockIdx.x * max_keys;
    for (int t = threadIdx.x; t < n; t += blockDim.x) {
        const __half* k = kc + ((size_t)(j0 + t) * HKV + kvh) * D;
        float acc = 0.0f;
        for (int i = 0; i < D; ++i) acc = fmaf(qs[i], __half2float(k[i]), acc);
        srow[t] = acc * scale;
    }
}

// One block per (row, head), blockDim.x == D: softmax over the scores, then the weighted sum of values.
__global__ void k_attn_out(const float* scores, const __half* vc, float* out, int H, int HKV, int D,
                           long long pos0, int window, int max_keys) {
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
    for (int t = 0; t < n; ++t) {
        const float pr = expf(srow[t] - mx);
        acc = fmaf(pr, __half2float(vc[((size_t)(j0 + t) * HKV + kvh) * D + d]), acc);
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
                       float* out_f32, __half* out_h, int M, int H, int D, cudaStream_t s) {
    k_head_norm_rope<<<M * H, D, 0, s>>>(x, w, eps, rope ? 1 : 0, base, (long long)pos0, out_f32, out_h, H, D);
}

void mg_store_half(const float* x, __half* dst, int64_t pos0, int M, int N, cudaStream_t s) {
    const long long n = (long long)M * N;
    k_store_half<<<grid_for(n, 256), 256, 0, s>>>(x, dst + (size_t)pos0 * N, n);
}

void mg_attention(const float* q, const __half* kc, const __half* vc, float* out, float* scores,
                  int M, int H, int HKV, int D, int64_t pos0, int window, float scale, cudaStream_t s) {
    const long long last = pos0 + M - 1;
    const int max_keys = (int)(window > 0 ? (last + 1 < window ? last + 1 : window) : last + 1);
    k_attn_scores<<<M * H, 256, 0, s>>>(q, kc, scores, H, HKV, D, (long long)pos0, window, max_keys, scale);
    k_attn_out<<<M * H, D, 0, s>>>(scores, vc, out, H, HKV, D, (long long)pos0, window, max_keys);
}

void mg_gate_bf16(const float* a, const float* g, __nv_bfloat16* out, int64_t n, cudaStream_t s) {
    k_gate_bf16<<<grid_for(n, 256), 256, 0, s>>>(a, g, out, (long long)n);
}

void mg_swiglu_bf16(const float* gate, const float* up, __nv_bfloat16* out, int64_t n, cudaStream_t s) {
    k_swiglu_bf16<<<grid_for(n, 256), 256, 0, s>>>(gate, up, out, (long long)n);
}

void mg_logit_finish(float* x, float scale, float softcap, int64_t n, cudaStream_t s) {
    k_logit_finish<<<grid_for(n, 256), 256, 0, s>>>(x, scale, softcap, (long long)n);
}

}  // namespace strata::muse_glimmer
