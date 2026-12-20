// mg_kernels.cu - see mg_kernels.cuh.
#include "mg_kernels.cuh"

#include "nc_kernels.cuh"
#include "mg_pdl.cuh"

#include <mma.h>

#include <cmath>
#include <cstdlib>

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

// One block of 32 values of a Q8_1 activation image (the layout nc_quant_bf16_to_act_img writes: int8 values, then a
// scale per block, then scale * sum per block). All 32 lanes of a warp call this together, each with its value
// already rounded to BF16, so a kernel that ends in it gives the image the separate quantizer would give.
//
// dsz == 0 selects the other layout, the Q8_1 blocks Strata's main kernels read (dense_i8_tc_mmvq): 36 bytes per
// block, an FP16 scale, an FP16 sum of the values, then the 32 int8 values. The values are quantized with the
// scale as stored, so value = q * scale holds to rounding.
__device__ __forceinline__ void emit_act_block(uint8_t* img_row, int K, size_t dsz, int blk, int lane, float v) {
    float amax = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (dsz == 0) {
        const __half dh = __float2half(fminf(amax / 127.0f, 65504.0f));
        const float d = __half2float(dh);
        const float id = d > 0.0f ? 1.0f / d : 0.0f;
        const int q = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, v * id)));
        float sum = v;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        uint8_t* b = img_row + (size_t)blk * 36;
        reinterpret_cast<int8_t*>(b)[4 + lane] = (int8_t)q;
        if (lane == 0) {
            reinterpret_cast<__half*>(b)[0] = dh;
            reinterpret_cast<__half*>(b)[1] = __float2half(fminf(65504.0f, fmaxf(-65504.0f, sum)));
        }
        return;
    }
    const bool live = amax >= 1e-30f;
    const float id = live ? (127.0f / amax) : 0.0f;
    const float r = fminf(127.0f, fmaxf(-127.0f, v * id));
    const int q = __float2int_rn(r);
    int sum_q = q;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum_q += __shfl_xor_sync(0xffffffffu, sum_q, o);
    reinterpret_cast<int8_t*>(img_row)[(blk << 5) + lane] = (int8_t)q;
    if (lane == 0) {
        const float d = live ? (amax / 127.0f) : 0.0f;
        reinterpret_cast<float*>(img_row + K)[blk] = d;
        reinterpret_cast<float*>(img_row + K + dsz)[blk] = d * (float)sum_q;
    }
}

__device__ __forceinline__ float bf16_round(float v, __nv_bfloat16& b) {
    b = __float2bfloat16(v);
    return __bfloat162float(b);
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

// x += rmsnorm(o) * w_post, then (w_next given) h = rmsnorm(x) * w_next as BF16 and / or an activation image:
// the end of one sub-block and the start of the next in one launch. N must be a multiple of 32 for the image.
__global__ void k_post_norm(const float* o, const float* w_post, float eps_post, float* x, const float* w_next,
                            float eps_next, __nv_bfloat16* out_bf16, uint8_t* act, int N, size_t cs, size_t dsz) {
    mg_pdl_wait();
    mg_pdl_trigger();
    __shared__ float sh[32];
    const size_t base = (size_t)blockIdx.x * N;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float v = o[base + i];
        ss = fmaf(v, v, ss);
    }
    const float rs = rsqrtf(block_sum(ss, sh) / (float)N + eps_post);
    float ss2 = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float xn = x[base + i] + o[base + i] * rs * w_post[i];
        x[base + i] = xn;
        ss2 = fmaf(xn, xn, ss2);
    }
    if (w_next == nullptr) return;
    const float rs2 = rsqrtf(block_sum(ss2, sh) / (float)N + eps_next);
    const int lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        __nv_bfloat16 b;
        const float h = bf16_round(x[base + i] * rs2 * w_next[i], b);
        if (out_bf16 != nullptr) out_bf16[base + i] = b;
        if (act != nullptr) emit_act_block(act + (size_t)blockIdx.x * cs, N, dsz, i >> 5, lane, h);
    }
}

// k_post_norm for N <= PER * TH: each thread keeps its elements in registers, all loads issued at once (the norm
// weights before the PDL wait).
template <int PER, int TH>
__global__ void __launch_bounds__(TH) k_post_norm_reg(const float* __restrict__ o, const float* __restrict__ w_post, float eps_post,
                                float* __restrict__ x, const float* __restrict__ w_next, float eps_next,
                                __nv_bfloat16* __restrict__ out_bf16, uint8_t* __restrict__ act, int N, size_t cs,
                                size_t dsz) {
    __shared__ float sh[32];
    const size_t base = (size_t)blockIdx.x * N;
    float wp[PER], wn[PER], ov[PER], xv[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int i = threadIdx.x + k * TH;
        wp[k] = i < N ? w_post[i] : 0.0f;
        wn[k] = i < N && w_next != nullptr ? w_next[i] : 0.0f;
    }
    mg_pdl_wait();
    mg_pdl_trigger();
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int i = threadIdx.x + k * TH;
        ov[k] = i < N ? o[base + i] : 0.0f;
        xv[k] = i < N ? x[base + i] : 0.0f;
    }
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < PER; ++k) ss = fmaf(ov[k], ov[k], ss);
    const float rs = rsqrtf(block_sum(ss, sh) / (float)N + eps_post);
    float ss2 = 0.0f;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int i = threadIdx.x + k * TH;
        xv[k] = xv[k] + ov[k] * rs * wp[k];
        if (i < N) x[base + i] = xv[k];
        ss2 = fmaf(xv[k], xv[k], ss2);
    }
    if (w_next == nullptr) return;
    const float rs2 = rsqrtf(block_sum(ss2, sh) / (float)N + eps_next);
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int i = threadIdx.x + k * TH;
        if (i >= N) continue;
        __nv_bfloat16 b;
        const float h = bf16_round(xv[k] * rs2 * wn[k], b);
        if (out_bf16 != nullptr) out_bf16[base + i] = b;
        if (act != nullptr) emit_act_block(act + (size_t)blockIdx.x * cs, N, dsz, i >> 5, lane, h);
    }
}

__global__ void k_rmsnorm(const float* x, const float* w, float eps, const float* add, float* out_f32,
                          __nv_bfloat16* out_bf16, uint8_t* act, int N, size_t cs, size_t dsz) {
    mg_pdl_wait();
    mg_pdl_trigger();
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
        __nv_bfloat16 b;
        const float yb = bf16_round(y, b);
        if (out_bf16 != nullptr) out_bf16[base + i] = b;
        if (out_f32 != nullptr) out_f32[base + i] = add != nullptr ? add[base + i] + y : y;
        if (act != nullptr) emit_act_block(act + (size_t)blockIdx.x * cs, N, dsz, i >> 5, threadIdx.x & 31, yb);
    }
}

// One block per (row, head); blockDim.x == D (a multiple of 32, at most 256).
__global__ void k_head_norm_rope(const float* x, int x_stride, const float* w, float eps, int rope, float base,
                                 long long pos0, float* out_f32, __half* out_h, int H, int D, int cap) {
    __shared__ float sh[32];
    __shared__ float val[256];
    const int m = blockIdx.x / H;
    const size_t off = (size_t)blockIdx.x * D;
    const int i = threadIdx.x;
    const float v = x[(size_t)m * x_stride + (size_t)(blockIdx.x % H) * D + i];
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
    if (out_h != nullptr) {
        const size_t slot = cap > 0 ? (size_t)((pos0 + m) % cap) : (size_t)m;  // cap 0: a plain [M][H][D] buffer
        out_h[slot * H * D + (size_t)(blockIdx.x % H) * D + i] = __float2half(y);
    }
}

// Row m of x (rows x_stride apart, N values each) goes to cache slot (pos0 + m) % cap.
// Query heads, key heads and values of one layer in one launch. Per row there are H + HKV blocks of D threads:
// the first H norm (and rotate) a query head into qh [M][H][D]; the others norm a key head into the key cache
// and copy the matching value head into the value cache (slot (pos0 + m) % cap).
// a: M rows a_stride apart, holding q at 0, k at k_off, v at v_off.
__global__ void k_qk_norm(const float* a, int a_stride, int k_off, int v_off, const float* wq, const float* wk,
                          float eps, int rope, float base, long long pos0, __half* qh, __half* kc, __half* vc,
                          int H, int HKV, int D, int cap, const int32_t* depth) {
    mg_pdl_wait();
    mg_pdl_trigger();
    __shared__ float sh[32];
    __shared__ float val[256];
    const int per = H + HKV;
    const int m = blockIdx.x / per, bi = blockIdx.x % per;
    // a tree batch: row m sits at position pos0 + depth[m], and keeps cache slot pos0 + m
    const long long rpos = pos0 + (depth != nullptr ? depth[m] : m);
    const bool is_q = bi < H;
    const int head = is_q ? bi : bi - H;
    const int i = threadIdx.x;
    const float* row = a + (size_t)m * a_stride;
    const float v = row[(is_q ? 0 : k_off) + (size_t)head * D + i];
    const float rs = rsqrtf(block_sum(v * v, sh) / (float)D + eps);
    val[i] = v * rs * (is_q ? wq[i] : wk[i]);
    __syncthreads();
    float y = val[i];
    if (rope) {
        const float theta = (float)rpos * powf(base, -2.0f * (float)(i >> 1) / (float)D);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        const float x0 = val[i & ~1], x1 = val[i | 1];
        y = (i & 1) ? fmaf(x0, sn, x1 * cs) : fmaf(-x1, sn, x0 * cs);
    }
    if (is_q) {
        qh[((size_t)m * H + head) * D + i] = __float2half(y);
    } else {
        const size_t slot = ((size_t)((pos0 + m) % cap) * HKV + head) * D + i;
        kc[slot] = __float2half(y);
        vc[slot] = __float2half(row[v_off + (size_t)head * D + i]);
    }
}

__global__ void k_store_half(const float* x, int x_stride, __half* dst, long long pos0, int N, int cap, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const long long m = i / N;
        const size_t c = (size_t)(i - m * N);
        dst[(size_t)((pos0 + m) % cap) * N + c] = __float2half(x[(size_t)m * x_stride + c]);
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

// ---- tensor-core attention ---------------------------------------------------------------------------------
// One warp takes one (row, key/value head, split): the 16 query heads that share the key/value head against a run
// of 16-key tiles, with a running softmax, so no score matrix is ever written out. Per tile:
//   scores  S[16 heads][16 keys] = Q[16 heads][D] . K[16 keys][D]^T      (ND = D / 16 tensor-core products)
//   softmax per head against the running maximum, the accumulated output rescaled when the maximum grows
//   output  O[16 heads][D]      += P[16 heads][16 keys] . V[16 keys][D]  (ND products)
// Tiles start at multiples of 16 positions and the ring capacities are multiples of 16, so a tile is always 16
// consecutive cache slots. Keys of a boundary tile outside the row's range are masked after the product; the
// caches hold only finite values (zeroed at allocation), so a masked key adds exactly nothing.
// A split's result is its unnormalised output, maximum and sum per head; k_attn_tc_merge joins the splits.
constexpr float kMgNegBig = -1.0e30f;  // stands in for minus infinity: exp(kMgNegBig - x) is exactly 0
constexpr int kMgSplitMax = 128;

// Splits a row's tiles are cut into when the batch is small (decode, verify): from the row's own tile count
// alone, so a row gives the same bits whatever batch it is in.
__host__ __device__ inline int mg_row_splits(long long n_tiles) {
    const long long s = n_tiles / 4;
    return s < 1 ? 1 : (s > kMgSplitMax ? kMgSplitMax : (int)s);
}

template <int ND>
__global__ void __launch_bounds__(128) k_attn_tc(const __half* __restrict__ q, const __half* __restrict__ kc,
                                                 const __half* __restrict__ vc, float* __restrict__ part,
                                                 int M, int H, int HKV, long long pos0, int window, int cap,
                                                 int splits, int adaptive, float scale,
                                                 const int32_t* __restrict__ depth, const __half* __restrict__ pk,
                                                 const __half* __restrict__ pv, long long tile_base) {
    mg_pdl_wait();
    using namespace nvcuda;
    constexpr int D = ND * 16;
    constexpr int PS = 16 * D + 32;
    __shared__ __align__(32) float s_s[4][256];
    __shared__ __align__(32) __half s_p[4][256];
    __shared__ __align__(32) float s_rows[256];
    __shared__ float s_alpha[4][16];
    s_rows[threadIdx.x] = (float)(threadIdx.x >> 4);
    s_rows[threadIdx.x + 128] = (float)((threadIdx.x + 128) >> 4);
    __syncthreads();

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long long item = (long long)blockIdx.x * 4 + warp;
    if (item >= (long long)M * HKV * splits) return;
    const int sp = (int)(item % splits);
    const int mg = (int)(item / splits);
    const int g = mg % HKV, m = mg / HKV;
    // A tree batch (depth given): row m is at position pos0 + depth[m] and reads the tiles from tile_base on out of
    // its own copy (pk, pv: [M][32 keys][HKV][D], k_tree_gather), where its ancestors sit in position order. So the
    // row does exactly the arithmetic it would do alone at that position.
    const long long p = pos0 + (depth != nullptr ? depth[m] : m);
    const long long j0 = window > 0 ? (p - window + 1 > 0 ? p - window + 1 : 0) : 0;
    const long long t0 = j0 >> 4, nt = (p >> 4) - t0 + 1;
    const int row_splits = adaptive ? mg_row_splits(nt) : 1;
    long long ta = 0, tb = 0;
    if (sp < row_splits) {
        ta = t0 + (long long)sp * nt / row_splits;
        tb = t0 + (long long)(sp + 1) * nt / row_splits;
    }

    // which head (row) each element of an accumulator fragment belongs to, read back from a matrix of row numbers
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> rowf;
    wmma::load_matrix_sync(rowf, s_rows, 16, wmma::mem_row_major);

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa[ND];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o[ND];
    const __half* qp = q + ((size_t)m * H + (size_t)g * 16) * D;
    #pragma unroll
    for (int d = 0; d < ND; ++d) {
        wmma::load_matrix_sync(qa[d], qp + d * 16, D);
        wmma::fill_fragment(o[d], 0.0f);
    }

    const int h = lane & 15, c0 = (lane >> 4) * 8;
    const size_t ldm = (size_t)HKV * D;
    float m_run = kMgNegBig, l_run = 0.0f;
    for (long long t = ta; t < tb; ++t) {
        const long long tile_pos = t << 4;
        const size_t off = ((size_t)(tile_pos % cap) * HKV + g) * D;
        const bool own = depth != nullptr && tile_pos >= tile_base;
        const size_t ooff = ((size_t)(m * 32 + (int)(tile_pos - tile_base)) * HKV + g) * D;
        const __half* kt = own ? pk + ooff : kc + off;
        const __half* vt = own ? pv + ooff : vc + off;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> sc;
        wmma::fill_fragment(sc, 0.0f);
        #pragma unroll
        for (int d = 0; d < ND; ++d) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
            wmma::load_matrix_sync(kb, kt + d * 16, ldm);
            wmma::mma_sync(sc, qa[d], kb, sc);
        }
        wmma::store_matrix_sync(s_s[warp], sc, 16, wmma::mem_row_major);
        __syncwarp();

        float sv[8];
        float tmax = kMgNegBig;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const long long pos = tile_pos + c0 + c;
            sv[c] = (pos >= j0 && pos <= p) ? s_s[warp][h * 16 + c0 + c] * scale : kMgNegBig;
            tmax = fmaxf(tmax, sv[c]);
        }
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 16));
        const float m_new = fmaxf(m_run, tmax);
        const float alpha = __expf(m_run - m_new);
        float sum = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const __half ph = __float2half(__expf(sv[c] - m_new));
            s_p[warp][h * 16 + c0 + c] = ph;
            sum += __half2float(ph);
        }
        sum += __shfl_xor_sync(0xffffffffu, sum, 16);
        l_run = l_run * alpha + sum;
        if (lane < 16) s_alpha[warp][h] = alpha;
        const bool grew = __any_sync(0xffffffffu, m_new > m_run) != 0;
        m_run = m_new;
        __syncwarp();

        if (grew) {
            float a8[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) a8[i] = s_alpha[warp][(int)rowf.x[i]];
            #pragma unroll
            for (int d = 0; d < ND; ++d) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) o[d].x[i] *= a8[i];
            }
        }
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
        wmma::load_matrix_sync(pa, s_p[warp], 16);
        #pragma unroll
        for (int d = 0; d < ND; ++d) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
            wmma::load_matrix_sync(vb, vt + d * 16, ldm);
            wmma::mma_sync(o[d], pa, vb, o[d]);
        }
    }

    float* out = part + (size_t)item * PS;
    #pragma unroll
    for (int d = 0; d < ND; ++d) wmma::store_matrix_sync(out + d * 16, o[d], D, wmma::mem_row_major);
    if (lane < 16) {
        out[16 * D + h] = m_run;
        out[16 * D + 16 + h] = l_run;
    }
}

// ---- prompt attention -----------------------------------------------------------------------------------------
// A prompt chunk's attention, FlashAttention-2 style: one block takes kApWarps consecutive positions of one key/value
// head, one warp a position's 16 query heads (the m16 rows of the products). Each tile of kApKeys keys and values is
// staged once in shared memory with cp.async (two stages, 16-byte pieces xor-swizzled by key so the ldmatrix reads of
// 8 keys hit 8 different bank groups) and read by every warp of the block. Scores stay in registers: their m16n8
// accumulators become the probabilities' A fragments. The softmax is online, base 2, in FP32; probabilities are
// rounded to FP16 for the value product and summed as rounded. Writes k_attn_tc's split format with one split.
namespace {
constexpr int kApWarps = 8;
constexpr int kApKeys = 64;
constexpr int kApTile = kApKeys * 128 * 2;  // bytes of one key or value tile (head size 128)
constexpr size_t kApSmem = 4 * (size_t)kApTile;  // two stages of keys and values

__device__ __forceinline__ void ap_cp16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ uint32_t ap_off(int r, int c) { return (uint32_t)(r * 256 + ((c ^ (r & 7)) << 4)); }
__device__ __forceinline__ void ap_ldsm4(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ap_ldsm4t(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ap_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t ap_h2(float a, float b, float& sum) {
    const __half2 h = __floats2half2_rn(a, b);
    const float2 f = __half22float2(h);
    sum += f.x + f.y;
    return *reinterpret_cast<const uint32_t*>(&h);
}
}  // namespace

__global__ void __launch_bounds__(32 * kApWarps, 1) k_attn_prompt(const __half* __restrict__ q, const __half* __restrict__ kc,
                                                                 const __half* __restrict__ vc, float* __restrict__ part,
                                                                 int M, int H, int HKV, long long pos0, int window,
                                                                 int cap, float scale_log2) {
    constexpr int D = 128, PS = 16 * D + 32;
    extern __shared__ __align__(128) unsigned char ap_sm[];
    mg_pdl_wait();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gr = lane >> 2, tq = lane & 3;
    const int nblk = (M + kApWarps - 1) / kApWarps;
    const int m0 = (nblk - 1 - (int)blockIdx.x) * kApWarps;  // the last positions (the most keys) first
    const int g = blockIdx.y;
    const int mlast = min(M, m0 + kApWarps) - 1;
    const int m = m0 + warp;
    const bool active = m < M;
    const long long p = pos0 + (active ? m : mlast);
    const long long j0 = window > 0 ? (p - window + 1 > 0 ? p - window + 1 : 0) : 0;
    const long long plo = pos0 + m0, phi = pos0 + mlast;
    const long long jlo = window > 0 ? (plo - window + 1 > 0 ? plo - window + 1 : 0) : 0;
    const long long ta = jlo / kApKeys, tb = phi / kApKeys + 1;
    const uint32_t sm0 = (uint32_t)__cvta_generic_to_shared(ap_sm);

    const auto load = [&](long long t, int st) {
        const uint32_t kb = sm0 + (uint32_t)(st * 2 * kApTile), vb = kb + kApTile;
        #pragma unroll
        for (int i = 0; i < kApKeys * 16 / (32 * kApWarps); ++i) {
            const int idx = threadIdx.x + i * 32 * kApWarps, r = idx >> 4, c = idx & 15;
            const size_t src = ((size_t)((t * kApKeys + r) % cap) * HKV + g) * D + c * 8;
            ap_cp16(kb + ap_off(r, c), kc + src);
            ap_cp16(vb + ap_off(r, c), vc + src);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    load(ta, 0);

    uint32_t qa[8][4];
    {
        const __half* qp = q + ((size_t)(active ? m : mlast) * H + (size_t)g * 16) * D;
        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int c = kk * 16 + 2 * tq;
            qa[kk][0] = *reinterpret_cast<const uint32_t*>(qp + (size_t)gr * D + c);
            qa[kk][1] = *reinterpret_cast<const uint32_t*>(qp + (size_t)(gr + 8) * D + c);
            qa[kk][2] = *reinterpret_cast<const uint32_t*>(qp + (size_t)gr * D + c + 8);
            qa[kk][3] = *reinterpret_cast<const uint32_t*>(qp + (size_t)(gr + 8) * D + c + 8);
        }
    }
    float o[16][4];
    #pragma unroll
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    float mr0 = kMgNegBig, mr1 = kMgNegBig, l0 = 0.0f, l1 = 0.0f;

    for (long long t = ta; t < tb; ++t) {
        const int st = (int)((t - ta) & 1);
        if (t + 1 < tb) {
            load(t + 1, st ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        const long long k0 = t * kApKeys;
        if (active && k0 + kApKeys - 1 >= j0 && k0 <= p) {
            const uint32_t kb = sm0 + (uint32_t)(st * 2 * kApTile), vb = kb + kApTile;
            float s[8][4];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
                #pragma unroll
                for (int kp = 0; kp < 4; ++kp) {
                    uint32_t b[4];
                    ap_ldsm4(b, kb + ap_off(j * 8 + (lane & 7), kp * 4 + (lane >> 3)));
                    ap_mma(s[j], qa[2 * kp], b[0], b[1]);
                    ap_mma(s[j], qa[2 * kp + 1], b[2], b[3]);
                }
            }
            float tx0 = kMgNegBig, tx1 = kMgNegBig;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const long long pos = k0 + j * 8 + 2 * tq + e;
                    const bool ok = pos >= j0 && pos <= p;
                    s[j][e] = ok ? s[j][e] * scale_log2 : kMgNegBig;
                    s[j][2 + e] = ok ? s[j][2 + e] * scale_log2 : kMgNegBig;
                    tx0 = fmaxf(tx0, s[j][e]);
                    tx1 = fmaxf(tx1, s[j][2 + e]);
                }
            }
            tx0 = fmaxf(tx0, __shfl_xor_sync(0xffffffffu, tx0, 1));
            tx0 = fmaxf(tx0, __shfl_xor_sync(0xffffffffu, tx0, 2));
            tx1 = fmaxf(tx1, __shfl_xor_sync(0xffffffffu, tx1, 1));
            tx1 = fmaxf(tx1, __shfl_xor_sync(0xffffffffu, tx1, 2));
            const float mn0 = fmaxf(mr0, tx0), mn1 = fmaxf(mr1, tx1);
            const float al0 = exp2f(mr0 - mn0), al1 = exp2f(mr1 - mn1);
            mr0 = mn0;
            mr1 = mn1;
            float sum0 = 0.0f, sum1 = 0.0f;
            uint32_t pa[4][4];
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                pa[kk][0] = ap_h2(exp2f(s[2 * kk][0] - mn0), exp2f(s[2 * kk][1] - mn0), sum0);
                pa[kk][1] = ap_h2(exp2f(s[2 * kk][2] - mn1), exp2f(s[2 * kk][3] - mn1), sum1);
                pa[kk][2] = ap_h2(exp2f(s[2 * kk + 1][0] - mn0), exp2f(s[2 * kk + 1][1] - mn0), sum0);
                pa[kk][3] = ap_h2(exp2f(s[2 * kk + 1][2] - mn1), exp2f(s[2 * kk + 1][3] - mn1), sum1);
            }
            l0 = l0 * al0 + sum0;
            l1 = l1 * al1 + sum1;
            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                o[n][0] *= al0;
                o[n][1] *= al0;
                o[n][2] *= al1;
                o[n][3] *= al1;
            }
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                #pragma unroll
                for (int n = 0; n < 16; n += 2) {
                    uint32_t b[4];
                    ap_ldsm4t(b, vb + ap_off(kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, n + (lane >> 4)));
                    ap_mma(o[n], pa[kk], b[0], b[1]);
                    ap_mma(o[n + 1], pa[kk], b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }
    if (!active) return;
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    float* out = part + ((size_t)m * HKV + g) * PS;
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        *reinterpret_cast<float2*>(out + (size_t)gr * D + n * 8 + 2 * tq) = make_float2(o[n][0], o[n][1]);
        *reinterpret_cast<float2*>(out + (size_t)(gr + 8) * D + n * 8 + 2 * tq) = make_float2(o[n][2], o[n][3]);
    }
    if (tq == 0) {
        constexpr float kLn2 = 0.69314718055994531f;
        out[16 * D + gr] = mr0 * kLn2;
        out[16 * D + gr + 8] = mr1 * kLn2;
        out[16 * D + 16 + gr] = l0;
        out[16 * D + 16 + gr + 8] = l1;
    }
}

// One block of 1024 threads per row: the index of the largest value, the lowest index among equals.
__global__ void __launch_bounds__(1024) k_argmax_rows(const float* __restrict__ x, int N, int32_t* __restrict__ out) {
    mg_pdl_wait();
    mg_pdl_trigger();
    __shared__ float sv[32];
    __shared__ int si[32];
    const float* row = x + (size_t)blockIdx.x * N;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float v = row[i];
        if (v > bv) { bv = v; bi = i; }  // ascending i: the first of equals stays
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        bv = sv[lane];
        bi = si[lane];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) out[blockIdx.x] = bi;
    }
}

// Tree batches: row m's own two key tiles, positions tile_base .. tile_base + 31 as that row sees them: the cached
// context below pos0, then m's ancestors in depth order (the root at pos0, m itself last), zeros after.
// One block per (row, key); KD = HKV * D values per key. anc[m * 16 + d]: the row at depth d on m's path.
__global__ void k_tree_gather(const __half* __restrict__ kc, const __half* __restrict__ vc, __half* __restrict__ pk,
                              __half* __restrict__ pv, const int32_t* __restrict__ depth,
                              const int32_t* __restrict__ anc, long long pos0, long long tile_base, int cap, int KD) {
    mg_pdl_wait();
    mg_pdl_trigger();
    const int m = blockIdx.x >> 5, j = blockIdx.x & 31;
    const long long q = tile_base + j;
    long long src = -1;
    if (q < pos0) src = q % cap;
    else if (q - pos0 <= depth[m]) src = (pos0 + anc[m * 16 + (int)(q - pos0)]) % cap;
    const size_t dst = ((size_t)m * 32 + j) * KD;
    for (int i = threadIdx.x; i < KD; i += blockDim.x) {
        pk[dst + i] = src >= 0 ? kc[(size_t)src * KD + i] : __float2half(0.0f);
        pv[dst + i] = src >= 0 ? vc[(size_t)src * KD + i] : __float2half(0.0f);
    }
}

// After a tree batch: the rows kept, path[1..k] (row indices, the one at depth i in path[i]), move from their
// slots pos0 + path[i] to pos0 + i in every layer's caches. One block per layer; a thread carries its own values
// through the moves in depth order, so a slot is read before a later move overwrites it.
__global__ void k_tree_commit(const MgKvRef* __restrict__ tab, const int32_t* __restrict__ path, long long pos0, int k,
                              int KD) {
    const MgKvRef r = tab[blockIdx.x];
    for (int i = 1; i <= k; ++i) {
        const int src = path[i];
        if (src == i) continue;
        const size_t so = (size_t)((pos0 + src) % r.cap) * KD, d0 = (size_t)((pos0 + i) % r.cap) * KD;
        for (int t = threadIdx.x; t < KD; t += blockDim.x) {
            r.kc[d0 + t] = r.kc[so + t];
            r.vc[d0 + t] = r.vc[so + t];
        }
    }
}

// One block per (row, query head), D threads: join the splits and normalise; then, when a gate is given, multiply
// by sigmoid(gate) and write the result as BF16 and / or as an activation image for the output matrix.
__global__ void k_attn_tc_merge(const float* __restrict__ part, float* __restrict__ out, int H, int HKV, int D,
                                int splits, const float* __restrict__ gate, int gate_stride,
                                __nv_bfloat16* __restrict__ out_bf16, uint8_t* __restrict__ act, size_t cs, size_t dsz) {
    mg_pdl_wait();
    mg_pdl_trigger();
    const int PS = 16 * D + 32;
    const int m = blockIdx.x / H, hq = blockIdx.x % H;
    const int g = hq >> 4, h = hq & 15;
    const float* base = part + ((size_t)m * HKV + g) * (size_t)splits * PS;
    float mx = kMgNegBig;
    for (int sidx = 0; sidx < splits; ++sidx) mx = fmaxf(mx, base[(size_t)sidx * PS + 16 * D + h]);
    float l = 0.0f, acc = 0.0f;
    const int d = threadIdx.x;
    for (int sidx = 0; sidx < splits; ++sidx) {
        const float* ps = base + (size_t)sidx * PS;
        const float w = __expf(ps[16 * D + h] - mx);
        l = fmaf(ps[16 * D + 16 + h], w, l);
        acc = fmaf(ps[h * D + d], w, acc);
    }
    const float r = acc / l;
    if (out != nullptr) out[(size_t)blockIdx.x * D + d] = r;
    if (gate != nullptr) {
        const float gv = gate[(size_t)m * gate_stride + (size_t)hq * D + d];
        __nv_bfloat16 b;
        const float gb = bf16_round(r / (1.0f + expf(-gv)), b);
        if (out_bf16 != nullptr) out_bf16[(size_t)blockIdx.x * D + d] = b;
        if (act != nullptr) emit_act_block(act + (size_t)m * cs, H * D, dsz, (hq * D + d) >> 5, d & 31, gb);
    }
}

// a, out: [M][N] dense; g: rows g_stride apart.
__global__ void k_gate_bf16(const float* a, const float* g, int g_stride, __nv_bfloat16* out, int N, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const long long m = i / N;
        out[i] = __float2bfloat16(a[i] / (1.0f + expf(-g[(size_t)m * g_stride + (size_t)(i - m * N)])));
    }
}

// gate, up: rows in_stride apart; out [M][N] dense. With an image, N must be a multiple of the block size (256).
__global__ void k_swiglu_bf16(const float* gate, const float* up, int in_stride, __nv_bfloat16* out, uint8_t* act,
                              int N, long long n, size_t cs, size_t dsz) {
    mg_pdl_wait();
    mg_pdl_trigger();
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const long long m = i / N;
        const int c = (int)(i - m * N);
        const size_t o = (size_t)m * in_stride + (size_t)c;
        const float g = gate[o];
        __nv_bfloat16 b;
        const float v = bf16_round(g / (1.0f + expf(-g)) * up[o], b);
        if (out != nullptr) out[i] = b;
        if (act != nullptr) emit_act_block(act + (size_t)m * cs, N, dsz, c >> 5, threadIdx.x & 31, v);
    }
}

__global__ void k_logit_finish(float* x, float scale, float softcap, long long n) {
    mg_pdl_wait();
    mg_pdl_trigger();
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

namespace {
bool g_act_q81 = false;
size_t act_cs(int K) { return g_act_q81 ? (size_t)(K / 32) * 36 : strata::nemochonk::nc_act_img_col_bytes(K); }
size_t act_dsz(int K) { return g_act_q81 ? 0 : strata::nemochonk::nc_act_img_dsz(K); }
}  // namespace

// Threads per row of the norm kernels. A thread walks its share of the row one value at a time, so with few rows
// (decode, a drafter's check) the kernel's time is that walk: 1024 threads make it a quarter as long. With many
// rows the device is full either way and smaller blocks pack better.
inline int norm_threads(int M) { return M <= 64 ? 1024 : 256; }

void mg_set_act_q81(bool on) { g_act_q81 = on; }
size_t mg_act_col_bytes(int K) { return act_cs(K); }

void mg_rmsnorm(const float* x, const float* w, float eps, const float* add, float* out_f32, __nv_bfloat16* out_bf16,
                int M, int N, cudaStream_t s, uint8_t* act) {
    mg_launch(k_rmsnorm, dim3(M), dim3(norm_threads(M)), 0, s, x, w, eps, add, out_f32, out_bf16, act, N, act_cs(N), act_dsz(N));
}

void mg_post_norm(const float* o, const float* w_post, float eps_post, float* x, const float* w_next, float eps_next,
                  __nv_bfloat16* out_bf16, uint8_t* act, int M, int N, cudaStream_t s) {
    const int th = norm_threads(M);
    if (th == 1024 && N <= 16 * 512)  // single rows and small batches
        mg_launch(k_post_norm_reg<16, 512>, dim3(M), dim3(512), 0, s, o, w_post, eps_post, x, w_next, eps_next, out_bf16, act, N,
                  act_cs(N), act_dsz(N));
    else
        mg_launch(k_post_norm, dim3(M), dim3(th), 0, s, o, w_post, eps_post, x, w_next, eps_next, out_bf16, act, N,
                  act_cs(N), act_dsz(N));
}

void mg_qk_norm(const float* a, int a_stride, int k_off, int v_off, const float* wq, const float* wk, float eps,
                bool rope, float base, int64_t pos0, __half* qh, __half* kc, __half* vc, int cap, int M, int H, int HKV,
                int D, cudaStream_t s, const int32_t* depth) {
    mg_launch(k_qk_norm, dim3(M * (H + HKV)), dim3(D), 0, s, a, a_stride, k_off, v_off, wq, wk, eps, rope ? 1 : 0, base, (long long)pos0,
                                          qh, kc, vc, H, HKV, D, cap, depth);
}

void mg_head_norm_rope(const float* x, int x_stride, const float* w, float eps, bool rope, float base, int64_t pos0,
                       float* out_f32, __half* out_h, int cap, int M, int H, int D, cudaStream_t s) {
    k_head_norm_rope<<<M * H, D, 0, s>>>(x, x_stride, w, eps, rope ? 1 : 0, base, (long long)pos0, out_f32, out_h, H, D, cap);
}

void mg_store_half(const float* x, int x_stride, __half* dst, int64_t pos0, int cap, int M, int N, cudaStream_t s) {
    const long long n = (long long)M * N;
    k_store_half<<<grid_for(n, 256), 256, 0, s>>>(x, x_stride, dst, (long long)pos0, N, cap, n);
}

void mg_attention(const float* q, const __half* kc, const __half* vc, int cap, float* out, float* scores,
                  int M, int H, int HKV, int D, int64_t pos0, int window, float scale, cudaStream_t s) {
    const long long last = pos0 + M - 1;
    const int max_keys = (int)(window > 0 ? (last + 1 < window ? last + 1 : window) : last + 1);
    k_attn_scores<<<M * H, 256, 0, s>>>(q, kc, scores, H, HKV, D, (long long)pos0, window, max_keys, scale, cap);
    k_attn_out<<<M * H, D, 0, s>>>(scores, vc, out, H, HKV, D, (long long)pos0, window, max_keys, cap);
}

bool mg_attention_tc_ok(int H, int HKV, int D) { return H == HKV * 16 && (D == 128 || D == 32); }

size_t mg_attention_tc_scratch(int M, int HKV, int D) {
    const size_t items = (size_t)M * HKV * (M <= kMgAdaptiveRows ? kMgSplitMax : 1);
    return items * (size_t)(16 * D + 32);
}

void mg_attention_tc(const __half* q, const __half* kc, const __half* vc, int cap, float* out, float* part,
                     int M, int H, int HKV, int D, int64_t pos0, int window, float scale, cudaStream_t s,
                     const float* gate, int gate_stride, __nv_bfloat16* out_bf16, uint8_t* act, const MgTreeDev* tree) {
    const int adaptive = M <= kMgAdaptiveRows ? 1 : 0;
    const int32_t* depth = nullptr;
    const __half *pk = nullptr, *pv = nullptr;
    const long long tile_base = ((long long)pos0 >> 4) << 4;
    if (tree != nullptr) {
        const int KD = HKV * D;
        depth = tree->depth;
        pk = tree->pk;
        pv = tree->pv;
        mg_launch(k_tree_gather, dim3(M * 32), dim3(KD < 256 ? KD : 256), 0, s, kc, vc, tree->pk, tree->pv, tree->depth, tree->anc,
                                                              (long long)pos0, tile_base, cap, KD);
    }
    int splits = 1;
    if (adaptive) {
        // the last row has the most tiles; every row cuts its own tiles by its own count and leaves the rest empty
        const long long p = pos0 + M - 1;
        const long long j0 = window > 0 ? (p - window + 1 > 0 ? p - window + 1 : 0) : 0;
        splits = mg_row_splits((p >> 4) - (j0 >> 4) + 1);
    }
    const char* ap_env = std::getenv("STRATA_MG_ATTN_PROMPT");
    static const bool ap_on = !(ap_env != nullptr && ap_env[0] == '0');
    if (ap_on && !adaptive && tree == nullptr && D == 128 && H == HKV * 16) {
        static bool ap_attr = false;
        if (!ap_attr) {
            cudaFuncSetAttribute(k_attn_prompt, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kApSmem);
            ap_attr = true;
        }
        constexpr float kLog2e = 1.4426950408889634f;
        mg_launch(k_attn_prompt, dim3((unsigned)((M + kApWarps - 1) / kApWarps), (unsigned)HKV), dim3(32 * kApWarps), kApSmem, s,
                  q, kc, vc, part, M, H, HKV, (long long)pos0, window, cap, scale * kLog2e);
    } else {
    const long long items = (long long)M * HKV * splits;
    const unsigned blocks = (unsigned)((items + 3) / 4);
    if (D == 128) mg_launch(k_attn_tc<8>, dim3(blocks), dim3(128), 0, s, q, kc, vc, part, M, H, HKV, (long long)pos0, window, cap, splits, adaptive, scale, depth, pk, pv, tile_base);
    else mg_launch(k_attn_tc<2>, dim3(blocks), dim3(128), 0, s, q, kc, vc, part, M, H, HKV, (long long)pos0, window, cap, splits, adaptive, scale, depth, pk, pv, tile_base);
    }
    mg_launch(k_attn_tc_merge, dim3(M * H), dim3(D), 0, s, part, out, H, HKV, D, splits, gate, gate_stride, out_bf16, act,
                                        act_cs(H * D), act_dsz(H * D));
}

void mg_gate_bf16(const float* a, const float* g, int g_stride, __nv_bfloat16* out, int M, int N, cudaStream_t s) {
    const long long n = (long long)M * N;
    k_gate_bf16<<<grid_for(n, 256), 256, 0, s>>>(a, g, g_stride, out, N, n);
}

void mg_swiglu_bf16(const float* gate, const float* up, int in_stride, __nv_bfloat16* out, int M, int N, cudaStream_t s,
                    uint8_t* act) {
    const long long n = (long long)M * N;
    mg_launch(k_swiglu_bf16, dim3(grid_for(n, 256)), dim3(256), 0, s, gate, up, in_stride, out, act, N, n,
                                                   act_cs(N), act_dsz(N));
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
    mg_launch(k_logit_finish, dim3(grid_for(n, 256)), dim3(256), 0, s, x, scale, softcap, (long long)n);
}

void mg_argmax_rows(const float* x, int M, int N, int32_t* out, cudaStream_t s) {
    mg_launch(k_argmax_rows, dim3(M), dim3(1024), 0, s, x, N, out);
}

void mg_tree_commit(const MgKvRef* tab, int n_layers, const int32_t* path, int64_t pos0, int k, int KD, cudaStream_t s) {
    if (k < 1) return;
    k_tree_commit<<<n_layers, KD < 256 ? KD : 256, 0, s>>>(tab, path, (long long)pos0, k, KD);
}

}  // namespace strata::muse_glimmer
