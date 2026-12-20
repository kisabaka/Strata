// mg_nvfp4.cu - NVFP4 (GGUF type 40) matrix kernels for the Muse-Glimmer engine.
//
// A GGUF NVFP4 block holds 64 weights in 36 bytes: d[4], one UE4M3 scale per 16 weights, then four 8-byte groups;
// in group s byte j holds weight 16 s + j (low nibble) and 16 s + j + 8 (high nibble) as E2M1. A weight is
// E2M1 x UE4M3; the matrix's own scale (the GGUF `.scale` tensor) multiplies the output and is applied per row
// here (row_scale[n]), so matrices joined into one keep their own scales.
#include "mg_nvfp4.cuh"

#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>

namespace strata::muse_glimmer {
namespace {

constexpr int kBlk = 36;         // bytes per 64 weights
constexpr int kMaxSplits = 16;

// UE4M3 -> float as ggml reads it: bit 7 ignored, 0x7F (NaN) and 0 read as 0.
__device__ __forceinline__ float ue4m3(uint32_t x) {
    x &= 0xFFu;
    if (x == 0u || x == 0x7Fu) return 0.0f;
    const int e = (int)((x >> 3) & 0xFu), m = (int)(x & 7u);
    return e == 0 ? (float)m * 0.001953125f : __int_as_float(((e - 7 + 127) << 23) | (m << 20));
}

// E2M1 code (4 bits) -> BF16 bits, exact.
__device__ __forceinline__ uint32_t e2m1_bf16(uint32_t c) {
    const uint32_t mag = c & 7u, e = mag >> 1, m = mag & 1u;
    const uint32_t bits = e != 0u ? (((e - 1u + 127u) << 7) | (m << 6)) : (m != 0u ? (126u << 7) : 0u);
    return bits | ((c & 8u) << 12);
}

// Two codes (the low nibbles, or the high nibbles, of two bytes) times a scale: a BF16 pair, exact (a code has one
// mantissa bit and a scale three, so the product fits BF16's seven).
__device__ __forceinline__ uint32_t pair_bf16(uint32_t c0, uint32_t c1, __nv_bfloat162 sc) {
    const uint32_t raw = e2m1_bf16(c0) | (e2m1_bf16(c1) << 16);
    __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&raw);
    v = __hmul2(v, sc);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Two E2M1 codes -> a BF16 pair, by table: x holds code 0 in bits 0..3 and code 1 in bits 8..11. The low and the
// high byte of a code's BF16 value each come from one byte_perm over an 8-entry table (entry 0 is 0, which the
// unused selector nibbles pick); the sign goes in separately.
__device__ __forceinline__ uint32_t e2m1x2_bf16(uint32_t x) {
    const uint32_t sel = x & 0x0707u;
    const uint32_t lo = __byte_perm(0xC0800000u, 0xC0804000u, sel);       // low bytes:  00 00 80 C0 00 40 80 C0
    const uint32_t hi = __byte_perm(0x3F3F3F00u, 0x40404040u, sel << 4);  // high bytes: 00 3F 3F 3F 40 40 40 40
    return lo | hi | ((x & 0x8u) << 12) | ((x & 0x800u) << 20);
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const uint32_t sa = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

constexpr int kRowsCta = 64;                 // 4 warps x 16 rows
constexpr int kStageK = 256;                 // weights per row per stage: 4 blocks, 144 bytes
constexpr int kStageBytes = 4 * kBlk;        // 144
constexpr int kActStride = kStageK + 8;      // BF16 per token row in shared memory (528 bytes: no bank conflicts)

// y[m][n] = row_scale[n] * sum_k W[n][k] a[m][k] for m < M <= 8 * NT. A CTA: 64 rows (a warp each 16) over its
// split's stages of 256 weights; the 64 rows' weights and the M rows' activations of a stage are copied into
// shared memory once (cp.async, two buffers) and read by all four warps. With one split the CTA writes y; with
// more, each split writes its partial sums and k_nvfp4_join adds them in split order. The splits depend on N and K
// only, so a row's result is the same whatever M is.
template <int NT>
__global__ void __launch_bounds__(128) k_nvfp4_rows(const uint8_t* __restrict__ W, const float* __restrict__ row_scale,
                                                    const __nv_bfloat16* __restrict__ a, float* __restrict__ y,
                                                    float* __restrict__ part, int M, int N, int K, int S) {
    __shared__ __align__(16) uint8_t wbuf[2][kRowsCta * kStageBytes];
    __shared__ __align__(16) __nv_bfloat16 abuf[2][8 * NT][kActStride];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t4 = lane & 3;
    const int row0 = blockIdx.x * kRowsCta;
    const int n_st = K / kStageK;
    const int sp = blockIdx.y;
    const int st_lo = (int)((long long)n_st * sp / S), st_hi = (int)((long long)n_st * (sp + 1) / S);
    const size_t row_bytes = (size_t)(K / 64) * kBlk;

    // token rows >= M stay zero in both buffers
    for (int i = tid; i < 2 * 8 * NT * kActStride / 2; i += 128) {
        const int b = i / (8 * NT * kActStride / 2), r = (i / (kActStride / 2)) % (8 * NT), c = i % (kActStride / 2);
        if (r >= M) reinterpret_cast<uint32_t*>(abuf[b][r])[c] = 0u;
    }
    auto issue = [&](int st, int buf) {
        for (int i = tid; i < kRowsCta * (kStageBytes / 16); i += 128) {
            const int r = i / (kStageBytes / 16), c = i - r * (kStageBytes / 16);
            cp_async16(wbuf[buf] + r * kStageBytes + 16 * c, W + (size_t)(row0 + r) * row_bytes + (size_t)st * kStageBytes + 16 * c);
        }
        for (int i = tid; i < M * (kStageK * 2 / 16); i += 128) {
            const int t = i / (kStageK * 2 / 16), c = i - t * (kStageK * 2 / 16);
            cp_async16(reinterpret_cast<uint8_t*>(abuf[buf][t]) + 16 * c,
                       reinterpret_cast<const uint8_t*>(a + (size_t)t * K + (size_t)st * kStageK) + 16 * c);
        }
        cp_async_commit();
    };

    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    if (st_lo < st_hi) issue(st_lo, 0);
    for (int st = st_lo; st < st_hi; ++st) {
        const int buf = (st - st_lo) & 1;
        if (st + 1 < st_hi) {
            issue(st + 1, buf ^ 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        const uint8_t* wl = wbuf[buf] + (16 * warp + g) * kStageBytes;  // row g of this warp
        const uint8_t* wh = wl + 8 * kStageBytes;                        // row g + 8
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const uint32_t dlo = *reinterpret_cast<const uint32_t*>(wl + bi * kBlk);
            const uint32_t dhi = *reinterpret_cast<const uint32_t*>(wh + bi * kBlk);
#pragma unroll
            for (int s4 = 0; s4 < 4; ++s4) {
                const float slo = ue4m3(dlo >> (8 * s4)), shi = ue4m3(dhi >> (8 * s4));
                const __nv_bfloat162 sl = __floats2bfloat162_rn(slo, slo), sh = __floats2bfloat162_rn(shi, shi);
                const uint32_t ql = *reinterpret_cast<const uint16_t*>(wl + bi * kBlk + 4 + 8 * s4 + 2 * t4);
                const uint32_t qh = *reinterpret_cast<const uint16_t*>(wh + bi * kBlk + 4 + 8 * s4 + 2 * t4);
                uint32_t af[4], v;
                __nv_bfloat162* vp = reinterpret_cast<__nv_bfloat162*>(&v);
                v = e2m1x2_bf16(ql);      *vp = __hmul2(*vp, sl); af[0] = v;
                v = e2m1x2_bf16(qh);      *vp = __hmul2(*vp, sh); af[1] = v;
                v = e2m1x2_bf16(ql >> 4); *vp = __hmul2(*vp, sl); af[2] = v;
                v = e2m1x2_bf16(qh >> 4); *vp = __hmul2(*vp, sh); af[3] = v;
                const int kk = 64 * bi + 16 * s4 + 2 * t4;
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&abuf[buf][8 * j + g][kk]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&abuf[buf][8 * j + g][kk + 8]);
                    mma_bf16(acc[j], af, b0, b1);
                }
            }
        }
        __syncthreads();
    }
    // C fragment: acc[j][0..1] row g, tokens 8 j + 2 t4 (+1); acc[j][2..3] row g + 8
    const int r = row0 + 16 * warp + g;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int t = 8 * j + 2 * t4 + (e & 1), n = r + (e >> 1) * 8;
            if (t >= M) continue;
            if (S == 1) y[(size_t)t * N + n] = acc[j][e] * row_scale[n];
            else part[((size_t)sp * 16 + t) * N + n] = acc[j][e];
        }
    }
}

// y[t][n] = row_scale[n] * (part[0][t][n] + part[1][t][n] + ...), in split order.
__global__ void k_nvfp4_join(const float* __restrict__ part, const float* __restrict__ row_scale, float* __restrict__ y,
                             int M, int N, int S) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)M * N) return;
    const int t = (int)(i / N), n = (int)(i % N);
    float v = 0.0f;
    for (int s = 0; s < S; ++s) v += part[((size_t)s * 16 + t) * N + n];
    y[i] = v * row_scale[n];
}

// Splits of K for an N x K matrix: enough CTAs to fill the card about four times over, at least two stages each.
int nvfp4_splits(int N, int K) {
    static int sms = 0;
    if (sms == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        if (sms <= 0) sms = 1;
    }
    const int ctas = N / kRowsCta, n_st = K / kStageK;
    int S = (4 * 3 * sms + ctas - 1) / ctas;
    S = std::max(1, std::min({S, n_st / 2, kMaxSplits}));
    return S;
}

// NVFP4 rows -> BF16 [N][K], without the matrix scale (applied to the product). One thread per 16-weight group.
__global__ void k_nvfp4_to_bf16(const uint8_t* __restrict__ W, __nv_bfloat16* __restrict__ out, long long groups) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= groups) return;
    const long long blk = i >> 2;
    const int s = (int)(i & 3);
    const uint8_t* b = W + blk * kBlk;
    const float sc = ue4m3(b[s]);
    const __nv_bfloat162 sc2 = __floats2bfloat162_rn(sc, sc);
    uint32_t q[2];
    q[0] = *reinterpret_cast<const uint32_t*>(b + 4 + 8 * s);
    q[1] = *reinterpret_cast<const uint32_t*>(b + 8 + 8 * s);
    uint32_t lo[4], hi[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t c0 = (q[p >> 1] >> (16 * (p & 1))) & 0xFFu, c1 = (q[p >> 1] >> (16 * (p & 1) + 8)) & 0xFFu;
        lo[p] = pair_bf16(c0 & 15u, c1 & 15u, sc2);
        hi[p] = pair_bf16(c0 >> 4, c1 >> 4, sc2);
    }
    uint4* o = reinterpret_cast<uint4*>(out + blk * 64 + 16 * s);
    o[0] = make_uint4(lo[0], lo[1], lo[2], lo[3]);
    o[1] = make_uint4(hi[0], hi[1], hi[2], hi[3]);
}

__global__ void k_scale_cols(float* __restrict__ c, const float* __restrict__ row_scale, long long total, int N) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) c[i] *= row_scale[i % N];
}

// One warp per Q8_0 block (32 weights): dequantize with the matrix scale, then d = amax / 127 (FP16), round.
__global__ void k_nvfp4_to_q8_0(const uint8_t* __restrict__ W, const float* __restrict__ row_scale,
                                uint8_t* __restrict__ out, long long n_q8, int K) {
    const long long qb = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (qb >= n_q8) return;
    const int lane = threadIdx.x & 31;
    const int per_row = K / 32;
    const long long row = qb / per_row;
    const long long e = (qb % per_row) * 32 + lane;           // element in the row
    const uint8_t* b = W + (row * (K / 64) + e / 64) * kBlk;
    const int k = (int)(e % 64), s = k >> 4, j = k & 15;
    const uint32_t byte = b[4 + 8 * s + (j & 7)];
    const uint32_t code = j < 8 ? (byte & 15u) : (byte >> 4);
    const uint32_t bits = e2m1_bf16(code) << 16;
    const float v = __uint_as_float(bits) * ue4m3(b[s]) * row_scale[row];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax / 127.0f;
    const __half dh = __float2half_rn(d);
    const float dq = __half2float(dh);
    const int q = dq > 0.0f ? max(-127, min(127, __float2int_rn(v / dq))) : 0;
    uint8_t* ob = out + qb * 34;
    if (lane == 0) *reinterpret_cast<__half*>(ob) = dh;
    ob[2 + lane] = (uint8_t)(int8_t)q;
}

}  // namespace

bool mg_nvfp4_rows_ok(int N, int K) { return N % kRowsCta == 0 && K % kStageK == 0; }

size_t mg_nvfp4_rows_scratch(int N, int K) { return (size_t)nvfp4_splits(N, K) * 16 * N; }

void mg_nvfp4_rows_f32(const uint8_t* W, const float* row_scale, const __nv_bfloat16* a, float* y, int M, int N, int K,
                       float* part, cudaStream_t s) {
    const int S = nvfp4_splits(N, K);
    const dim3 grid((unsigned)(N / kRowsCta), (unsigned)S);
    if (M <= 8) k_nvfp4_rows<1><<<grid, 128, 0, s>>>(W, row_scale, a, y, part, M, N, K, S);
    else k_nvfp4_rows<2><<<grid, 128, 0, s>>>(W, row_scale, a, y, part, M, N, K, S);
    if (S > 1) {
        const long long total = (long long)M * N;
        k_nvfp4_join<<<(unsigned)((total + 255) / 256), 256, 0, s>>>(part, row_scale, y, M, N, S);
    }
}

void mg_nvfp4_to_bf16(const uint8_t* W, __nv_bfloat16* out, int N, int K, cudaStream_t s) {
    const long long groups = (long long)N * (K / 16);
    k_nvfp4_to_bf16<<<(unsigned)((groups + 255) / 256), 256, 0, s>>>(W, out, groups);
}

void mg_scale_cols(float* c, const float* row_scale, int M, int N, cudaStream_t s) {
    const long long total = (long long)M * N;
    k_scale_cols<<<(unsigned)((total + 255) / 256), 256, 0, s>>>(c, row_scale, total, N);
}

void mg_nvfp4_to_q8_0(const uint8_t* W, const float* row_scale, uint8_t* out, int N, int K, cudaStream_t s) {
    const long long n_q8 = (long long)N * (K / 32);
    k_nvfp4_to_q8_0<<<(unsigned)((n_q8 + 7) / 8), 256, 0, s>>>(W, row_scale, out, n_q8, K);
}

}  // namespace strata::muse_glimmer
