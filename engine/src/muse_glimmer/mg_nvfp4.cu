// mg_nvfp4.cu - NVFP4 (GGUF type 40) matrix kernels for the Muse-Glimmer engine.
//
// A GGUF NVFP4 block holds 64 weights in 36 bytes: d[4], one UE4M3 scale per 16 weights, then four 8-byte groups;
// in group s byte j holds weight 16 s + j (low nibble) and 16 s + j + 8 (high nibble) as E2M1. A weight is
// E2M1 x UE4M3; the matrix's own scale (the GGUF `.scale` tensor) multiplies the output and is applied per row
// here (row_scale[n]), so matrices joined into one keep their own scales.
//
// On the device the weights are kept in fragment order (mg_nvfp4_to_fragment_order): for each group of 16 rows and
// each 512 weights of K, a 4608-byte tile. Its first 4096 bytes are eight 512-byte pieces, one per 64-weight block
// kt; in piece kt, lane L = 4 g + t4 holds at bytes 16 L .. 16 L + 7 row g's group t4 codes of block kt and at
// 16 L + 8 .. 16 L + 15 row g + 8's. The last 512 bytes hold the scales: lane L's 16 bytes are, for kt = 0..7,
// row g's then row g + 8's UE4M3 scale of group t4. A lane's 16-byte load is its m16n8k16 A fragment for four
// MMAs: in MMA i it takes weights 2 i, 2 i + 1, 2 i + 8, 2 i + 9 of its group, so the K order inside a block is
// permuted, the same way for the activations.
#include "mg_nvfp4.cuh"
#include "mg_pdl.cuh"

#include <cuda_bf16.h>
#include <cstdint>

namespace strata::muse_glimmer {
namespace {

constexpr int kBlk = 36;         // bytes per 64 weights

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

constexpr int kTileBytes = 4608;   // 16 rows x 512 weights
constexpr int kTileU4 = kTileBytes / 16;
constexpr int kWarpsK = 8;         // warps of a CTA, each a fixed share of K for the CTA's 16 rows

__device__ __forceinline__ uint4 ld_stream(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const uint32_t sa = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(gmem) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait0() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t v, __nv_bfloat162 s) {
    __nv_bfloat162 x = *reinterpret_cast<__nv_bfloat162*>(&v);
    x = __hmul2(x, s);
    return *reinterpret_cast<uint32_t*>(&x);
}

// GGUF rows -> fragment order. One thread per (row group, 512-weight tile, lane).
__global__ void k_nvfp4_fragment_order(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int N, int K) {
    const int nt = K / 512, nb = K / 64;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)(N / 16) * nt * 32) return;
    const int lane = (int)(i & 31), tile = (int)((i >> 5) % nt), rg = (int)((i >> 5) / nt);
    const int g = lane >> 2, t4 = lane & 3;
    const size_t rb = (size_t)nb * kBlk;
    const uint8_t* r0 = src + (size_t)(16 * rg + g) * rb;
    const uint8_t* r1 = r0 + 8 * rb;
    uint8_t* o = dst + ((size_t)rg * nt + tile) * kTileBytes;
    for (int kt = 0; kt < 8; ++kt) {
        const size_t b = (size_t)(8 * tile + kt) * kBlk;
        for (int j = 0; j < 8; ++j) {
            o[kt * 512 + lane * 16 + j] = r0[b + 4 + 8 * t4 + j];
            o[kt * 512 + lane * 16 + 8 + j] = r1[b + 4 + 8 * t4 + j];
        }
        o[4096 + lane * 16 + 2 * kt] = r0[b + t4];
        o[4096 + lane * 16 + 2 * kt + 1] = r1[b + t4];
    }
}

// y[m][n] = row_scale[n] * sum_k W[n][k] a[m][k] for m < M <= 8 * NT. A CTA: 16 rows; its 8 warps each take a fixed
// share of the 512-weight tiles, loading a whole tile (nine 16-byte loads a lane) one tile ahead, and the shares are
// added in warp order. Nothing depends on M, so a row's result is the same whatever M is.
//
// GLU: the matrix is gate | up with rows interleaved by mg_nvfp4_interleave8_rows (in each 16 rows, 8 gate rows, then
// the same 8 up rows), so a lane holds gate and up of one column; the CTA writes SwiGLU(gate, up) as BF16 to
// h[m][N / 2] instead of y.
template <int NT, bool GLU>
__global__ void __launch_bounds__(32 * kWarpsK) k_nvfp4_rows(const uint4* __restrict__ W, const float* __restrict__ row_scale,
                                                             const __nv_bfloat16* __restrict__ a, float* __restrict__ y,
                                                             __nv_bfloat16* __restrict__ h, int M, int N, int K) {
    __shared__ float red[kWarpsK][NT * 4][32];
    // the next tile: in registers for one token group; in shared memory for two (cp.async, each lane its own 16-byte
    // pieces), whose registers would otherwise allow one CTA per SM
    constexpr bool kSmem = NT == 2;
    __shared__ __align__(16) uint4 stage[kSmem ? kWarpsK : 1][kTileU4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int rg = blockIdx.x, nt = K / 512;
    const int t_lo = nt * warp / kWarpsK, t_hi = nt * (warp + 1) / kWarpsK;
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    const __nv_bfloat16* arow[NT];
    bool aval[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        aval[j] = 8 * j + g < M;
        arow[j] = a + (size_t)(aval[j] ? 8 * j + g : 0) * K + 16 * t4;
    }
    const uint4* base = W + (size_t)rg * nt * kTileU4 + lane;
    uint4* st = stage[warp] + lane;
    auto fetch = [&](int tile) {
#pragma unroll
        for (int q = 0; q < 9; ++q) cp_async16(st + 32 * q, base + (size_t)tile * kTileU4 + 32 * q);
        cp_async_commit();
    };
    uint4 c[9], cn[kSmem ? 1 : 9];
    if (t_lo < t_hi) {
        if constexpr (kSmem) {
            fetch(t_lo);
        } else {
#pragma unroll
            for (int q = 0; q < 9; ++q) c[q] = ld_stream(base + (size_t)t_lo * kTileU4 + 32 * q);
        }
    }
    mg_pdl_wait();  // the weights are loading; the activations come from the previous kernel
    for (int tile = t_lo; tile < t_hi; ++tile) {
        if constexpr (kSmem) {
            cp_async_wait0();
#pragma unroll
            for (int q = 0; q < 9; ++q) c[q] = st[32 * q];
            if (tile + 1 < t_hi) fetch(tile + 1);
        } else if (tile + 1 < t_hi) {
#pragma unroll
            for (int q = 0; q < 9; ++q) cn[q] = ld_stream(base + (size_t)(tile + 1) * kTileU4 + 32 * q);
        }
        const uint32_t scw[4] = {c[8].x, c[8].y, c[8].z, c[8].w};
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const uint32_t sw = scw[kt >> 1] >> (16 * (kt & 1));
            const float fl = ue4m3(sw), fh = ue4m3(sw >> 8);
            const __nv_bfloat162 sl = __floats2bfloat162_rn(fl, fl), sh = __floats2bfloat162_rn(fh, fh);
            const uint32_t lo[2] = {c[kt].x, c[kt].y}, hi[2] = {c[kt].z, c[kt].w};
            const int k0 = (8 * tile + kt) * 64;
            // the block's 16 weights of each row as four A fragments, then per token group its 16 activations in
            // two 16-byte loads and four MMAs
            uint32_t af[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t ql = lo[i >> 1] >> (16 * (i & 1)), qh = hi[i >> 1] >> (16 * (i & 1));
                af[i][0] = mul_bf16x2(e2m1x2_bf16(ql), sl);
                af[i][1] = mul_bf16x2(e2m1x2_bf16(qh), sh);
                af[i][2] = mul_bf16x2(e2m1x2_bf16(ql >> 4), sl);
                af[i][3] = mul_bf16x2(e2m1x2_bf16(qh >> 4), sh);
            }
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                uint4 av0 = make_uint4(0u, 0u, 0u, 0u), av1 = av0;
                if (aval[j]) {
                    const uint4* ap = reinterpret_cast<const uint4*>(arow[j] + k0);
                    av0 = __ldg(ap);
                    av1 = __ldg(ap + 1);
                }
                const uint32_t w0[4] = {av0.x, av0.y, av0.z, av0.w};
                const uint32_t w1[4] = {av1.x, av1.y, av1.z, av1.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) mma_bf16(acc[j], af[i], w0[i], w1[i]);
            }
        }
        if constexpr (!kSmem) {
#pragma unroll
            for (int q = 0; q < 9; ++q) c[q] = cn[q];
        }
    }
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) red[warp][4 * j + e][lane] = acc[j][e];
    __syncthreads();
    if (warp != 0) return;
    // C fragment: acc[j][0..1] row g, tokens 8 j + 2 t4 (+1); acc[j][2..3] row g + 8
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        float v[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            v[e] = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarpsK; ++w) v[e] += red[w][4 * j + e][lane];
            v[e] *= row_scale[16 * rg + g + (e >> 1) * 8];
        }
#pragma unroll
        for (int e = 0; e < (GLU ? 2 : 4); ++e) {
            const int t = 8 * j + 2 * t4 + (e & 1);
            if (t >= M) continue;
            if (GLU) {
                const float gt = v[e], up = v[e + 2];
                h[(size_t)t * (N / 2) + 8 * rg + g] = __float2bfloat16_rn(gt / (1.0f + expf(-gt)) * up);
            } else {
                y[(size_t)t * N + 16 * rg + g + (e >> 1) * 8] = v[e];
            }
        }
    }
}

// [rows][row_bytes] -> rows interleaved by 8: in each 16 rows, rows 8 q .. 8 q + 7 of the first half, then the same
// of the second half. One thread per 4 bytes.
__global__ void k_interleave8_rows(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, int rows, int row_words) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)rows * row_words) return;
    const int p = (int)(i / row_words), w = (int)(i % row_words);
    const int q = p >> 4, r = p & 15, half = rows / 2;
    const int from = (r < 8 ? 0 : half) + 8 * q + (r & 7);
    dst[i] = src[(size_t)from * row_words + w];
}

// SwiGLU of an interleaved gate | up product [M][N] (see k_interleave8_rows) -> BF16 [M][N / 2].
__global__ void k_swiglu_il(const float* __restrict__ c, __nv_bfloat16* __restrict__ h, int N, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int F = N / 2;
    const long long m = i / F;
    const int f = (int)(i % F);
    const float* row = c + (size_t)m * N + 16 * (f >> 3) + (f & 7);
    const float gt = row[0], up = row[8];
    h[i] = __float2bfloat16_rn(gt / (1.0f + expf(-gt)) * up);
}

// Code (4 bits) and scale byte of weight (n, k) in fragment order.
__device__ __forceinline__ void frag_weight(const uint8_t* __restrict__ W, int K, long long n, int k, uint32_t& code,
                                            uint32_t& scale) {
    const int nt = K / 512, rg = (int)(n >> 4), r = (int)(n & 15), g = r & 7, half = r >> 3;
    const int blk = k >> 6, tile = blk >> 3, kt = blk & 7, kk = k & 63, t4 = kk >> 4, j = kk & 15;
    const uint8_t* t = W + ((size_t)rg * nt + tile) * kTileBytes;
    const int lane = 4 * g + t4;
    const uint32_t byte = t[kt * 512 + lane * 16 + 8 * half + (j & 7)];
    code = j < 8 ? (byte & 15u) : (byte >> 4);
    scale = t[4096 + lane * 16 + 2 * kt + half];
}

__global__ void k_nvfp4_to_bf16(const uint8_t* __restrict__ W, __nv_bfloat16* __restrict__ out, int N, int K) {
    const int nt = K / 512;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)(N / 16) * nt * 256) return;
    const int lane = (int)(i & 31), kt = (int)((i >> 5) & 7), tile = (int)((i >> 8) % nt), rg = (int)((i >> 8) / nt);
    const int g = lane >> 2, t4 = lane & 3;
    const uint8_t* t = W + ((size_t)rg * nt + tile) * kTileBytes;
    const uint4 c = *reinterpret_cast<const uint4*>(t + kt * 512 + lane * 16);
    const uint32_t q[2][2] = {{c.x, c.y}, {c.z, c.w}};
    for (int h = 0; h < 2; ++h) {
        const float sc = ue4m3(t[4096 + lane * 16 + 2 * kt + h]);
        const __nv_bfloat162 sc2 = __floats2bfloat162_rn(sc, sc);
        uint32_t lo[4], hi[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t w = q[h][p >> 1] >> (16 * (p & 1));
            const uint32_t c0 = w & 0xFFu, c1 = (w >> 8) & 0xFFu;
            lo[p] = pair_bf16(c0 & 15u, c1 & 15u, sc2);
            hi[p] = pair_bf16(c0 >> 4, c1 >> 4, sc2);
        }
        const size_t row = (size_t)16 * rg + g + 8 * h;
        uint4* o = reinterpret_cast<uint4*>(out + row * K + (size_t)(8 * tile + kt) * 64 + 16 * t4);
        o[0] = make_uint4(lo[0], lo[1], lo[2], lo[3]);
        o[1] = make_uint4(hi[0], hi[1], hi[2], hi[3]);
    }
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
    const int e = (int)(qb % per_row) * 32 + lane;           // element in the row
    uint32_t code, sbyte;
    frag_weight(W, K, row, e, code, sbyte);
    const uint32_t bits = e2m1_bf16(code) << 16;
    const float v = __uint_as_float(bits) * ue4m3(sbyte) * row_scale[row];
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

bool mg_nvfp4_rows_ok(int N, int K) { return N % 16 == 0 && K % 512 == 0; }

void mg_nvfp4_to_fragment_order(const uint8_t* src, uint8_t* dst, int N, int K, cudaStream_t s) {
    const long long th = (long long)(N / 16) * (K / 512) * 32;
    k_nvfp4_fragment_order<<<(unsigned)((th + 127) / 128), 128, 0, s>>>(src, dst, N, K);
}

void mg_nvfp4_rows_f32(const uint8_t* W, const float* row_scale, const __nv_bfloat16* a, float* y, int M, int N, int K,
                       cudaStream_t s) {
    const uint4* w = reinterpret_cast<const uint4*>(W);
    __nv_bfloat16* none = nullptr;
    if (M <= 8) mg_launch(k_nvfp4_rows<1, false>, dim3(N / 16), dim3(32 * kWarpsK), 0, s, w, row_scale, a, y, none, M, N, K);
    else mg_launch(k_nvfp4_rows<2, false>, dim3(N / 16), dim3(32 * kWarpsK), 0, s, w, row_scale, a, y, none, M, N, K);
}

void mg_nvfp4_rows_swiglu(const uint8_t* W, const float* row_scale, const __nv_bfloat16* a, __nv_bfloat16* h, int M,
                          int N, int K, cudaStream_t s) {
    const uint4* w = reinterpret_cast<const uint4*>(W);
    float* none = nullptr;
    if (M <= 8) mg_launch(k_nvfp4_rows<1, true>, dim3(N / 16), dim3(32 * kWarpsK), 0, s, w, row_scale, a, none, h, M, N, K);
    else mg_launch(k_nvfp4_rows<2, true>, dim3(N / 16), dim3(32 * kWarpsK), 0, s, w, row_scale, a, none, h, M, N, K);
}

void mg_interleave8_rows(const uint8_t* src, uint8_t* dst, int rows, size_t row_bytes, cudaStream_t s) {
    const int words = (int)(row_bytes / 4);
    const long long n = (long long)rows * words;
    k_interleave8_rows<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(reinterpret_cast<const uint32_t*>(src),
                                                                 reinterpret_cast<uint32_t*>(dst), rows, words);
}

void mg_swiglu_interleaved(const float* c, __nv_bfloat16* h, int M, int N, cudaStream_t s) {
    const long long n = (long long)M * (N / 2);
    k_swiglu_il<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(c, h, N, n);
}

void mg_nvfp4_to_bf16(const uint8_t* W, __nv_bfloat16* out, int N, int K, cudaStream_t s) {
    const long long th = (long long)(N / 16) * (K / 512) * 256;
    k_nvfp4_to_bf16<<<(unsigned)((th + 255) / 256), 256, 0, s>>>(W, out, N, K);
}

namespace {
__global__ void k_f32_to_bf16(const float* __restrict__ x, __nv_bfloat16* __restrict__ out, long long n) {
    mg_pdl_wait();
    mg_pdl_trigger();
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16_rn(x[i]);
}
}  // namespace

void mg_f32_to_bf16(const float* x, __nv_bfloat16* out, long long n, cudaStream_t s) {
    mg_launch(k_f32_to_bf16, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, s, x, out, n);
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
