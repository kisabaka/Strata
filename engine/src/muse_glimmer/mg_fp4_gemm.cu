// engine/src/muse_glimmer/mg_fp4_gemm.cu - W4A4 products for prompt batches on the sm_120a FP4 tensor cores.
//
// mma.sync m16n8k64 kind::mxf4nvf4, scale_vec::4X, UE4M3 scales, as the PTX ISA specifies it. The weights are A
// (16 output rows), the tokens B (8 columns). Lane (g = lane / 4, t = lane % 4) supplies, for a 64-wide K step:
//   A: rows g and g + 8, K [8t, 8t + 8) and [32 + 8t, 32 + 8t + 8); B: token g, the same K.
// The K order inside a step is a permutation both operands share: MMA K [8t, 8t + 8) is word t % 2 of 16-value group
// t / 2, MMA K [32 + 8t, ...) word t % 2 of group 2 + t / 2, so the MMA's scale group i is exactly NVFP4 group i.
//
// A CTA: 128 weight rows (8 fragment-order tiles of 16) x 128 tokens, 8 warps of 64 rows x 32 tokens, K in stages
// of 128 through two cp.async stages; two CTAs an SM, so one computes while the other waits. A stage's weight codes are copied in 8-byte pieces into an
// order where a warp's 4-byte fragment reads hit 32 different banks; the scales of a tile are rebuilt per stage as
// one 32-bit word per (row, K step).
#include "mg_fp4_gemm.cuh"

#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <mutex>

namespace strata::muse_glimmer {
namespace {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ < 1300) && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
#define MG_FP4_DEV 1
#endif

constexpr int kTileBytes = 4608;  // fragment order: 16 rows x 512 K
constexpr int kBM = 128, kBN = 128, kThreads = 256, kKS = 128, kStages = 2;
constexpr int kBRow = 80;                       // a token's 64 code bytes of a stage, padded
constexpr int kOffAS = 8 * 2 * 512;             // A codes
constexpr int kOffB = kOffAS + 8 * 32 * 4;      // A scales: 4 bytes of each lane's 16
constexpr int kOffBS = kOffB + kBN * kBRow;     // B codes
constexpr int kStage = kOffBS + kBN * 8;        // B scales
constexpr int kSmem = kStages * kStage;

__global__ void k_fp4_probe(int* out) {
#if defined(MG_FP4_DEV)
    *out = 1;
#else
    *out = 0;
#endif
}

// One 16-value group i of x: codes q[8 i ..] and scale sc[i], global scale gs.
__device__ __forceinline__ void quant_group(const __nv_bfloat16* __restrict__ x, long long i, float gs, float inv_gs,
                                            uint8_t* __restrict__ q, uint8_t* __restrict__ sc) {
    const uint4* p = reinterpret_cast<const uint4*>(x + i * 16);
    const uint4 u0 = p[0], u1 = p[1];
    const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
    const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
    float v[16];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 a = __bfloat1622float2(h0[j]), b = __bfloat1622float2(h1[j]);
        v[2 * j] = a.x;
        v[2 * j + 1] = a.y;
        v[8 + 2 * j] = b.x;
        v[8 + 2 * j + 1] = b.y;
    }
    float am = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) am = fmaxf(am, fabsf(v[j]));
    const __nv_fp8_e4m3 s8(fminf(am * inv_gs * (1.0f / 6.0f), 448.0f));
    const float sd = (float)s8;
    const float inv = sd > 0.0f ? 1.0f / (sd * gs) : 0.0f;
    uint32_t w[2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        uint32_t r = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __nv_fp4x2_e2m1 c(make_float2(v[4 * h + j] * inv, v[4 * h + j + 8] * inv));
            r |= (uint32_t)c.__x << (8 * j);
        }
        w[h] = r;
    }
    *reinterpret_cast<uint2*>(q + i * 8) = make_uint2(w[0], w[1]);
    sc[i] = s8.__x;
}

__global__ void __launch_bounds__(256) k_quant_act(const __nv_bfloat16* __restrict__ x, int K, float gs, float inv_gs,
                                                   uint8_t* __restrict__ q, uint8_t* __restrict__ sc, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) quant_group(x, i, gs, inv_gs, q, sc);
}

// One block per row: the row's global scale amax / (6 * 448) (so the largest block scale is 448), then its groups.
__global__ void __launch_bounds__(256) k_quant_act_rows(const __nv_bfloat16* __restrict__ x, int K, uint8_t* __restrict__ q,
                                                        uint8_t* __restrict__ sc, float* __restrict__ gtok) {
    __shared__ float red[8];
    const long long m = blockIdx.x;
    const __nv_bfloat162* row = reinterpret_cast<const __nv_bfloat162*>(x + m * K);
    float am = 0.0f;
    for (int i = threadIdx.x; i < K / 2; i += blockDim.x) {
        const float2 v = __bfloat1622float2(row[i]);
        am = fmaxf(am, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = am;
    __syncthreads();
    am = red[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) am = fmaxf(am, red[w]);
    const float gs = am > 0.0f ? am * (1.0f / (6.0f * 448.0f)) : 1.0f;
    if (threadIdx.x == 0) gtok[m] = gs;
    const long long g0 = m * (K / 16);
    for (int i = threadIdx.x; i < K / 16; i += blockDim.x) quant_group(x, g0 + i, gs, 1.0f / gs, q, sc);
}

#if defined(MG_FP4_DEV)
__device__ __forceinline__ void cp8(uint32_t d, const void* s) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(d), "l"(s));
}
__device__ __forceinline__ void cp4(uint32_t d, const void* s) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(d), "l"(s));
}
__device__ __forceinline__ void cp16(uint32_t d, const void* s) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(s));
}
__device__ __forceinline__ void ldsm4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma_fp4(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1, uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
#endif

template <bool GLU>
__global__ void __launch_bounds__(kThreads, 2) k_fp4_gemm(const uint8_t* __restrict__ W, const float* __restrict__ rs,
                                                         float gs, const uint8_t* __restrict__ aq,
                                                         const uint8_t* __restrict__ asc, float* __restrict__ y,
                                                         __nv_bfloat16* __restrict__ h, int M, int N, int K,
                                                         const float* __restrict__ gtok) {
#if defined(MG_FP4_DEV)
    extern __shared__ __align__(128) unsigned char sm[];
    const uint32_t s0 = (uint32_t)__cvta_generic_to_shared(sm);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wr = warp >> 2, wc = warp & 3;  // 2 x 4 warps of 64 rows x 32 tokens
    const int t0 = blockIdx.x * kBN, n0 = blockIdx.y * kBM;
    const int nt = K / 512, ns = K / kKS;
    const size_t qrow = (size_t)K / 2, srow = (size_t)K / 16;
    const uint8_t* wb = W + (size_t)(n0 / 16) * nt * kTileBytes;

    // stage st: K [128 st, 128 st + 128) = K steps 2 (st % 4), 2 (st % 4) + 1 of 512-wide tile st / 4
    const auto load = [&](int st, int buf) {
        if (st < ns) {
            const uint32_t b = s0 + (uint32_t)(buf * kStage);
            const int tile = st >> 2, q = st & 3;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = tid + i * kThreads;
                const int ti = idx >> 7, kt = (idx >> 6) & 1, L = (idx >> 1) & 31, r = idx & 1, gg = L >> 2, j = L & 3;
                const uint8_t* src = wb + ((size_t)ti * nt + tile) * kTileBytes + (2 * q + kt) * 512 + L * 16 + r * 8;
                cp8(b + (uint32_t)((ti * 2 + kt) * 512 + ((r * 2 + (j >> 1)) * 16 + gg * 2 + (j & 1)) * 8), src);
            }
            {   // the scale bytes of these two K steps: 4 of each lane's 16
                const int idx = tid, ti = idx >> 5, L = idx & 31;
                cp4(b + (uint32_t)(kOffAS + idx * 4), wb + ((size_t)ti * nt + tile) * kTileBytes + 4096 + L * 16 + q * 4);
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int idx = tid + i * kThreads, tok = idx >> 2, c = idx & 3;
                const int m = min(t0 + tok, M - 1);
                cp16(b + (uint32_t)(kOffB + tok * kBRow + c * 16), aq + (size_t)m * qrow + (size_t)st * 64 + c * 16);
            }
            if (tid < kBN) {
                const int m = min(t0 + tid, M - 1);
                cp8(b + (uint32_t)(kOffBS + tid * 8), asc + (size_t)m * srow + (size_t)st * 8);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    float acc[4][4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int n = 0; n < 4; ++n) acc[i][n][0] = acc[i][n][1] = acc[i][n][2] = acc[i][n][3] = 0.0f;

    // ldmatrix row addresses: lane L gives row L % 8 of matrix L / 8. A: the four 128-byte blocks of a fragment
    // (a0 +0, a1 +256, a2 +128, a3 +384); B: tokens of two 8-token groups, bytes +0 and +16 of the K step.
    const uint32_t a_lane = (uint32_t)(((lane >> 3) == 1 ? 256 : (lane >> 3) == 2 ? 128 : (lane >> 3) == 3 ? 384 : 0) + (lane & 7) * 16);
    const uint32_t b_lane = (uint32_t)(kOffB + (wc * 32 + ((lane >> 4) * 8) + (lane & 7)) * kBRow + ((lane >> 3) & 1) * 16);

    #pragma unroll
    for (int i = 0; i < kStages - 1; ++i) load(i, i);
    for (int st = 0; st < ns; ++st) {
        const int buf = st % kStages;
        asm volatile("cp.async.wait_group %0;\n" ::"n"(kStages - 2));
        __syncthreads();
        load(st + kStages - 1, (st + kStages - 1) % kStages);

        const unsigned char* base = sm + buf * kStage;
        // the A scales of this lane's row (g + 8 (t % 2)) for its 4 tiles and the stage's 2 K steps: each of the 4
        // groups' pieces holds [K step 0: row g, row g + 8][K step 1: row g, row g + 8]
        uint32_t sfa[4][2];
        {
            const unsigned char* raw = base + kOffAS;
            const uint32_t s_lo = (uint32_t)(t & 1), s_hi = s_lo + 2;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 rw = *reinterpret_cast<const uint4*>(raw + ((wr * 4 + i) * 32 + 4 * g) * 4);
                #pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    const uint32_t b = kt ? s_hi : s_lo, sel = b | ((b + 4) << 4);
                    sfa[i][kt] = __byte_perm(__byte_perm(rw.x, rw.y, sel), __byte_perm(rw.z, rw.w, sel), 0x5410);
                }
            }
        }
        const uint32_t sA = s0 + (uint32_t)(buf * kStage);
        const unsigned char* BS = base + kOffBS;
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            uint32_t b0[4], b1[4], sfb[4];
            #pragma unroll
            for (int n = 0; n < 4; n += 2) ldsm4(b0[n], b1[n], b0[n + 1], b1[n + 1], sA + b_lane + (uint32_t)(n * 8 * kBRow + kt * 32));
            #pragma unroll
            for (int n = 0; n < 4; ++n) sfb[n] = *reinterpret_cast<const uint32_t*>(BS + (wc * 32 + n * 8 + g) * 8 + kt * 4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t a0, a1, a2, a3;
                ldsm4(a0, a1, a2, a3, sA + (uint32_t)(((wr * 4 + i) * 2 + kt) * 512) + a_lane);
                #pragma unroll
                for (int n = 0; n < 4; ++n) mma_fp4(acc[i][n], a0, a1, a2, a3, b0[n], b1[n], sfa[i][kt], sfb[n]);
            }
        }
    }

    {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = n0 + (wr * 4 + i) * 16 + g;
            const float r_lo = rs[row], r_hi = rs[row + 8];
            #pragma unroll
            for (int n = 0; n < 4; ++n)
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int m = t0 + wc * 32 + n * 8 + 2 * t + e;
                    if (m >= M) continue;
                    const float gm = gtok != nullptr ? gtok[m] : gs;
                    const float lo = acc[i][n][e] * (r_lo * gm), hi = acc[i][n][2 + e] * (r_hi * gm);
                    if constexpr (GLU) {
                        h[(size_t)m * (N / 2) + n0 / 2 + (wr * 4 + i) * 8 + g] = __float2bfloat16_rn(lo / (1.0f + expf(-lo)) * hi);
                    } else {
                        y[(size_t)m * N + row] = lo;
                        y[(size_t)m * N + row + 8] = hi;
                    }
                }
        }
    }
#else
    (void)W; (void)rs; (void)gs; (void)aq; (void)asc; (void)y; (void)h; (void)M; (void)N; (void)K; (void)gtok;
#endif
}

template <bool GLU>
void launch(const uint8_t* W, const float* rs, float gs, const uint8_t* q, const uint8_t* sc, float* y,
            __nv_bfloat16* h, int M, int N, int K, cudaStream_t s, const float* gtok) {
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(k_fp4_gemm<GLU>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        attr = true;
    }
    k_fp4_gemm<GLU><<<dim3((unsigned)((M + kBN - 1) / kBN), (unsigned)(N / kBM)), kThreads, kSmem, s>>>(W, rs, gs, q, sc, y, h, M, N, K, gtok);
}
}  // namespace

bool mg_fp4_gemm_available() {
    static std::once_flag once;
    static bool ok = false;
    std::call_once(once, [] {
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            major != 12) {
            (void)cudaGetLastError();
            return;
        }
        int* d = nullptr;
        int v = 0;
        if (cudaMalloc(&d, sizeof(int)) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        k_fp4_probe<<<1, 1>>>(d);
        if (cudaMemcpy(&v, d, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) v = 0;
        cudaFree(d);
        (void)cudaGetLastError();
        ok = v == 1;
    });
    return ok;
}

void mg_quant_act_nvfp4(const __nv_bfloat16* x, int M, int K, float input_scale, uint8_t* q, uint8_t* sc, cudaStream_t s) {
    const long long n = (long long)M * (K / 16);
    k_quant_act<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(x, K, input_scale, 1.0f / input_scale, q, sc, n);
}

void mg_quant_act_nvfp4_rows(const __nv_bfloat16* x, int M, int K, uint8_t* q, uint8_t* sc, float* token_scale, cudaStream_t s) {
    k_quant_act_rows<<<(unsigned)M, 256, 0, s>>>(x, K, q, sc, token_scale);
}

void mg_fp4_gemm_f32(const uint8_t* W, const float* row_scale, float input_scale, const uint8_t* q, const uint8_t* sc,
                     float* y, int M, int N, int K, cudaStream_t s, const float* token_scale) {
    launch<false>(W, row_scale, input_scale, q, sc, y, nullptr, M, N, K, s, token_scale);
}

void mg_fp4_gemm_swiglu(const uint8_t* W, const float* row_scale, float input_scale, const uint8_t* q, const uint8_t* sc,
                        __nv_bfloat16* h, int M, int N, int K, cudaStream_t s) {
    launch<true>(W, row_scale, input_scale, q, sc, nullptr, h, M, N, K, s, nullptr);
}

}  // namespace strata::muse_glimmer
