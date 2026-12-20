// mg_unit_test.cpp - Muse-Glimmer unit tests that need no model file.
//
//   sampler: top_p by selection keeps exactly the nucleus a full sort gives; greedy, top_k and min_p pick only
//            the tokens they may.
//   kernels: each device kernel against a plain host version on random data (needs a CUDA device; skipped
//            with a note when there is none). NVFP4: the few-row product against the host's dequantized weights,
//            a row's result bit for bit the same at every batch size, the BF16 dequantization exact.
#include "mg_kernels.cuh"
#include "mg_nvfp4.cuh"
#include "mg_fp4_gemm.cuh"

#include <cuda_fp8.h>
#include "nc_gguf.hpp"
#include "mg_sampling.hpp"
#include "nc_kernels.cuh"

#include <cstring>
#include <cstdio>
#include <set>
using namespace strata::muse_glimmer;
static int test_sampler() {
    std::mt19937_64 g(3);
    int bad = 0, cases = 0;
    for (int n : {1, 2, 3, 17, 1000, 50000}) for (float scale : {0.1f, 2.0f, 8.0f}) for (float tp : {0.01f, 0.5f, 0.9f, 0.999f}) for (float t : {0.3f, 1.0f}) {
        std::vector<float> lg((size_t)n); for (auto& v : lg) v = std::normal_distribution<float>(0, scale)(g);
        // reference nucleus
        std::vector<std::pair<double, int>> ref; float mx = *std::max_element(lg.begin(), lg.end());
        for (int i = 0; i < n; ++i) if (lg[i] >= mx + std::log(9.3e-14f) * t) ref.emplace_back((double)std::exp((lg[i] - mx) / t), i);
        std::sort(ref.begin(), ref.end(), [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        double tot = 0; for (auto& r : ref) tot += r.first; double run = 0; std::set<int> nucleus;
        for (auto& r : ref) { nucleus.insert(r.second); run += r.first; if (run >= (double)tp * tot) break; }
        // every draw must land in the nucleus, and with enough draws small nuclei are covered
        MgSampling sp; sp.temperature = t; sp.top_p = tp; std::vector<std::pair<float, int>> work; std::set<int> seen;
        std::mt19937_64 rng(11);
        for (int d = 0; d < 400; ++d) { int id = mg_sample(lg.data(), n, sp, rng, work); seen.insert(id); if (!nucleus.count(id)) { ++bad; break; } }
        if (nucleus.size() <= 3 && seen.size() != nucleus.size() && tp > 0.4f) ++bad;
        ++cases;
    }
    // greedy and top_k
    std::vector<float> lg = {0.1f, 3.0f, 2.9f, -1.0f}; std::vector<std::pair<float, int>> work; std::mt19937_64 rng(1);
    MgSampling sp; if (mg_sample(lg.data(), 4, sp, rng, work) != 1) ++bad;
    sp.temperature = 5.0f; sp.top_k = 2; for (int d = 0; d < 200; ++d) { int id = mg_sample(lg.data(), 4, sp, rng, work); if (id != 1 && id != 2) ++bad; }
    sp.top_k = 0; sp.min_p = 0.9f; for (int d = 0; d < 200; ++d) { int id = mg_sample(lg.data(), 4, sp, rng, work); if (id != 1 && id != 2) ++bad; }
    std::printf("sampler: %d cases, %d failures\n", cases, bad);
    return bad;
}

namespace {

struct Dev {
    std::vector<void*> ptrs;
    ~Dev() { for (void* p : ptrs) cudaFree(p); }
    template <typename T> T* up(const std::vector<T>& h) {
        void* p = nullptr;
        cudaMalloc(&p, h.size() * sizeof(T));
        cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
        ptrs.push_back(p);
        return static_cast<T*>(p);
    }
    template <typename T> T* make(size_t n) {
        void* p = nullptr;
        cudaMalloc(&p, n * sizeof(T));
        cudaMemset(p, 0, n * sizeof(T));
        ptrs.push_back(p);
        return static_cast<T*>(p);
    }
    template <typename T> std::vector<T> down(const T* p, size_t n) {
        std::vector<T> h(n);
        cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
        return h;
    }
};

std::vector<float> rnd(size_t n, std::mt19937_64& g, float scale = 1.0f) {
    std::vector<float> v(n);
    std::normal_distribution<float> d(0.0f, scale);
    for (auto& x : v) x = d(g);
    return v;
}

// largest |a - b| relative to the largest |b|
double rel_err(const std::vector<float>& a, const std::vector<float>& b) {
    double md = 0.0, mx = 1e-30;
    for (size_t i = 0; i < a.size(); ++i) {
        md = std::max(md, (double)std::fabs(a[i] - b[i]));
        mx = std::max(mx, (double)std::fabs(b[i]));
    }
    return md / mx;
}

int report(const char* name, double err, double tol) {
    std::printf("  %-34s rel err %.2e (limit %.0e)  %s\n", name, err, tol, err <= tol ? "ok" : "FAILED");
    return err <= tol ? 0 : 1;
}

float bf16_round(float v) { return __bfloat162float(__float2bfloat16(v)); }
float half_round(float v) { return __half2float(__float2half(v)); }

}  // namespace

static int test_kernels() {
    using namespace strata::muse_glimmer;
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("kernels: no CUDA device, skipped\n");
        return 0;
    }
    std::printf("kernels:\n");
    int bad = 0;
    std::mt19937_64 g(5);
    Dev d;

    {   // RMS norm, with weight and residual add, float and BF16 outputs
        const int M = 5, N = 1000;
        const float eps = 1e-5f;
        auto x = rnd((size_t)M * N, g, 3.0f), w = rnd(N, g), add = rnd((size_t)M * N, g);
        std::vector<float> ref((size_t)M * N), refb((size_t)M * N);
        for (int m = 0; m < M; ++m) {
            double ss = 0.0;
            for (int i = 0; i < N; ++i) ss += (double)x[(size_t)m * N + i] * x[(size_t)m * N + i];
            const double rs = 1.0 / std::sqrt(ss / N + eps);
            for (int i = 0; i < N; ++i) {
                const float y = (float)(x[(size_t)m * N + i] * rs * w[i]);
                ref[(size_t)m * N + i] = add[(size_t)m * N + i] + y;
                refb[(size_t)m * N + i] = y;
            }
        }
        float* dx = d.up(x); float* dw = d.up(w); float* da = d.up(add);
        float* of = d.make<float>((size_t)M * N);
        __nv_bfloat16* ob = d.make<__nv_bfloat16>((size_t)M * N);
        mg_rmsnorm(dx, dw, eps, da, of, ob, M, N, 0);
        bad += report("rmsnorm + add (float)", rel_err(d.down(of, (size_t)M * N), ref), 1e-5);
        auto hb = d.down(ob, (size_t)M * N);
        std::vector<float> gotb(hb.size());
        for (size_t i = 0; i < hb.size(); ++i) gotb[i] = __bfloat162float(hb[i]);
        bad += report("rmsnorm (BF16)", rel_err(gotb, refb), 5e-3);
    }

    {   // per-head norm + RoPE, into a ring cache
        // a ring always holds at least one batch (window + chunk): 7 rows into 9 slots, starting at slot 7
        const int M = 7, H = 3, D = 64, cap = 9;
        const int64_t pos0 = 1240;
        const float eps = 1e-5f, base = 500000.0f;
        auto x = rnd((size_t)M * H * D, g, 2.0f), w = rnd(D, g);
        for (int rope = 0; rope < 2; ++rope) {
            std::vector<float> ref((size_t)M * H * D);
            for (int m = 0; m < M; ++m) for (int h = 0; h < H; ++h) {
                const float* v = &x[((size_t)m * H + h) * D];
                double ss = 0.0;
                for (int i = 0; i < D; ++i) ss += (double)v[i] * v[i];
                const double rs = 1.0 / std::sqrt(ss / D + eps);
                std::vector<double> n(D);
                for (int i = 0; i < D; ++i) n[i] = v[i] * rs * w[i];
                for (int j = 0; j < D / 2; ++j) {
                    double x0 = n[2 * j], x1 = n[2 * j + 1];
                    if (rope) {
                        const double th = (double)(pos0 + m) * std::pow((double)base, -2.0 * j / D);
                        const double c = std::cos(th), sn = std::sin(th);
                        const double r0 = x0 * c - x1 * sn, r1 = x0 * sn + x1 * c;
                        x0 = r0; x1 = r1;
                    }
                    ref[((size_t)m * H + h) * D + 2 * j] = (float)x0;
                    ref[((size_t)m * H + h) * D + 2 * j + 1] = (float)x1;
                }
            }
            float* dx = d.up(x); float* dw = d.up(w);
            float* of = d.make<float>((size_t)M * H * D);
            __half* oh = d.make<__half>((size_t)cap * H * D);
            mg_head_norm_rope(dx, H * D, dw, eps, rope != 0, base, pos0, of, oh, cap, M, H, D, 0);
            // positions run to 1e3 radians: float sin/cos of a float angle limits the agreement
            bad += report(rope ? "head norm + RoPE (float)" : "head norm (float)", rel_err(d.down(of, (size_t)M * H * D), ref), rope ? 2e-3 : 1e-5);
            // row m sits in slot (pos0 + m) % cap
            auto hh = d.down(oh, (size_t)cap * H * D);
            std::vector<float> got, want;
            for (int m = 0; m < M; ++m) for (int i = 0; i < H * D; ++i) {
                got.push_back(__half2float(hh[(size_t)((pos0 + m) % cap) * H * D + i]));
                want.push_back(ref[(size_t)m * H * D + i]);
            }
            bad += report(rope ? "head norm + RoPE (ring cache)" : "head norm (ring cache)", rel_err(got, want), rope ? 2e-3 : 1e-3);
        }
    }

    {   // attention: grouped heads, a window, a ring that has wrapped; and a global layer
        const int H = 4, HKV = 2, D = 32, M = 6;
        for (int window : {0, 9}) {
            const int cap = window > 0 ? 17 : 64;
            const int64_t pos0 = window > 0 ? 40 : 20;  // rows at pos0 .. pos0 + M - 1
            const int64_t last = pos0 + M - 1;
            const float scale = 1.0f / std::sqrt((float)D);
            // keys / values for every position 0..last, kept by position on the host and in ring slots on the device
            auto kall = rnd((size_t)(last + 1) * HKV * D, g), vall = rnd((size_t)(last + 1) * HKV * D, g), q = rnd((size_t)M * H * D, g);
            for (auto& v : kall) v = half_round(v);
            for (auto& v : vall) v = half_round(v);
            std::vector<__half> kr((size_t)cap * HKV * D), vr((size_t)cap * HKV * D);
            for (int64_t p = 0; p <= last; ++p) for (int i = 0; i < HKV * D; ++i) {
                kr[(size_t)(p % cap) * HKV * D + i] = __float2half(kall[(size_t)p * HKV * D + i]);
                vr[(size_t)(p % cap) * HKV * D + i] = __float2half(vall[(size_t)p * HKV * D + i]);
            }
            std::vector<float> ref((size_t)M * H * D);
            for (int m = 0; m < M; ++m) for (int h = 0; h < H; ++h) {
                const int kvh = h / (H / HKV);
                const int64_t p = pos0 + m, j0 = window > 0 ? std::max<int64_t>(0, p - window + 1) : 0;
                std::vector<double> sc;
                for (int64_t j = j0; j <= p; ++j) {
                    double a = 0.0;
                    for (int i = 0; i < D; ++i) a += (double)q[((size_t)m * H + h) * D + i] * kall[((size_t)j * HKV + kvh) * D + i];
                    sc.push_back(a * scale);
                }
                double mx = *std::max_element(sc.begin(), sc.end()), sum = 0.0;
                for (auto& a : sc) { a = std::exp(a - mx); sum += a; }
                for (int i = 0; i < D; ++i) {
                    double o = 0.0;
                    for (size_t t = 0; t < sc.size(); ++t) o += sc[t] / sum * vall[((size_t)(j0 + (int64_t)t) * HKV + kvh) * D + i];
                    ref[((size_t)m * H + h) * D + i] = (float)o;
                }
            }
            float* dq = d.up(q); __half* dk = d.up(kr); __half* dv = d.up(vr);
            float* out = d.make<float>((size_t)M * H * D);
            float* scores = d.make<float>((size_t)M * H * (size_t)(last + 1));
            mg_attention(dq, dk, dv, cap, out, scores, M, H, HKV, D, pos0, window, scale, 0);
            bad += report(window > 0 ? "attention (window 9, wrapped ring)" : "attention (global)", rel_err(d.down(out, (size_t)M * H * D), ref), 1e-4);
        }
    }

    {   // tensor-core attention on a prompt batch (M > kMgAdaptiveRows): 16 query heads per key/value head, D 128
        const int H = 32, HKV = 2, D = 128, M = 37;
        for (int window : {0, 70}) {
            const int cap = window > 0 ? 112 : 128;
            const int64_t pos0 = window > 0 ? 120 : 50;  // the windowed ring has wrapped
            const int64_t last = pos0 + M - 1;
            const float scale = 1.0f / std::sqrt((float)D);
            auto kall = rnd((size_t)(last + 1) * HKV * D, g), vall = rnd((size_t)(last + 1) * HKV * D, g), q = rnd((size_t)M * H * D, g);
            for (auto& v : kall) v = half_round(v);
            for (auto& v : vall) v = half_round(v);
            for (auto& v : q) v = half_round(v);
            std::vector<__half> kr((size_t)cap * HKV * D), vr((size_t)cap * HKV * D), qh(q.size());
            for (int64_t p = 0; p <= last; ++p) for (int i = 0; i < HKV * D; ++i) {
                kr[(size_t)(p % cap) * HKV * D + i] = __float2half(kall[(size_t)p * HKV * D + i]);
                vr[(size_t)(p % cap) * HKV * D + i] = __float2half(vall[(size_t)p * HKV * D + i]);
            }
            for (size_t i = 0; i < q.size(); ++i) qh[i] = __float2half(q[i]);
            std::vector<float> ref((size_t)M * H * D);
            for (int m = 0; m < M; ++m) for (int h = 0; h < H; ++h) {
                const int kvh = h / (H / HKV);
                const int64_t p = pos0 + m, j0 = window > 0 ? std::max<int64_t>(0, p - window + 1) : 0;
                std::vector<double> sc;
                for (int64_t j = j0; j <= p; ++j) {
                    double a = 0.0;
                    for (int i = 0; i < D; ++i) a += (double)q[((size_t)m * H + h) * D + i] * kall[((size_t)j * HKV + kvh) * D + i];
                    sc.push_back(a * scale);
                }
                double mx = *std::max_element(sc.begin(), sc.end()), sum = 0.0;
                for (auto& a : sc) { a = std::exp(a - mx); sum += a; }
                for (int i = 0; i < D; ++i) {
                    double o = 0.0;
                    for (size_t t = 0; t < sc.size(); ++t) o += sc[t] / sum * vall[((size_t)(j0 + (int64_t)t) * HKV + kvh) * D + i];
                    ref[((size_t)m * H + h) * D + i] = (float)o;
                }
            }
            __half* dq = d.up(qh); __half* dk = d.up(kr); __half* dv = d.up(vr);
            float* out = d.make<float>((size_t)M * H * D);
            float* part = d.make<float>(mg_attention_tc_scratch(M, HKV, D));
            mg_attention_tc(dq, dk, dv, cap, out, part, M, H, HKV, D, pos0, window, scale, 0);
            bad += report(window > 0 ? "prompt attention, tensor cores (window 70, wrapped ring)" : "prompt attention, tensor cores (global)",
                          rel_err(d.down(out, (size_t)M * H * D), ref), 5e-3);
        }
    }

    {   // gate, SwiGLU, logit finish, half store, Q8_0 embedding
        const size_t n = 4099;
        auto a = rnd(n, g, 2.0f), b = rnd(n, g, 2.0f);
        std::vector<float> rg(n), rs(n), rl(n);
        for (size_t i = 0; i < n; ++i) {
            rg[i] = bf16_round((float)(a[i] / (1.0 + std::exp(-(double)b[i]))));
            rs[i] = bf16_round((float)(a[i] / (1.0 + std::exp(-(double)a[i])) * b[i]));
            rl[i] = (float)(20.0 * std::tanh((double)a[i] * 3.5 / 20.0));
        }
        float* da = d.up(a); float* db = d.up(b);
        __nv_bfloat16* ob = d.make<__nv_bfloat16>(n);
        auto as_f = [](const std::vector<__nv_bfloat16>& h) { std::vector<float> f(h.size()); for (size_t i = 0; i < h.size(); ++i) f[i] = __bfloat162float(h[i]); return f; };
        mg_gate_bf16(da, db, (int)n, ob, 1, (int)n, 0);
        bad += report("gate: a * sigmoid(g)", rel_err(as_f(d.down(ob, n)), rg), 5e-3);
        mg_swiglu_bf16(da, db, (int)n, ob, 1, (int)n, 0);
        bad += report("SwiGLU: silu(gate) * up", rel_err(as_f(d.down(ob, n)), rs), 5e-3);
        float* dl = d.up(a);
        mg_logit_finish(dl, 3.5f, 20.0f, (int64_t)n, 0);
        bad += report("logit scale + soft cap", rel_err(d.down(dl, n), rl), 1e-5);

        const int M = 3, N = 96, cap = 4;  // rows land in slots 3, 0, 1
        auto x = rnd((size_t)M * N, g);
        float* dx = d.up(x);
        __half* oh = d.make<__half>((size_t)cap * N);
        mg_store_half(dx, N, oh, 7, cap, M, N, 0);
        auto hh = d.down(oh, (size_t)cap * N);
        std::vector<float> got, want;
        for (int m = 0; m < M; ++m) for (int i = 0; i < N; ++i) { got.push_back(__half2float(hh[(size_t)((7 + m) % cap) * N + i])); want.push_back(x[(size_t)m * N + i]); }
        bad += report("value store (ring cache)", rel_err(got, want), 1e-3);

        const int K = 96, V = 50, T = 4;
        std::vector<uint8_t> tab((size_t)V * (K / 32) * 34);
        std::vector<float> full((size_t)V * K);
        for (int v = 0; v < V; ++v) for (int bl = 0; bl < K / 32; ++bl) {
            uint8_t* p = &tab[((size_t)v * (K / 32) + bl) * 34];
            const __half sc = __float2half(0.01f + 0.001f * (float)(g() % 50));
            std::memcpy(p, &sc, 2);
            for (int i = 0; i < 32; ++i) {
                const int8_t qv = (int8_t)((int)(g() % 255) - 127);
                p[2 + i] = (uint8_t)qv;
                full[(size_t)v * K + bl * 32 + i] = __half2float(sc) * (float)qv;
            }
        }
        const std::vector<int32_t> toks = {49, 0, 17, 17};
        std::vector<float> re((size_t)T * K);
        for (int t = 0; t < T; ++t) for (int i = 0; i < K; ++i) re[(size_t)t * K + i] = full[(size_t)toks[(size_t)t] * K + i];
        uint8_t* dt = d.up(tab); int32_t* dtk = d.up(toks);
        float* oe = d.make<float>((size_t)T * K);
        mg_embed(dt, true, dtk, oe, T, K, 0);
        bad += report("Q8_0 embedding rows", rel_err(d.down(oe, (size_t)T * K), re), 1e-6);
    }

    {   // Q8_0 weights times 7..16 activation rows: against the float product of the dequantized operands
        const int N = 70, K = 160;
        std::vector<uint8_t> w((size_t)N * (K / 32) * 34);
        std::vector<float> wf((size_t)N * K);
        for (int r = 0; r < N; ++r) for (int bl = 0; bl < K / 32; ++bl) {
            uint8_t* p = &w[((size_t)r * (K / 32) + bl) * 34];
            const __half sc = __float2half(0.005f + 0.0005f * (float)(g() % 40));
            std::memcpy(p, &sc, 2);
            for (int i = 0; i < 32; ++i) {
                const int8_t qv = (int8_t)((int)(g() % 255) - 127);
                p[2 + i] = (uint8_t)qv;
                wf[(size_t)r * K + bl * 32 + i] = __half2float(sc) * (float)qv;
            }
        }
        uint8_t* dw = d.up(w);
        double worst = 0.0;
        for (int M : {7, 8, 9, 12, 13, 16}) {
            auto a = rnd((size_t)M * K, g);
            std::vector<__nv_bfloat16> ab(a.size());
            for (size_t i = 0; i < a.size(); ++i) { ab[i] = __float2bfloat16(a[i]); a[i] = __bfloat162float(ab[i]); }
            __nv_bfloat16* da = d.up(ab);
            uint8_t* img = d.make<uint8_t>(strata::nemochonk::nc_act_img_col_bytes(K) * (size_t)M);
            float* c = d.make<float>((size_t)M * N);
            strata::nemochonk::nc_quant_bf16_to_act_img(da, img, M, K, 0);
            mg_q8_0_rows_f32(dw, img, c, M, N, K, 0);
            std::vector<float> ref((size_t)M * N);
            for (int m = 0; m < M; ++m) for (int r = 0; r < N; ++r) {
                double acc = 0.0;
                for (int i = 0; i < K; ++i) acc += (double)wf[(size_t)r * K + i] * a[(size_t)m * K + i];
                ref[(size_t)m * N + r] = (float)acc;
            }
            worst = std::max(worst, rel_err(d.down(c, (size_t)M * N), ref));
        }
        // the activations are rounded to 8 bits per block of 32 before the product
        bad += report("Q8_0 x 7..16 rows (int8)", worst, 2e-2);
    }
    {   // post-attention / post-FFN norm: x += rmsnorm(o) * w_post, then the next layer's input rmsnorm(x) * w_next
        const int N = 6656;
        double worst_x = 0.0, worst_h = 0.0;
        for (int M : {1, 3, 80}) {
            auto o = rnd((size_t)M * N, g), x0 = rnd((size_t)M * N, g), wp = rnd((size_t)N, g), wn = rnd((size_t)N, g);
            float* d_o = d.up(o); float* d_x = d.up(x0); float* d_wp = d.up(wp); float* d_wn = d.up(wn);
            __nv_bfloat16* d_h = d.make<__nv_bfloat16>((size_t)M * N);
            mg_post_norm(d_o, d_wp, 1e-6f, d_x, d_wn, 1e-6f, d_h, nullptr, M, N, 0);
            auto gx = d.down(d_x, (size_t)M * N);
            auto gh = d.down(d_h, (size_t)M * N);
            std::vector<float> rx((size_t)M * N), rh((size_t)M * N), fh((size_t)M * N);
            for (int m = 0; m < M; ++m) {
                double ss = 0.0, ss2 = 0.0;
                for (int i = 0; i < N; ++i) ss += (double)o[(size_t)m * N + i] * o[(size_t)m * N + i];
                const double rs = 1.0 / std::sqrt(ss / N + 1e-6);
                for (int i = 0; i < N; ++i) {
                    const size_t k = (size_t)m * N + i;
                    rx[k] = (float)(x0[k] + o[k] * rs * wp[(size_t)i]);
                    ss2 += (double)rx[k] * rx[k];
                }
                const double rs2 = 1.0 / std::sqrt(ss2 / N + 1e-6);
                for (int i = 0; i < N; ++i) {
                    const size_t k = (size_t)m * N + i;
                    rh[k] = (float)(rx[k] * rs2 * wn[(size_t)i]);
                    fh[k] = __bfloat162float(gh[k]);
                }
            }
            worst_x = std::max(worst_x, rel_err(gx, rx));
            worst_h = std::max(worst_h, rel_err(fh, rh));
        }
        bad += report("post norm: residual (1, 3, 80 rows)", worst_x, 1e-5);
        bad += report("post norm: next input (BF16)", worst_h, 5e-3);
    }
    {   // NVFP4 (GGUF type 40): random codes, scales UE4M3 0x28..0x47, per-row matrix scales in 3 parts
        const int N = 48, K = 3584, nb = K / 64;
        std::vector<uint8_t> w((size_t)N * nb * 36);
        std::uniform_int_distribution<int> byte(0, 255), sc(0x28, 0x47);
        for (size_t b = 0; b < (size_t)N * nb; ++b) {
            for (int s = 0; s < 4; ++s) w[b * 36 + s] = (uint8_t)sc(g);
            for (int j = 4; j < 36; ++j) w[b * 36 + j] = (uint8_t)byte(g);
        }
        std::vector<float> rs((size_t)N);
        for (int r = 0; r < N; ++r) rs[(size_t)r] = r < 16 ? 0.75f : (r < 32 ? 1.0f / 3.0f : 2.5f);
        std::vector<float> wf((size_t)N * K);
        for (int r = 0; r < N; ++r)
            strata::nemochonk::nc_dq::dequant_row_f32(strata::nemochonk::NcQuantType::NVFP4, w.data() + (size_t)r * nb * 36,
                                                      wf.data() + (size_t)r * K, K);
        const int MM = 16;
        auto af = rnd((size_t)MM * K, g);
        std::vector<__nv_bfloat16> ab(af.size());
        for (size_t i = 0; i < af.size(); ++i) { ab[i] = __float2bfloat16(af[i]); af[i] = __bfloat162float(ab[i]); }
        uint8_t* dg = d.up(w); float* drs = d.up(rs); __nv_bfloat16* da = d.up(ab);
        uint8_t* dw = d.make<uint8_t>(w.size());
        mg_nvfp4_to_fragment_order(dg, dw, N, K, 0);
        float* c = d.make<float>((size_t)MM * N);
        double worst = 0.0;
        std::vector<float> row0;
        bool same = true;
        for (int M : {1, 3, 8, 9, 16}) {
            mg_nvfp4_rows_f32(dw, drs, da, c, M, N, K, 0);
            auto got = d.down(c, (size_t)M * N);
            std::vector<float> ref((size_t)M * N);
            for (int m = 0; m < M; ++m) for (int r = 0; r < N; ++r) {
                double acc = 0.0;
                for (int i = 0; i < K; ++i) acc += (double)wf[(size_t)r * K + i] * af[(size_t)m * K + i];
                ref[(size_t)m * N + r] = (float)(acc * rs[(size_t)r]);
            }
            worst = std::max(worst, rel_err(got, ref));
            if (row0.empty()) row0.assign(got.begin(), got.begin() + N);
            else same = same && std::memcmp(row0.data(), got.data(), (size_t)N * sizeof(float)) == 0;
        }
        // weights and activations exact in BF16, FP32 accumulation
        bad += report("NVFP4 x 1..16 rows (BF16 MMA)", worst, 1e-5);
        bad += report("NVFP4 rows the same at every M", same ? 0.0 : 1.0, 0.0);
        {   // gate | up (rows 0..N/2-1 gate, N/2.. up), interleaved, the product ending in SwiGLU
            uint8_t* dil = d.make<uint8_t>(w.size());
            uint8_t* dfo = d.make<uint8_t>(w.size());
            mg_interleave8_rows(dg, dil, N, (size_t)nb * 36, 0);
            mg_nvfp4_to_fragment_order(dil, dfo, N, K, 0);
            std::vector<float> rsi((size_t)N);
            for (int p = 0; p < N; ++p) rsi[(size_t)p] = rs[(size_t)((p & 15) < 8 ? 0 : N / 2) + 8 * (p >> 4) + (p & 7)];
            float* drsi = d.up(rsi);
            __nv_bfloat16* hg = d.make<__nv_bfloat16>((size_t)MM * N / 2);
            double worst_g = 0.0;
            for (int M : {1, 9, 16}) {
                mg_nvfp4_rows_swiglu(dfo, drsi, da, hg, M, N, K, 0);
                auto got = d.down(hg, (size_t)M * N / 2);
                std::vector<float> gf(got.size()), ref(got.size());
                for (int m = 0; m < M; ++m) for (int f = 0; f < N / 2; ++f) {
                    double gt = 0.0, up = 0.0;
                    for (int i = 0; i < K; ++i) {
                        gt += (double)wf[(size_t)f * K + i] * af[(size_t)m * K + i];
                        up += (double)wf[(size_t)(f + N / 2) * K + i] * af[(size_t)m * K + i];
                    }
                    gt *= rs[(size_t)f];
                    up *= rs[(size_t)(f + N / 2)];
                    ref[(size_t)m * (N / 2) + f] = (float)(gt / (1.0 + std::exp(-gt)) * up);
                    gf[(size_t)m * (N / 2) + f] = __bfloat162float(got[(size_t)m * (N / 2) + f]);
                }
                worst_g = std::max(worst_g, rel_err(gf, ref));
            }
            // the output is rounded to BF16
            bad += report("NVFP4 gate | up -> SwiGLU (BF16)", worst_g, 5e-3);
        }
        __nv_bfloat16* wb = d.make<__nv_bfloat16>((size_t)N * K);
        mg_nvfp4_to_bf16(dw, wb, N, K, 0);
        auto hb = d.down(wb, (size_t)N * K);
        std::vector<float> gotw(hb.size());
        for (size_t i = 0; i < hb.size(); ++i) gotw[i] = __bfloat162float(hb[i]);
        bad += report("NVFP4 -> BF16 (exact)", rel_err(gotw, wf), 0.0);
        uint8_t* q8 = d.make<uint8_t>((size_t)N * (K / 32) * 34);
        mg_nvfp4_to_q8_0(dw, drs, q8, N, K, 0);
        auto hq = d.down(q8, (size_t)N * (K / 32) * 34);
        std::vector<float> gq((size_t)N * K), wref((size_t)N * K);
        for (int r = 0; r < N; ++r) {
            strata::nemochonk::nc_dq::dequant_row_f32(strata::nemochonk::NcQuantType::Q8_0, hq.data() + (size_t)r * (K / 32) * 34,
                                                      gq.data() + (size_t)r * K, K);
            for (int i = 0; i < K; ++i) wref[(size_t)r * K + i] = wf[(size_t)r * K + i] * rs[(size_t)r];
        }
        bad += report("NVFP4 -> Q8_0 copy (scale included)", rel_err(gq, wref), 1e-2);
    }
    if (!mg_fp4_gemm_available()) {
        std::printf("  W4A4 (FP4 tensor cores): not on this card or build, skipped\n");
    } else {   // W4A4: activations rounded to NVFP4 with a static global scale, products on the FP4 tensor cores
        const int N = 256, K = 1024, M = 200, nb = K / 64;
        const float gs = 0.02f;
        std::vector<uint8_t> w((size_t)N * nb * 36);
        std::uniform_int_distribution<int> byte(0, 255), sc(0x28, 0x47);
        for (size_t b = 0; b < (size_t)N * nb; ++b) {
            for (int s2 = 0; s2 < 4; ++s2) w[b * 36 + s2] = (uint8_t)sc(g);
            for (int j = 4; j < 36; ++j) w[b * 36 + j] = (uint8_t)byte(g);
        }
        std::vector<float> rs((size_t)N);
        for (int r = 0; r < N; ++r) rs[(size_t)r] = 0.5f + 0.01f * (float)(r % 7);
        std::vector<float> wf((size_t)N * K);
        for (int r = 0; r < N; ++r)
            strata::nemochonk::nc_dq::dequant_row_f32(strata::nemochonk::NcQuantType::NVFP4, w.data() + (size_t)r * nb * 36,
                                                      wf.data() + (size_t)r * K, K);
        auto af = rnd((size_t)M * K, g);
        std::vector<__nv_bfloat16> ab(af.size());
        for (size_t i = 0; i < af.size(); ++i) { ab[i] = __float2bfloat16(af[i]); af[i] = __bfloat162float(ab[i]); }
        __nv_bfloat16* da = d.up(ab);
        uint8_t* dq = d.make<uint8_t>((size_t)M * K / 2);
        uint8_t* ds = d.make<uint8_t>((size_t)M * K / 16);
        mg_quant_act_nvfp4(da, M, K, gs, dq, ds, 0);
        const auto hq = d.down(dq, (size_t)M * K / 2), hs = d.down(ds, (size_t)M * K / 16);
        // the activations as the tensor cores see them; the scales must be the rounded amax / (6 gs)
        static const float e2m1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        std::vector<float> aq((size_t)M * K);
        size_t scale_bad = 0;
        for (size_t G = 0; G < (size_t)M * K / 16; ++G) {
            __nv_fp8_e4m3 s8;
            s8.__x = hs[G];
            const float sd = (float)s8;
            float am = 0.0f;
            for (int j = 0; j < 16; ++j) am = std::max(am, std::fabs(af[G * 16 + (size_t)j]));
            if (__nv_fp8_e4m3(std::min(am / gs / 6.0f, 448.0f)).__x != hs[G]) ++scale_bad;
            for (int j = 0; j < 8; ++j) {
                const uint8_t b = hq[G * 8 + (size_t)j];
                const int lo = b & 15, hi = b >> 4;
                aq[G * 16 + (size_t)j] = (lo & 8 ? -1.0f : 1.0f) * e2m1[lo & 7] * sd * gs;
                aq[G * 16 + (size_t)j + 8] = (hi & 8 ? -1.0f : 1.0f) * e2m1[hi & 7] * sd * gs;
            }
        }
        bad += report("NVFP4 activations: block scales", (double)scale_bad, 0.0);
        bad += report("NVFP4 activations: round trip", rel_err(aq, af), 0.15);
        uint8_t* dg = d.up(w); float* drs = d.up(rs);
        uint8_t* dw = d.make<uint8_t>(w.size());
        mg_nvfp4_to_fragment_order(dg, dw, N, K, 0);
        float* y = d.make<float>((size_t)M * N);
        mg_fp4_gemm_f32(dw, drs, gs, dq, ds, y, M, N, K, 0);
        std::vector<float> ref((size_t)M * N);
        for (int m = 0; m < M; ++m) for (int r = 0; r < N; ++r) {
            double acc = 0.0;
            for (int i = 0; i < K; ++i) acc += (double)wf[(size_t)r * K + i] * aq[(size_t)m * K + i];
            ref[(size_t)m * N + r] = (float)(acc * rs[(size_t)r]);
        }
        bad += report("W4A4 product (FP4 tensor cores)", rel_err(d.down(y, (size_t)M * N), ref), 1e-5);
        uint8_t* dil = d.make<uint8_t>(w.size());
        mg_interleave8_rows(dg, dil, N, (size_t)nb * 36, 0);
        mg_nvfp4_to_fragment_order(dil, dw, N, K, 0);
        std::vector<float> rsi((size_t)N);
        for (int p2 = 0; p2 < N; ++p2) rsi[(size_t)p2] = rs[(size_t)((p2 & 15) < 8 ? 0 : N / 2) + 8 * (p2 >> 4) + (p2 & 7)];
        __nv_bfloat16* hg = d.make<__nv_bfloat16>((size_t)M * N / 2);
        mg_fp4_gemm_swiglu(dw, d.up(rsi), gs, dq, ds, hg, M, N, K, 0);
        const auto got = d.down(hg, (size_t)M * N / 2);
        std::vector<float> gf(got.size()), rg(got.size());
        for (int m = 0; m < M; ++m) for (int f = 0; f < N / 2; ++f) {
            const double gt = ref[(size_t)m * N + f], up = ref[(size_t)m * N + f + N / 2];
            rg[(size_t)m * (N / 2) + f] = (float)(gt / (1.0 + std::exp(-gt)) * up);
            gf[(size_t)m * (N / 2) + f] = __bfloat162float(got[(size_t)m * (N / 2) + f]);
        }
        bad += report("W4A4 gate | up -> SwiGLU (BF16)", rel_err(gf, rg), 5e-3);
        {   // a global scale per token (no static scale): the same product with token_scale[m]
            float* dt = d.make<float>((size_t)M);
            mg_quant_act_nvfp4_rows(da, M, K, dq, ds, dt, 0);
            const auto tq = d.down(dq, (size_t)M * K / 2), tsc = d.down(ds, (size_t)M * K / 16);
            const auto tt = d.down(dt, (size_t)M);
            std::vector<float> at((size_t)M * K);
            double tok_bad = 0.0;
            for (int m = 0; m < M; ++m) {
                float am = 0.0f;
                for (int i = 0; i < K; ++i) am = std::max(am, std::fabs(af[(size_t)m * K + i]));
                tok_bad = std::max(tok_bad, std::fabs((double)tt[(size_t)m] - am / (6.0 * 448.0)) / (am / (6.0 * 448.0)));
                for (int G = 0; G < K / 16; ++G) {
                    const size_t gi = (size_t)m * (K / 16) + (size_t)G;
                    __nv_fp8_e4m3 s8;
                    s8.__x = tsc[gi];
                    const float sd = (float)s8 * tt[(size_t)m];
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t b = tq[gi * 8 + (size_t)j];
                        at[gi * 16 + (size_t)j] = (b & 8 ? -1.0f : 1.0f) * e2m1[b & 7] * sd;
                        at[gi * 16 + (size_t)j + 8] = (b & 128 ? -1.0f : 1.0f) * e2m1[(b >> 4) & 7] * sd;
                    }
                }
            }
            bad += report("NVFP4 activations, per-token scale", tok_bad, 1e-6);
            bad += report("NVFP4 activations, per-token round trip", rel_err(at, af), 0.15);
            mg_nvfp4_to_fragment_order(dg, dw, N, K, 0);
            mg_fp4_gemm_f32(dw, drs, 0.0f, dq, ds, y, M, N, K, 0, dt);
            std::vector<float> rt((size_t)M * N);
            for (int m = 0; m < M; ++m) for (int r = 0; r < N; ++r) {
                double acc = 0.0;
                for (int i = 0; i < K; ++i) acc += (double)wf[(size_t)r * K + i] * at[(size_t)m * K + i];
                rt[(size_t)m * N + r] = (float)(acc * rs[(size_t)r]);
            }
            bad += report("W4A4 product, per-token scale", rel_err(d.down(y, (size_t)M * N), rt), 1e-5);
        }
    }
    if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("  a device error occurred\n"); ++bad; }
    return bad;
}

int main() {
    int bad = 0;
    bad += test_sampler();
    bad += test_kernels();
    std::printf(bad == 0 ? "mg_unit_test: all passed\n" : "mg_unit_test: FAILED\n");
    return bad != 0;
}
