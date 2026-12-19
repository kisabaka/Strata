// mg_kernels.cuh - Muse-Glimmer device kernels: embedding, norms, per-head QK norm + RoPE, attention, gate, SwiGLU.
// The quantized linear layers come from the NemoChonk kernel library (nc_linear_f32).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::muse_glimmer {

/// Token rows of a Q8_0 or F32 embedding table -> out [M][K] (float).
void mg_embed(const uint8_t* table, bool q8_0, const int32_t* toks, float* out, int M, int K, cudaStream_t s);

/// RMS norm of each row of x [M][N]: y = x / sqrt(mean(x^2) + eps) * w (w null: no weight).
/// Writes add + y to out_f32 (add null: y alone; out_f32 may alias add) and/or y to out_bf16; either may be null.
/// Which layout the `act` outputs below are written in. false (default): NemoChonk's activation image, for its row
/// kernels and mg_q8_0_rows_f32. true: the 36-byte Q8_1 blocks of Strata's main kernels (dense_i8_tc_mmvq).
/// Process-wide; set once after load.
void mg_set_act_q81(bool on);
/// Bytes one row of K values takes in the current layout.
size_t mg_act_col_bytes(int K);

/// act (optional): also write y, rounded to BF16, as a Q8_1 activation image (the layout of
/// nc_quant_bf16_to_act_img, one row per image column); N must then be a multiple of 32.
void mg_rmsnorm(const float* x, const float* w, float eps, const float* add, float* out_f32, __nv_bfloat16* out_bf16,
                int M, int N, cudaStream_t s, uint8_t* act = nullptr);

/// The end of one sub-block and the start of the next in one launch: x += rmsnorm(o) * w_post, then, when w_next
/// is given, h = rmsnorm(x) * w_next written as BF16 and / or as an activation image (either may be null).
void mg_post_norm(const float* o, const float* w_post, float eps_post, float* x, const float* w_next, float eps_next,
                  __nv_bfloat16* out_bf16, uint8_t* act, int M, int N, cudaStream_t s);

/// A tree batch of up to 16 rows: the rows are the nodes of a tree rooted at row 0, parents before children.
/// Row m is at position pos0 + depth[m] and may attend only to the context and to its own path from the root.
/// Its keys and values go to cache slot pos0 + m, as in a plain batch. All pointers are device memory.
struct MgTreeDev {
    const int32_t* depth;  ///< [M]
    const int32_t* anc;    ///< [M][16]: anc[m * 16 + d] = the row at depth d on m's path, d <= depth[m]
    __half* pk;            ///< scratch [16][32][HKV * D]
    __half* pv;            ///< scratch [16][32][HKV * D]
};

/// One layer's caches, for mg_tree_commit.
struct MgKvRef {
    __half* kc;
    __half* vc;
    int cap;
    int pad;
};

/// out[m] = the index of the largest of x[m][0 .. N), the lowest index among equals (as a host scan from 0 gives).
void mg_argmax_rows(const float* x, int M, int N, int32_t* out, cudaStream_t s);

/// After a tree batch at pos0: keep the path path[0] = 0, path[1..k] (row indices by depth) and move those rows'
/// keys and values to slots pos0 + 1 .. pos0 + k in every layer. tab [n_layers] and path are device memory.
void mg_tree_commit(const MgKvRef* tab, int n_layers, const int32_t* path, int64_t pos0, int k, int KD, cudaStream_t s);

/// Query heads, key heads and values of one layer in one launch: per-head norm (and RoPE) of the queries into
/// qh [M][H][D] half, of the keys into the key cache, and the values copied into the value cache.
/// a: M rows a_stride floats apart, with the queries at 0, the keys at k_off and the values at v_off.
void mg_qk_norm(const float* a, int a_stride, int k_off, int v_off, const float* wq, const float* wk, float eps,
                bool rope, float base, int64_t pos0, __half* qh, __half* kc, __half* vc, int cap, int M, int H, int HKV,
                int D, cudaStream_t s, const int32_t* depth = nullptr);

/// Per-head RMS norm with weight w [D], then RoPE (interleaved pairs, theta_j = pos * base^(-2j/D)) when rope.
/// x: M rows x_stride floats apart, each [H][D]; row m sits at position pos0 + m. Writes float to out_f32 [M][H][D] and/or half to the cache
/// out_h at slot (pos0 + m) % cap (cap 0: out_h is a plain [M][H][D] buffer); either may be null.
///
/// Caches hold `cap` positions as a ring: position p lives in slot p % cap. A global layer's cap is the context
/// length (no wrap); a sliding-window layer's is the window plus what one batch and a rollback need.
void mg_head_norm_rope(const float* x, int x_stride, const float* w, float eps, bool rope, float base, int64_t pos0,
                       float* out_f32, __half* out_h, int cap, int M, int H, int D, cudaStream_t s);

/// M rows of N floats, x_stride apart -> half, row m written to cache slot (pos0 + m) % cap.
void mg_store_half(const float* x, int x_stride, __half* dst, int64_t pos0, int cap, int M, int N, cudaStream_t s);

/// Causal attention for M query rows at positions pos0..pos0+M-1 against the cached keys / values
/// (kc, vc: [cap][HKV][D] half rings). Query head h reads KV head h / (H / HKV). window > 0: a query at p sees
/// positions p - window + 1 .. p; window 0: 0 .. p. scores: scratch for M * H * max_keys floats.
/// out [M][H][D] float.
void mg_attention(const float* q, const __half* kc, const __half* vc, int cap, float* out, float* scores,
                  int M, int H, int HKV, int D, int64_t pos0, int window, float scale, cudaStream_t s);

/// The same attention on tensor cores, without writing the scores out (see mg_kernels.cu). Needs 16 query heads
/// per key/value head and a head size of 128 or 32 (mg_attention_tc_ok), ring capacities that are multiples of
/// 16, and caches that hold only finite values. q: [M][H][D] half. part: scratch of mg_attention_tc_scratch
/// floats. A row in a batch of at most kMgAdaptiveRows gives the same bits whatever the batch.
bool mg_attention_tc_ok(int H, int HKV, int D);
size_t mg_attention_tc_scratch(int M, int HKV, int D);
/// gate (optional; M rows gate_stride floats apart): also write out * sigmoid(gate) as BF16 [M][H * D] and / or
/// as an activation image; `out` may then be null.
void mg_attention_tc(const __half* q, const __half* kc, const __half* vc, int cap, float* out, float* part,
                     int M, int H, int HKV, int D, int64_t pos0, int window, float scale, cudaStream_t s,
                     const float* gate = nullptr, int gate_stride = 0, __nv_bfloat16* out_bf16 = nullptr,
                     uint8_t* act = nullptr, const MgTreeDev* tree = nullptr);
constexpr int kMgAdaptiveRows = 16;

/// out = a * sigmoid(g), as BF16 for the next linear layer. a, out [M][N]; g: M rows g_stride floats apart.
void mg_gate_bf16(const float* a, const float* g, int g_stride, __nv_bfloat16* out, int M, int N, cudaStream_t s);

/// out = silu(gate) * up, as BF16 [M][N]. gate, up: M rows in_stride floats apart.
/// act (optional): also as an activation image; N must then be a multiple of 256. `out` may then be null.
void mg_swiglu_bf16(const float* gate, const float* up, int in_stride, __nv_bfloat16* out, int M, int N, cudaStream_t s,
                    uint8_t* act = nullptr);

/// Q8_0 weights [N][K] times M activation rows (7 <= M <= 16) by int8 dot products, for the small batches a
/// drafter's verify pass makes: the weights are read once, at close to the rate of a single row.
/// act_img: the rows as a Q8_1 activation image (nc_quant_bf16_to_act_img). C [M][N] float.
void mg_q8_0_rows_f32(const uint8_t* W, const uint8_t* act_img, float* C, int M, int N, int K, cudaStream_t s);
constexpr int kMgQ8RowsMax = 16;

/// logits = softcap * tanh(x * scale / softcap) (softcap 0: x * scale). In place, [n].
void mg_logit_finish(float* x, float scale, float softcap, int64_t n, cudaStream_t s);

}  // namespace strata::muse_glimmer
