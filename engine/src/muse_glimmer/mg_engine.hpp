// mg_engine.hpp - Muse-Glimmer forward pass on one CUDA device.
#pragma once

#include "mg_config.hpp"
#include "nc_kernels.cuh"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::muse_glimmer {

struct MgLayer {
    /// Matrices that read the same input are stored as one, rows appended, so a pass is one multiply:
    ///   w_in  = attn_q | attn_gate | attn_k | attn_v   (2 * q_dim + 2 * kv_dim rows)
    ///   w_ff  = ffn_gate | ffn_up                       (2 * n_ff rows)
    strata::nemochonk::NcLinearWeight w_in, wo, w_ff, ffn_down;
    float* attn_norm = nullptr;
    float* post_attn_norm = nullptr;
    float* q_norm = nullptr;
    float* k_norm = nullptr;
    float* ffn_norm = nullptr;
    float* post_ffn_norm = nullptr;
    __half* kc = nullptr;  ///< keys   [cap][n_head_kv][head_dim], after norm and RoPE; position p in slot p % cap
    __half* vc = nullptr;  ///< values [cap][n_head_kv][head_dim]
    int cap = 0;           ///< positions the two caches hold: the context for a global layer, less for a windowed one
};

/// A tree batch for MgEngine::eval: rows 0 .. n - 1 are the nodes of a tree rooted at row 0 (the next position),
/// every parent before its children. parent[0] is -1. At most kMaxRows rows.
struct MgTree {
    static constexpr int kMaxRows = 16;
    int32_t parent[kMaxRows] = {};
};

class MgEngine {
  public:
    MgEngine() = default;
    ~MgEngine();
    MgEngine(const MgEngine&) = delete;
    MgEngine& operator=(const MgEngine&) = delete;

    /// Load a Muse-Glimmer GGUF onto `device`. n_ctx: the context length. chunk: most rows one eval takes.
    /// swa_keep: positions a sliding-window layer keeps beyond its window and one chunk, i.e. how far back
    /// truncate() can go beyond one chunk without starting over (see can_truncate).
    bool load(const std::string& path, int device, int n_ctx, int chunk, int swa_keep, std::string& err);

    /// Run `n` tokens at positions n_past .. n_past + n - 1 (n <= chunk) and advance n_past.
    /// logits_rows: 0 none, 1 the last row, n every row. The logits are then on the host, see logits().
    /// tree (optional, n <= MgTree::kMaxRows, logits for every row): the rows are a tree of candidate
    /// continuations instead of a sequence; row r sits one position after its parent and sees only the context and
    /// its own path, so its logits are those it would get as the last token of that path. Follow with commit_tree.
    bool eval(const int32_t* toks, int n, int logits_rows, std::string& err, const MgTree* tree = nullptr);

    /// After a tree eval: keep the path path[0] = 0, path[1], .. path[k] (row indices, each the child of the one
    /// before) and drop the other rows. The engine then stands k + 1 positions after where the tree started, and
    /// the kept rows' taps are rows 0 .. k of taps().
    bool commit_tree(const int32_t* path, int k, std::string& err);

    /// True when the engine can continue from position `pos` (<= n_past): the sliding-window layers keep only
    /// their recent positions, so after a long run an old position can be reached again only from 0.
    bool can_truncate(int64_t pos) const {
        if (pos <= 0 || pos >= n_past_) return true;
        const int64_t first_needed = pos - cfg_.n_swa + 1;
        return (first_needed < 0 ? 0 : first_needed) >= ring_lo_;
    }
    /// Forget everything at and after position `pos`. When can_truncate(pos) is false this goes back to 0.
    void truncate(int64_t pos) {
        if (pos >= n_past_) return;
        if (pos <= 0 || !can_truncate(pos)) { n_past_ = 0; ring_lo_ = 0; return; }
        n_past_ = pos;
    }
    uint64_t kv_bytes() const { return kv_bytes_; }

    /// Feature taps for a drafter: after each eval the residual stream as it leaves every layer in `layers`
    /// (0-based) is in taps(), row r of the eval at taps() + r * n_taps() * n_embd, one n_embd slice per layer
    /// in the order given. Call once, after load.
    bool set_taps(const std::vector<int>& layers, std::string& err);
    float* taps() const { return taps_; }
    int n_taps() const { return (int)tap_layers_.size(); }
    /// The raw rows of the token embedding (no norm) for `n` token ids on the device -> out [n][n_embd].
    void embed_raw(const int32_t* toks_dev, int n, float* out, cudaStream_t s) const;
    /// The output head as Q8_0 blocks, n_vocab rows of n_embd: the file's own when it stores Q8_0; for an NVFP4
    /// head a Q8_0 copy made on the first call (for the drafter, which reads the head as Q8_0). Null otherwise,
    /// or when the copy does not fit.
    const uint8_t* head_q8();
    /// An NVFP4 head for the drafter without a Q8_0 copy: prepare_draft_head() once (allocates a BF16 scratch of
    /// 16 rows), then draft_head() writes logits [rows][n_vocab] (FP32, the matrix scale applied, no logit scale or
    /// softcap) from FP32 rows x [rows][n_embd], rows <= 16, on stream s.
    const void* head_raw() const { return head_.raw; }
    bool head_is_nvfp4() const { return head_.qtype == strata::nemochonk::NcQuantType::NVFP4; }
    bool prepare_draft_head(std::string& err);
    void draft_head(const float* x, int rows, float* logits, cudaStream_t s);
    cudaStream_t stream() const { return stream_; }

    /// Per-stage timing: when on, eval() waits for the device after every stage and adds up the time per stage
    /// (slower overall; for finding where the time goes).
    enum Stage { kStEmbed, kStNorm, kStLinAttn, kStHeadNorm, kStAttention, kStGate, kStLinOut, kStLinFfn, kStSwiglu,
                 kStLinDown, kStHead, kStCount };
    /// Use the plain reference attention kernels instead of the tensor-core ones (for tests).
    void set_reference_attention(bool on) { attn_ref_ = on; }
    void set_profile(bool on) { profile_ = on; for (double& t : stage_ms_) t = 0.0; }
    const double* stage_ms() const { return stage_ms_; }
    static const char* stage_name(int s);

    const MgConfig& config() const { return cfg_; }
    int64_t n_past() const { return n_past_; }
    int n_ctx() const { return n_ctx_; }
    int chunk() const { return chunk_; }
    /// The rows eval() asked for, [logits_rows][n_vocab].
    const std::vector<float>& logits() const { return logits_; }
    /// Greedy decoding needs only each row's best token: when on, eval() finds it on the device, leaves logits()
    /// empty and fills best() with one token per row asked for (the token a scan of that row's logits would give).
    void set_best_only(bool on) { best_only_ = on; }
    const std::vector<int32_t>& best() const { return best_; }
    uint64_t weight_bytes() const { return weight_bytes_; }

  private:
    /// Load the named matrices (all n_in wide, the same format) as one, rows appended in the order given. glu (two
    /// equal parts, gate then up): an NVFP4 matrix gets its rows interleaved by 8 (mg_interleave8_rows) so its
    /// product can end in SwiGLU.
    bool load_linear(const strata::nemochonk::NcGgufDir& g, const std::vector<std::string>& names,
                     const std::vector<int>& n_outs, int n_in, strata::nemochonk::NcLinearWeight& w, std::string& err,
                     bool glu = false);
    bool ff_glu_ = false;  ///< the FFN gate | up matrices are NVFP4 with interleaved rows
    /// Prompt batches run the FFN W4A4 on the FP4 tensor cores (NVFP4 file with `.input_scale`, sm_120a build and card;
    /// STRATA_MG_W4A4=0 keeps BF16): activations rounded with the release's static input scales.
    bool ff_w4a4_ = false;
    /// The attention's input and output products W4A4 too, with a global scale per token (no static scale in the
    /// file); STRATA_MG_W4A4_ATTN=0 keeps them BF16.
    bool attn_w4a4_ = false;
    float* tok_scale_ = nullptr;  ///< [chunk] the per-token global scales of the attention's W4A4 inputs
    std::unordered_map<const void*, float> nvfp4_in_scale_;
    std::unordered_map<const void*, float> nvfp4_one_scale_;
    int sm_ = 0;  ///< the device's compute capability, major * 10 + minor  ///< the matrix scale, when every row has the same one  ///< an NVFP4 matrix's `.input_scale`, by its weights
    uint8_t* act_q_ = nullptr;   ///< W4A4 activation codes [chunk][max(E, F) / 2]
    uint8_t* act_s_ = nullptr;   ///< and their scales [chunk][max(E, F) / 16]
    bool load_vec(const strata::nemochonk::NcGgufDir& g, const std::string& name, int n, float*& dst, std::string& err);
    void linear(const __nv_bfloat16* a, const strata::nemochonk::NcLinearWeight& w, float* c, int m);
    void linear_img(const uint8_t* img, const strata::nemochonk::NcLinearWeight& w, float* c, int m);

    MgConfig cfg_;
    int device_ = 0;
    int n_ctx_ = 0;
    int chunk_ = 0;
    int64_t n_past_ = 0;
    int64_t ring_lo_ = 0;   ///< lowest position every sliding-window cache still holds
    int swa_cap_ = 0;       ///< cache capacity of a sliding-window layer
    uint64_t weight_bytes_ = 0;
    uint64_t kv_bytes_ = 0;

    std::vector<MgLayer> layers_;
    uint8_t* tok_embd_ = nullptr;
    bool tok_embd_q8_ = true;
    strata::nemochonk::NcLinearWeight head_;
    float* out_norm_ = nullptr;

    cublasHandle_t cublas_ = nullptr;
    cudaStream_t stream_ = nullptr;
    std::vector<void*> owned_;  ///< every device allocation, freed in the destructor

    // work buffers, sized for `chunk` rows
    int32_t* d_toks_ = nullptr;
    float* x_ = nullptr;            ///< residual stream [chunk][n_embd]
    __nv_bfloat16* h_bf_ = nullptr; ///< normed input of a sub-block [chunk][n_embd]
    float* a_in_ = nullptr;         ///< w_in's output [chunk][2 * q_dim + 2 * kv_dim]: q | gate | k | v
    float* q_ = nullptr;            ///< [chunk][q_dim] (reference attention only)
    __half* qh_ = nullptr;          ///< queries after norm and RoPE, for the tensor-core attention
    float* att_part_ = nullptr;     ///< its per-split results
    bool attn_tc_ = false;          ///< the shape allows the tensor-core attention
    float* att_ = nullptr;          ///< [chunk][q_dim]
    __nv_bfloat16* att_bf_ = nullptr;
    float* o_ = nullptr;            ///< [chunk][n_embd]
    float* a_ff_ = nullptr;         ///< w_ff's output [chunk][2 * n_ff]: gate | up
    __nv_bfloat16* ff_bf_ = nullptr;
    float* scores_ = nullptr;
    size_t scores_elems_ = 0;
    __nv_bfloat16* lin_scratch_ = nullptr;
    size_t lin_scratch_elems_ = 0;
    uint8_t* act_scratch_ = nullptr;
    // tree batches
    int32_t* d_tree_ = nullptr;     ///< device: depth [16], anc [16][16], path [16]
    __half* tree_k_ = nullptr;      ///< [16][32][kv_dim], a row's own last key tiles
    __half* tree_v_ = nullptr;
    void* d_kv_tab_ = nullptr;      ///< MgKvRef per layer
    int32_t h_tree_[16 + 256 + 16] = {};
    int64_t tree_pos0_ = -1;        ///< where the last tree eval started, -1: none pending
    int tree_n_ = 0;
    float* taps_ = nullptr;         ///< [chunk][n_taps][n_embd], see set_taps
    std::vector<int> tap_layers_;
    std::vector<int> tap_of_layer_; ///< per layer: its slot in a taps row, or -1
    float* d_logits_ = nullptr;     ///< [kLogitRows][n_vocab]
    std::vector<float> logits_;
    std::unordered_map<const void*, float*> nvfp4_scale_;  ///< an NVFP4 matrix's per-row scales, by its weights
    uint8_t* head_q8_copy_ = nullptr;
    __nv_bfloat16* draft_bf_ = nullptr;  ///< draft_head's BF16 rows
    int32_t* d_best_ = nullptr;     ///< [kLogitRows]
    std::vector<int32_t> best_;
    bool best_only_ = false;

    bool attn_ref_ = false;
    bool tc_lin_ = false;         ///< small batches use Strata's int8 tensor-core kernel (and its Q8_1 activations)
    bool tc_lin_failed_ = false;
    bool all_q8_ = true;   ///< every matrix is Q8_0: small batches can run on activation images end to end
    bool profile_ = false;
    double stage_ms_[kStCount] = {};
    double stage_t0_ = 0.0;
    void mark(Stage st);

    static constexpr int kSmallRows = 6;   ///< rows NemoChonk's quantized row kernels take in one call
    static constexpr int kLogitRows = 16;  ///< rows of logits computed per pass over the output head
};

}  // namespace strata::muse_glimmer
