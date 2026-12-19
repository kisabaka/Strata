// mg_engine.hpp - Muse-Glimmer forward pass on one CUDA device.
#pragma once

#include "mg_config.hpp"
#include "nc_kernels.cuh"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::muse_glimmer {

struct MgLayer {
    strata::nemochonk::NcLinearWeight wq, wk, wv, wo, wgate, ffn_up, ffn_gate, ffn_down;
    float* attn_norm = nullptr;
    float* post_attn_norm = nullptr;
    float* q_norm = nullptr;
    float* k_norm = nullptr;
    float* ffn_norm = nullptr;
    float* post_ffn_norm = nullptr;
    __half* kc = nullptr;  ///< keys   [n_ctx][n_head_kv][head_dim], after norm and RoPE
    __half* vc = nullptr;  ///< values [n_ctx][n_head_kv][head_dim]
};

class MgEngine {
  public:
    MgEngine() = default;
    ~MgEngine();
    MgEngine(const MgEngine&) = delete;
    MgEngine& operator=(const MgEngine&) = delete;

    /// Load a Muse-Glimmer GGUF onto `device`. n_ctx: positions the KV cache holds. chunk: most rows one eval takes.
    bool load(const std::string& path, int device, int n_ctx, int chunk, std::string& err);

    /// Run `n` tokens at positions n_past .. n_past + n - 1 (n <= chunk) and advance n_past.
    /// logits_rows: 0 none, 1 the last row, n every row. The logits are then on the host, see logits().
    bool eval(const int32_t* toks, int n, int logits_rows, std::string& err);

    /// Forget everything at and after position `pos`.
    void truncate(int64_t pos) { if (pos < n_past_) n_past_ = pos < 0 ? 0 : pos; }

    const MgConfig& config() const { return cfg_; }
    int64_t n_past() const { return n_past_; }
    int n_ctx() const { return n_ctx_; }
    int chunk() const { return chunk_; }
    /// The rows eval() asked for, [logits_rows][n_vocab].
    const std::vector<float>& logits() const { return logits_; }
    uint64_t weight_bytes() const { return weight_bytes_; }

  private:
    bool load_linear(const strata::nemochonk::NcGgufDir& g, const std::string& name, int n_in, int n_out,
                     strata::nemochonk::NcLinearWeight& w, std::string& err);
    bool load_vec(const strata::nemochonk::NcGgufDir& g, const std::string& name, int n, float*& dst, std::string& err);
    void linear(const __nv_bfloat16* a, const strata::nemochonk::NcLinearWeight& w, float* c, int m);

    MgConfig cfg_;
    int device_ = 0;
    int n_ctx_ = 0;
    int chunk_ = 0;
    int64_t n_past_ = 0;
    uint64_t weight_bytes_ = 0;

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
    float* q_ = nullptr;            ///< [chunk][q_dim]
    float* kv_ = nullptr;           ///< [chunk][kv_dim]
    float* g_ = nullptr;            ///< gate [chunk][q_dim]
    float* att_ = nullptr;          ///< [chunk][q_dim]
    __nv_bfloat16* att_bf_ = nullptr;
    float* o_ = nullptr;            ///< [chunk][n_embd]
    float* up_ = nullptr;           ///< [chunk][n_ff]
    float* gate_ = nullptr;         ///< [chunk][n_ff]
    __nv_bfloat16* ff_bf_ = nullptr;
    float* scores_ = nullptr;
    size_t scores_elems_ = 0;
    __nv_bfloat16* lin_scratch_ = nullptr;
    size_t lin_scratch_elems_ = 0;
    uint8_t* act_scratch_ = nullptr;
    float* d_logits_ = nullptr;     ///< [kLogitRows][n_vocab]
    std::vector<float> logits_;

    static constexpr int kSmallRows = 6;   ///< rows NemoChonk's quantized row kernels take in one call
    static constexpr int kLogitRows = 16;  ///< rows of logits computed per pass over the output head
};

}  // namespace strata::muse_glimmer
