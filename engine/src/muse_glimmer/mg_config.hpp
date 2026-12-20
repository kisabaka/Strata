// mg_config.hpp - Muse-Glimmer hyperparameters, read from GGUF metadata.
//
// Muse-Glimmer is a dense transformer: every layer is attention + SwiGLU FFN, with RMS norms before and after
// each sub-block. Most layers attend through a sliding window and use RoPE; the remaining "global" layers see the
// whole context and use no positional encoding. Which layer is which comes from the file.
#pragma once

#include "nc_gguf.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::muse_glimmer {

/// Metadata lookup by C string. Not inlined, so every key stays one whole NUL-terminated string in the binary
/// (inlined std::string construction splits literals into 16-byte pieces that the release symbol checks misread).
#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((noinline))
#endif
inline const strata::nemochonk::GgufMetaVal* mg_meta(const strata::nemochonk::NcGgufDir& g, const char* prefix,
                                                     const char* key) {
    std::string k(prefix);
    k += key;
    return g.get_meta(k);
}

/// True when a tensor is an [n_in, n_out] matrix. Files written by some converters pad the shape with 1s
/// ([6656, 202048, 1, 1]), so trailing 1s are ignored.
inline bool mg_is_matrix(const strata::nemochonk::GgufTensorInfo& ti, int64_t n_in, int64_t n_out) {
    size_t nd = ti.dims.size();
    while (nd > 2 && ti.dims[nd - 1] == 1) --nd;
    return nd == 2 && ti.dims[0] == n_in && ti.dims[1] == n_out;
}

struct MgConfig {
    int n_layer = 0;
    int n_embd = 0;
    int n_ff = 0;
    int n_head = 0;     ///< query heads
    int n_head_kv = 0;  ///< key / value heads (each serves n_head / n_head_kv query heads)
    int head_dim = 0;
    int n_vocab = 0;
    int n_swa = 0;      ///< sliding window: a position sees itself and the n_swa - 1 before it
    int n_ctx_train = 0;
    float rms_eps = 1e-5f;
    float post_eps = 1e-8f;  ///< the norms after attention and after the FFN use their own epsilon
    float rope_base = 10000.0f;
    float logit_scale = 1.0f;
    float softcap = 0.0f;    ///< 0: none
    std::vector<uint8_t> is_swa;  ///< per layer: 1 sliding window + RoPE, 0 global and no positional encoding
    int bos = -1, eos = -1, eot = -1;
    std::string name;

    int q_dim() const { return n_head * head_dim; }
    int kv_dim() const { return n_head_kv * head_dim; }

    bool load(const strata::nemochonk::NcGgufDir& g, std::string& err) {
        using strata::nemochonk::GgufMetaVal;
        const GgufMetaVal* a = mg_meta(g, "", "general.architecture");
        if (a == nullptr || a->str != "muse-glimmer") {
            err = "not a Muse-Glimmer GGUF (general.architecture is '" + (a ? a->str : std::string("missing")) + "')";
            return false;
        }
        const char* p = "muse-glimmer.";
        auto geti = [&](const char* k, int def) {
            const GgufMetaVal* v = mg_meta(g, p, k);
            return v ? (int)v->as_i64(def) : def;
        };
        auto getf = [&](const char* k, float def) {
            const GgufMetaVal* v = mg_meta(g, p, k);
            return v ? (float)v->as_f64(def) : def;
        };
        n_layer = geti("block_count", 0);
        n_embd = geti("embedding_length", 0);
        n_ff = geti("feed_forward_length", 0);
        n_head = geti("attention.head_count", 0);
        n_head_kv = geti("attention.head_count_kv", 0);
        head_dim = geti("attention.key_length", 0);
        n_swa = geti("attention.sliding_window", 0);
        n_ctx_train = geti("context_length", 0);
        rms_eps = getf("attention.layer_norm_rms_epsilon", 1e-5f);
        rope_base = getf("rope.freq_base_swa", getf("rope.freq_base", 10000.0f));
        logit_scale = getf("logit_scale", 1.0f);
        softcap = getf("final_logit_softcapping", 0.0f);
        if (const GgufMetaVal* n = mg_meta(g, "", "general.name")) name = n->str;
        if (const GgufMetaVal* v = mg_meta(g, "", "tokenizer.ggml.bos_token_id")) bos = (int)v->as_i64(-1);
        if (const GgufMetaVal* v = mg_meta(g, "", "tokenizer.ggml.eos_token_id")) eos = (int)v->as_i64(-1);
        if (const GgufMetaVal* v = mg_meta(g, "", "tokenizer.ggml.eot_token_id")) eot = (int)v->as_i64(-1);

        if (n_layer <= 0 || n_embd <= 0 || n_ff <= 0 || n_head <= 0 || n_head_kv <= 0 || head_dim <= 0) {
            err = "Muse-Glimmer GGUF is missing a size (layers, width, FFN, heads or head size)";
            return false;
        }
        if (n_head % n_head_kv != 0 || (head_dim & 1) != 0) {
            err = "unsupported Muse-Glimmer attention shape";
            return false;
        }
        if (geti("attention.value_length", head_dim) != head_dim) {
            err = "Muse-Glimmer key and value head sizes differ";
            return false;
        }

        is_swa.assign((size_t)n_layer, 0);
        const GgufMetaVal* pat = mg_meta(g, p, "attention.sliding_window_pattern");
        if (pat != nullptr && (int)pat->arr_i64.size() == n_layer) {
            for (int i = 0; i < n_layer; ++i) is_swa[(size_t)i] = pat->arr_i64[(size_t)i] != 0 ? 1 : 0;
        } else if (pat != nullptr && !pat->arr_i64.empty()) {
            err = "Muse-Glimmer sliding_window_pattern does not have one entry per layer";
            return false;
        } else {
            for (int i = 0; i < n_layer; ++i) is_swa[(size_t)i] = (i % 4) < 3 ? 1 : 0;  // three windowed layers, then a global one
        }
        if (n_swa <= 0) {
            for (auto& s : is_swa) s = 0;
        }

        const strata::nemochonk::GgufTensorInfo* te = g.find("token_embd.weight");
        if (te == nullptr || te->dims.size() < 2 || !mg_is_matrix(*te, n_embd, te->dims[1])) {
            err = "Muse-Glimmer GGUF has no usable token_embd.weight";
            return false;
        }
        n_vocab = (int)te->dims[1];
        return true;
    }
};

}  // namespace strata::muse_glimmer
