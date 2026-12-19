// mg_engine.cu - see mg_engine.hpp.
#include "mg_engine.hpp"
#include "mg_kernels.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace strata::muse_glimmer {

using strata::nemochonk::GgufTensorInfo;
using strata::nemochonk::NcGgufDir;
using strata::nemochonk::NcLinearWeight;
using strata::nemochonk::NcQuantType;

namespace {

template <typename T>
bool dev_alloc(T*& p, size_t elems, std::vector<void*>& owned, std::string& err, const char* what, bool zero = false) {
    void* v = nullptr;
    if (cudaMalloc(&v, elems * sizeof(T)) != cudaSuccess) {
        err = std::string("out of device memory for ") + what;
        return false;
    }
    if (zero) cudaMemset(v, 0, elems * sizeof(T));
    owned.push_back(v);
    p = static_cast<T*>(v);
    return true;
}

}  // namespace

const char* MgEngine::stage_name(int s) {
    static const char* const names[kStCount] = {"embedding", "norms", "attention q/k/v/gate matrices", "QK norm + RoPE + cache write",
                                                 "attention", "attention gate", "attention output matrix", "FFN up + gate matrices",
                                                 "SwiGLU", "FFN down matrix", "output head + logits to host"};
    return s >= 0 && s < kStCount ? names[s] : "?";
}

// Charge the time since the last mark to `st` (profiling only: waits for the device).
void MgEngine::mark(Stage st) {
    if (!profile_) return;
    cudaStreamSynchronize(stream_);
    const double now = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    stage_ms_[st] += now - stage_t0_;
    stage_t0_ = now;
}

MgEngine::~MgEngine() {
    if (cublas_ != nullptr) cublasDestroy(cublas_);
    for (void* p : owned_) cudaFree(p);
    if (stream_ != nullptr) cudaStreamDestroy(stream_);
}

bool MgEngine::load_linear(const NcGgufDir& g, const std::vector<std::string>& names, const std::vector<int>& n_outs,
                           int n_in, NcLinearWeight& w, std::string& err) {
    size_t total = 0;
    int rows = 0;
    NcQuantType qt = NcQuantType::UNKNOWN;
    for (size_t i = 0; i < names.size(); ++i) {
        const GgufTensorInfo* ti = g.find(names[i]);
        if (ti == nullptr) {
            err = "missing tensor " + names[i];
            return false;
        }
        if (!mg_is_matrix(*ti, n_in, n_outs[i])) {
            err = "unexpected shape for " + names[i];
            return false;
        }
        if (ti->qtype == NcQuantType::UNKNOWN) {
            err = "unsupported weight format in " + names[i] + " (GGUF type " + std::to_string(ti->gguf_type) + ")";
            return false;
        }
        if (i == 0) qt = ti->qtype;
        if (ti->qtype != qt) {
            err = names[i] + " and " + names[0] + " are stored in different formats; this engine needs them alike";
            return false;
        }
        total += (size_t)ti->nbytes;
        rows += n_outs[i];
    }
    uint8_t* dev = nullptr;
    if (!dev_alloc(dev, total, owned_, err, names[0].c_str())) return false;
    size_t off = 0;
    std::vector<uint8_t> host;
    for (const std::string& name : names) {
        const GgufTensorInfo* ti = g.find(name);
        host.resize((size_t)ti->nbytes);
        if (!g.read_tensor(name, host.data(), host.size(), err)) return false;
        if (cudaMemcpy(dev + off, host.data(), host.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "upload failed for " + name;
            return false;
        }
        off += host.size();
    }
    weight_bytes_ += total;
    w = NcLinearWeight{};
    w.qtype = qt;
    w.N = rows;
    w.K = n_in;
    if (qt == NcQuantType::BF16) w.bf16 = reinterpret_cast<__nv_bfloat16*>(dev);
    else w.raw = dev;
    return true;
}

bool MgEngine::load_vec(const NcGgufDir& g, const std::string& name, int n, float*& dst, std::string& err) {
    std::vector<float> v;
    if (!g.read_tensor_f32(name, v, err)) {
        if (err.empty()) err = "missing tensor " + name;
        return false;
    }
    if ((int)v.size() != n) {
        err = "unexpected size for " + name;
        return false;
    }
    if (!dev_alloc(dst, (size_t)n, owned_, err, name.c_str())) return false;
    cudaMemcpy(dst, v.data(), (size_t)n * sizeof(float), cudaMemcpyHostToDevice);
    return true;
}

bool MgEngine::load(const std::string& path, int device, int n_ctx, int chunk, int swa_keep, std::string& err) {
    NcGgufDir g;
    if (!g.open(path, err)) return false;
    if (!cfg_.load(g, err)) return false;
    if (cudaSetDevice(device) != cudaSuccess) {
        err = "cannot select CUDA device " + std::to_string(device);
        return false;
    }
    device_ = device;
    n_ctx_ = n_ctx;
    chunk_ = std::max(1, std::min(chunk, n_ctx));
    cudaStreamCreate(&stream_);
    if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) {
        err = "cuBLAS failed to start (out of device memory?)";
        return false;
    }

    const int E = cfg_.n_embd, F = cfg_.n_ff, Q = cfg_.q_dim(), KD = cfg_.kv_dim(), D = cfg_.head_dim;
    // A windowed layer reads the window behind each row of a batch, written before it attends: window + chunk
    // positions are live at once. swa_keep more let a reply be rolled back that far without starting over.
    // Capacities are multiples of 16: the tensor-core attention reads the caches in tiles of 16 positions.
    const int ctx_cap = (n_ctx_ + 15) / 16 * 16;
    swa_cap_ = (int)std::min<int64_t>(ctx_cap, ((int64_t)cfg_.n_swa + chunk_ + std::max(0, swa_keep) + 15) / 16 * 16);
    attn_tc_ = mg_attention_tc_ok(cfg_.n_head, cfg_.n_head_kv, D);

    {   // token embedding: kept in its file format, rows are read one token at a time
        const GgufTensorInfo* ti = g.find("token_embd.weight");
        if (ti->qtype != NcQuantType::Q8_0 && ti->qtype != NcQuantType::F32) {
            err = "token_embd.weight must be Q8_0 or F32 for now";
            return false;
        }
        tok_embd_q8_ = ti->qtype == NcQuantType::Q8_0;
        std::vector<uint8_t> host((size_t)ti->nbytes);
        if (!g.read_tensor("token_embd.weight", host.data(), host.size(), err)) return false;
        if (!dev_alloc(tok_embd_, host.size(), owned_, err, "token_embd.weight")) return false;
        cudaMemcpy(tok_embd_, host.data(), host.size(), cudaMemcpyHostToDevice);
        weight_bytes_ += host.size();
    }
    if (!load_linear(g, {"output.weight"}, {cfg_.n_vocab}, E, head_, err)) return false;
    if (!load_vec(g, "output_norm.weight", E, out_norm_, err)) return false;

    layers_.resize((size_t)cfg_.n_layer);
    for (int il = 0; il < cfg_.n_layer; ++il) {
        MgLayer& l = layers_[(size_t)il];
        const std::string p = "blk." + std::to_string(il) + ".";
        if (!load_vec(g, p + "attn_norm.weight", E, l.attn_norm, err)) return false;
        if (!load_vec(g, p + "post_attention_norm.weight", E, l.post_attn_norm, err)) return false;
        if (!load_linear(g, {p + "attn_q.weight", p + "attn_gate.weight", p + "attn_k.weight", p + "attn_v.weight"},
                         {Q, Q, KD, KD}, E, l.w_in, err)) return false;
        if (!load_linear(g, {p + "attn_output.weight"}, {E}, Q, l.wo, err)) return false;
        if (!load_vec(g, p + "attn_q_norm.weight", D, l.q_norm, err)) return false;
        if (!load_vec(g, p + "attn_k_norm.weight", D, l.k_norm, err)) return false;
        if (!load_vec(g, p + "ffn_norm.weight", E, l.ffn_norm, err)) return false;
        if (!load_vec(g, p + "post_ffw_norm.weight", E, l.post_ffn_norm, err)) return false;
        if (!load_linear(g, {p + "ffn_gate.weight", p + "ffn_up.weight"}, {F, F}, E, l.w_ff, err)) return false;
        if (!load_linear(g, {p + "ffn_down.weight"}, {E}, F, l.ffn_down, err)) return false;
        l.cap = cfg_.is_swa[(size_t)il] != 0 ? swa_cap_ : ctx_cap;
        // zeroed: a masked key of a boundary tile must multiply a finite value
        if (!dev_alloc(l.kc, (size_t)l.cap * KD, owned_, err, "the key cache", true)) return false;
        if (!dev_alloc(l.vc, (size_t)l.cap * KD, owned_, err, "the value cache", true)) return false;
        kv_bytes_ += (uint64_t)2 * l.cap * KD * sizeof(__half);
    }

    const size_t C = (size_t)chunk_;
    if (!dev_alloc(d_toks_, C, owned_, err, "work buffers")) return false;
    if (!dev_alloc(x_, C * E, owned_, err, "work buffers")) return false;
    if (!dev_alloc(h_bf_, C * E, owned_, err, "work buffers")) return false;
    const int NIN = 2 * Q + 2 * KD;
    if (!dev_alloc(a_in_, C * NIN, owned_, err, "work buffers")) return false;
    if (!attn_tc_ && !dev_alloc(q_, C * Q, owned_, err, "work buffers")) return false;
    if (attn_tc_) {
        if (!dev_alloc(qh_, C * Q, owned_, err, "work buffers")) return false;
        const size_t part = std::max(mg_attention_tc_scratch(chunk_, cfg_.n_head_kv, D),
                                     mg_attention_tc_scratch(std::min(chunk_, kMgAdaptiveRows), cfg_.n_head_kv, D));
        if (!dev_alloc(att_part_, part, owned_, err, "the attention scratch")) return false;
    }
    if (!dev_alloc(att_, C * Q, owned_, err, "work buffers")) return false;
    if (!dev_alloc(att_bf_, C * Q, owned_, err, "work buffers")) return false;
    if (!dev_alloc(o_, C * E, owned_, err, "work buffers")) return false;
    if (!dev_alloc(a_ff_, C * 2 * F, owned_, err, "work buffers")) return false;
    if (!dev_alloc(ff_bf_, C * F, owned_, err, "work buffers")) return false;

    // attention scores: rows of one eval are attended in groups that fit this scratch
    const size_t per_row_global = (size_t)cfg_.n_head * (size_t)n_ctx_;
    scores_elems_ = std::max(per_row_global, std::min<size_t>(C * per_row_global, (size_t)1 << 28));
    if (!dev_alloc(scores_, scores_elems_, owned_, err, "the attention scratch")) return false;

    // dense batches dequantize one matrix at a time into this scratch (the vocabulary head only ever sees small batches)
    const size_t max_nk = (size_t)2 * F * E;  // w_ff, the largest
    lin_scratch_elems_ = max_nk + C * ((size_t)2 * F + E);
    if (!dev_alloc(lin_scratch_, lin_scratch_elems_, owned_, err, "the dequantize scratch")) return false;
    if (!dev_alloc(act_scratch_, strata::nemochonk::nc_act_img_col_bytes(std::max(F, std::max(E, Q))) * 16, owned_, err,
                   "the activation scratch")) return false;
    if (!dev_alloc(d_logits_, (size_t)kLogitRows * cfg_.n_vocab, owned_, err, "the logits")) return false;
    return true;
}

void MgEngine::linear(const __nv_bfloat16* a, const NcLinearWeight& w, float* c, int m) {
    if (m > kSmallRows && m <= kMgQ8RowsMax && w.qtype == NcQuantType::Q8_0) {
        // verify-sized batches: int8 rows, the weights are read once (the general path would dequantize the matrix)
        strata::nemochonk::nc_quant_bf16_to_act_img(a, act_scratch_, m, w.K, stream_);
        mg_q8_0_rows_f32(w.raw, act_scratch_, c, m, w.N, w.K, stream_);
        return;
    }
    strata::nemochonk::nc_linear_f32(cublas_, a, w, c, m, lin_scratch_, stream_, nullptr, act_scratch_, lin_scratch_elems_);
}

bool MgEngine::eval(const int32_t* toks, int n, int logits_rows, std::string& err) {
    if (n <= 0 || n > chunk_) {
        err = "eval takes 1.." + std::to_string(chunk_) + " tokens";
        return false;
    }
    if (n_past_ + n > n_ctx_) {
        err = "context is full";
        return false;
    }
    for (int i = 0; i < n; ++i) {
        if (toks[i] < 0 || toks[i] >= cfg_.n_vocab) {
            err = "token id out of range";
            return false;
        }
    }
    const int E = cfg_.n_embd, F = cfg_.n_ff, Q = cfg_.q_dim(), KD = cfg_.kv_dim(), D = cfg_.head_dim;
    const int H = cfg_.n_head, HKV = cfg_.n_head_kv;
    const int NIN = 2 * Q + 2 * KD;
    const float att_scale = 1.0f / std::sqrt((float)D);
    const bool tc = attn_tc_ && !attn_ref_;
    cudaStream_t s = stream_;

    if (profile_) {
        cudaStreamSynchronize(s);
        stage_t0_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    cudaMemcpyAsync(d_toks_, toks, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    mg_embed(tok_embd_, tok_embd_q8_, d_toks_, o_, n, E, s);
    mg_rmsnorm(o_, nullptr, cfg_.rms_eps, nullptr, x_, nullptr, n, E, s);
    mark(kStEmbed);

    for (int il = 0; il < cfg_.n_layer; ++il) {
        const MgLayer& l = layers_[(size_t)il];
        const bool swa = cfg_.is_swa[(size_t)il] != 0;

        // attention
        mg_rmsnorm(x_, l.attn_norm, cfg_.rms_eps, nullptr, nullptr, h_bf_, n, E, s);
        mark(kStNorm);
        linear(h_bf_, l.w_in, a_in_, n);  // q | gate | k | v
        mark(kStLinAttn);
        const float* a_gate = a_in_ + Q;
        const float* a_k = a_in_ + 2 * Q;
        const float* a_v = a_in_ + 2 * Q + KD;
        mg_head_norm_rope(a_in_, NIN, l.q_norm, cfg_.rms_eps, swa, cfg_.rope_base, n_past_, tc ? nullptr : q_, tc ? qh_ : nullptr, 0, n, H, D, s);
        mg_head_norm_rope(a_k, NIN, l.k_norm, cfg_.rms_eps, swa, cfg_.rope_base, n_past_, nullptr, l.kc, l.cap, n, HKV, D, s);
        mg_store_half(a_v, NIN, l.vc, n_past_, l.cap, n, KD, s);
        mark(kStHeadNorm);

        const int window = swa ? cfg_.n_swa : 0;
        if (tc) mg_attention_tc(qh_, l.kc, l.vc, l.cap, att_, att_part_, n, H, HKV, D, n_past_, window, att_scale, s);
        for (int r0 = tc ? n : 0; r0 < n;) {
            // rows r0.. as long as their score rows fit the scratch
            const int64_t last_all = n_past_ + n - 1;
            const size_t keys = (size_t)(window > 0 ? std::min<int64_t>(last_all + 1, window) : last_all + 1);
            const int fit = (int)std::max<size_t>(1, scores_elems_ / ((size_t)H * keys));
            const int rows = std::min(n - r0, fit);
            mg_attention(q_ + (size_t)r0 * Q, l.kc, l.vc, l.cap, att_ + (size_t)r0 * Q, scores_, rows, H, HKV, D,
                         n_past_ + r0, window, att_scale, s);
            r0 += rows;
        }
        mark(kStAttention);
        mg_gate_bf16(att_, a_gate, NIN, att_bf_, n, Q, s);
        mark(kStGate);
        linear(att_bf_, l.wo, o_, n);
        mark(kStLinOut);
        mg_rmsnorm(o_, l.post_attn_norm, cfg_.post_eps, x_, x_, nullptr, n, E, s);

        // feed-forward
        mg_rmsnorm(x_, l.ffn_norm, cfg_.rms_eps, nullptr, nullptr, h_bf_, n, E, s);
        mark(kStNorm);
        linear(h_bf_, l.w_ff, a_ff_, n);  // gate | up
        mark(kStLinFfn);
        mg_swiglu_bf16(a_ff_, a_ff_ + F, 2 * F, ff_bf_, n, F, s);
        mark(kStSwiglu);
        linear(ff_bf_, l.ffn_down, o_, n);
        mark(kStLinDown);
        mg_rmsnorm(o_, l.post_ffn_norm, cfg_.post_eps, x_, x_, nullptr, n, E, s);
        mark(kStNorm);
    }

    logits_.clear();
    if (logits_rows > 0) {
        const int rows = std::min(logits_rows, n);
        const int first = n - rows;
        mg_rmsnorm(x_, out_norm_, cfg_.rms_eps, nullptr, nullptr, h_bf_, n, E, s);
        logits_.resize((size_t)rows * cfg_.n_vocab);
        for (int r = 0; r < rows; r += kLogitRows) {
            const int m = std::min(kLogitRows, rows - r);
            linear(h_bf_ + (size_t)(first + r) * E, head_, d_logits_, m);
            mg_logit_finish(d_logits_, cfg_.logit_scale, cfg_.softcap, (int64_t)m * cfg_.n_vocab, s);
            cudaMemcpyAsync(logits_.data() + (size_t)r * cfg_.n_vocab, d_logits_, (size_t)m * cfg_.n_vocab * sizeof(float),
                            cudaMemcpyDeviceToHost, s);
            cudaStreamSynchronize(s);
        }
    }
    mark(kStHead);
    if (cudaStreamSynchronize(s) != cudaSuccess) {
        err = "a device error occurred during eval";
        return false;
    }
    n_past_ += n;
    ring_lo_ = std::max(ring_lo_, n_past_ - swa_cap_);
    return true;
}

}  // namespace strata::muse_glimmer
