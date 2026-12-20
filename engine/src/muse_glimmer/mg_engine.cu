// mg_engine.cu - see mg_engine.hpp.
#include "mg_engine.hpp"

#ifdef MG_HAVE_DFLASH2
#include "strata/kernels/dense_i8_tc.hpp"
#endif
#include "mg_kernels.cuh"
#include "mg_nvfp4.cuh"
#include "mg_fp4_gemm.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
                           int n_in, NcLinearWeight& w, std::string& err, bool glu) {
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
    if (qt != NcQuantType::Q8_0) all_q8_ = false;
    if (qt == NcQuantType::NVFP4) {
        if (!mg_nvfp4_rows_ok(rows, n_in)) {
            err = names[0] + ": an NVFP4 matrix of " + std::to_string(rows) + " x " + std::to_string(n_in) +
                  " is not a shape this engine takes";
            return false;
        }
        // each matrix's scale (the GGUF `<name>.scale`, one float) for its rows of the joined matrix
        std::vector<float> rs;
        rs.reserve((size_t)rows);
        for (size_t i = 0; i < names.size(); ++i) {
            const std::string sn = names[i].substr(0, names[i].size() - std::strlen(".weight")) + ".scale";
            const GgufTensorInfo* si = g.find(sn);
            float v = 0.0f;
            if (si == nullptr || si->qtype != NcQuantType::F32 || si->nbytes != sizeof(float) ||
                !g.read_tensor(sn, &v, sizeof(float), err)) {
                err = "missing or malformed " + sn + " (an NVFP4 matrix needs its scale)";
                return false;
            }
            rs.insert(rs.end(), (size_t)n_outs[i], v);
        }
        glu = glu && names.size() == 2 && n_outs[0] == n_outs[1] && rows % 16 == 0;
        if (glu) {
            std::vector<float> il(rs.size());
            const int half = rows / 2;
            for (int p = 0; p < rows; ++p) il[(size_t)p] = rs[(size_t)((p & 15) < 8 ? 0 : half) + 8 * (p >> 4) + (p & 7)];
            rs.swap(il);
        }
        // the static input scale, when every part has one and they agree (W4A4 prompt products)
        float in_scale = 0.0f;
        bool in_ok = true;
        {
            bool& ok = in_ok;
            for (size_t i = 0; i < names.size() && ok; ++i) {
                const std::string sn = names[i].substr(0, names[i].size() - std::strlen(".weight")) + ".input_scale";
                const GgufTensorInfo* si = g.find(sn);
                float v = 0.0f;
                std::string e2;
                ok = si != nullptr && si->qtype == NcQuantType::F32 && si->nbytes == sizeof(float) &&
                     g.read_tensor(sn, &v, sizeof(float), e2) && v > 0.0f && (i == 0 || v == in_scale);
                in_scale = v;
            }
        }
        float* d_rs = nullptr;
        if (!dev_alloc(d_rs, rs.size(), owned_, err, "NVFP4 scales")) return false;
        cudaMemcpy(d_rs, rs.data(), rs.size() * sizeof(float), cudaMemcpyHostToDevice);
        nvfp4_scale_[dev] = d_rs;
        if (std::all_of(rs.begin(), rs.end(), [&](float v) { return v == rs[0]; })) nvfp4_one_scale_[dev] = rs[0];
        if (in_ok) nvfp4_in_scale_[dev] = in_scale;
        // the few-row kernel reads the weights in fragment order
        uint8_t* tmp = nullptr;
        if (cudaMalloc(&tmp, total) != cudaSuccess) {
            err = "out of device memory reordering " + names[0];
            return false;
        }
        if (glu) {
            // gate | up -> interleaved rows, through tmp, back into dev
            mg_interleave8_rows(dev, tmp, rows, total / (size_t)rows, nullptr);
            cudaMemcpy(dev, tmp, total, cudaMemcpyDeviceToDevice);
            ff_glu_ = true;
        }
        cudaMemcpy(tmp, dev, total, cudaMemcpyDeviceToDevice);
        mg_nvfp4_to_fragment_order(tmp, dev, rows, n_in, nullptr);
        const cudaError_t e = cudaDeviceSynchronize();
        cudaFree(tmp);
        if (e != cudaSuccess) {
            err = "reordering " + names[0] + " failed: " + cudaGetErrorString(e);
            return false;
        }
    }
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
    {
        int ma = 0, mi = 0;
        cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, device);
        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, device);
        sm_ = ma * 10 + mi;
    }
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
        if (!load_linear(g, {p + "ffn_gate.weight", p + "ffn_up.weight"}, {F, F}, E, l.w_ff, err, true)) return false;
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
    {
        const char* e = std::getenv("STRATA_MG_W4A4");
        ff_w4a4_ = ff_glu_ && !(e != nullptr && e[0] == '0') && mg_fp4_gemm_available() &&
                   mg_fp4_gemm_shape_ok(2 * F, E) && mg_fp4_gemm_shape_ok(E, F);
        for (const MgLayer& l : layers_)
            ff_w4a4_ = ff_w4a4_ && nvfp4_in_scale_.count(l.w_ff.raw) != 0 && nvfp4_in_scale_.count(l.ffn_down.raw) != 0 &&
                       l.ffn_down.qtype == NcQuantType::NVFP4;
        const char* ea = std::getenv("STRATA_MG_W4A4_ATTN");
        const MgLayer& l0 = layers_[0];
        attn_w4a4_ = !(ea != nullptr && ea[0] == '0') && mg_fp4_gemm_available() && l0.w_in.qtype == NcQuantType::NVFP4 &&
                     l0.wo.qtype == NcQuantType::NVFP4 && mg_fp4_gemm_shape_ok(l0.w_in.N, E) && mg_fp4_gemm_shape_ok(E, Q);
        if (attn_w4a4_ && !dev_alloc(tok_scale_, C, owned_, err, "work buffers")) return false;
        if (ff_w4a4_ || attn_w4a4_) {
            const size_t K = (size_t)std::max(E, std::max(F, Q));
            if (!dev_alloc(act_q_, C * K / 2, owned_, err, "work buffers")) return false;
            if (!dev_alloc(act_s_, C * K / 16, owned_, err, "work buffers")) return false;
        }
    }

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
    if (!dev_alloc(d_best_, (size_t)kLogitRows, owned_, err, "work buffers")) return false;
    // tree batches: the tables, a row's own key tiles, and the layers' caches as one table
    if (!dev_alloc(d_tree_, (size_t)(16 + 256 + 16), owned_, err, "tree tables")) return false;
    if (!dev_alloc(tree_k_, (size_t)16 * 32 * KD, owned_, err, "tree key tiles")) return false;
    if (!dev_alloc(tree_v_, (size_t)16 * 32 * KD, owned_, err, "tree key tiles")) return false;
    {
        std::vector<MgKvRef> tab((size_t)cfg_.n_layer);
        for (int il = 0; il < cfg_.n_layer; ++il) tab[(size_t)il] = MgKvRef{layers_[(size_t)il].kc, layers_[(size_t)il].vc, layers_[(size_t)il].cap, 0};
        MgKvRef* d = nullptr;
        if (!dev_alloc(d, tab.size(), owned_, err, "tree tables")) return false;
        cudaMemcpy(d, tab.data(), tab.size() * sizeof(MgKvRef), cudaMemcpyHostToDevice);
        d_kv_tab_ = d;
    }
#ifdef MG_HAVE_DFLASH2
    // Built with Strata's kernels: small batches (decode, the drafter's check) run on its int8 tensor-core kernel
    // (STRATA_MG_TC_LINEAR=0 keeps this engine's own row kernels)
    {
        const char* e = std::getenv("STRATA_MG_TC_LINEAR");
        tc_lin_ = all_q8_ && attn_tc_ && strata::kernels::dense_i8_tc_supported() && !(e != nullptr && e[0] == '0');
        mg_set_act_q81(tc_lin_);
    }
#endif
    if (!dev_alloc(d_logits_, (size_t)kLogitRows * cfg_.n_vocab, owned_, err, "the logits")) return false;
    return true;
}

void MgEngine::linear(const __nv_bfloat16* a, const NcLinearWeight& w, float* c, int m) {
    if (w.qtype == NcQuantType::NVFP4) {
        const float* rs = nvfp4_scale_.at(w.raw);
        if (m <= kMgQ8RowsMax) {
            // decode and verify batches: the weights read once, converted to BF16 exactly on the way
            mg_nvfp4_rows_f32(w.raw, rs, a, c, m, w.N, w.K, stream_);
        } else {
            // prompt chunks: the matrix as BF16 (exact) into the scratch, cuBLAS, then the matrix scale
            mg_nvfp4_to_bf16(w.raw, lin_scratch_, w.N, w.K, stream_);
            const auto one = nvfp4_one_scale_.find(w.raw);
            if (one != nvfp4_one_scale_.end() && sm_ >= 80) {
                // one scale for the whole matrix: cuBLAS applies it (alpha), the same single FP32 multiply
                cublasSetStream(cublas_, stream_);
                const float alpha = one->second, beta = 0.0f;
                cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, w.N, m, w.K, &alpha, lin_scratch_, CUDA_R_16BF, w.K, a,
                             CUDA_R_16BF, w.K, &beta, c, CUDA_R_32F, w.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            } else {
                strata::nemochonk::nc_bf16_linear_f32(cublas_, a, lin_scratch_, c, m, w.N, w.K, stream_, nullptr);
                mg_scale_cols(c, rs, m, w.N, stream_);
            }
        }
        return;
    }
    if (m > kSmallRows && m <= kMgQ8RowsMax && w.qtype == NcQuantType::Q8_0) {
        // verify-sized batches: int8 rows, the weights are read once (the general path would dequantize the matrix)
        strata::nemochonk::nc_quant_bf16_to_act_img(a, act_scratch_, m, w.K, stream_);
        mg_q8_0_rows_f32(w.raw, act_scratch_, c, m, w.N, w.K, stream_);
        return;
    }
    strata::nemochonk::nc_linear_f32(cublas_, a, w, c, m, lin_scratch_, stream_, nullptr, act_scratch_, lin_scratch_elems_);
}

bool MgEngine::set_taps(const std::vector<int>& layers, std::string& err) {
    tap_of_layer_.assign((size_t)cfg_.n_layer, -1);
    for (size_t t = 0; t < layers.size(); ++t) {
        if (layers[t] < 0 || layers[t] >= cfg_.n_layer || tap_of_layer_[(size_t)layers[t]] >= 0) {
            err = "tap layer " + std::to_string(layers[t]) + " is out of range or listed twice";
            return false;
        }
        tap_of_layer_[(size_t)layers[t]] = (int)t;
    }
    tap_layers_ = layers;
    cudaSetDevice(device_);
    return dev_alloc(taps_, (size_t)chunk_ * layers.size() * (size_t)cfg_.n_embd, owned_, err, "drafter taps");
}

void MgEngine::embed_raw(const int32_t* toks_dev, int n, float* out, cudaStream_t s) const {
    mg_embed(tok_embd_, tok_embd_q8_, toks_dev, out, n, cfg_.n_embd, s);
}

bool MgEngine::prepare_draft_head(std::string& err) {
    if (!head_is_nvfp4()) {
        err = "the drafter's NVFP4 head needs an NVFP4 output matrix";
        return false;
    }
    cudaSetDevice(device_);
    return draft_bf_ != nullptr || dev_alloc(draft_bf_, (size_t)16 * cfg_.n_embd, owned_, err, "the drafter's head rows");
}

void MgEngine::draft_head(const float* x, int rows, float* logits, cudaStream_t s) {
    mg_f32_to_bf16(x, draft_bf_, (long long)rows * cfg_.n_embd, s);
    mg_nvfp4_rows_f32(head_.raw, nvfp4_scale_.at(head_.raw), draft_bf_, logits, rows, head_.N, head_.K, s);
}

const uint8_t* MgEngine::head_q8() {
    if (head_.qtype == NcQuantType::Q8_0) return head_.raw;
    if (head_.qtype != NcQuantType::NVFP4) return nullptr;
    if (head_q8_copy_ == nullptr) {
        std::string err;
        uint8_t* d = nullptr;
        if (!dev_alloc(d, (size_t)head_.N * (size_t)(head_.K / 32) * 34, owned_, err, "the drafter's Q8_0 head")) return nullptr;
        mg_nvfp4_to_q8_0(head_.raw, nvfp4_scale_.at(head_.raw), d, head_.N, head_.K, stream_);
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return nullptr;
        head_q8_copy_ = d;
    }
    return head_q8_copy_;
}

// The same for rows that already are an activation image (at most kMgQ8RowsMax of them).
void MgEngine::linear_img(const uint8_t* img, const NcLinearWeight& w, float* c, int m) {
#ifdef MG_HAVE_DFLASH2
    if (tc_lin_) {
        // Strata's int8 tensor-core kernel: one pass for 1..16 rows, and a row's result does not depend on how many
        // rows share the pass, so a token checked in a batch gets the logits it would get alone
        if (!strata::kernels::dense_i8_tc_mmvq(8, w.raw, img, c, w.K, w.N, m, stream_)) tc_lin_failed_ = true;
        return;
    }
#endif
    if (m > kSmallRows) mg_q8_0_rows_f32(w.raw, img, c, m, w.N, w.K, stream_);
    else strata::nemochonk::nc_linear_f32(cublas_, nullptr, w, c, m, lin_scratch_, stream_, img, act_scratch_, lin_scratch_elems_);
}

bool MgEngine::commit_tree(const int32_t* path, int k, std::string& err) {
    if (tree_pos0_ < 0 || k < 0 || k >= tree_n_ || path[0] != 0) {
        err = "commit_tree: no tree batch to commit, or a bad path";
        return false;
    }
    for (int i = 1; i <= k; ++i) {
        if (path[i] <= path[i - 1] || path[i] >= tree_n_ || h_tree_[16 + path[i] * 16 + i - 1] != path[i - 1]) {
            err = "commit_tree: the path does not follow the tree";
            return false;
        }
    }
    cudaStream_t s = stream_;
    int32_t* h_path = h_tree_ + 16 + 256;
    for (int i = 0; i <= k; ++i) h_path[i] = path[i];
    cudaMemcpyAsync(d_tree_ + 16 + 256, h_path, 16 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    mg_tree_commit(static_cast<const MgKvRef*>(d_kv_tab_), cfg_.n_layer, d_tree_ + 16 + 256, tree_pos0_, k, cfg_.kv_dim(), s);
    if (taps_ != nullptr) {
        const size_t row = tap_layers_.size() * (size_t)cfg_.n_embd * sizeof(float);
        char* t = reinterpret_cast<char*>(taps_);
        for (int i = 1; i <= k; ++i) {  // in depth order: a row is read before a later move can overwrite it
            if (path[i] != i) cudaMemcpyAsync(t + (size_t)i * row, t + (size_t)path[i] * row, row, cudaMemcpyDeviceToDevice, s);
        }
    }
    if (cudaStreamSynchronize(s) != cudaSuccess) {
        err = "a device error occurred in commit_tree";
        return false;
    }
    n_past_ = tree_pos0_ + k + 1;
    tree_pos0_ = -1;
    return true;
}

bool MgEngine::eval(const int32_t* toks, int n, int logits_rows, std::string& err, const MgTree* tree) {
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
    // Small batches (decode, verify) of Q8_0 files run on int8 products: every stage that feeds a matrix writes
    // the Q8_1 activation image itself, so a layer is 10 launches. Larger batches pass BF16 to the dense path.
    const bool img = tc && n <= kMgQ8RowsMax && all_q8_ && (E % 256) == 0 && (F % 256) == 0 && (Q % 256) == 0;
    tc_lin_failed_ = false;

    tree_pos0_ = -1;
    MgTreeDev tdev{};
    const MgTreeDev* tdp = nullptr;
    if (tree != nullptr) {
        if (!tc || n > MgTree::kMaxRows || logits_rows != n || tree->parent[0] != -1) {
            err = "a tree batch needs the tensor-core attention, at most 16 rows, logits for every row and row 0 as the root";
            return false;
        }
        int32_t* depth = h_tree_;
        int32_t* anc = h_tree_ + 16;
        depth[0] = 0;
        anc[0] = 0;
        for (int r = 1; r < n; ++r) {
            const int p = tree->parent[r];
            if (p < 0 || p >= r) {
                err = "a tree batch lists every parent before its children";
                return false;
            }
            depth[r] = depth[p] + 1;
            for (int d = 0; d < depth[r]; ++d) anc[r * 16 + d] = anc[p * 16 + d];
            anc[r * 16 + depth[r]] = r;
        }
        cudaMemcpyAsync(d_tree_, h_tree_, (16 + 256) * sizeof(int32_t), cudaMemcpyHostToDevice, s);
        tdev.depth = d_tree_;
        tdev.anc = d_tree_ + 16;
        tdev.pk = tree_k_;
        tdev.pv = tree_v_;
        tdp = &tdev;
    }
    uint8_t* act = img ? act_scratch_ : nullptr;
    __nv_bfloat16* hb = img ? nullptr : h_bf_;
    auto run = [&](const NcLinearWeight& w, const __nv_bfloat16* a_bf, float* c) {
        if (img) linear_img(act_scratch_, w, c, n);
        else linear(a_bf, w, c, n);
    };

    cudaMemcpyAsync(d_toks_, toks, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    mg_embed(tok_embd_, tok_embd_q8_, d_toks_, o_, n, E, s);
    mg_rmsnorm(o_, nullptr, cfg_.rms_eps, nullptr, x_, nullptr, n, E, s);
    mg_rmsnorm(x_, layers_[0].attn_norm, cfg_.rms_eps, nullptr, nullptr, hb, n, E, s, act);
    mark(kStEmbed);

    const bool want_logits = logits_rows > 0;
    for (int il = 0; il < cfg_.n_layer; ++il) {
        const MgLayer& l = layers_[(size_t)il];
        const bool swa = cfg_.is_swa[(size_t)il] != 0;
        const int window = swa ? cfg_.n_swa : 0;
        const float* a_gate = a_in_ + Q;

        // attention: the normed input is in hb / act
        if (attn_w4a4_ && !img && n > kMgQ8RowsMax) {  // q | gate | k | v
            mg_quant_act_nvfp4_rows(h_bf_, n, E, act_q_, act_s_, tok_scale_, s);
            mg_fp4_gemm_f32(static_cast<const uint8_t*>(l.w_in.raw), nvfp4_scale_.at(l.w_in.raw), 0.0f, act_q_, act_s_, a_in_, n,
                            l.w_in.N, E, s, tok_scale_);
        } else {
            run(l.w_in, h_bf_, a_in_);  // q | gate | k | v
        }
        mark(kStLinAttn);
        if (tc) {
            mg_qk_norm(a_in_, NIN, 2 * Q, 2 * Q + KD, l.q_norm, l.k_norm, cfg_.rms_eps, swa, cfg_.rope_base, n_past_,
                       qh_, l.kc, l.vc, l.cap, n, H, HKV, D, s, tdp != nullptr ? tdp->depth : nullptr);
            mark(kStHeadNorm);
            mg_attention_tc(qh_, l.kc, l.vc, l.cap, nullptr, att_part_, n, H, HKV, D, n_past_, window, att_scale, s,
                            a_gate, NIN, img ? nullptr : att_bf_, act, tdp);
            mark(kStAttention);
        } else {
            mg_head_norm_rope(a_in_, NIN, l.q_norm, cfg_.rms_eps, swa, cfg_.rope_base, n_past_, q_, nullptr, 0, n, H, D, s);
            mg_head_norm_rope(a_in_ + 2 * Q, NIN, l.k_norm, cfg_.rms_eps, swa, cfg_.rope_base, n_past_, nullptr, l.kc, l.cap, n, HKV, D, s);
            mg_store_half(a_in_ + 2 * Q + KD, NIN, l.vc, n_past_, l.cap, n, KD, s);
            mark(kStHeadNorm);
            for (int r0 = 0; r0 < n;) {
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
        }
        if (attn_w4a4_ && !img && n > kMgQ8RowsMax) {
            mg_quant_act_nvfp4_rows(att_bf_, n, Q, act_q_, act_s_, tok_scale_, s);
            mg_fp4_gemm_f32(static_cast<const uint8_t*>(l.wo.raw), nvfp4_scale_.at(l.wo.raw), 0.0f, act_q_, act_s_, o_, n, E, Q, s,
                            tok_scale_);
        } else {
            run(l.wo, att_bf_, o_);
        }
        mark(kStLinOut);

        // feed-forward
        mg_post_norm(o_, l.post_attn_norm, cfg_.post_eps, x_, l.ffn_norm, cfg_.rms_eps, hb, act, n, E, s);
        mark(kStNorm);
        if (ff_glu_ && n <= kMgQ8RowsMax) {
            // NVFP4 decode and verify: gate | up and SwiGLU in one kernel
            mg_nvfp4_rows_swiglu(l.w_ff.raw, nvfp4_scale_.at(l.w_ff.raw), h_bf_, ff_bf_, n, 2 * F, E, s);
            mark(kStLinFfn);
        } else if (ff_w4a4_ && !img) {
            // a prompt batch: W4A4 on the FP4 tensor cores, SwiGLU in the gate | up product's epilogue
            const float gs = nvfp4_in_scale_.at(l.w_ff.raw);
            mg_quant_act_nvfp4(h_bf_, n, E, gs, act_q_, act_s_, s);
            mg_fp4_gemm_swiglu(static_cast<const uint8_t*>(l.w_ff.raw), nvfp4_scale_.at(l.w_ff.raw), gs, act_q_, act_s_, ff_bf_, n, 2 * F, E, s);
            mark(kStLinFfn);
        } else {
            run(l.w_ff, h_bf_, a_ff_);  // gate | up
            mark(kStLinFfn);
            if (ff_glu_) mg_swiglu_interleaved(a_ff_, ff_bf_, n, 2 * F, s);
            else mg_swiglu_bf16(a_ff_, a_ff_ + F, 2 * F, img ? nullptr : ff_bf_, n, F, s, act);
        }
        mark(kStSwiglu);
        if (ff_w4a4_ && !img && n > kMgQ8RowsMax) {
            const float gs = nvfp4_in_scale_.at(l.ffn_down.raw);
            mg_quant_act_nvfp4(ff_bf_, n, F, gs, act_q_, act_s_, s);
            mg_fp4_gemm_f32(static_cast<const uint8_t*>(l.ffn_down.raw), nvfp4_scale_.at(l.ffn_down.raw), gs, act_q_, act_s_, o_, n, E, F, s);
        } else {
            run(l.ffn_down, ff_bf_, o_);
        }
        mark(kStLinDown);
        // ... and the norm that starts the next layer, or the output norm after the last one
        const bool last = il + 1 == cfg_.n_layer;
        const float* w_next = last ? (want_logits ? out_norm_ : nullptr) : layers_[(size_t)il + 1].attn_norm;
        mg_post_norm(o_, l.post_ffn_norm, cfg_.post_eps, x_, w_next, cfg_.rms_eps, hb, act, n, E, s);
        if (taps_ != nullptr && tap_of_layer_[(size_t)il] >= 0) {
            const size_t row = tap_layers_.size() * (size_t)E * sizeof(float);
            cudaMemcpy2DAsync(taps_ + (size_t)tap_of_layer_[(size_t)il] * E, row, x_, (size_t)E * sizeof(float),
                              (size_t)E * sizeof(float), (size_t)n, cudaMemcpyDeviceToDevice, s);
        }
        mark(kStNorm);
    }

    // a launch that failed (resources, shape) leaves its outputs unwritten: stop here rather than go on with them
    if (const cudaError_t le = cudaPeekAtLastError(); le != cudaSuccess) {
        err = std::string("a kernel launch failed: ") + cudaGetErrorString(le);
        return false;
    }
    logits_.clear();
    best_.clear();
    if (want_logits) {
        const int rows = std::min(logits_rows, n);
        const int first = n - rows;
        if (best_only_) best_.resize((size_t)rows);
        else logits_.resize((size_t)rows * cfg_.n_vocab);
        const size_t cs = mg_act_col_bytes(E);
        for (int r = 0; r < rows; r += kLogitRows) {
            const int m = std::min(kLogitRows, rows - r);
            if (img) linear_img(act_scratch_ + (size_t)(first + r) * cs, head_, d_logits_, m);
            else linear(h_bf_ + (size_t)(first + r) * E, head_, d_logits_, m);
            mg_logit_finish(d_logits_, cfg_.logit_scale, cfg_.softcap, (int64_t)m * cfg_.n_vocab, s);
            if (best_only_) {
                mg_argmax_rows(d_logits_, m, cfg_.n_vocab, d_best_, s);
                cudaMemcpyAsync(best_.data() + r, d_best_, (size_t)m * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
            } else {
                cudaMemcpyAsync(logits_.data() + (size_t)r * cfg_.n_vocab, d_logits_, (size_t)m * cfg_.n_vocab * sizeof(float),
                                cudaMemcpyDeviceToHost, s);
            }
            cudaStreamSynchronize(s);
        }
    }
    mark(kStHead);
    if (tc_lin_failed_) {
        err = "the int8 tensor-core kernel refused a matrix of this model";
        return false;
    }
    if (cudaStreamSynchronize(s) != cudaSuccess) {
        err = "a device error occurred during eval";
        return false;
    }
    if (tree != nullptr) {
        tree_pos0_ = n_past_;
        tree_n_ = n;
    }
    n_past_ += n;
    ring_lo_ = std::max(ring_lo_, n_past_ - swa_cap_);
    return true;
}

}  // namespace strata::muse_glimmer
