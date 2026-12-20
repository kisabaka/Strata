// mg_draft.cpp - see mg_draft.hpp.
#include "mg_draft.hpp"

#include "mg_sampling.hpp"

#ifdef MG_HAVE_DFLASH2
#include "strata/core/dflash2.hpp"
#include "strata/spec/ubtree.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#endif

namespace strata::muse_glimmer {

#ifdef MG_HAVE_DFLASH2

namespace {
double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
constexpr int kTypeQ8_0 = 8;  // the GGUF type number the drafter's head kernels take
}  // namespace

struct MgDrafter::Impl {
    strata::core::Dflash2Drafter d;
    MgEngine* eng = nullptr;
    int max_drafts = 0;
    bool tree = false;
    int pend_n = 0;         ///< rows at the start of eng->taps() the drafter has not taken yet
    int64_t pend_pos0 = 0;  ///< position of the first of them
    MgDraftStats st;
};

MgDrafter::MgDrafter() : p_(new Impl) {}
MgDrafter::~MgDrafter() = default;
bool MgDrafter::available() { return true; }
const MgDraftStats& MgDrafter::stats() const { return p_->st; }
uint64_t MgDrafter::vram_bytes() const { return p_->d.vram_bytes(); }

bool MgDrafter::load(MgEngine& eng, const std::string& pack, int max_drafts, bool tree, std::string& err) {
    Impl& s = *p_;
    s.eng = &eng;
    const MgConfig& c = eng.config();
    // an NVFP4 head is read by the NVFP4 product (STRATA_MG_DRAFT_HEAD_Q8=1: through a Q8_0 copy, as before)
    const char* hq = std::getenv("STRATA_MG_DRAFT_HEAD_Q8");
    const bool fp4_head = eng.head_is_nvfp4() && !(hq != nullptr && hq[0] == '1');
    if (fp4_head ? !eng.prepare_draft_head(err) : eng.head_q8() == nullptr) {
        if (!fp4_head) err = "the drafter needs the output head as Q8_0 or NVFP4 (and room for a Q8_0 copy of an NVFP4 head)";
        return false;
    }
    if (!s.d.load(pack, 0, err)) return false;
    if (s.d.n_embd() != c.n_embd) {
        err = "the drafter pack is " + std::to_string(s.d.n_embd()) + " wide, the model " + std::to_string(c.n_embd);
        return false;
    }
    s.max_drafts = std::clamp(max_drafts, 1, (int)strata::core::Dflash2Drafter::kDrafts);
    if (eng.chunk() < strata::core::Dflash2Drafter::kRows) {
        err = "--chunk must be at least " + std::to_string(strata::core::Dflash2Drafter::kRows) + " with a drafter";
        return false;
    }
    // the pack lists the layers whose output the drafter reads, 0-based
    if (!eng.set_taps(s.d.tap_layers(), err)) return false;
    MgEngine* e = &eng;
    auto embed = [e](const int32_t* toks_dev, int n, float* out, cudaStream_t cs) { e->embed_raw(toks_dev, n, out, cs); };
    if (fp4_head) {
        // native_mmvq is never called on these bytes: the callback reads the head
        if (!s.d.bind_raw(embed, eng.head_raw(), kTypeQ8_0, c.n_vocab, {}, err)) return false;
        s.d.set_head_fn([e](const float* x, int rows, float* logits, cudaStream_t cs) { e->draft_head(x, rows, logits, cs); });
    } else if (!s.d.bind_raw(embed, eng.head_q8(), kTypeQ8_0, c.n_vocab, {}, err)) {
        return false;
    }
    s.tree = tree;
    if (tree) {
        s.max_drafts = (int)strata::core::Dflash2Drafter::kDrafts;  // the tree is chosen from every position's candidates
        // Edge scores as Meta's release scores candidates (Basalt's reading): log-probability and selector dot each
        // times 0.6 (a temperature of 1 / 0.6: the selector's stated chances run high), every candidate of an
        // expanded node offered, no tail term. STRATA_MG_TREE=u,c,push,sink overrides (sink 0 / 1).
        float us = 0.6f, cs = 0.6f;
        int push = 16, sink = 0;
        if (const char* e = std::getenv("STRATA_MG_TREE")) std::sscanf(e, "%f,%f,%d,%d", &us, &cs, &push, &sink);
        s.d.set_tree16_mode(true, sink != 0);
        s.d.set_tree16_scoring(us, cs, push);
    }
    s.d.set_max_drafts(s.max_drafts);
    return s.d.prepare(eng.taps(), err);
}

void MgDrafter::reset() {
    p_->d.reset();
    p_->pend_n = 0;
    p_->pend_pos0 = 0;
}

bool MgDrafter::prompt_rows(int n, int64_t pos0, bool last, std::string& err) {
    Impl& s = *p_;
    if (n <= 0) return true;
    cudaStreamSynchronize(s.eng->stream());  // the taps are written on the engine's stream
    const double t0 = now_ms();
    const int ctx = last ? n - 1 : n;
    if (ctx > 0 && !s.d.context(s.eng->taps(), ctx, pos0, err)) return false;
    if (last) {
        // the last prompt row goes in with the first draft, from row 0 of the taps
        const size_t row = (size_t)s.eng->n_taps() * (size_t)s.eng->config().n_embd * sizeof(float);
        if (n > 1) {
            cudaMemcpy(s.eng->taps(), reinterpret_cast<const char*>(s.eng->taps()) + (size_t)(n - 1) * row, row,
                       cudaMemcpyDeviceToDevice);
        }
        s.pend_n = 1;
        s.pend_pos0 = pos0 + n - 1;
    }
    s.st.ms_draft += now_ms() - t0;
    return true;
}

bool MgDrafter::round(int32_t anchor, std::vector<int32_t>& out, std::string& err) {
    Impl& s = *p_;
    MgEngine& eng = *s.eng;
    if (s.pend_n < 1) {
        err = "drafter: round() before the prompt's last rows";
        return false;
    }
    const int64_t P = eng.n_past();
    int32_t toks[strata::core::Dflash2Drafter::kRows];
    float probs[strata::core::Dflash2Drafter::kDrafts];
    const double t0 = now_ms();
    if (!s.d.draft(eng.taps(), s.pend_n, s.pend_pos0, anchor, toks + 1, probs, err)) return false;
    const double t1 = now_ms();
    if (s.tree) {
        strata::spec::TreePlan16 plan;
        s.d.last_tree16(plan);
        const int T = std::min<int>(plan.T, MgTree::kMaxRows);
        MgTree tr;
        int32_t tt[MgTree::kMaxRows];
        bool sane = T >= 1 && plan.parent[0] == -1;
        for (int u = 1; sane && u < T; ++u) sane = plan.parent[u] >= 0 && plan.parent[u] < u;
        if (!sane) {
            err = "drafter: the tree plan is malformed";
            return false;
        }
        for (int u = 0; u < T; ++u) {
            tr.parent[u] = plan.parent[u];
            tt[u] = plan.tok[u];
        }
        tt[0] = anchor;
        eng.set_best_only(true);
        const bool ok = eng.eval(tt, T, T, err, &tr);
        eng.set_best_only(false);
        if (!ok) return false;
        int32_t ver[MgTree::kMaxRows], path[MgTree::kMaxRows], emitted[MgTree::kMaxRows];
        for (int u = 0; u < T; ++u) ver[u] = eng.best()[(size_t)u];
        // row u's logits give the token after node u; the walk follows the children that match
        const int a = strata::spec::walk_tree16_greedy(plan, T, ver, path, emitted);
        for (int i = 0; i <= a; ++i) out.push_back(emitted[i]);
        if (!eng.commit_tree(path, a, err)) return false;
        s.pend_n = a + 1;
        s.pend_pos0 = P;
        s.st.rounds += 1;
        s.st.drafted += T - 1;
        s.st.accepted += a;
        s.st.ms_draft += t1 - t0;
        s.st.ms_verify += now_ms() - t1;
        return true;
    }
    toks[0] = anchor;
    const int m = s.max_drafts;
    eng.set_best_only(true);
    const bool ok = eng.eval(toks, m + 1, m + 1, err);
    eng.set_best_only(false);
    if (!ok) return false;
    const std::vector<int32_t>& best = eng.best();
    int k = 0;
    int32_t next = best[0];
    out.push_back(next);
    while (k < m && toks[k + 1] == next) {
        ++k;
        next = best[(size_t)k];
        out.push_back(next);
    }
    eng.truncate(P + k + 1);  // the anchor and the k drafts kept
    s.pend_n = k + 1;
    s.pend_pos0 = P;
    s.st.rounds += 1;
    s.st.drafted += m;
    s.st.accepted += k;
    s.st.ms_draft += t1 - t0;
    s.st.ms_verify += now_ms() - t1;
    return true;
}

#else  // no drafter in this build

struct MgDrafter::Impl {
    MgDraftStats st;
};
MgDrafter::MgDrafter() : p_(new Impl) {}
MgDrafter::~MgDrafter() = default;
bool MgDrafter::available() { return false; }
const MgDraftStats& MgDrafter::stats() const { return p_->st; }
uint64_t MgDrafter::vram_bytes() const { return 0; }
bool MgDrafter::load(MgEngine&, const std::string&, int, bool, std::string& err) {
    err = "this build has no drafter: build strata-muse-glimmer as part of the Strata engine (-DSTRATA_BUILD_MUSE_GLIMMER=ON)";
    return false;
}
void MgDrafter::reset() {}
bool MgDrafter::prompt_rows(int, int64_t, bool, std::string&) { return true; }
bool MgDrafter::round(int32_t, std::vector<int32_t>&, std::string& err) {
    err = "this build has no drafter";
    return false;
}

#endif

}  // namespace strata::muse_glimmer
