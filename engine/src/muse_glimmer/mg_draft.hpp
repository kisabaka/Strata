// mg_draft.hpp - speculative decoding for Muse-Glimmer with Strata's DFlash2 drafter.
//
// The drafter is the model's own (meta-models/Muse-Glimmer-1.5-30B-assistant), packed by terminal/tools/dflash2_pack.py
// and run by strata::core::Dflash2Drafter, the class the main engine uses for its Qwen drafters. It reads the target's
// residual stream after five layers (the taps), drafts the next tokens in one pass, and the target then checks the
// anchor and the drafts in one batch: every token kept is the token the target alone would have chosen.
//
// Only built when the engine is part of the Strata build (the drafter lives in strata_engine); see CMakeLists.txt.
#pragma once

#include "mg_engine.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::muse_glimmer {

struct MgDraftStats {
    int64_t rounds = 0;
    int64_t drafted = 0;    ///< draft tokens (tree: candidate rows) sent to the target
    int64_t accepted = 0;   ///< of those, kept
    double ms_draft = 0.0;  ///< in the drafter
    double ms_verify = 0.0; ///< in the target
};

class MgDrafter {
  public:
    MgDrafter();
    ~MgDrafter();

    /// True when this build has the drafter.
    static bool available();

    /// Load a DF2P pack and tie it to `eng` (which must outlive this object and have room for max_drafts + 1 rows
    /// in a chunk). max_drafts: draft tokens per round, 1 .. 7.
    /// tree: instead of one chain of drafts, check a tree of candidates per round (the drafter's selector ranks 16
    /// candidates per position; the tree holds the likeliest continuations, as many rows as the build's window,
    /// STRATA_WINDOW_MAX_T, up to 16). The target checks all of them in one batch and the branch it agrees with
    /// is kept, so a round no longer ends at the first draft the chain got wrong.
    bool load(MgEngine& eng, const std::string& pack, int max_drafts, bool tree, std::string& err);

    /// A new sequence starts at position 0.
    void reset();

    /// After eng.eval() of `n` prompt tokens at positions pos0 .. : hand their features to the drafter.
    /// last: these rows end the prompt. Prompt rows more than 2048 positions before the end need not be given.
    bool prompt_rows(int n, int64_t pos0, bool last, std::string& err);

    /// One round. anchor: the token chosen for position eng.n_past() (not evaluated yet). Appends to `out` the
    /// tokens the target chooses after it, greedily: between 1 and max_drafts + 1 of them. On return the target
    /// holds the anchor and all of `out` but its last token, which is the next anchor.
    bool round(int32_t anchor, std::vector<int32_t>& out, std::string& err);

    const MgDraftStats& stats() const;
    uint64_t vram_bytes() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace strata::muse_glimmer
