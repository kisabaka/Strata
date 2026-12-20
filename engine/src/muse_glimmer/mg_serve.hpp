// mg_serve.hpp - the `--serve` line protocol: Strata's Python server on stdin / stdout.
#pragma once

#include "mg_draft.hpp"
#include "mg_engine.hpp"

#include <vector>

namespace strata::muse_glimmer {

struct MgServeOpts {
    std::vector<int32_t> extra_stop_ids;  ///< besides the file's end-of-sequence and end-of-turn ids
    /// A loaded drafter, or null. Greedy requests (temperature 0) then run in drafting rounds: the same tokens as
    /// without it. Sampled requests run without it.
    MgDrafter* drafter = nullptr;
};

/// Runs until QUIT / EXIT or end of input. Returns the process exit code.
///
///   stdout  INFO engine=strata-muse-glimmer-serve-0 arch=muse-glimmer backend=cuda gpus=1 blocks=N vocab=N chunk=N dflash=0|1 images=0
///           READY <max_ctx> stop
///           per request: [RESUME n]  PP <done> <total> <ms> <tok/s> ...  (T <id>)...
///                        DONE <made> <prompt_tokens> <prompt_ms> <decode_ms> <finish> <draft_accepted> <draft_made> <reused>
///                        or ERR <code>
///           finish = stop | length | stopped
///   stdin   GEN <max_new> [temperature=T | temp=T] [top_p=P] [min_p=M] [top_k=K] [seed=S] [prefill=1] <id>,<id>,...
///           STOP      QUIT | EXIT
///           Unknown key=value pairs are ignored. Defaults: greedy, top_p 1, min_p 0, top_k 0, seed 42.
int mg_run_serve(MgEngine& eng, const MgServeOpts& opts);

}  // namespace strata::muse_glimmer
