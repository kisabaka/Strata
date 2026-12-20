"""The Muse-Glimmer 1.5 engine as serve sees it: `strata-muse-glimmer` behind the same `--serve` line protocol as the other engine programs.

The program is engine/src/muse_glimmer (mg_main.cpp, mg_serve.cpp).  It reads the model's GGUF file and takes token ids; the tokenizer and the chat template come from the same file
(tools/strata_tokenizer.py --gguf writes them out), the reply's messages are read by serve/muse_glimmer_dialect.py.

The protocol (mg_serve.hpp):
    start    strata-muse-glimmer --serve --model FILE.gguf [--ctx N] [--chunk N] [--stop-ids CSV] [--draft-pack FILE [--draft-max N] [--draft-tree]]
    stdout   INFO engine=strata-muse-glimmer-serve-0 arch=muse-glimmer backend=cuda gpus=1 blocks=N vocab=N chunk=N dflash=0|1 images=0
             READY <max_ctx> stop
             per request:  [RESUME n]  PP <done> <total> <ms> <tok/s>  (T <id>)...  DONE <made> <prompt_tokens> <prompt_ms> <decode_ms> <finish> <draft_accepted> <draft_made> <reused>
             ERR <code>;  finish = stop | length | stopped
    stdin    GEN <max_new> [temperature=T] [top_p=P] [min_p=M] [top_k=K] [seed=S] <id>,<id>,...      STOP      QUIT | EXIT
             Greedy requests (no temperature) run with the DFlash2 drafter when one is loaded: the same tokens as without it.
    ids      <|begin_of_text|> 200000, <|end_of_text|> 200001, <|eom|> 200007, <|eot|> 200008 (the engine stops at the file's end-of-text and end-of-turn ids by itself)
"""
from __future__ import annotations

from pathlib import Path

ARCH = "muse-glimmer"
EXE_PREFIX = "strata-muse-glimmer"
REFERENCE = "component:strata-muse-glimmer"
END_TEXTS = ("<|eot|>", "<|end_of_text|>")
MODEL_IDS = ("muse-glimmer", "muse-glimmer-1.5", "muse-glimmer-1.5-30b")
REFUSED = {"logprobs": "logprobs: not supported by the Muse-Glimmer engine",
           "logit_bias": "logit_bias: not supported by the Muse-Glimmer engine",
           "repetition_penalty": "repetition_penalty: not supported by the Muse-Glimmer engine",
           "frequency_penalty": "frequency_penalty: not supported by the Muse-Glimmer engine",
           "presence_penalty": "presence_penalty: not supported by the Muse-Glimmer engine"}
NO_IMAGES_REPLY = "this Muse-Glimmer engine does not read pictures yet; send the text of the picture instead"


def _base(exe) -> str:
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower()


def is_muse(cfg: dict | None) -> bool:
    """A run config for this engine: its arch, or its program."""
    if not isinstance(cfg, dict):
        return False
    if cfg.get("arch") == ARCH:
        return True
    exe = str(cfg.get("exe") or "")
    return exe == REFERENCE or _base(exe).startswith(EXE_PREFIX)


def is_muse_exe(exe) -> bool:
    return _base(exe).startswith(EXE_PREFIX)


def model_path(cfg: dict) -> Path | None:
    args = [str(a) for a in cfg.get("args") or []]
    if "--model" in args and args.index("--model") + 1 < len(args):
        return Path(args[args.index("--model") + 1])
    return None


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    """The config's arguments with the ones the person set by hand over them; `--serve` is put first by the caller."""
    from strata_control import user_args
    args = [str(a) for a in cfg["args"] if str(a) != "--serve"]
    mine = user_args.capture(cfg)
    if mine:
        args = [str(a) for a in user_args.merge(args, mine) if str(a) != "--serve"]
    return args


def refuse(engine, req: dict) -> None:
    """A request for something this engine cannot do is a 400 with the reason, never a silent difference in the answer.  min_p is supported."""
    if getattr(engine, "muse_engine", False) is not True:
        return
    from serve.server_parts.core import top_logprobs
    if top_logprobs(req) is not None:
        raise ValueError(REFUSED["logprobs"])
    if not isinstance(req, dict):
        return
    if req.get("logit_bias"):
        raise ValueError(REFUSED["logit_bias"])
    v = req.get("repetition_penalty")
    if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) != 1.0:
        raise ValueError(REFUSED["repetition_penalty"])
    for key in ("frequency_penalty", "presence_penalty"):
        v = req.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) != 0.0:
            raise ValueError(REFUSED[key])


def end_ids(tokenizer) -> set[int]:
    ids = set()
    for text in END_TEXTS:
        got = tokenizer.encode(text, parse_special=True)
        if len(got) == 1:
            ids.add(int(got[0]))
    return ids


def ensure_tokenizer(cfg: dict, tpath: Path) -> bool:
    """Write the tokenizer folder serve reads (vocab, merges, token types, the chat template) from the model's GGUF when it is missing."""
    src = model_path(cfg)
    if src is None or not src.is_file():
        return False
    import sys
    tools = str(Path(__file__).resolve().parents[1] / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import strata_tokenizer as ST
    if tpath.name == "tokenizer":
        ST.extract(str(src), str(tpath.parent))
    else:
        tmp = tpath.parent / (tpath.name + ".gguf-extract")
        ST.extract(str(src), str(tmp))
        tpath.mkdir(parents=True, exist_ok=True)
        for f in (tmp / "tokenizer").iterdir():
            f.replace(tpath / f.name)
    return (tpath / "vocab.json").exists()


def stats_view(info: dict | None, last: dict | None, totals: dict | None = None) -> dict:
    """The facts for `/metrics` and `/v1/status`."""
    info, last, totals = info or {}, last or {}, totals or {}
    offered, accepted = totals.get("drafts_offered") or 0, totals.get("drafts_accepted") or 0
    return {
        "drafting": {"on": str(info.get("dflash")) == "1", "drafts_accepted_total": accepted, "drafts_offered_total": offered,
                     "acceptance_total": round(accepted / offered, 3) if offered else None},
        "images": False,
    }
