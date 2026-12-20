"""The Muse-Glimmer 1.5 30B family: the person's own GGUF file (unsloth/Muse-Glimmer-1.5-30B-GGUF: NVFP4, Q8_0 and the other quantizations), run by the engine program
`strata-muse-glimmer` (engine/src/muse_glimmer, CUDA only; its fast path needs the FP4 architecture sm_120a).  Pure data and small helpers for setup.py (install_muse_glimmer), the launcher
(strata_cli/launch) and the model import check (strata_control/models.py); serve's side is serve/muse_glimmer_kind.py.

There is no Strata pack and no download for this family: the model file is the person's own (`setup.py --gguf-dir`, `strata launch --model-path`).  The tokenizer and the chat template are
read from the GGUF by serve on its first start (serve/muse_glimmer_kind.ensure_tokenizer), so nothing is extracted at install time.

Speculative decoding: a DFlash2 drafter pack (`muse-glimmer-1.5-30b-dflash2.q4_0.pack` or `.q8_0.pack`) makes greedy requests decode about 2.5x faster with the same tokens.  It is looked
for beside the GGUF, in `<data dir>/models/muse-glimmer/`, then in a folder named `*Muse-Glimmer*assistant*` beside or one level above the GGUF's folder (find_draft_pack).
The files named `dflash-*.gguf` and `mmproj-*.gguf` next to the GGUF are llama.cpp's drafter and picture projector: companions, never the model.

Environment variables (for developers):
    STRATA_MUSE_GLIMMER_EXE         absolute path of an already built `strata-muse-glimmer`: when set and the file exists, setup and the launcher use it as the run config's "exe" and skip
                                    the engine component lookup (no feed, no build).
    STRATA_MUSE_GLIMMER_DRAFT_PACK  absolute path of a DFlash2 pack, used before the search above (setup's --drafter takes a drafter kind, not a path).
"""

from __future__ import annotations

import os
import re
from pathlib import Path

FAMILY = "muse-glimmer"
ARCH = "muse-glimmer"                        # GGUF general.architecture, and the run config's "arch" (serve/muse_glimmer_kind.ARCH)
#: shape_engine's name of the engine (a shape name is [a-z0-9_]: component id strata-muse-glimmer, run config exe component:strata-muse-glimmer)
SHAPE = "muse_glimmer"
COMPONENT = "strata-muse-glimmer"
EXE = COMPONENT + (".exe" if os.name == "nt" else "")
TAG = "muse-glimmer-1.5-30b-"                # run config strata-muse-glimmer-1.5-30b-<quant>.json
MODEL_NAME = "muse-glimmer-1.5-30b"          # the served model id (serve/muse_glimmer_kind.MODEL_IDS)
TITLE = "Muse-Glimmer 1.5 30B"
BY = "your own GGUF file (unsloth/Muse-Glimmer-1.5-30B-GGUF)"
ABOUT = ("a 30B dense model (52 layers, sliding-window and global attention, reasoning effort low / medium / high / xhigh, tool calls): your own GGUF file, "
         "on an NVIDIA card (the NVFP4 file needs a GeForce RTX 50 / RTX PRO Blackwell card for full speed)")
LICENSE_NOTE = "the license on the model card of the GGUF you use"
HF_REPO = "unsloth/Muse-Glimmer-1.5-30B-GGUF"

BACKENDS = ("cuda",)
NOT_CUDA_WORDS = "Muse-Glimmer 1.5 30B runs on an NVIDIA card (CUDA) only in this release."

CONTEXTS = (32768, 65536, 131072, 262144)
DEFAULT_CONTEXT = 65536
MAX_CONTEXT = 262144                         # used when the GGUF's own `muse-glimmer.context_length` cannot be read
DEFAULT_CHUNK = 4096                         # prompt tokens per prefill step (--chunk)
PARALLEL_MAX = 1                             # the engine answers one request at a time

#: the size words setup's --model and the launcher take for a file of this family (the quantization word of the file name; GGUF when it has none of these)
SIZES = ("NVFP4", "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q4_K_M", "Q4_K_S", "Q4_0", "IQ4_XS", "Q3_K_M", "UD-Q4_K_XL", "UD-Q5_K_XL", "UD-Q6_K_XL", "UD-Q8_K_XL",
         "MXFP4", "BF16", "F16", "GGUF")
_QUANT = re.compile(r"(UD-Q\d_K_[A-Z]+|UD-IQ\d_[A-Z]+|IQ\d_[A-Z]+|Q\d_K_[MSL]|Q\d_K|Q\d_\d|NVFP4|MXFP4|BF16|F16)")

EXE_ENV = "STRATA_MUSE_GLIMMER_EXE"
DRAFT_PACK_ENV = "STRATA_MUSE_GLIMMER_DRAFT_PACK"
DRAFT_FLAGS = ("--draft-pack", "--draft-tree")
NO_PACK_NOTE = ("no DFlash2 drafter pack (muse-glimmer-1.5-30b-dflash2.q4_0.pack) was found: greedy decoding is about 2.5x faster with it "
                f"(put it beside the GGUF, or set {DRAFT_PACK_ENV})")

_COMPANION_PREFIXES = ("dflash-", "dflash_", "mmproj-", "mmproj_", "mtp-", "mtp_", "imatrix")
_SHARD = re.compile(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$", re.I)


def _name(path) -> str:
    return str(path or "").replace("\\", "/").rsplit("/", 1)[-1]


def is_companion_path(path) -> bool:
    """llama.cpp's drafter (dflash-*.gguf), the picture projector (mmproj-*.gguf), an MTP or imatrix file, or a drafter pack: never the model itself."""
    low = _name(path).lower()
    return low.startswith(_COMPANION_PREFIXES) or low.endswith(".pack")


def gguf_architecture(path) -> str | None:
    """general.architecture of a GGUF file (its header only), None when it cannot be read."""
    try:
        from strata_control.gguf_preflight import inspect_metadata
        return inspect_metadata(Path(str(path))).get("architecture")
    except Exception:                                   # noqa: BLE001 - not a readable GGUF
        return None


def is_muse_gguf(path) -> bool:
    """A Muse-Glimmer model GGUF (not a companion): its header says architecture muse-glimmer; a header that cannot be read falls back to the file name."""
    p = Path(str(path))
    if not p.name.lower().endswith(".gguf") or is_companion_path(p):
        return False
    arch = gguf_architecture(p)
    if arch is not None:
        return arch == ARCH
    return "muse-glimmer" in p.name.lower() or "muse_glimmer" in p.name.lower()


def size_word(path) -> str | None:
    """The size name of a GGUF of the person's own: its quantization word (NVFP4, Q8_0, Q4_K_M ...) when it is one of SIZES, else GGUF; None for anything that is not a .gguf."""
    name = _name(path)
    if not name.lower().endswith(".gguf"):
        return None
    m = _QUANT.search(name.upper())
    word = m.group(1) if m else None
    return word if word in SIZES else "GGUF"


def first_shard(path: Path) -> Path:
    """Shard 1 of a split GGUF set (the engine opens the set from it); the file itself otherwise."""
    m = _SHARD.match(path.name)
    if m:
        first = path.with_name(f"{m.group(1)}-00001-of-{m.group(3)}.gguf")
        if first.is_file():
            return first
    return path


def local_model_in(folder, model: str | None = None) -> Path | None:
    """The Muse-Glimmer GGUF a folder (or a file) names: the file itself, else the one model GGUF of the folder (the first shard of a split set), the one of size `model` when the folder holds
    several.  The dflash- / mmproj- companions are left out.  None when there is none."""
    p = Path(str(folder))
    try:
        if p.is_file():
            return first_shard(p) if is_muse_gguf(p) else None
        found = [q for q in sorted(p.glob("*.gguf")) if q.is_file() and is_muse_gguf(q)]
    except OSError:
        return None
    found = [q for q in found if not _SHARD.match(q.name) or _SHARD.match(q.name).group(2) == "00001"]
    if model:
        same = [q for q in found if (size_word(q) or "").lower() == str(model).lower()]
        if same:
            return same[0]
    return found[0] if found else None


def trained_context(path) -> int:
    """The context length the model was trained for (GGUF `muse-glimmer.context_length`), MAX_CONTEXT when it cannot be read."""
    try:
        from tools.gguf_reader import GGUFFile
        n = GGUFFile(Path(str(path))).metadata.get(f"{ARCH}.context_length")
        if isinstance(n, int) and n > 0:
            return n
    except Exception:                                   # noqa: BLE001 - the fallback below
        pass
    return MAX_CONTEXT


def contexts_for(path=None) -> tuple[int, ...]:
    """CONTEXTS clipped to the model's trained context."""
    top = trained_context(path) if path is not None else MAX_CONTEXT
    return tuple(c for c in CONTEXTS if c <= top) or (min(CONTEXTS),)


def _pack_in(folder: Path) -> Path | None:
    """The DFlash2 pack of a folder: q4_0 first, then q8_0, then any other *dflash2*.pack."""
    try:
        packs = [q for q in sorted(folder.glob("*.pack")) if q.is_file() and "dflash2" in q.name.lower()]
    except OSError:
        return None
    for word in ("q4_0", "q8_0"):
        hit = [q for q in packs if word in q.name.lower()]
        if hit:
            return hit[0]
    return packs[0] if packs else None


def _assistant_dirs(base: Path) -> list[Path]:
    try:
        return [d for d in sorted(base.iterdir()) if d.is_dir() and re.fullmatch(r".*muse-glimmer.*assistant.*", d.name.lower())]
    except OSError:
        return []


def find_draft_pack(model_path, data_dir=None, env: dict | None = None) -> Path | None:
    """The DFlash2 drafter pack for the model at `model_path`: STRATA_MUSE_GLIMMER_DRAFT_PACK when it names a file; else beside the GGUF; else in <data_dir>/models/muse-glimmer/; else in a
    folder named *Muse-Glimmer*assistant* beside or one level above the GGUF's folder.  None when there is none."""
    env = os.environ if env is None else env
    named = str(env.get(DRAFT_PACK_ENV) or "").strip()
    if named and Path(named).expanduser().is_file():
        return Path(named).expanduser()
    p = Path(str(model_path))
    folder = p if p.is_dir() else p.parent
    places = [folder]
    if data_dir:
        places.append(Path(str(data_dir)) / "models" / FAMILY)
    for base in (folder.parent, folder.parent.parent):
        places += _assistant_dirs(base)
    for place in places:
        got = _pack_in(place)
        if got is not None:
            return got
    return None


def build_run_config(model_path, exe, ctx: int = DEFAULT_CONTEXT, draft_pack=None, chunk: int = DEFAULT_CHUNK) -> dict:
    """The engine part of a run config: {"args": [...], "drafting": "dflash2" | "off"}.  `--serve` is put first by serve."""
    args = ["--model", str(model_path), "--ctx", str(int(ctx)), "--chunk", str(int(chunk))]
    if draft_pack:
        args += ["--draft-pack", str(draft_pack), "--draft-tree"]
    return {"exe": str(exe), "arch": ARCH, "family": FAMILY, "args": args, "drafting": "dflash2" if draft_pack else "off"}


def without_drafter(args: list) -> list[str]:
    """The arguments with the drafter flags taken out (`--draft-pack FILE`, `--draft-max N`, `--draft-tree`)."""
    out: list[str] = []
    a = [str(x) for x in args]
    i = 0
    while i < len(a):
        if a[i] in ("--draft-pack", "--draft-max"):
            i += 2
            continue
        if a[i] == "--draft-tree":
            i += 1
            continue
        out.append(a[i])
        i += 1
    return out


def local_exe(env: dict | None = None) -> Path | None:
    """STRATA_MUSE_GLIMMER_EXE when it names a file that exists, else None."""
    env = os.environ if env is None else env
    named = str(env.get(EXE_ENV) or "").strip()
    if named and Path(named).expanduser().is_file():
        return Path(named).expanduser()
    return None


def model_key(model: str) -> str:
    """The run config tag's model part: TAG + the size word in lower case (muse-glimmer-1.5-30b-nvfp4)."""
    return (TAG + str(model)).lower()
