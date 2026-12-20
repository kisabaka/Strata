"""Muse-Glimmer 1.5 30B in the installer and the launcher: the family module (strata_control/muse_glimmer_family.py: the model GGUF of a folder, its size word, the DFlash2 pack search,
the engine arguments), the model import check (strata_control/models.py: a GGUF of architecture muse-glimmer is the family muse-glimmer, launch only), the launcher's fallback config
(strata_cli/launch/adopt.py) and its choices (runner.apply_choices), and setup.py (--family muse-glimmer is accepted; install_muse_glimmer writes the run config).  Synthetic GGUF headers."""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_control import models, shape_engine, updater  # noqa: E402
from strata_control import muse_glimmer_family as F  # noqa: E402


def _string(value: str) -> bytes:
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def _string_array(count: int, element: str = "a b") -> bytes:
    return struct.pack("<IQ", 8, count) + _string(element) * count


def make_gguf(architecture: str = "muse-glimmer", context: int | None = None) -> bytes:
    """A GGUF v3 file: the architecture, a gpt2 tokenizer, (optionally) the trained context, and one dense Q8_0 tensor (32 elements, 34 bytes; type 8) with its payload."""
    pairs = [("general.architecture", 8, _string(architecture)), ("tokenizer.ggml.model", 8, _string("gpt2")),
             ("tokenizer.ggml.tokens", 9, _string_array(4, "t")), ("tokenizer.ggml.merges", 9, _string_array(2))]
    if context is not None:
        pairs.append((f"{architecture}.context_length", 4, struct.pack("<I", context)))
    header = (b"GGUF" + struct.pack("<IQQ", 3, 1, len(pairs)) +
              b"".join(_string(key) + struct.pack("<I", kind) + value for key, kind, value in pairs))
    header += _string("blk.0.ffn_up.weight") + struct.pack("<IQIQ", 1, 32, 8, 0)
    return header + b"\x00" * (-len(header) % 32) + b"\x00" * 34


class Base(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name)
        env = mock.patch.dict(os.environ, {}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(F.DRAFT_PACK_ENV, None)
        os.environ.pop(F.EXE_ENV, None)

    def write(self, rel: str, data: bytes = b"") -> Path:
        p = self.dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return p

    def model_folder(self) -> Path:
        """The layout of Unsloth's repository: the model, llama.cpp's DFlash drafter and the picture projector."""
        self.write("snap/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", make_gguf("dflash"))
        self.write("snap/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf", make_gguf("clip"))
        self.write("snap/Muse-Glimmer-1.5-30B-NVFP4.gguf", make_gguf(context=131072))
        return self.dir / "snap"


class Family(Base):
    def test_the_model_of_a_folder_leaves_the_companions_out(self):
        folder = self.model_folder()
        self.assertEqual(F.local_model_in(folder), folder / "Muse-Glimmer-1.5-30B-NVFP4.gguf")
        self.assertEqual(F.local_model_in(folder / "Muse-Glimmer-1.5-30B-NVFP4.gguf"), folder / "Muse-Glimmer-1.5-30B-NVFP4.gguf")
        self.assertIsNone(F.local_model_in(folder / "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"))
        self.assertIsNone(F.local_model_in(folder / "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"))
        for name in ("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "mmproj-x.gguf", "muse-glimmer-1.5-30b-dflash2.q4_0.pack"):
            self.assertTrue(F.is_companion_path(name))
        self.assertFalse(F.is_companion_path("Muse-Glimmer-1.5-30B-NVFP4.gguf"))

    def test_another_architecture_is_not_the_model(self):
        self.write("x/Other-Q8_0.gguf", make_gguf("llama"))
        self.assertIsNone(F.local_model_in(self.dir / "x"))

    def test_a_folder_with_two_sizes_takes_the_named_one(self):
        self.write("two/Muse-Glimmer-1.5-30B-NVFP4.gguf", make_gguf())
        self.write("two/Muse-Glimmer-1.5-30B-Q8_0.gguf", make_gguf())
        self.assertEqual(F.local_model_in(self.dir / "two", "Q8_0").name, "Muse-Glimmer-1.5-30B-Q8_0.gguf")
        self.assertEqual(F.local_model_in(self.dir / "two", "nvfp4").name, "Muse-Glimmer-1.5-30B-NVFP4.gguf")

    def test_size_word(self):
        self.assertEqual(F.size_word("Muse-Glimmer-1.5-30B-NVFP4.gguf"), "NVFP4")
        self.assertEqual(F.size_word("Muse-Glimmer-1.5-30B-Q8_0.gguf"), "Q8_0")
        self.assertEqual(F.size_word("Muse-Glimmer-1.5-30B-Q4_K_M.gguf"), "Q4_K_M")
        self.assertEqual(F.size_word("Muse-Glimmer-1.5-30B-UD-Q4_K_XL-00001-of-00002.gguf"), "UD-Q4_K_XL")
        self.assertEqual(F.size_word("muse-mine.gguf"), "GGUF")
        self.assertIsNone(F.size_word("muse.safetensors"))

    def test_contexts_are_clipped_to_the_trained_context(self):
        self.write("c/Muse-Glimmer-1.5-30B-NVFP4.gguf", make_gguf(context=131072))
        self.assertEqual(F.contexts_for(self.dir / "c" / "Muse-Glimmer-1.5-30B-NVFP4.gguf"), (32768, 65536, 131072))
        self.assertEqual(F.trained_context(self.dir / "nothing.gguf"), F.MAX_CONTEXT)

    def test_the_draft_pack_search_order(self):
        folder = self.model_folder()
        gguf = folder / "Muse-Glimmer-1.5-30B-NVFP4.gguf"
        data = self.dir / "data"
        self.assertIsNone(F.find_draft_pack(gguf, data))
        above = self.write("Muse-Glimmer-1.5-30B-assistant/muse-glimmer-1.5-30b-dflash2.q8_0.pack")       # beside the GGUF's folder
        self.assertEqual(F.find_draft_pack(gguf, data), above)
        q4 = self.write("Muse-Glimmer-1.5-30B-assistant/muse-glimmer-1.5-30b-dflash2.q4_0.pack")          # q4_0 before q8_0
        self.assertEqual(F.find_draft_pack(gguf, data), q4)
        in_data = self.write("data/models/muse-glimmer/muse-glimmer-1.5-30b-dflash2.q8_0.pack")
        self.assertEqual(F.find_draft_pack(gguf, data), in_data)
        beside = self.write("snap/muse-glimmer-1.5-30b-dflash2.q8_0.pack")
        self.assertEqual(F.find_draft_pack(gguf, data), beside)
        named = self.write("elsewhere/my.pack")
        self.assertEqual(F.find_draft_pack(gguf, data, env={F.DRAFT_PACK_ENV: str(named)}), named)

    def test_a_pack_one_level_above(self):
        deep = self.dir / "hub" / "models--x" / "snapshots" / "rev"
        self.write("hub/models--x/snapshots/rev/Muse-Glimmer-1.5-30B-NVFP4.gguf", make_gguf())
        p = self.write("hub/models--x/Muse-Glimmer-1.5-30B-assistant/muse-glimmer-1.5-30b-dflash2.q4_0.pack")
        self.assertEqual(F.find_draft_pack(deep / "Muse-Glimmer-1.5-30B-NVFP4.gguf"), p)

    def test_run_config_args(self):
        on = F.build_run_config("/m/M.gguf", "component:strata-muse-glimmer", 65536, "/m/p.pack")
        self.assertEqual(on["args"], ["--model", "/m/M.gguf", "--ctx", "65536", "--chunk", "4096", "--draft-pack", "/m/p.pack", "--draft-tree"])
        self.assertEqual((on["drafting"], on["arch"], on["family"]), ("dflash2", "muse-glimmer", "muse-glimmer"))
        off = F.build_run_config("/m/M.gguf", "x", 32768, None)
        self.assertEqual(off["args"], ["--model", "/m/M.gguf", "--ctx", "32768", "--chunk", "4096"])
        self.assertEqual(off["drafting"], "off")
        self.assertEqual(F.without_drafter(on["args"] + ["--draft-max", "8"]), off["args"][:3] + ["65536", "--chunk", "4096"])

    def test_the_engine_component(self):
        self.assertEqual(shape_engine.component_id(F.SHAPE), F.COMPONENT)
        self.assertEqual(shape_engine.reference(F.SHAPE), "component:strata-muse-glimmer")
        self.assertEqual(shape_engine.shape_of_component(F.COMPONENT), F.SHAPE)
        self.assertIn(F.SHAPE, shape_engine.CUSTOM_SHAPES)
        self.assertTrue(shape_engine.valid(F.SHAPE))
        self.assertEqual(shape_engine.exe_name(F.SHAPE, target="linux-x86_64"), "strata-muse-glimmer")
        self.assertEqual(updater._config_component_id({"exe": "/b/strata-muse-glimmer", "args": []}), F.COMPONENT)
        self.assertEqual(updater._config_component_id({"exe": "component:strata-muse-glimmer", "args": []}), F.COMPONENT)

    def test_the_exe_override(self):
        exe = self.write("bin/strata-muse-glimmer", b"x")
        self.assertEqual(F.local_exe({F.EXE_ENV: str(exe)}), exe)
        self.assertIsNone(F.local_exe({F.EXE_ENV: str(self.dir / "missing")}))
        self.assertIsNone(F.local_exe({}))


class Import(Base):
    def test_a_muse_glimmer_gguf_is_the_family_launch_only(self):
        p = self.write("Muse-Glimmer-1.5-30B-NVFP4.gguf", make_gguf())
        plan = models.plan_import(str(p))
        self.assertEqual(plan["issues"], [])
        cand = plan["candidate_selection"]
        self.assertEqual((cand["family"], cand["model"], cand["basis"]), ("muse-glimmer", "NVFP4", "muse_glimmer_gguf"))
        self.assertTrue(cand["launch_only"])
        self.assertFalse(cand["custom"])
        self.assertTrue(any("strata launch --family muse-glimmer" in m for m in plan["messages"]))

    def test_the_folder_with_its_companions_is_one_model(self):
        folder = self.model_folder()
        plan = models.plan_import(str(folder))
        self.assertEqual(plan["issues"], [])
        self.assertEqual(plan["candidate_selection"]["model"], "NVFP4")
        self.assertEqual(plan["projectors"], [])                   # llama.cpp's mmproj is not read by this engine
        self.assertEqual(models.import_target(str(folder), plan), str(folder))

    def test_the_dflash_companion_is_refused_as_a_model(self):
        p = self.write("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", make_gguf("dflash"))
        with self.assertRaises(models.ProfileError):
            models.plan_import(str(p))

    def test_the_context_flag(self):
        self.assertEqual(models.context_flags("muse-glimmer"), ("--ctx",))


class Launcher(Base):
    def test_adopt_writes_the_run_config(self):
        from strata_cli.launch import adopt
        folder = self.model_folder()
        pack = self.write("snap/muse-glimmer-1.5-30b-dflash2.q4_0.pack")
        notes: list = []
        cfg, problems = adopt.plan(family="muse-glimmer", model="NVFP4", model_dir=folder, data_dir=self.dir / "data", src=ROOT, context=65536, kv=None,
                                   model_name="muse-glimmer-1.5-30b-nvfp4", family_def={}, log=self.dir / "x.log", backend="cuda", notes=notes,
                                   pack_name="muse-glimmer-1.5-30b-nvfp4")
        self.assertEqual(problems, [])
        gguf = str(folder / "Muse-Glimmer-1.5-30B-NVFP4.gguf")
        self.assertEqual(cfg["args"], ["--model", gguf, "--ctx", "65536", "--chunk", "4096", "--draft-pack", str(pack), "--draft-tree"])
        self.assertEqual((cfg["exe"], cfg["arch"], cfg["family"], cfg["model_name"], cfg["drafting"]),
                         ("component:strata-muse-glimmer", "muse-glimmer", "muse-glimmer", "muse-glimmer-1.5-30b", "dflash2"))
        self.assertEqual(cfg["tokenizer"], str(self.dir / "data" / "packs" / "muse-glimmer-1.5-30b-nvfp4" / "tokenizer"))
        self.assertEqual(adopt.model_files(folder, "muse-glimmer"), [Path(gguf)])

    def test_adopt_with_drafting_off_and_the_exe_override(self):
        from strata_cli.launch import adopt
        folder = self.model_folder()
        self.write("snap/muse-glimmer-1.5-30b-dflash2.q4_0.pack")
        exe = self.write("bin/strata-muse-glimmer", b"x")
        with mock.patch.dict(os.environ, {F.EXE_ENV: str(exe)}):
            cfg, _ = adopt.plan(family="muse-glimmer", model="NVFP4", model_dir=folder, data_dir=self.dir / "data", src=ROOT, context=32768, kv=None,
                                model_name="m", family_def={}, log=self.dir / "x.log", backend="cuda", drafting="off")
        self.assertEqual(cfg["exe"], str(exe))
        self.assertNotIn("--draft-pack", cfg["args"])
        self.assertEqual(cfg["drafting"], "off")
        cfg, problems = adopt.plan(family="muse-glimmer", model="NVFP4", model_dir=folder, data_dir=self.dir / "data", src=ROOT, context=32768, kv=None,
                                   model_name="m", family_def={}, log=self.dir / "x.log", backend="hip")
        self.assertIsNone(cfg)
        self.assertEqual(problems, [F.NOT_CUDA_WORDS])

    def test_apply_choices_context_and_drafting(self):
        from strata_cli.launch import runner as R, settings as S
        base = {"exe": "component:strata-muse-glimmer", "arch": "muse-glimmer", "drafting": "dflash2",
                "args": ["--model", "/m/M.gguf", "--ctx", "65536", "--chunk", "4096", "--draft-pack", "/m/p.pack", "--draft-tree"]}
        out = R.apply_choices(base, S.LaunchSettings(family="muse-glimmer", context=131072))
        self.assertEqual(out["args"], ["--model", "/m/M.gguf", "--ctx", "131072", "--chunk", "4096", "--draft-pack", "/m/p.pack", "--draft-tree"])
        off = R.apply_choices(base, S.LaunchSettings(family="muse-glimmer", mtp="off"))
        self.assertEqual(off["args"], ["--model", "/m/M.gguf", "--ctx", "65536", "--chunk", "4096"])
        self.assertEqual(off["drafting"], "off")
        self.assertEqual(base["args"][3], "65536")                  # the input is not touched

    def test_the_runner_knows_the_family(self):
        from strata_cli.launch import runner as R, settings as S
        r = object.__new__(R.Runner)
        r.s = S.LaunchSettings(family="muse-glimmer")
        self.assertEqual(r.model_shape(), F.SHAPE)
        self.assertTrue(r.is_muse())
        self.assertTrue(r.is_native_strata_family())
        self.assertEqual(S.max_parallel("muse-glimmer"), 1)

    def test_the_catalog_resolves_the_size_words(self):
        from strata_cli.launch import catalog as C
        cat = C.Catalog(ROOT)
        self.assertEqual(cat.resolve("nvfp4", "muse-glimmer"), ("muse-glimmer", "NVFP4"))
        self.assertEqual(cat.resolve("Q8_0", "muse-glimmer"), ("muse-glimmer", "Q8_0"))
        self.assertEqual(cat.tag_of("muse-glimmer", "NVFP4"), "muse-glimmer-1.5-30b-nvfp4")
        with self.assertRaises(ValueError):
            cat.resolve("Ultra", "muse-glimmer")


class _Parsed(Exception):
    pass


class Setup(Base):
    def setUp(self):
        super().setUp()
        import setup as strata_setup
        self.setup = strata_setup

    def test_the_family_table(self):
        fam = self.setup.MUSE_GLIMMER_FAMILIES[F.FAMILY]
        self.assertEqual((fam["tag"], fam["arch"], fam["title"]), (F.TAG, F.ARCH, F.TITLE))
        self.assertIn("NVFP4", fam["models"])
        self.assertIn("Q8_0", fam["models"])

    def test_the_parser_takes_family_muse_glimmer(self):
        real = argparse.ArgumentParser.parse_args
        seen = {}

        def capture(parser, args=None, namespace=None):
            if seen:
                return real(parser, args, namespace)
            seen["a"] = real(parser, args, namespace)
            raise _Parsed()

        argv = ["setup.py", "--family", "muse-glimmer", "--model", "NVFP4", "--gguf-dir", str(self.dir), "--yes", "--no-start"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(argparse.ArgumentParser, "parse_args", capture), \
                mock.patch.object(self.setup, "feed_models_setup", side_effect=AssertionError("a built-in family needs no feed")):
            with self.assertRaises(_Parsed):
                self.setup.main()
        self.assertEqual((seen["a"].family, seen["a"].model), ("muse-glimmer", "NVFP4"))

    def ns(self, **kw):
        base = dict(yes=True, build=False, model=None, gguf_dir=None, models_dir=None, backend=None, context=None, vision=None, kv=None, tier=None, mtp=None, effort=None, parallel=None,
                    rope_scaling=None, rope_scale=None, resident_budget_gib=None, low_ram=None, host=None, api_key=None, browser=None, gpu=None, gpus=None,
                    custom_label=None, data_dir=None, port=None, family=None, drafter=None)
        base.update(kw)
        return argparse.Namespace(**base)

    def install(self, a, hip=False):
        home_dir = self.dir / "home"
        home_dir.mkdir(exist_ok=True)
        gpu = {"index": 0, "name": "RTX 5090", "vram_gb": 32.0, "arch": "120"}
        exe = self.write("bin/strata-muse-glimmer", b"x")
        with mock.patch.dict(os.environ, {F.EXE_ENV: str(exe)}), \
                mock.patch.object(self.setup, "home", return_value=home_dir), \
                mock.patch.object(self.setup, "pip_install"), \
                mock.patch.object(self.setup, "engine_step", side_effect=AssertionError("STRATA_MUSE_GLIMMER_EXE skips the engine step")), \
                mock.patch.object(self.setup, "data_folder_for", return_value=(self.dir / "data", False)), \
                mock.patch("builtins.input", side_effect=AssertionError("input() must not be called with --yes")):
            code = self.setup.install_muse_glimmer(a, F.FAMILY, gpu, hip, [], 13, [], 8080, 64.0, None)
        return code, home_dir, exe

    def test_install_writes_the_run_config(self):
        folder = self.model_folder()
        pack = self.write("snap/muse-glimmer-1.5-30b-dflash2.q4_0.pack")
        code, home_dir, exe = self.install(self.ns(gguf_dir=str(folder / "Muse-Glimmer-1.5-30B-NVFP4.gguf")))
        self.assertEqual(code, 0)
        cfg = json.loads((home_dir / "strata-muse-glimmer-1.5-30b-nvfp4.json").read_text(encoding="utf-8"))
        gguf = str(folder / "Muse-Glimmer-1.5-30B-NVFP4.gguf")
        self.assertEqual(cfg["args"], ["--model", gguf, "--ctx", "65536", "--chunk", "4096", "--draft-pack", str(pack), "--draft-tree"])
        self.assertEqual((cfg["exe"], cfg["arch"], cfg["family"], cfg["model_name"], cfg["drafting"]), (str(exe), "muse-glimmer", "muse-glimmer", "muse-glimmer-1.5-30b", "dflash2"))
        self.assertEqual(cfg["tokenizer"], str(self.dir / "data" / "packs" / "muse-glimmer-1.5-30b-nvfp4" / "tokenizer"))
        ch = self.setup.choices_from_config(home_dir / "strata-muse-glimmer-1.5-30b-nvfp4.json")
        self.assertEqual((ch["family"], ch["model"], ch["context"]), ("muse-glimmer", "NVFP4", 65536))

    def test_install_with_mtp_off_and_a_folder(self):
        folder = self.model_folder()
        self.write("snap/muse-glimmer-1.5-30b-dflash2.q4_0.pack")
        code, home_dir, _exe = self.install(self.ns(gguf_dir=str(folder), mtp="off", context=131072))
        self.assertEqual(code, 0)
        cfg = json.loads((home_dir / "strata-muse-glimmer-1.5-30b-nvfp4.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["args"][2:], ["--ctx", "131072", "--chunk", "4096"])
        self.assertEqual(cfg["drafting"], "off")

    def test_no_file_and_not_nvidia_stop_plainly(self):
        with self.assertRaises(SystemExit):
            self.install(self.ns())
        folder = self.model_folder()
        with self.assertRaises(SystemExit):
            self.install(self.ns(gguf_dir=str(folder)), hip=True)
        with self.assertRaises(SystemExit):
            self.install(self.ns(gguf_dir=str(folder / "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")))


if __name__ == "__main__":
    unittest.main()
