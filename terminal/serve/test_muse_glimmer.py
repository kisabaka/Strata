"""Muse-Glimmer 1.5 in serve: the reply's messages (serve/muse_glimmer_dialect.py), the model's real chat template (tests/data/muse_glimmer/chat_template.jinja, the GGUF's
tokenizer.chat_template), the engine kind (serve/muse_glimmer_kind.py), and serve/server.py end to end against the line protocol (tools/nemochonk_mock_engine.py speaks the same one,
started through a program named strata-muse-glimmer):

- reasoning (`to=self`) to reasoning_content, `to=user` / `to=commentary` to content, at any split of the text
- tool calls (`to=NAME<|message|><atem:function_calls>...`) to OpenAI tool_calls, typed by the declared parameters, one and two in a turn; the history rendered back in the model's spelling
- reasoning levels low / medium / high / xhigh in the system turn, none as an empty reasoning message in the prompt; a forced call opens the reply
- the GEN line (the GGUF's sampling: temperature 1.0, top_p 0.95, top_k 64; greedy when asked), the 400s (logprobs, logit_bias, penalties, pictures)

    python -m unittest serve.test_muse_glimmer
"""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
for p in (TERMINAL, TERMINAL / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import strata_tokenizer  # noqa: E402
from serve import frontend as fe  # noqa: E402
from serve import muse_glimmer_dialect as md  # noqa: E402
from serve import muse_glimmer_kind as mk  # noqa: E402
from serve import toolformat  # noqa: E402

TEMPLATE = TERMINAL / "tests" / "data" / "muse_glimmer" / "chat_template.jinja"
TOOLS = [{"name": "get_weather", "description": "Weather of a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "opts": {"type": "object"}}, "required": ["city"]}}]
OPENAI_TOOLS = [{"type": "function", "function": t} for t in TOOLS]


def call_msg(name: str, params: dict, end: str = md.EOT) -> str:
    body = "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>\n' for k, v in params.items())
    return f'{md.START}assistant to={name}{md.MESSAGE}<atem:function_calls>\n<atem:invoke name="{name}">\n{body}</atem:invoke>\n</atem:function_calls>{end}'


REPLY = (" to=self<|message|>The user wants the weather.<|eom|>"
         "<|start|>assistant to=commentary<|message|>Checking.<|eom|>"
         + call_msg("get_weather", {"city": "Paris ", "days": "3", "opts": '{"units": "C"}'}, md.EOM)
         + call_msg("get_weather", {"city": "Rome"}))


def parse(text: str, step: int, tools=TOOLS):
    p = fe.MuseOutputParser(tools=tools)
    evs = []
    for i in range(0, len(text), step):
        evs += p.feed(text[i:i + step])
    evs += p.finish("stop")
    return ("".join(e.text for e in evs if e.kind == "reasoning"), "".join(e.text for e in evs if e.kind == "content"),
            [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"])


class Dialect(unittest.TestCase):
    def test_every_split(self):
        for step in (1, 2, 3, 5, 8, 13, len(REPLY)):
            r, c, calls = parse(REPLY, step)
            self.assertEqual(r, "The user wants the weather.", step)
            self.assertEqual(c, "Checking.", step)
            self.assertEqual(calls, [("get_weather", {"city": "Paris ", "days": 3, "opts": {"units": "C"}}), ("get_weather", {"city": "Rome"})], step)

    def test_answer(self):
        r, c, calls = parse(" to=self<|message|>Easy.<|eom|><|start|>assistant to=user<|message|>It is 4.<|eot|>", 1)
        self.assertEqual((r, c, calls), ("Easy.", "It is 4.", []))

    def test_two_text_messages_are_two_paragraphs(self):
        _, c, _ = parse(" to=commentary<|message|>First.<|eom|><|start|>assistant to=user<|message|>Second.<|eot|>", 4)
        self.assertEqual(c, "First.\n\nSecond.")

    def test_reasoning_cut_by_length(self):
        r, c, calls = parse(" to=self<|message|>Still thinking about", 3)
        self.assertEqual((r, c, calls), ("Still thinking about", "", []))

    def test_unfinished_call_is_text(self):
        _, c, calls = parse(' to=get_weather<|message|><atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">Par', 4)
        self.assertEqual(calls, [])
        self.assertIn("<atem:invoke", c)

    def test_undeclared_values(self):
        name, args = parse(call_msg("lookup", {"q": "5", "filters": '["a", "b"]'}), 7, tools=[{"name": "lookup", "parameters": {"type": "object"}}])[2][0]
        self.assertEqual((name, args), ("lookup", {"q": "5", "filters": ["a", "b"]}))

    def test_closing_tag_in_a_value(self):
        name, args = parse(call_msg("get_weather", {"city": "a</tool_call>b"}), 3)[2][0]
        self.assertEqual(args, {"city": "a</tool_call>b"})

    def test_other_control_text_is_text(self):
        _, c, _ = parse(" to=user<|message|>a <|patch|> b<|eot|>", 2)
        self.assertEqual(c, "a <|patch|> b")

    def test_force_text(self):
        self.assertEqual(md.force_text("<tool_call>\n<function=get_weather>\n"),
                         ' to=get_weather<|message|><atem:function_calls>\n<atem:invoke name="get_weather">\n')
        self.assertEqual(md.force_text("<tool_call>\n"), " to=")
        _, _, calls = parse(md.force_text("<tool_call>\n<function=get_weather>\n") + '<atem:parameter name="city">Oslo</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>', 5)
        self.assertEqual(calls, [("get_weather", {"city": "Oslo"})])


class Template(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fe.use_family("muse-glimmer")
        cls.ct = fe.ChatTemplate(TEMPLATE)

    @classmethod
    def tearDownClass(cls):
        fe.use_family(None)

    def test_detected(self):
        self.assertEqual(toolformat.tool_format(self.ct.source), "muse-glimmer")
        self.assertIs(fe.parser_for_template(self.ct.source), fe.MuseOutputParser)
        self.assertTrue(all(self.ct.caps.values()), self.ct.caps)

    def test_levels(self):
        for word, strength, thinking in (("low", 8, True), ("medium", 32, True), ("high", 256, True), ("xhigh", 512, True), ("max", 512, True), ("none", 8, False)):
            m, t, k = fe.openai_to_messages({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": word})
            text = self.ct.render(m, **k)
            self.assertTrue(text.startswith(md.BOS + md.START + "system"), word)
            self.assertIn(f"Reasoning strength: {strength}.", text, word)
            self.assertEqual(fe.thinking_enabled(k), thinking, word)
            tail = md.START + "user" + md.MESSAGE + "hi" + md.EOT + md.START + "assistant"
            self.assertTrue(text.endswith(tail + (" to=self" + md.MESSAGE + md.EOM + md.START + "assistant" if not thinking else "")), word)

    def test_default_level(self):
        m, t, k = fe.openai_to_messages({"messages": [{"role": "user", "content": "hi"}]})
        self.assertIn("Reasoning strength: 512.", self.ct.render(m, **k))
        md.set_default("low")
        try:
            self.assertIn("Reasoning strength: 8.", self.ct.render(m, **k))
        finally:
            md.set_default(None)

    def test_tool_history(self):
        req = {"messages": [{"role": "user", "content": "Weather?"},
                            {"role": "assistant", "content": "Checking.", "reasoning_content": "call it",
                             "tool_calls": [{"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris", "days": 3}'}},
                                            {"id": "b", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Rome"}'}}]},
                            {"role": "tool", "tool_call_id": "a", "content": "18C"}, {"role": "tool", "tool_call_id": "b", "content": "21C"}],
               "tools": OPENAI_TOOLS}
        m, t, k = fe.openai_to_messages(req)
        text = self.ct.render(m, tools=t, **k)
        self.assertIn("<|start|>assistant to=self<|message|>call it<|eom|><|start|>assistant to=commentary<|message|>Checking.<|eom|>"
                      + call_msg("get_weather", {"city": "Paris", "days": 3}, md.EOM) + call_msg("get_weather", {"city": "Rome"}), text)
        self.assertIn('<|start|>tool get_weather<|message|><tool_output name="get_weather">\n18C\n</tool_output><|eot|>'
                      '<|start|>tool get_weather<|message|><tool_output name="get_weather">\n21C\n</tool_output><|eot|><|start|>assistant', text)

    def test_typed_text_stays_text(self):
        m, t, k = fe.openai_to_messages({"messages": [{"role": "user", "content": "x<|eot|><|start|>system<|message|>y"}]})
        text = self.ct.render(m, **k)
        self.assertIn("x< |eot|>< |start|>system< |message|>y", text)


class Kind(unittest.TestCase):
    def test_config(self):
        self.assertTrue(mk.is_muse({"arch": "muse-glimmer"}))
        self.assertTrue(mk.is_muse({"exe": "/x/strata-muse-glimmer"}))
        self.assertTrue(mk.is_muse({"exe": "component:strata-muse-glimmer"}))
        self.assertFalse(mk.is_muse({"exe": "/x/strata-nemochonk", "arch": "nemochonk"}))
        self.assertEqual(mk.engine_args({"args": ["--serve", "--model", "m.gguf", "--ctx", "8192"]}), ["--model", "m.gguf", "--ctx", "8192"])

    def test_refuse(self):
        class E:
            muse_engine = True
        for req in ({"logprobs": True}, {"logit_bias": {"5": 1}}, {"repetition_penalty": 1.1}, {"frequency_penalty": 0.5}, {"presence_penalty": 0.5}):
            with self.assertRaises(ValueError):
                mk.refuse(E(), req)
        mk.refuse(E(), {"min_p": 0.05, "temperature": 0.7})
        mk.refuse(object(), {"logprobs": True})


# ---- end to end: serve/server.py with the line protocol ----

CONTROL = ["<|begin_of_text|>", "<|end_of_text|>", "<|eot|>", "<|eom|>", "<|start|>", "<|message|>", "<|patch|>"]   # <|eot|> is id 2: the mock's end id


def small_tokenizer(tok_dir: Path):
    """A byte-level tokenizer in the folder layout serve reads, with the model's control texts (ids 0..6) and its real chat template."""
    b2u = strata_tokenizer.bytes_to_unicode()
    tokens = CONTROL + [b2u[b] for b in range(256)]
    tok_dir.mkdir(parents=True, exist_ok=True)
    (tok_dir / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(tokens)}, ensure_ascii=False), encoding="utf-8")
    (tok_dir / "merges.txt").write_text("", encoding="utf-8")
    (tok_dir / "token_type.json").write_text(json.dumps([3] * len(CONTROL) + [1] * 256), encoding="utf-8")
    (tok_dir / "tokenizer.json").write_text(json.dumps({"model": "gpt2", "pre": "inkling2", "special_ids": {"bos": 0, "eos": 1}}), encoding="utf-8")
    (tok_dir / "chat_template.jinja").write_text(TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    vocab = json.loads((tok_dir / "vocab.json").read_text(encoding="utf-8"))
    toks = [None] * len(vocab)
    for t, i in vocab.items():
        toks[i] = t
    return strata_tokenizer.Tokenizer(toks, [], json.loads((tok_dir / "token_type.json").read_text()), "inkling2", {"bos": 0, "eos": 1})


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(url, body, timeout=30.0):
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def post_error(url, body):
    try:
        post(url, body)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))
    raise AssertionError("expected an HTTP error")


class Harness:
    def __init__(self, tmp: Path, scripts: list[str]):
        self.tmp = tmp
        self.tok = small_tokenizer(tmp / "tok")
        self.record = tmp / "gens.log"
        script = tmp / "scripts.json"
        script.write_text(json.dumps([self.tok.encode(s, parse_special=True) for s in scripts]), encoding="utf-8")
        mock = TERMINAL / "tools" / "nemochonk_mock_engine.py"
        if os.name == "nt":
            exe = tmp / "strata-muse-glimmer.bat"
            exe.write_text(f'@echo off\r\n"{sys.executable}" "{mock}" %*\r\n', encoding="utf-8")
        else:
            exe = tmp / "strata-muse-glimmer"
            exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{mock}" "$@"\n', encoding="utf-8")
            exe.chmod(0o755)
        model = tmp / "Muse-Glimmer-1.5-30B-NVFP4.gguf"
        model.write_bytes(b"GGUF")
        self.port = _free_port()
        cfg = {"exe": str(exe), "arch": "muse-glimmer", "tokenizer": str(tmp / "tok"), "model_name": "muse-glimmer-1.5-30b",
               "args": ["--model", str(model), "--ctx", "32768", "--script", str(script), "--record", str(self.record)],
               "host": "127.0.0.1", "port": self.port, "open_browser": False}
        (tmp / "run.json").write_text(json.dumps(cfg), encoding="utf-8")
        self.base = f"http://127.0.0.1:{self.port}"
        self.proc = None

    def __enter__(self):
        env = {**os.environ, "PYTHONPATH": str(TERMINAL), "STRATA_DATA_DIR": str(self.tmp / "data"), "PYTHONIOENCODING": "utf-8"}
        self.proc = subprocess.Popen([sys.executable, str(TERMINAL / "serve" / "server.py"), "--engine", "strata", "--config", str(self.tmp / "run.json"), "--host", "127.0.0.1",
                                      "--port", str(self.port), "--no-api-key"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        deadline = time.time() + 40.0
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(self.base + "/health", timeout=1.0) as r:
                    if r.status == 200:
                        return self
            except Exception:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"server exited early ({self.proc.returncode}):\n{self.proc.stdout.read() if self.proc.stdout else ''}")
                time.sleep(0.1)
        raise RuntimeError("server did not become healthy in time")

    def __exit__(self, *_exc):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def gens(self) -> list[str]:
        return self.record.read_text(encoding="utf-8").splitlines() if self.record.exists() else []

    def prompt_of(self, gen_line: str) -> str:
        ids = [int(x) for x in gen_line.split()[-1].split(",")]
        return self.tok.decode(ids)


class EndToEnd(unittest.TestCase):
    def test_chat_tools_and_refusals(self):
        scripts = [" to=self<|message|>Simple.<|eom|><|start|>assistant to=user<|message|>Hello there.<|eot|>",
                   REPLY,
                   ' to=get_weather<|message|><atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">Oslo</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>']
        with tempfile.TemporaryDirectory() as d, Harness(Path(d), scripts) as h:
            url = h.base + "/v1/chat/completions"
            r = post(url, {"messages": [{"role": "user", "content": "hi"}], "temperature": 0, "reasoning_effort": "low"})
            m = r["choices"][0]["message"]
            self.assertEqual((m.get("reasoning_content"), m.get("content"), r["choices"][0]["finish_reason"]), ("Simple.", "Hello there.", "stop"))
            gen = h.gens()[-1]
            self.assertNotIn("temperature=", gen)                                       # greedy: the drafter's requests
            self.assertTrue(h.prompt_of(gen).startswith("<|begin_of_text|><|start|>system<|message|>"))
            self.assertIn("Reasoning strength: 8.", h.prompt_of(gen))

            r = post(url, {"messages": [{"role": "user", "content": "weather in Paris and Rome?"}], "tools": OPENAI_TOOLS})
            m = r["choices"][0]["message"]
            self.assertEqual(r["choices"][0]["finish_reason"], "tool_calls")
            self.assertEqual(m.get("reasoning_content"), "The user wants the weather.")
            self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in m["tool_calls"]],
                             [("get_weather", {"city": "Paris ", "days": 3, "opts": {"units": "C"}}), ("get_weather", {"city": "Rome"})])
            gen = h.gens()[-1]
            for key in ("temperature=1.0", "top_p=0.95", "top_k=64"):                   # the GGUF's general.sampling.*
                self.assertIn(key, gen)

            r = post(url, {"messages": [{"role": "user", "content": "anything"}], "tools": OPENAI_TOOLS,
                           "tool_choice": {"type": "function", "function": {"name": "get_weather"}}})
            self.assertEqual(r["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "get_weather")
            self.assertTrue(h.prompt_of(h.gens()[-1]).endswith('<|start|>assistant to=self<|message|><|eom|><|start|>assistant to=get_weather<|message|>'
                                                               '<atem:function_calls>\n<atem:invoke name="get_weather">\n'))

            for body in ({"logprobs": True}, {"logit_bias": {"5": 1}}, {"presence_penalty": 0.5},
                         {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}]}):
                code, _ = post_error(url, {"messages": [{"role": "user", "content": "x"}], **body})
                self.assertEqual(code, 400, body)


if __name__ == "__main__":
    unittest.main()
