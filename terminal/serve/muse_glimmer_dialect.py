"""Muse-Glimmer 1.5's reply format, translated to Strata's OutputParser / JsonOutputParser form.

The model's chat template (the GGUF's `tokenizer.chat_template`) ends the prompt with `<|start|>assistant`; the model then writes one or more messages, each a recipient, `<|message|>`, a body and
an end token:
    <|start|>assistant to=self<|message|> ... <|eom|>                      reasoning
    <|start|>assistant to=commentary<|message|> ... <|eom|>                text the user sees while the turn goes on (before or between tool calls)
    <|start|>assistant to=user<|message|> ... <|eot|>                      the answer; <|eot|> ends the turn
    <|start|>assistant to=NAME<|message|><atem:function_calls>
    <atem:invoke name="NAME">
    <atem:parameter name="KEY">VALUE</atem:parameter>
    </atem:invoke>
    </atem:function_calls><|eom|> or <|eot|>                               one tool call per message; the last call of the turn ends with <|eot|>
The first message's `<|start|>assistant` is the prompt's.  The engine stops at `<|eot|>` and `<|end_of_text|>`.

`MuseDialect.feed_channels()` turns the stream into ("reasoning", text) and ("content", text) chunks; a whole tool call becomes one content chunk
`<tool_call>\\n{"name": NAME, "arguments": {...}}\\n</tool_call>`, which JsonOutputParser reads.  Parameter values are strings unless the tool declares another type for the key (the template
writes lists and objects as JSON, scalars as they are), so a declared integer, number, boolean, array or object is read back as JSON.

The template breaks `<|` in every text it writes (`< |`), so `<|` in the model's output starts one of its control tokens; only the five below are read as tags, anything else is text.
"""
from __future__ import annotations

import json
import re

START = "<|start|>"
MESSAGE = "<|message|>"
EOM = "<|eom|>"
EOT = "<|eot|>"
EOS = "<|end_of_text|>"
BOS = "<|begin_of_text|>"
TAGS = (START, MESSAGE, EOM, EOT, EOS)
END_TEXTS = (EOT, EOS)

MAX_HEADER_CHARS = 256
MAX_CALL_CHARS = 4 * 1024 * 1024

_INVOKE = re.compile(r'<atem:invoke name="([^"]*)">(.*?)</atem:invoke>', re.S)
_PARAM = re.compile(r'<atem:parameter name="([^"]*)">(.*?)</atem:parameter>', re.S)
_TYPED = frozenset({"integer", "number", "boolean", "array", "object", "null"})

#: what closes the reasoning when its budget is spent, and the bare end when the room left to answer is short
WRAP_UP = "\n\nI have thought about this long enough; time to give my answer." + EOM
WRAP_UP_SHORT = EOM


def _partial_tag(buf: str) -> int:
    """The index where a tag may begin at the end of `buf` (a prefix of one of TAGS), or len(buf)."""
    i = buf.rfind("<|")
    if i < 0:
        return len(buf) - 1 if buf.endswith("<") else len(buf)
    tail = buf[i:]
    return i if any(t.startswith(tail) for t in TAGS) else (len(buf) - 1 if buf.endswith("<") else len(buf))


def _earliest_tag(buf: str):
    best = None
    for t in TAGS:
        i = buf.find(t)
        if i >= 0 and (best is None or i < best[0]):
            best = (i, t)
    return best


def _declared_types(tools) -> dict[str, dict[str, set]]:
    """tool name -> {parameter: the JSON types its schema names}."""
    out: dict[str, dict[str, set]] = {}
    for t in tools or []:
        fn = t.get("function", t) if isinstance(t, dict) else None
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            continue
        props = (fn.get("parameters") or {}).get("properties") if isinstance(fn.get("parameters"), dict) else None
        types: dict[str, set] = {}
        for key, schema in (props or {}).items():
            got: set = set()
            for s in [schema] + list((schema or {}).get("anyOf") or []) + list((schema or {}).get("oneOf") or []) if isinstance(schema, dict) else []:
                ty = s.get("type") if isinstance(s, dict) else None
                got.update(ty if isinstance(ty, list) else [ty] if isinstance(ty, str) else [])
            types[key] = got
        out[fn["name"]] = types
    return out


def _value(raw: str, types: set | None):
    """A parameter's text -> its value: JSON when the schema names a non-string type (or, undeclared, the text is a JSON object or list), else the text."""
    text = raw
    if types and "string" in types and not (types & _TYPED):
        return text
    s = text.strip()
    if (types and types & _TYPED) or (not types and s[:1] in ("{", "[")):
        try:
            return json.loads(s)
        except ValueError:
            return text
    return text


def call_text(name: str, arguments: dict) -> str:
    """A call in the form JsonOutputParser reads; `</` is escaped so a value holding `</tool_call>` cannot end it."""
    payload = json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False).replace("</", "<\\/")
    return f"<tool_call>\n{payload}\n</tool_call>"


def parse_calls(header_name: str, body: str, declared: dict | None = None) -> list[str] | None:
    """The `<atem:invoke>` blocks of a call message -> call texts, None when it holds no complete one."""
    out = []
    for m in _INVOKE.finditer(body):
        name = m.group(1).strip() or header_name.strip()
        types = (declared or {}).get(name) or {}
        args = {}
        for p in _PARAM.finditer(m.group(2)):
            args[p.group(1)] = _value(p.group(2), types.get(p.group(1)))
        out.append(call_text(name, args))
    return out or None


class MuseDialect:
    """The streaming reader: feed it decoded text as it comes, get reasoning and content chunks back."""

    def __init__(self, tools=None):
        self.state = "header"         # header | think | text | call | idle | done
        self.buf = ""
        self.header = ""
        self.recipient = ""
        self.body = ""
        self.said = False             # content was written: a later text message starts after a blank line
        self.declared = _declared_types(tools)

    @property
    def in_think(self) -> bool:
        return self.state == "think"

    def _open(self, header: str, out: list) -> None:
        h = header.replace(START, "").strip()
        m = re.search(r"\bto=(\S+)", h)
        self.recipient = m.group(1) if m else "user"
        if self.recipient == "self":
            self.state = "think"
        elif self.recipient in ("user", "commentary", "all", "final"):
            self.state = "text"
            if self.said:
                out.append(("content", "\n\n"))
        else:
            self.state = "call"
            self.body = ""

    def _close_call(self, out: list, final: bool = False) -> None:
        calls = parse_calls(self.recipient, self.body, self.declared)
        if calls:
            for c in calls:
                out.append(("content", c))
            self.said = True
        elif self.body.strip():                                        # not a call after all: its text, as written
            out.append(("content", self.body))
            self.said = True
        self.body = ""

    def _end(self, tag: str) -> None:
        self.state = "idle" if tag == EOM else "done"

    def feed_channels(self, text: str = "", final: bool = False, reason: str | None = None) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        self.buf += text or ""
        while True:
            if self.state == "done":
                self.buf = ""
                break
            if self.state in ("header", "idle"):
                if self.state == "idle":
                    s = self.buf.lstrip()
                    if not s:
                        self.buf = ""
                        break
                    if not s.startswith(START) and not START.startswith(s):
                        self.state, self.buf = "text", s           # text outside a message: content
                        continue
                    if not s.startswith(START):
                        self.buf = s
                        break
                    self.buf = s[len(START):]
                    self.state, self.header = "header", ""
                    continue
                i = self.buf.find(MESSAGE)
                if i < 0:
                    if len(self.header) + len(self.buf) > MAX_HEADER_CHARS:      # no header after all: text
                        self.state, self.buf = "text", self.header + self.buf
                        self.header = ""
                        continue
                    if final:
                        self.buf = ""
                    break
                self.header += self.buf[:i]
                self.buf = self.buf[i + len(MESSAGE):]
                self._open(self.header, out)
                self.header = ""
                continue
            hit = _earliest_tag(self.buf)
            if hit is None:
                keep = len(self.buf) if final else _partial_tag(self.buf)
                chunk, self.buf = self.buf[:keep], self.buf[keep:]
                if self.state == "call":
                    self.body += chunk
                    if len(self.body) > MAX_CALL_CHARS:
                        self._close_call(out)
                        self.state = "text"
                elif chunk:
                    out.append(("reasoning" if self.state == "think" else "content", chunk))
                    if self.state == "text":
                        self.said = True
                if final and self.state == "call":
                    self._close_call(out, final=True)
                    self.state = "done"
                break
            i, tag = hit
            chunk, self.buf = self.buf[:i], self.buf[i + len(tag):]
            if self.state == "call":
                self.body += chunk
            elif chunk:
                out.append(("reasoning" if self.state == "think" else "content", chunk))
                if self.state == "text":
                    self.said = True
            if self.state == "call" and tag != MESSAGE:
                self._close_call(out)
            if tag in (EOM, EOT, EOS):
                self._end(tag)
            elif tag == START:                                        # a new message without the end of the last one
                self.state, self.header = "header", ""
            elif tag == MESSAGE:                                      # a stray <|message|> inside a body: text
                if self.state == "call":
                    self.body += MESSAGE
                else:
                    out.append(("reasoning" if self.state == "think" else "content", MESSAGE))
        return out


# ---- the template's variables, reasoning effort and forced calls ----

#: Strata's effort words -> the template's levels (low 8, medium 32, high 256, xhigh 512 is its `Reasoning strength`); none / off is the low level with an empty reasoning message written
#: into the prompt (finish_prompt), so the reply starts at the choice of recipient
LEVELS = ("low", "medium", "high", "xhigh")
EFFORT = {"none": None, "off": None, "disabled": None, "false": None, "no_think": None, "minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh",
          "max": "xhigh", "maximum": "xhigh"}
_DEFAULT = "xhigh"


def set_default(word) -> None:
    """The run config's reasoning default (anything unknown keeps the template's own, xhigh)."""
    global _DEFAULT
    w = str(word if word is not None else "").strip().lower()
    _DEFAULT = w if w in EFFORT else "xhigh"


def default_effort() -> str:
    return _DEFAULT


def effort_of(kwargs: dict | None) -> str | None:
    """The level a render with these kwargs asks for: low / medium / high / xhigh, or None for no reasoning."""
    kwargs = kwargs or {}
    en = kwargs.get("enable_thinking")
    if en is False:
        return None
    for key in ("reasoning_effort", "thinking_mode"):
        value = kwargs.get(key)
        if value is None or value == "":
            continue
        key2 = str(value).strip().lower()
        if key2 not in EFFORT:
            raise ValueError(f"unknown reasoning effort {value!r}: use none, low, medium, high or xhigh")
        return EFFORT[key2]
    return EFFORT.get(_DEFAULT, "xhigh")


def wants_thinking(kwargs: dict | None) -> bool:
    return effort_of(kwargs) is not None


def effort_kwargs(value) -> dict:
    if value is False:
        return {"reasoning_effort": "none"}
    key = str(value).strip().lower()
    if key not in EFFORT:
        raise ValueError(f"unknown reasoning effort {value!r}: use none, low, medium, high or xhigh")
    return {"reasoning_effort": EFFORT[key] or "none"}


def template_kwargs(kwargs: dict | None) -> dict:
    """The variables the template reads: `reasoning_effort` always one of its four levels, `bos_token` (the template writes it; serve defines none)."""
    out = dict(kwargs or {})
    level = effort_of(out)
    out["reasoning_effort"] = level or "low"
    out["strata_reasoning_off"] = level is None
    out.pop("enable_thinking", None)
    out.pop("thinking_mode", None)
    out["bos_token"] = BOS
    return out


def prepare_messages(messages: list[dict]) -> list[dict]:
    """The template needs each tool result's tool name: a result without one takes the name of the call at its place among the calls of the assistant message before it."""
    out = []
    calls: list[str] = []
    k = 0
    for m in messages:
        if not isinstance(m, dict):
            out.append(m)
            continue
        role = m.get("role")
        if role == "assistant":
            calls = [str(((c or {}).get("function") or {}).get("name") or "") for c in m.get("tool_calls") or []]
            k = 0
        elif role == "tool":
            if not m.get("name") and not m.get("tool_call_id"):
                m = {**m, "name": calls[k] if k < len(calls) and calls[k] else "tool"}
            k += 1
        else:
            calls, k = [], 0
        out.append(m)
    return out


def finish_prompt(text: str, messages, kwargs: dict, add_generation_prompt: bool = True) -> str:
    """No reasoning: an empty reasoning message after the prompt's `<|start|>assistant`, and the next message opened, so the model starts at its choice of recipient."""
    last = messages[-1] if messages and isinstance(messages[-1], dict) else None
    if add_generation_prompt and kwargs.get("strata_reasoning_off") and last is not None and last.get("role") != "assistant" and text.endswith(START + "assistant"):
        return text + " to=self" + MESSAGE + EOM + START + "assistant"
    return text


def force_text(force):
    """forced_call's opening of the call (Qwen's spelling `<tool_call>\\n<function=NAME>\\n`) in this model's: the reply starts right after `<|start|>assistant` (a forced call is made with the
    reasoning off: serve/server.py)."""
    if not isinstance(force, str):
        return force
    m = re.fullmatch(r"<tool_call>\n(?:<function=([^>\n]+)>\n)?", force)
    if not m:
        return force
    if not m.group(1):
        return " to="
    name = m.group(1)
    return f' to={name}{MESSAGE}<atem:function_calls>\n<atem:invoke name="{name}">\n'


def is_muse_template(source: str) -> bool:
    return isinstance(source, str) and "<atem:function_calls>" in source and "<|start|>assistant to=" in source
