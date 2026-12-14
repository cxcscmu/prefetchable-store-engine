"""DeepSeek-V4.1-Flash's chat format for python/serve/dmserve.py: the interface of python/serve/generic/chat_format.py
(Tok, template_kwargs, parse_turn, to_message, to_template, StreamSplitter, bind, tool_skeletons).

Prompt rendering, in order of preference:
  1. the folder's own Jinja template (tokenizer_config.json chat_template, else chat_template.jinja): the generic
     module, unchanged (a template written for the release, or one supplied with the converted folder);
  2. the release's reference encoder, encoding/encoding.py (encode_messages(messages, thinking_mode, drop_thinking), as
     train/router_deepseek_v41.py renders its data: tools attached to the system message, tool-call arguments as JSON
     strings). It is Python code from the model folder, so it runs only when DMSERVE_TRUST_RELEASE_ENCODING=1 is set
     (the same decision as transformers' trust_remote_code); otherwise the folder is refused with that explanation.
A request's reasoning_effort (or reasoning.effort, chat_template_kwargs.thinking) selects the mode: none / off / minimal
-> chat (no reasoning), anything else -> thinking. The template receives `thinking` (bool) and `thinking_mode`.

Responses: the folder's response_template when it declares one (the generic schema); otherwise DeepSeek's DSML turn
format, parsed here: reasoning up to </think> (opened by the prompt in thinking mode, or by the model's own <think>), the
text, then tool calls

  <｜DSML｜function_calls>
  <｜DSML｜invoke name="NAME">
  <｜DSML｜parameter name="KEY" string="true|false">VALUE</｜DSML｜parameter>
  </｜DSML｜invoke>
  </｜DSML｜function_calls>

(string="true": the value is the text; "false": JSON). This is DeepSeek-V3.2's published DSML syntax; it has not been
checked against V4.1's own encoder output (docs/RELEASE_UNIFIED.md: release qualification runs a real tool round trip).
"""
import importlib.util
import json
import os
import re

_g = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "generic", "chat_format.py")
_spec = importlib.util.spec_from_file_location("generic_chat_format", _g)
_G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_G)
for _k in dir(_G):
    if not _k.startswith("__"):
        globals()[_k] = getattr(_G, _k)

TRUST_ENV = "DMSERVE_TRUST_RELEASE_ENCODING"
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
FC_OPEN, FC_CLOSE = "<｜DSML｜function_calls>", "</｜DSML｜function_calls>"
END_MARKS = ("<｜end▁of▁sentence｜>", "<｜end_of_sentence｜>")
INVOKE_RE = re.compile(r"<｜DSML｜invoke\s+name=\"([^\"]*)\"\s*>(.*?)</｜DSML｜invoke>", re.S)
PARAM_RE = re.compile(r"<｜DSML｜parameter\s+name=\"([^\"]*)\"(?:\s+string=\"(true|false)\")?\s*>(.*?)</｜DSML｜parameter>", re.S)
OFF = ("none", "off", "minimal", "false", "0")


def _has_template(path):
    tc = os.path.join(path, "tokenizer_config.json")
    if os.path.exists(tc) and json.load(open(tc)).get("chat_template"):
        return True
    return os.path.exists(os.path.join(path, "chat_template.jinja"))


class DsmlParser:
    """the response schema when the folder declares none: DeepSeek's think / DSML turn (see the module text)"""

    def __init__(self, lead=""):
        self.lead = lead  # the generation prompt's opened field ("<think>" in thinking mode)

    def hold_from(self, text):
        """where streaming must stop: a tool-call block, or a marker possibly beginning at the end of the text"""
        cut = len(text)
        i = text.find(FC_OPEN)
        if i >= 0:
            cut = min(cut, i)
        for m in (FC_OPEN, THINK_CLOSE, THINK_OPEN) + END_MARKS:
            for k in range(min(len(m) - 1, len(text)), 0, -1):
                if text.endswith(m[:k]):
                    cut = min(cut, len(text) - k)
                    break
        return cut


def _value(raw, is_string):
    if is_string == "true":
        return raw
    try:
        return json.loads(raw)
    except Exception:
        return raw


def parse_dsml(text, thinking=False):
    """a generated turn -> (reasoning or None, content, OpenAI tool calls)"""
    for m in END_MARKS:
        text = text.replace(m, "")
    reasoning = None
    t = text
    if not thinking and t.lstrip().startswith(THINK_OPEN):
        t, thinking = t.lstrip()[len(THINK_OPEN):], True
    if thinking:
        i = t.find(THINK_CLOSE)
        reasoning, t = (t, "") if i < 0 else (t[:i], t[i + len(THINK_CLOSE):])
        reasoning = reasoning.strip() or None
    elif t.lstrip().startswith(THINK_CLOSE):  # chat mode: the prompt closed an empty reasoning field
        t = t.lstrip()[len(THINK_CLOSE):]
    calls = []
    i = t.find(FC_OPEN)
    content = t if i < 0 else t[:i]
    if i >= 0:
        j = t.find(FC_CLOSE, i)
        block = t[i + len(FC_OPEN): j if j >= 0 else len(t)]
        for name, body in INVOKE_RE.findall(block):  # only complete invokes (a call cut by max_tokens is not a call)
            args = {k: _value(v.strip("\n") if s == "true" else v.strip(), s) for k, s, v in PARAM_RE.findall(body)}
            calls.append({"id": call_id(), "type": "function", "function": {"name": name.strip(), "arguments": json.dumps(args, ensure_ascii=False)}})
    return reasoning, content.strip(), calls


class Tok(_G.Tok):
    def __init__(self, path, defaults=None):
        self.enc = None
        if _has_template(path):
            super().__init__(path, defaults)
            if not self.response_template:  # the thinking-mode generation prompt: does it open the reasoning field?
                u = [{"role": "user", "content": "x"}]
                try:
                    gp = self.render(u, None, add_generation_prompt=True, thinking=True, thinking_mode="thinking")
                except Exception:
                    gp = ""
                self.parser = DsmlParser(THINK_OPEN if gp.rstrip().endswith(THINK_OPEN) else "")
            return
        enc = os.path.join(path, "encoding", "encoding.py")
        if not os.path.exists(enc):
            raise SystemExit(f"{path}: no chat template (tokenizer_config.json chat_template / chat_template.jinja) and no "
                             "encoding/encoding.py: copy the release's encoding/ folder, or pass --format with a template")
        if os.environ.get(TRUST_ENV) != "1":
            raise SystemExit(f"{path} renders prompts with the release's encoding/encoding.py (Python code from the model "
                             f"folder); set {TRUST_ENV}=1 to run it, or supply a chat_template.jinja")
        from tokenizers import Tokenizer

        spec = importlib.util.spec_from_file_location("dsv41_release_encoding", enc)
        self.enc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.enc)
        self.tk = Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
        tc = json.load(open(os.path.join(path, "tokenizer_config.json"))) if os.path.exists(os.path.join(path, "tokenizer_config.json")) else {}
        tok_of = lambda t: t.get("content") if isinstance(t, dict) else t
        self.bos_token, self.eos_token = tok_of(tc.get("bos_token")), tok_of(tc.get("eos_token"))
        self.response_template, self.chat_template = None, ""
        self.defaults = dict(defaults or {})
        self.uses_effort = True
        u = [{"role": "user", "content": "x"}]
        self.gp = THINK_OPEN if self.render(u, None, thinking_mode="thinking").rstrip().endswith(THINK_OPEN) else ""
        self.parser = DsmlParser(self.gp)

    def render(self, messages, tools=None, add_generation_prompt=True, **kw):
        if self.enc is None:
            return super().render(messages, tools, add_generation_prompt, **kw)
        kw = {**self.defaults, **{k: v for k, v in kw.items() if v is not None}}
        ms = [dict(m) for m in messages]
        for m in ms:  # the encoder's message form: tool-call arguments as JSON strings
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", {})
                if not isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.dumps(fn.get("arguments") or {}, ensure_ascii=False)
        if tools:
            if not ms or ms[0].get("role") != "system":
                ms.insert(0, {"role": "system", "content": ""})
            ms[0]["tools"] = tools
        mode = kw.get("thinking_mode") or ("thinking" if kw.get("thinking", True) else "chat")
        # the encoder adds the assistant prefix after a user / tool turn itself; a conversation ending in an assistant
        # turn (add_generation_prompt=False) renders without one
        return self.enc.encode_messages(ms, thinking_mode=mode, drop_thinking=bool(kw.get("drop_thinking", True)))

    def thinking(self, ids):
        return bool(self.parser.lead) and self.decode(ids[-8:]).rstrip().endswith(self.parser.lead)


def template_kwargs(req, default_effort=None, tok=None):
    """(template variables, thinking budget = 0): chat_template_kwargs as given, the effort mapped to thinking / chat"""
    kw = dict(req.get("chat_template_kwargs") or {})
    eff = req.get("reasoning_effort")
    if not eff and isinstance(req.get("reasoning"), dict):
        eff = req["reasoning"].get("effort")
    eff = kw.pop("reasoning_effort", None) or eff or default_effort
    on = kw.get("thinking", kw.get("enable_thinking", True))
    if eff is not None and str(eff).lower() in OFF:
        on = False
    kw.pop("enable_thinking", None)
    kw["thinking"] = bool(on)
    kw.setdefault("thinking_mode", "thinking" if on else "chat")
    return kw, 0


PARSER = [None]


def parse_turn(text, thinking=False, tools=(), parser=None):
    sch = parser or PARSER[0]
    if isinstance(sch, DsmlParser):
        return parse_dsml(text, thinking and bool(sch.lead))
    return _G.parse_turn(text, thinking, tools, sch)


class StreamSplitter:
    """reasoning_content and content sent as they grow (prefixes of the final parse); tool calls at the end"""

    def __init__(self, thinking, send, parser=None):
        self.text, self.sent, self.send, self.parser = "", {"reasoning_content": "", "content": ""}, send, parser or PARSER[0]
        self.thinking = thinking

    def feed(self, piece):
        self.text += piece
        cut = self.parser.hold_from(self.text)
        r, c, _ = parse_turn(self.text[: max(0, cut)], self.thinking, (), self.parser)
        for field, v in (("reasoning_content", r or ""), ("content", c or "")):
            s = self.sent[field]
            if len(v) > len(s) and v.startswith(s):
                self.send(field, v[len(s):])
                self.sent[field] = v


def bind(tok):
    PARSER[0] = tok.parser
    _G.bind(tok)
