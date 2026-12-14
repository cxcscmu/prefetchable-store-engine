"""Qwen4-35B-A3B's chat format: the generic module (python/serve/generic/chat_format.py: the folder's own tokenizer, chat
template and response_template, nothing model-specific in code) on the release's Jinja-compatible files,
tokenizer-compat/ (tokenizer.json, tokenizer_config.json with its response_template, chat_template.jinja), with the
release's reasoning switches. The release's reference tokenizer (tiktoken.model with encoding_qwen4.py) tokenizes message
data with control tokens disallowed; the compatible files render one string, tokenized with every control-token string
recognised: the ids agree for messages whose text holds no control-token string (the release's README: the compatible
template gives the same text, the ids can differ). The template states the effort in its system prompt and takes
reasoning_effort xhigh, high (its default), low or off; enable_thinking=false is off. A request's reasoning_effort (or
reasoning.effort) maps onto those: medium -> high, minimal -> low, none -> off. Tool results are the template's own
`tool` role; tool calls are Qwen3-Coder XML (<tool_call><function=NAME><parameter=KEY>...), thinking is <think>...</think>
opened by the generation prompt."""
import importlib.util
import os

_g = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "generic", "chat_format.py")
_spec = importlib.util.spec_from_file_location("generic_chat_format", _g)
_G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_G)
for _k in dir(_G):
    if not _k.startswith("__"):
        globals()[_k] = getattr(_G, _k)


class Tok(_G.Tok):
    """the generic reader on DIR/tokenizer-compat/ when the folder has it (the release's layout), else on DIR"""

    def __init__(self, path, defaults=None):
        compat = os.path.join(path, "tokenizer-compat")
        super().__init__(compat if os.path.exists(os.path.join(compat, "tokenizer_config.json")) else path, defaults)


EFFORT = {"xhigh": "xhigh", "high": "high", "medium": "high", "low": "low", "minimal": "low", "none": "off", "off": "off"}


def effort_kwargs(eff):
    """template variables for an effort name (None: the template's default, high)"""
    if not eff:
        return {}
    e = str(eff).lower()
    return {"reasoning_effort": EFFORT.get(e, e)}


def template_kwargs(req, default_effort=None, tok=None):
    """(template variables, thinking budget = 0) from a request: chat_template_kwargs as given, the effort mapped"""
    kw = dict(req.get("chat_template_kwargs") or {})
    eff = req.get("reasoning_effort")
    if not eff and isinstance(req.get("reasoning"), dict):
        eff = req["reasoning"].get("effort")
    eff = kw.pop("reasoning_effort", None) or eff or default_effort
    if kw.get("enable_thinking") is False:
        eff = None  # the template's own rule: enable_thinking=false is effort off
    return {**effort_kwargs(eff), **kw}, 0
