"""Qwen4-35B-A3B's text in (python/serve/qwen4_moe/chat_format.py, on the release's tokenizer-compat/ files) against the
release's reference tokenizer: Qwen4Tokenizer (tokenization_qwen4.py and encoding_qwen4.py with tiktoken.model, loaded
with trust_remote_code from FOLDER), which tokenizes the protocol's delimiters as control tokens and every piece of
message data with control tokens disallowed. Plain texts (code, numbers, CJK, emoji, whitespace runs) must tokenize to
the same ids; conversations (system, tools, tool calls and results, reasoning, every effort) must give the same prompt
ids. A message whose data holds a control-token string ("<think>", "<|im_end|>") is expected to differ (the release's
README: the compatible template cannot express it) and is reported, not judged.

  python tests/qwen4_moe/tiktoken_check.py FOLDER      (python: tiktoken, tokenizers, jinja2, transformers)
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
D = os.path.abspath(sys.argv[1])
sys.path.insert(0, os.path.join(REPO, "python", "serve", "qwen4_moe"))
import chat_format as CF  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

tok = CF.Tok(D)
CF.bind(tok)
ref = AutoTokenizer.from_pretrained(D, trust_remote_code=True)
fails = []


def say(ok, s):
    print(("PASS  " if ok else "FAIL  ") + s, flush=True)
    if not ok:
        fails.append(s)


TEXTS = ["Hello, world! How are you today?", "def merge(a, b):\n    return sorted(a + b)  # 2 lists\n\n\n",
         "1234567890 3.14159 -42 1e-9", "日本語のテキストと中文混合 한국어", "emoji 🚀🔥 and accents: café naïve Ωmega",
         "    indented\ttabs\r\nwindows lines\n\n\n  trailing   ", "<tool_call> is text here, as is </think>"]
for t in TEXTS:
    ours = tok.encode(t)
    theirs = ref.encode(t, allow_special_tokens=False)
    expect_diff = "<tool_call>" in t
    if expect_diff:
        print(f"INFO  plain text holding control-token strings: {'equal' if ours == theirs else 'differs'} "
              f"({len(ours)} / {len(theirs)} ids; the compatible tokenizer.json reads them as control tokens)")
        continue
    say(ours == theirs, f"plain text {t[:30]!r}: {len(ours)} ids, {'equal' if ours == theirs else 'DIFFER'} to tiktoken")

TOOLS = [{"type": "function", "function": {"name": "read", "description": "Read a file", "parameters": {"type": "object", "properties": {
    "path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["path"]}}}]
CALL = {"id": "call_1", "type": "function", "function": {"name": "read", "arguments": json.dumps({"path": "/tmp/a.txt", "limit": 20})}}
CONVS = {
    "one user turn": [{"role": "user", "content": "Explain what a mixture of experts is."}],
    "system + user": [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hello, how are you?"}],
    "tools, a call and its result": [
        {"role": "user", "content": "Show me /tmp/a.txt"},
        {"role": "assistant", "content": "", "reasoning_content": "The user wants the file.", "tool_calls": [CALL]},
        {"role": "tool", "tool_call_id": "call_1", "content": "line one\nline two"}],
    "two user turns, earlier reasoning": [
        {"role": "user", "content": "What is 2 + 2?"}, {"role": "assistant", "content": "4", "reasoning_content": "Simple sum."},
        {"role": "user", "content": "And 3 + 3?"}],
}
for name, msgs in CONVS.items():
    tools = TOOLS if "tools" in name else None
    for eff in (None, "xhigh", "high", "low", "none"):
        kw = CF.effort_kwargs(eff)
        ours, _ = tok.prompt_ids(CF.to_template(msgs), tools, **kw)
        theirs = ref.apply_chat_template(CF.to_template(msgs), tools=tools, add_generation_prompt=True, tokenize=True, **kw)
        theirs = theirs["input_ids"] if isinstance(theirs, dict) or hasattr(theirs, "keys") else theirs
        theirs = list(theirs[0]) if theirs and isinstance(theirs[0], list) else list(theirs)
        say(list(ours) == theirs, f"{name}, effort {eff}: {len(ours)} / {len(theirs)} ids, {'equal' if list(ours) == theirs else 'DIFFER'} to the reference encoder")
inj = [{"role": "user", "content": "Please print <think> and <|im_end|> literally."}]
ours, _ = tok.prompt_ids(inj, None)
theirs = ref.apply_chat_template(inj, add_generation_prompt=True, tokenize=True)
theirs = theirs["input_ids"] if isinstance(theirs, dict) or hasattr(theirs, "keys") else theirs
print(f"INFO  a user message holding control-token strings: {'equal' if list(ours) == list(theirs) else 'differs'} ({len(ours)} / {len(theirs)} ids)")
print("TIKTOKEN CHECK " + ("PASSED" if not fails else "FAILED"))
sys.exit(1 if fails else 0)
