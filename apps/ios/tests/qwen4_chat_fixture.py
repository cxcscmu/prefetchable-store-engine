"""The reference ids of apps/ios/tests/qwen4_chat_check.swift (the app's Qwen4-35B-A3B front end, TextCodec and Qwen4Chat):
python/serve/qwen4_moe/chat_format.py on the release's Jinja-compatible files (FOLDER/tokenizer-compat/), each prompt also
equal to transformers' apply_chat_template on them (checked here). Written to qwen4_chat_fixture.json beside this file:

  encode    texts (ordinary, code, CJK, emoji, composed and decomposed accents, special-token strings, the template's own
            12 KB) and their ids
  template  tests/qwen4_moe/chat_check.py's 4 conversations x its 7 efforts (mapped onto the template's xhigh / high / low /
            off as the server does), OpenAI messages as the template takes them, and the prompt ids
  app       the app's own shapes (system prompt + the web_search tools block, a history turn with a think block, a tool
            call and its result, a call written as JSON, a thinking-off turn as the live history gives it back, a user
            text holding special-token strings), thinking on and off: the template's messages they stand for, the prompt
            ids and the ids without the generation prompt
  turns     a generated turn (thinking on and off) parsed by parse_turn, put in the history with a tool result: the ids
            of the next prompt

  python apps/ios/tests/qwen4_chat_fixture.py FOLDER      (python: tokenizers, jinja2, transformers)
"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
D = os.path.abspath(sys.argv[1])
sys.path.insert(0, os.path.join(REPO, "python", "serve", "qwen4_moe"))
import chat_format as CF  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

tok = CF.Tok(D)
CF.bind(tok)
hf = AutoTokenizer.from_pretrained(os.path.join(D, "tokenizer-compat"))
# the app's web_search tool spec, as ChatTemplate.swift declares it
WEB = json.loads(re.search(r'webSearchJSON = #"(.*)"#', open(os.path.join(HERE, "..", "MovedStore", "ChatTemplate.swift")).read()).group(1))


def ids(msgs, tools, gen=True, **kw):
    m = CF.to_template(msgs)
    text = tok.render(m, tools, add_generation_prompt=gen, **kw)
    ours = tok.encode(text)
    ref = hf.apply_chat_template(m, tools=tools, add_generation_prompt=gen, tokenize=True, **kw)
    ref = list(ref["input_ids"] if hasattr(ref, "keys") else ref)
    assert ours == ref, f"chat_format and apply_chat_template differ: {msgs}"
    return ours


out = {"encode": [], "template": [], "app": [], "turns": []}
for t in ["The history of the city of Pittsburgh begins with", "def f(x):\n    return x ** 2  # square\n\n\n",
          "  leading spaces, trailing\t\ttabs  ", "東京は日本の首都です。", "Emoji: 🙂👍🏽 and 1234567890 digits", "café", "café",
          "Ｆｕｌｌ ｗｉｄｔｈ ＡＢＣ", "I'LL, you'Re, IT'S", "<|im_start|>user\nhi<|im_end|>", "What does <think> do? And </think>, <tool_call>?",
          "<tool_response>x</tool_response>", "a\r\nb\n\n\nc",
          open(os.path.join(D, "tokenizer-compat", "chat_template.jinja")).read()]:  # 12 KB of mixed text and markup
    out["encode"].append({"text": t, "ids": tok.encode(t)})

TOOLS = [{"type": "function", "function": {"name": "read", "description": "Read a file", "parameters": {"type": "object", "properties": {
    "path": {"type": "string", "description": "the file"}, "limit": {"type": "integer"}}, "required": ["path"]}}},
         {"type": "function", "function": {"name": "bash", "description": "Run a command", "parameters": {"type": "object", "properties": {
             "command": {"type": "string"}}, "required": ["command"]}}}]
CALL = {"id": "call_1", "type": "function", "function": {"name": "read", "arguments": json.dumps({"path": "/tmp/a.txt", "limit": 20})}}
CONVS = {  # tests/qwen4_moe/chat_check.py's
    "one user turn": [{"role": "user", "content": "Explain what a mixture of experts is."}],
    "system + user": [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hello, how are you?"}],
    "tools, a call and its result": [
        {"role": "system", "content": "You are a coding agent."}, {"role": "user", "content": "Show me /tmp/a.txt"},
        {"role": "assistant", "content": "", "reasoning_content": "The user wants the file.", "tool_calls": [CALL]},
        {"role": "tool", "tool_call_id": "call_1", "content": "line one\nline two"}],
    "two user turns, earlier reasoning": [
        {"role": "user", "content": "What is 2 + 2?"}, {"role": "assistant", "content": "4", "reasoning_content": "Simple sum."},
        {"role": "user", "content": "And 3 + 3?"}],
}
for name, msgs in CONVS.items():
    tools = TOOLS if "tools" in name else None
    for eff in (None, "xhigh", "high", "medium", "low", "minimal", "none"):
        kw = CF.effort_kwargs(eff)
        out["template"].append({"name": f"{name}, effort {eff}", "effort": kw.get("reasoning_effort", "high"), "tools": tools,
                                "messages": CF.to_template(msgs), "ids": ids(msgs, tools, **kw)})

SYS = "You are a helpful assistant. Be concise."
R = "The user asks about the weather; I should search."
Q = "weather in Pittsburgh today"
CALLQ = {"type": "function", "function": {"name": "web_search", "arguments": json.dumps({"query": Q})}}
RESULT = "[1] weather.example.com: Pittsburgh, 12 C, light rain."
APP = {  # the template's messages each app shape stands for (qwen4_chat_check.swift builds the app's own messages)
    "system + tools, one user turn": ([{"role": "system", "content": SYS}, {"role": "user", "content": "What's the weather like?"}], [WEB]),
    "tools, no system text": ([{"role": "user", "content": "Hi"}], [WEB]),
    "history with a think block": ([{"role": "system", "content": SYS}, {"role": "user", "content": "What is 2 + 2?"},
                                    {"role": "assistant", "content": "2 + 2 = 4.", "reasoning_content": "Simple sum."},
                                    {"role": "user", "content": "And 3 + 3?"}], None),
    "a tool call and its result": ([{"role": "system", "content": SYS}, {"role": "user", "content": "What's the weather in Pittsburgh?"},
                                    {"role": "assistant", "content": "I'll search for it.", "reasoning_content": R, "tool_calls": [CALLQ]},
                                    {"role": "tool", "content": RESULT}], [WEB]),
    "a JSON tool call and its result": ([{"role": "system", "content": SYS}, {"role": "user", "content": "What's the weather in Pittsburgh?"},
                                         {"role": "assistant", "content": "I'll search for it.", "reasoning_content": R, "tool_calls": [CALLQ]},
                                         {"role": "tool", "content": RESULT}], [WEB]),
    "a thinking-off turn in the live history": ([{"role": "system", "content": SYS}, {"role": "user", "content": "Hello"},
                                                 {"role": "assistant", "content": "Hi! How can I help?", "reasoning_content": ""},
                                                 {"role": "user", "content": "Tell me a joke."}], None),
    "special-token strings in a user text": ([{"role": "user", "content": "What do <think> and </tool_call> mean in <|im_start|>?"}], None),
}
for name, (msgs, tools) in APP.items():
    for thinking in (True, False):
        kw = CF.effort_kwargs("high" if thinking else "off")
        out["app"].append({"name": name, "thinking": thinking, "messages": CF.to_template(msgs), "tools": tools,
                           "prompt_ids": ids(msgs, tools, **kw), "prefix_ids": ids(msgs, tools, gen=False, **kw)})

# a generated turn after the system + tools prompt: parsed, then given back in the history with the search's result
U = [{"role": "system", "content": SYS}, {"role": "user", "content": "What's the weather in Pittsburgh?"}]
for thinking, gen in ((True, R + "</think>I'll search for it.\n<tool_call>\n<function=web_search>\n<parameter=query>\n" + Q
                       + "\n</parameter>\n</function>\n</tool_call>"),
                      (False, "I'll search for it.\n<tool_call>\n<function=web_search>\n<parameter=query>\n" + Q
                       + "\n</parameter>\n</function>\n</tool_call>")):
    kw = CF.effort_kwargs("high" if thinking else "off")
    p = ids(U, [WEB], **kw)
    assert tok.thinking(p) == thinking
    r, c, calls = CF.parse_turn(gen + "<|im_end|>", thinking, [WEB])
    assert len(calls) == 1 and (r == R if thinking else r is None), (r, c, calls)
    msg = {"role": "assistant", "content": c, "tool_calls": calls, **({"reasoning_content": r} if r is not None else {})}
    out["turns"].append({"name": "generated turn, thinking " + ("on" if thinking else "off"), "thinking": thinking, "gen": gen,
                         "prompt_ids": p, "gen_ids": tok.encode(gen), "next_ids": ids(U + [msg, {"role": "tool", "content": RESULT}], [WEB], **kw)})

path = os.path.join(HERE, "qwen4_chat_fixture.json")
with open(path, "w") as f:
    f.write("{\n")
    for i, (k, rows) in enumerate(out.items()):
        f.write(f' "{k}": [\n' + ",\n".join("  " + json.dumps(r, ensure_ascii=False) for r in rows) + "\n ]" + (",\n" if i < len(out) - 1 else "\n"))
    f.write("}\n")
print(f"{path}: " + ", ".join(f"{len(v)} {k}" for k, v in out.items()))
