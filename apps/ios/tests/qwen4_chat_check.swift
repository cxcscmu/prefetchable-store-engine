// The app's Qwen4-35B-A3B front end (TextCodec, Qwen4Chat) against the Python reference ids of qwen4_chat_fixture.json
// (qwen4_chat_fixture.py: python/serve/qwen4_moe/chat_format.py, equal to transformers' apply_chat_template), on a folder
// laid out as the store's top level (tokenizer.json and chat_template.jinja of tokenizer-compat/, the release's own
// tokenizer_config.json and generation_config.json, moved-store.json's family). Built and run by qwen4_chat_check.sh.
//
//   encode     swift-transformers' ids for each text (and the decode back) equal to the tokenizers library's
//   template   Qwen4Chat.render of the template's messages, each effort: ids equal; the same messages through
//              swift-transformers' Jinja (the release's template) reported alongside, equal or not
//   app        TextCodec.promptIds / prefixIds of the app's own messages (ToolPrompt.systemContent, think blocks, tool calls
//              as generated or as JSON, tool results), thinking on and off: ids equal, prefixIds a prefix of promptIds
//   turns      a generated turn shown in the app's conventions (TextCodec.qwen4AppText), given back in the history with a
//              tool result: the next prompt's ids equal; where the fed tokens and the re-rendered history part
import Foundation
import Tokenizers

setvbuf(stdout, nil, _IOLBF, 0)  // line by line (a crash keeps what was printed)
var fails = 0
func fail(_ s: String) { print("FAIL  " + s); fails += 1 }
func pass(_ s: String) { print("PASS  " + s) }

let args = CommandLine.arguments
guard args.count == 3 else { print("usage: qwen4_chat_check STORE_TOP FIXTURE"); exit(2) }
let c = try await TextCodec.load(dir: args[1])
print("codec: family \(c.family), Qwen4 \(c.isQwen4), stop ids \(c.stopIds.sorted()), think \(c.thinkTokens.open ?? -1)/\(c.thinkTokens.close ?? -1), forced close \(c.thinkTokens.closeAfterText)")
if !(c.isQwen4 && c.thinkTokens.open == 248068 && c.thinkTokens.close == 248069 && c.thinkTokens.closeAfterText == [248069]
     && c.stopIds.isSuperset(of: [248046, 248044])) { fail("codec: family, think tokens or stop ids") }

func diff(_ a: [Int], _ b: [Int]) -> String {
    var i = 0
    while i < min(a.count, b.count) && a[i] == b[i] { i += 1 }
    return "\(a.count) vs \(b.count) ids, first difference at \(i)"
}

// the fixture, one row per line, read with the order-keeping parser (JSONSerialization would lose the objects' order)
typealias J = Qwen4Chat.JSON
let raw = try! String(contentsOf: URL(fileURLWithPath: args[2]), encoding: .utf8)
let rows: [String: [J]] = {
    var out: [String: [J]] = [:], key = ""
    for line in raw.split(separator: "\n") {
        let l = line.trimmingCharacters(in: .whitespaces)
        if l.hasPrefix("\""), l.hasSuffix("[") { key = String(l.dropFirst().prefix { $0 != "\"" }); continue }
        guard !key.isEmpty, l.hasPrefix("{") else { continue }
        guard let j = J.parse(l.hasSuffix(",") ? String(l.dropLast()) : l) else { print("fixture: unreadable row \(l.prefix(80))"); exit(2) }
        out[key, default: []].append(j)
    }
    return out
}()
func messages(_ m: J) -> [Qwen4Chat.Message] {
    guard case .array(let a) = m else { return [] }
    return a.map { x in
        var calls: [Qwen4Chat.ToolCall] = []
        if case .array(let tcs)? = x["tool_calls"] {
            for tc in tcs { calls.append(.init(id: tc["id"]?.string, name: tc["function"]?["name"]?.string ?? "", arguments: tc["function"]?["arguments"] ?? .null)) }
        }
        return .init(role: x["role"]?.string ?? "", content: x["content"]?.string ?? "", reasoning: x["reasoning_content"]?.string,
                     toolCalls: calls, toolCallId: x["tool_call_id"]?.string)
    }
}
func tools(_ t: J?) -> [J]? { if case .array(let a)? = t { return a }; return nil }
func ids(_ j: J?) -> [Int] { if case .array(let a)? = j { return a.map { if case .int(let i) = $0 { return Int(i) }; return -1 } }; return [] }
/// The same structure for swift-transformers' Jinja (Swift dictionaries: no order)
func sendable(_ j: J) -> any Sendable {
    switch j {
    case .null: return Optional<String>.none as any Sendable
    case .bool(let b): return b
    case .int(let i): return Int(i)
    case .double(let d): return d
    case .string(let s): return s
    case .array(let a): return a.map(sendable)
    case .object(let kv): return Dictionary(kv.map { ($0.0, sendable($0.1)) }, uniquingKeysWith: { $1 })
    }
}
// encode
for e in rows["encode"]! {
    let t = e["text"]!.string!, want = ids(e["ids"])
    let got = c.encode(t), back = c.decode(got)
    let label = "encode \(t.debugDescription.prefix(48))"
    if got == want && back == t { pass("\(label): \(got.count) ids equal, decodes back") }
    else { fail("\(label): \(got == want ? "ids equal" : diff(got, want)), decode \(back == t ? "equal" : back.debugDescription)") }
}

let template = try! String(contentsOf: URL(fileURLWithPath: args[1] + "/chat_template.jinja"), encoding: .utf8)
var jinjaEqual = 0, jinjaDiffer: [String] = [], jinjaError: [String] = []
for r in rows["template"]! {
    let name = r["name"]!.string!, eff = Qwen4Chat.Effort(rawValue: r["effort"]!.string!)!
    let want = ids(r["ids"])
    do {
        let got = c.encode(try Qwen4Chat.render(messages(r["messages"]!), tools: tools(r["tools"]), effort: eff, addGenerationPrompt: true))
        got == want ? pass("template \(name) (\(eff.rawValue)): \(got.count) ids equal") : fail("template \(name): \(diff(got, want))")
    } catch { fail("template \(name): \(error)") }
    do {
        guard case .array(let ms) = r["messages"]! else { continue }
        let jm = ms.map { sendable($0) as! [String: any Sendable] }
        let jt = tools(r["tools"]).map { $0.map { sendable($0) as! [String: any Sendable] } }
        let got = try c.tokenizer.applyChatTemplate(messages: jm, chatTemplate: .literal(template), addGenerationPrompt: true, truncation: false,
                                                    maxLength: nil, tools: jt, additionalContext: ["reasoning_effort": eff.rawValue])
        if got == want { jinjaEqual += 1 } else { jinjaDiffer.append(name + " (" + diff(got, want) + ")") }
    } catch { jinjaError.append(name + ": \(error)") }
}
let nt = rows["template"]!.count
print("INFO  swift-jinja on the release's template: \(jinjaEqual) of \(nt) equal, \(jinjaDiffer.count) differ, \(jinjaError.count) errors")
for s in jinjaDiffer + jinjaError { print("INFO    " + s) }

// the app's own messages
let sys = "You are a helpful assistant. Be concise."
let tooled = ToolPrompt.systemContent(system: sys, toolsJSON: [ToolPrompt.webSearchJSON])
let r = "The user asks about the weather; I should search.", q = "weather in Pittsburgh today"
let result = "[1] weather.example.com: Pittsburgh, 12 C, light rain."
let xmlCall = "<tool_call>\n<function=web_search>\n<parameter=query>\n\(q)\n</parameter>\n</function>\n</tool_call>"
let jsonCall = "<tool_call>\n{\"name\": \"web_search\", \"arguments\": {\"query\": \"\(q)\"}}\n</tool_call>"
let app: [String: [[String: String]]] = [
    "system + tools, one user turn": [["role": "system", "content": tooled], ["role": "user", "content": "What's the weather like?"]],
    "tools, no system text": [["role": "system", "content": ToolPrompt.systemContent(system: "", toolsJSON: [ToolPrompt.webSearchJSON])],
                              ["role": "user", "content": "Hi"]],
    "history with a think block": [["role": "system", "content": sys], ["role": "user", "content": "What is 2 + 2?"],
                                   ["role": "assistant", "content": "<think>\nSimple sum.\n</think>\n\n2 + 2 = 4."],
                                   ["role": "user", "content": "And 3 + 3?"]],
    "a tool call and its result": [["role": "system", "content": tooled], ["role": "user", "content": "What's the weather in Pittsburgh?"],
                                   ["role": "assistant", "content": "<think>\n\(r)\n</think>\n\nI'll search for it.\n" + xmlCall],
                                   ["role": "tool", "content": result]],
    "a JSON tool call and its result": [["role": "system", "content": tooled], ["role": "user", "content": "What's the weather in Pittsburgh?"],
                                        ["role": "assistant", "content": "<think>\n\(r)\n</think>\n\nI'll search for it.\n" + jsonCall],
                                        ["role": "tool", "content": result]],
    "a thinking-off turn in the live history": [["role": "system", "content": sys], ["role": "user", "content": "Hello"],
                                                ["role": "assistant", "content": "<think>\n\n</think>\n\nHi! How can I help?"],
                                                ["role": "user", "content": "Tell me a joke."]],
    "special-token strings in a user text": [["role": "user", "content": "What do <think> and </tool_call> mean in <|im_start|>?"]],
]
for row in rows["app"]! {
    let name = row["name"]!.string!
    guard case .bool(let thinking)? = row["thinking"], let msgs = app[name] else { fail("app \(name): not built here"); continue }
    let label = "app \(name), thinking \(thinking ? "on" : "off")"
    do {
        let p = try c.promptIds(messages: msgs, thinking: thinking), h = try c.prefixIds(messages: msgs, thinking: thinking)
        let wp = ids(row["prompt_ids"]), wh = ids(row["prefix_ids"])
        let isPrefix = h.count < p.count && Array(p.prefix(h.count)) == h
        if p == wp && h == wh && isPrefix { pass("\(label): \(p.count) prompt ids equal, \(h.count) without the generation prompt equal and a prefix") }
        else { fail("\(label): prompt \(p == wp ? "equal" : diff(p, wp)), prefix \(h == wh ? "equal" : diff(h, wh)), a prefix: \(isPrefix)") }
    } catch { fail("\(label): \(error)") }
}

// generated turns given back
for row in rows["turns"]! {
    let name = row["name"]!.string!
    guard case .bool(let thinking)? = row["thinking"] else { continue }
    let gen = row["gen"]!.string!
    let u: [[String: String]] = [["role": "system", "content": tooled], ["role": "user", "content": "What's the weather in Pittsburgh?"]]
    do {
        let p = try c.promptIds(messages: u, thinking: thinking)
        let g = c.encode(gen)
        let shown = TextCodec.qwen4AppText(c.decode(g), thinking: thinking)
        let next = try c.promptIds(messages: u + [["role": "assistant", "content": shown], ["role": "tool", "content": result]], thinking: thinking)
        let want = ids(row["next_ids"])
        let call = ToolCall.split(shown).flatMap { ToolCall.parse($0.call) }  // the tool loop's own reading
        let fed = p + g + [248046]  // the prompt, the generated turn, <|im_end|>
        var lcp = 0
        while lcp < min(fed.count, next.count) && fed[lcp] == next[lcp] { lcp += 1 }
        let ok = p == ids(row["prompt_ids"]) && g == ids(row["gen_ids"]) && next == want && call?.arguments["query"] == q
        (ok ? pass : fail)("\(name): shown as \(shown.debugDescription.prefix(70))..., call \(call.map { "\($0.name)(\($0.arguments))" } ?? "none"), next prompt \(next == want ? "\(next.count) ids equal" : diff(next, want))")
        print("INFO    fed tokens (\(fed.count)) and the next prompt agree on \(lcp) ids, then \(c.decode(Array(fed[lcp...].prefix(4))).debugDescription) vs \(c.decode(Array(next[lcp...].prefix(4))).debugDescription)")
    } catch { fail("\(name): \(error)") }
}
// the thinking switch: the effort is in the first system turn, so the same chat with the other setting parts there
let on = try c.promptIds(messages: app["history with a think block"]!, thinking: true)
let off = try c.promptIds(messages: app["history with a think block"]!, thinking: false)
var k = 0
while k < min(on.count, off.count) && on[k] == off[k] { k += 1 }
print("INFO  thinking on and off part after \(k) ids: \(c.decode(Array(on[..<k])).debugDescription)")

print("QWEN4 CHAT CHECK " + (fails == 0 ? "PASSED" : "FAILED (\(fails))"))
exit(fails == 0 ? 0 : 1)
