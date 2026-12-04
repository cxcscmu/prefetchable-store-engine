import Foundation

/// Qwen4-35B-A3B's text front end without a Jinja engine: a hand-written renderer equivalent to the release's
/// Jinja-compatible chat_template.jinja (tokenizer-compat/, copied to the store's top level by the converter). The spec is
/// the engine's Python front end (python/serve/qwen4_moe/chat_format.py: jinja2 with transformers' tojson =
/// json.dumps(ensure_ascii=False, ...), equal to transformers' apply_chat_template); apps/ios/tests/qwen4_chat_check.sh
/// compares the ids. swift-jinja renders the template, but its objects are Swift dictionaries: the tools' JSON and a tool
/// call's parameters lose the order the template writes them in (the check shows the cases).
///
/// The format, in short:
/// - always a first system turn `<|im_start|>system\nReasoning effort is set to E.` (E: xhigh, high (the default), low or
///   off), then, with tools, `\n\n# Tools ...<tools>\n` + one JSON line per tool + `</tools>...`, then `<|im_end|>\n`; a
///   system message is its own turn after it;
/// - an assistant turn is `<|im_start|>assistant\n<think>` + reasoning (trimmed) + `</think>` + content (trimmed) + its
///   calls, each `<tool_call>\n<function=NAME>\n` + `<parameter=K>\nV\n</parameter>\n` per argument +
///   `</function>\n</tool_call>`, then `<|im_end|>\n` (no newlines around the think block);
/// - a tool result is its own `tool` turn, `<|im_start|>tool\n` + result + `\n<|im_end|>\n`;
/// - the generation prompt is `<|im_start|>assistant\n<think>` (effort off: `<think></think>`).
public enum Qwen4Chat {
    public typealias JSON = InklingChat.JSON

    /// The template's reasoning_effort values (the Python front end maps medium -> high, minimal -> low, none -> off).
    public enum Effort: String, CaseIterable, Sendable { case xhigh, high, low, off }

    public struct ToolCall: Sendable {
        public var id: String?
        public var name: String
        public var arguments: JSON  // an object (the template refuses anything else but null)
        public init(id: String? = nil, name: String, arguments: JSON) { self.id = id; self.name = name; self.arguments = arguments }
    }

    public struct Message: Sendable {
        public var role: String  // system | developer | user | assistant | tool
        public var content: String
        public var reasoning: String?  // reasoning_content of an assistant turn
        public var toolCalls: [ToolCall]
        public var toolCallId: String?
        public init(role: String, content: String, reasoning: String? = nil, toolCalls: [ToolCall] = [], toolCallId: String? = nil) {
            self.role = role; self.content = content; self.reasoning = reasoning; self.toolCalls = toolCalls; self.toolCallId = toolCallId
        }
    }

    public enum RenderError: Error, Equatable { case unknownRole(String), badTool, badArguments(String) }

    static let toolsHead = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
    static let toolsTail = "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>"

    /// Python's str.strip() (Jinja's trim): the whitespace str.isspace() takes, \x1c-\x1f included.
    static let pyWhitespace = CharacterSet.whitespacesAndNewlines.union(CharacterSet(charactersIn: "\u{1C}\u{1D}\u{1E}\u{1F}"))
    static func trim(_ s: String) -> String { s.trimmingCharacters(in: pyWhitespace) }

    /// The prompt text. tools: OpenAI tool objects ({"type": "function", "function": {...}}) as order-kept JSON.
    public static func render(_ messages: [Message], tools: [JSON]? = nil, effort: Effort = .high, addGenerationPrompt: Bool) throws -> String {
        var out = "<|im_start|>system\nReasoning effort is set to " + effort.rawValue + "."
        if let tools, !tools.isEmpty {
            out += "\n\n" + toolsHead
            for t in tools {
                guard case .object = t else { throw RenderError.badTool }
                if t["type"]?.string == "function", t["function"] != nil {
                    out += t.dumps()
                } else if let f = t["function"] {
                    out += JSON.object([("type", .string("function")), ("function", f)]).dumps()
                } else {
                    out += JSON.object([("type", .string("function")), ("function", t)]).dumps()
                }
                out += "\n"
            }
            out += toolsTail
        }
        out += "<|im_end|>\n"
        for m in ordered(messages) {
            let role = m.role == "developer" ? "system" : m.role
            switch role {
            case "system", "user":
                out += "<|im_start|>" + role + "\n" + m.content + "<|im_end|>\n"
            case "assistant":
                // effort off with no reasoning renders `<think></think>` as well: the same text
                out += "<|im_start|>assistant\n<think>" + trim(m.reasoning ?? "") + "</think>" + trim(m.content)
                for c in m.toolCalls {
                    out += "<tool_call>\n<function=" + c.name + ">\n"
                    switch c.arguments {
                    case .object(let kv):
                        for (k, v) in kv {
                            out += "<parameter=" + k + ">\n" + (v.string ?? v.dumps()) + "\n</parameter>\n"
                        }
                    case .null: break
                    case .string(let s) where trim(s).isEmpty: break
                    default: throw RenderError.badArguments(c.name)
                    }
                    out += "</function>\n</tool_call>"
                }
                out += "<|im_end|>\n"
            case "tool":
                out += "<|im_start|>tool\n" + m.content + "\n<|im_end|>\n"
            default:
                throw RenderError.unknownRole(m.role)
            }
        }
        if addGenerationPrompt { out += "<|im_start|>assistant\n<think>" + (effort == .off ? "</think>" : "") }
        return out
    }

    /// The template's tool-result order: a run of tool messages is sorted by the position of the call it answers
    /// (tool_call_id against the ids of the last assistant turn's calls) when every one of them resolves; else kept.
    static func ordered(_ messages: [Message]) -> [Message] {
        var out: [Message] = [], callIds: [String] = []
        var pending: [(Int?, Message)] = [], unresolved = false
        func flush() {
            if !unresolved { pending = pending.enumerated().sorted { ($0.element.0 ?? 0, $0.offset) < ($1.element.0 ?? 0, $1.offset) }.map(\.element) }
            out += pending.map(\.1)
            pending = []
            unresolved = false
        }
        for m in messages {
            if m.role != "tool" {
                flush()
                if m.role == "assistant" { callIds = m.toolCalls.compactMap(\.id) }
                out.append(m)
            } else {
                let pos = m.toolCallId.flatMap { callIds.firstIndex(of: $0) }
                if pos == nil { unresolved = true }
                pending.append((pos, m))
            }
        }
        flush()
        return out
    }

    // MARK: - The generated turn

    /// A generated turn (decoded with its special tokens) after the generation prompt: with thinking on the prompt opened
    /// `<think>`, so the text up to `</think>` is the reasoning (nil: thinking off) and the rest the content, tool calls
    /// included as generated.
    public static func parseTurn(_ raw: String, thinking: Bool) -> (reasoning: String?, closed: Bool, content: String) {
        guard thinking else { return (nil, false, raw) }
        guard let c = raw.range(of: "</think>") else { return (raw, false, "") }
        return (String(raw[..<c.lowerBound]), true, String(raw[c.upperBound...]))
    }

    /// A `<tool_call>` body as a call: Qwen3-Coder XML (`<function=NAME>` + `<parameter=K>\nV\n</parameter>`, every value a
    /// string, in order) or JSON ({"name": N, "arguments": {...}}, Qwen2.5 / Hermes style). nil: neither.
    public static func parseCall(_ body: String) -> ToolCall? {
        let b = trim(body)
        if b.hasPrefix("{"), let j = JSON.parse(b), let name = j["name"]?.string {
            var args = j["arguments"] ?? j["parameters"] ?? .object([])
            if case .string(let s) = args { args = JSON.parse(s) ?? .object([]) }
            return ToolCall(name: name, arguments: args)
        }
        guard let f = b.range(of: "<function=") else { return nil }
        let afterF = b[f.upperBound...]
        guard let gt = afterF.firstIndex(of: ">") else { return nil }
        let name = String(afterF[..<gt])
        var args: [(String, JSON)] = []
        var rest = afterF[afterF.index(after: gt)...]
        while let p = rest.range(of: "<parameter=") {
            let a = rest[p.upperBound...]
            guard let g = a.firstIndex(of: ">") else { break }
            let key = String(a[..<g])
            let vStart = a.index(after: g)
            let end = a[vStart...].range(of: "</parameter>")
            var v = String(end.map { a[vStart..<$0.lowerBound] } ?? a[vStart...])
            // the template writes "\n" + value + "\n" around each value
            if v.hasPrefix("\n") { v.removeFirst() }
            if v.hasSuffix("\n") { v.removeLast() }
            if let i = args.firstIndex(where: { $0.0 == key }) { args[i].1 = .string(v) } else { args.append((key, .string(v))) }
            guard let e = end else { break }
            rest = a[e.upperBound...]
        }
        return name.isEmpty ? nil : ToolCall(name: name, arguments: .object(args))
    }
}
