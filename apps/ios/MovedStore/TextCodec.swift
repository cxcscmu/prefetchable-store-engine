// The text side the engine leaves to the app: the model folder's tokenizer and chat template (swift-transformers), stop
// ids and the think-block tokens.
//
// Three front ends, chosen by the folder's moved-store.json `family`:
// - Qwen3.6-35B-A3B (qwen3_5_moe): the release's Jinja template through swift-transformers (ChatPrompt);
// - Inkling 2 Mini (inkling2_loop): InklingChat, the hand-written renderer of its template (InklingChatTemplate.swift;
//   swift-jinja is never used for it). The app's messages keep the Qwen conventions (a `<think>` block and `<tool_call>`
//   JSON in an assistant's content, the tools block in the system content: ToolPrompt), and are mapped onto Inkling's
//   messages here (inklingMessages); a generated Inkling turn is shown in the same conventions (inklingAppText);
// - Qwen4-35B-A3B (qwen4_moe): Qwen4Chat, the hand-written renderer of its template (Qwen4ChatTemplate.swift), the app's
//   messages mapped onto its messages the same way (qwen4Messages) and a generated turn shown in the app's conventions
//   (qwen4AppText).
import Foundation
import Tokenizers

public final class TextCodec: @unchecked Sendable {
    public let tokenizer: Tokenizer
    public let stopIds: Set<Int>
    public let thinkTokens: ThinkTokens
    public let dir: String
    /// The folder's model family (moved-store.json `family`), "" when unknown.
    public let family: String
    public var isInkling: Bool { family == "inkling2_loop" }
    public var isQwen4: Bool { family == "qwen4_moe" }
    /// A generated turn is parsed and shown in the app's conventions (appText), not as decoded.
    public var mapsTurn: Bool { isInkling || isQwen4 }
    /// Inkling: the app's thinking switch. On: the template's default effort (0.9, "high"); the thinking limit setting
    /// still ends a long reasoning segment. Off: effort "none" (0) and the model's turn opened as an answer
    /// (`<|message_model|><|content_text|>` after the prompt): at effort 0 alone it still reasons first. This is the counterpart of Qwen's thinking-off generation
    /// prompt (an empty think block), and the history renders it back exactly (an answer-only turn).
    public var inklingEffortOn: InklingChat.Effort? = nil
    public static let inklingEffortOff = InklingChat.Effort.name("none")
    public static let inklingAnswerLead = "<|message_model|><|content_text|>"
    public static let inklingAnswerLeadIds = [200001, 200004]
    /// The text the prompt already holds of the model's turn (thinking off: the answer's opening), for parsing a reply.
    public func inklingLead(thinking: Bool) -> String { isInkling && !thinking ? Self.inklingAnswerLead : "" }
    /// Qwen4: the app's thinking switch. On: the template's default effort, high; the thinking limit setting still ends a
    /// long think block. Off: effort off (the template's own rule for enable_thinking=false: its generation prompt closes
    /// the block, `<think></think>`). The effort is stated in the first system turn, so a change re-renders the chat
    /// from its start (as Inkling's effort message).
    public var qwen4EffortOn = Qwen4Chat.Effort.high
    public static let qwen4EffortOff = Qwen4Chat.Effort.off

    init(tokenizer: Tokenizer, stopIds: Set<Int>, dir: String, family: String) {
        self.tokenizer = tokenizer
        self.dir = dir
        self.family = family
        if family == "inkling2_loop" {
            // <|content_thinking|> 200008 opens the reasoning, <|end_message|> 200010 closes it; a forced close is
            // <|end_message|><|message_model|><|content_text|> (the answer's segment)
            self.thinkTokens = ThinkTokens(open: 200008, close: 200010, forcedClose: [200010, 200001, 200004])
            self.stopIds = stopIds.union(InklingChat.stopIds)
        } else if family == "qwen4_moe" {
            // `<think>` / `</think>` as Qwen3.6 (special tokens here); a forced close is `</think>` alone: the template has
            // no newlines around the block (`reasoning</think>content`)
            let t = ThinkTokens(tokenizer)
            self.thinkTokens = t.close.map { ThinkTokens(open: t.open ?? -1, close: $0, forcedClose: [$0], imStart: t.imStart) } ?? t
            self.stopIds = stopIds
        } else {
            self.thinkTokens = ThinkTokens(tokenizer)
            self.stopIds = stopIds
        }
    }

    /// tokenizer.json, tokenizer_config.json, chat_template.jinja and generation_config.json of `dir`.
    /// Qwen4: the store's tokenizer_config.json is the release's own (tokenizer_class Qwen4Tokenizer, its reference
    /// tiktoken tokenizer), which swift-transformers does not know; tokenizer.json is the Jinja-compatible copy (BPE), so
    /// the tokenizer is loaded with swift-transformers' BPE fallback (strict: false).
    public static func load(dir: String) async throws -> TextCodec {
        let fam = family(dir: dir)
        let tk = try await AutoTokenizer.from(modelFolder: URL(fileURLWithPath: dir), strict: fam != "qwen4_moe")
        var stop = Set<Int>()
        if let d = try? Data(contentsOf: URL(fileURLWithPath: dir + "/generation_config.json")),
           let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any] {
            if let a = j["eos_token_id"] as? [NSNumber] { a.forEach { stop.insert($0.intValue) } }
            if let a = j["eos_token_id"] as? NSNumber { stop.insert(a.intValue) }
        }
        if let e = tk.eosTokenId { stop.insert(e) }
        return TextCodec(tokenizer: tk, stopIds: stop, dir: dir, family: fam)
    }

    /// moved-store.json's `family` (a small read: the key is near the top of the file).
    public static func family(dir: String) -> String {
        guard let d = try? Data(contentsOf: URL(fileURLWithPath: dir + "/moved-store.json")),
              let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else { return "" }
        return j["family"] as? String ?? ""
    }

    /// The prompt ids (add_generation_prompt, enable_thinking = `thinking`). Inkling: its
    /// render (no generation prompt: the model opens its own turn), effort from `thinking`. Qwen4: its render with the
    /// generation prompt, effort from `thinking`.
    public func promptIds(messages: [[String: String]], thinking: Bool) throws -> [Int] {
        if isInkling { return encode(try inklingRender(messages, thinking: thinking)) + (thinking ? [] : Self.inklingAnswerLeadIds) }
        if isQwen4 { return encode(try qwen4Render(messages, effort: thinking ? qwen4EffortOn : Self.qwen4EffortOff, addGenerationPrompt: true)) }
        return try ChatPrompt.ids(tokenizer, messages: messages, thinking: thinking)
    }

    /// The ids of `messages` without the generation prompt (a prefix of promptIds when the template is prefix-stable).
    /// Inkling has no generation prompt: its render (thinking off: promptIds less the answer's opening). Qwen4: its render
    /// without the generation prompt (the text is a prefix of promptIds' and ends in `<|im_end|>\n`, before the special
    /// `<|im_start|>`, so the ids are a prefix too).
    public func prefixIds(messages: [[String: String]], thinking: Bool) throws -> [Int] {
        if isInkling { return encode(try inklingRender(messages, thinking: thinking)) }
        if isQwen4 { return encode(try qwen4Render(messages, effort: thinking ? qwen4EffortOn : Self.qwen4EffortOff, addGenerationPrompt: false)) }
        return try ChatPrompt.ids(tokenizer, messages: messages.map { $0 as [String: any Sendable] }, thinking: thinking, tools: nil,
                                  addGenerationPrompt: false)
    }

    public func decode(_ ids: [Int]) -> String { tokenizer.decode(tokens: ids) }
    public func encode(_ text: String) -> [Int] { tokenizer.encode(text: text, addSpecialTokens: false) }
    public var generationDefaults: SamplingParams { SamplingParams.generationConfig(dir: dir) }

    /// A generated turn (decoded with its special tokens, after the prompt's own part of the turn) in the app's
    /// conventions; the decoded text where the front end is the template's (Qwen3.6).
    public func appText(_ raw: String, thinking: Bool) -> String {
        if isInkling { return Self.inklingAppText(raw) }
        if isQwen4 { return Self.qwen4AppText(raw, thinking: thinking) }
        return raw
    }

    // MARK: Inkling

    public func inklingRender(_ messages: [[String: String]], thinking: Bool) throws -> String {
        let (msgs, tools) = Self.inklingMessages(messages)
        return try InklingChat.render(msgs, tools: tools, effort: thinking ? inklingEffortOn : Self.inklingEffortOff)
    }

    /// The app's messages (Qwen conventions) as Inkling's: the tools block of a system content (ToolPrompt.systemContent)
    /// becomes the declared tools and the rest the system text; an assistant's `<think>\nR\n</think>\n\n` becomes its
    /// reasoning (kept for every turn, as it was generated: the next turn then continues the engine's state) and each
    /// `<tool_call>\n{"name": N, "arguments": A}\n</tool_call>` a tool call; a tool result is named by the last call
    /// before it.
    public static func inklingMessages(_ messages: [[String: String]]) -> ([InklingChat.Message], [InklingChat.JSON]?) {
        var out: [InklingChat.Message] = []
        var tools: [InklingChat.JSON]? = nil
        var lastCall: String? = nil
        for d in messages {
            let role = d["role"] ?? "user"
            var content = d["content"] ?? ""
            switch role {
            case "system":
                if content.hasPrefix(ToolPrompt.head), let t = content.range(of: ToolPrompt.tail) {
                    let block = content[content.index(content.startIndex, offsetBy: ToolPrompt.head.count)..<t.lowerBound]
                    tools = block.split(separator: "\n").compactMap { InklingChat.JSON.parse(String($0)) }
                    content = String(content[t.upperBound...])
                    if content.hasPrefix("\n\n") { content.removeFirst(2) }
                }
                out.append(.init(role: "system", content: content))
            case "assistant":
                var reasoning: String? = nil
                if content.hasPrefix("<think>"), let c = content.range(of: "</think>") {
                    var r = String(content[content.index(content.startIndex, offsetBy: 7)..<c.lowerBound])
                    if r.hasPrefix("\n") { r.removeFirst() }
                    if r.hasSuffix("\n") { r.removeLast() }
                    reasoning = r
                    content = String(content[c.upperBound...])
                    if content.hasPrefix("\n\n") { content.removeFirst(2) }
                }
                var calls: [InklingChat.ToolCall] = []
                while let o = content.range(of: ToolPrompt.callOpen) {
                    let rest = content[o.upperBound...]
                    let close = rest.range(of: ToolPrompt.callClose)
                    let body = String(close.map { rest[..<$0.lowerBound] } ?? rest).trimmingCharacters(in: .whitespacesAndNewlines)
                    if let j = InklingChat.JSON.parse(body), let name = j["name"]?.string {
                        var args = j["arguments"] ?? j["args"] ?? .object([])
                        if case .string(let s) = args { args = InklingChat.JSON.parse(s) ?? .object([]) }
                        calls.append(.init(name: name, arguments: args))
                        lastCall = name
                    }
                    let after = close.map { String(rest[$0.upperBound...]) } ?? ""
                    content = String(content[..<o.lowerBound]) + after
                }
                out.append(.init(role: "assistant", content: content, reasoning: reasoning, toolCalls: calls))
            case "tool":
                out.append(.init(role: "tool", content: content, name: lastCall))
            default:
                out.append(.init(role: role, content: content))
            }
        }
        return (out, tools)
    }

    /// A generated Inkling turn (decoded with its special tokens) in the app's conventions: the reasoning as a `<think>`
    /// block (closed once its segment ended), the answer, each call as `<tool_call>` JSON (name, arguments).
    public static func inklingAppText(_ raw: String) -> String {
        let t = InklingChat.parseTurn(raw)
        var s = ""
        if let r = t.reasoning {
            s += "<think>\n" + r
            var closed = !t.content.isEmpty || !t.calls.isEmpty
            if !closed, let o = raw.range(of: "<|content_thinking|>", options: .backwards) {
                closed = raw[o.upperBound...].contains("<|end_message|>")
            }
            if closed { s += "\n</think>\n\n" }
        }
        s += t.content
        for c in t.calls {
            s += ToolPrompt.callOpen + "\n{\"name\": " + InklingChat.JSON.string(c.name).dumps() + ", \"arguments\": " + c.arguments + "}\n"
                + ToolPrompt.callClose
        }
        return s
    }

    // MARK: Qwen4

    public func qwen4Render(_ messages: [[String: String]], effort: Qwen4Chat.Effort, addGenerationPrompt: Bool) throws -> String {
        let (msgs, tools) = Self.qwen4Messages(messages)
        return try Qwen4Chat.render(msgs, tools: tools, effort: effort, addGenerationPrompt: addGenerationPrompt)
    }

    /// The app's messages (Qwen conventions) as Qwen4's: the tools block of a system content (ToolPrompt.systemContent)
    /// becomes the declared tools (the template writes its own block into its first system turn) and the rest the system
    /// message, left out when empty; an assistant's `<think>\nR\n</think>\n\n` becomes its reasoning (kept for every turn,
    /// as the template does by default and as it was generated) and each `<tool_call>` (Qwen3-Coder XML as generated, or
    /// JSON) a tool call with its arguments in order; a tool result is the template's `tool` turn (no call id: the app runs
    /// one call per round, so the template keeps the order).
    public static func qwen4Messages(_ messages: [[String: String]]) -> ([Qwen4Chat.Message], [Qwen4Chat.JSON]?) {
        var out: [Qwen4Chat.Message] = []
        var tools: [Qwen4Chat.JSON]? = nil
        for d in messages {
            let role = d["role"] ?? "user"
            var content = d["content"] ?? ""
            switch role {
            case "system":
                if content.hasPrefix(ToolPrompt.head), let t = content.range(of: ToolPrompt.tail) {
                    let block = content[content.index(content.startIndex, offsetBy: ToolPrompt.head.count)..<t.lowerBound]
                    tools = block.split(separator: "\n").compactMap { Qwen4Chat.JSON.parse(String($0)) }
                    content = String(content[t.upperBound...])
                    if content.hasPrefix("\n\n") { content.removeFirst(2) }
                }
                if !content.isEmpty { out.append(.init(role: "system", content: content)) }
            case "assistant":
                var reasoning: String? = nil
                if content.hasPrefix("<think>"), let c = content.range(of: "</think>") {
                    var r = String(content[content.index(content.startIndex, offsetBy: 7)..<c.lowerBound])
                    if r.hasPrefix("\n") { r.removeFirst() }
                    if r.hasSuffix("\n") { r.removeLast() }
                    reasoning = r
                    content = String(content[c.upperBound...])
                    if content.hasPrefix("\n\n") { content.removeFirst(2) }
                }
                var calls: [Qwen4Chat.ToolCall] = []
                while let o = content.range(of: ToolPrompt.callOpen) {
                    let rest = content[o.upperBound...]
                    let close = rest.range(of: ToolPrompt.callClose)
                    if let c = Qwen4Chat.parseCall(String(close.map { rest[..<$0.lowerBound] } ?? rest)) { calls.append(c) }
                    let after = close.map { String(rest[$0.upperBound...]) } ?? ""
                    content = String(content[..<o.lowerBound]) + after
                }
                out.append(.init(role: "assistant", content: content, reasoning: reasoning, toolCalls: calls))
            default:
                out.append(.init(role: role, content: content))
            }
        }
        return (out, tools)
    }

    /// A generated Qwen4 turn in the app's conventions: the reasoning as a `<think>` block (closed once `</think>` came),
    /// then the content with its tool calls as generated (`<tool_call>` XML, which ToolCall.parse reads).
    public static func qwen4AppText(_ raw: String, thinking: Bool) -> String {
        let t = Qwen4Chat.parseTurn(raw, thinking: thinking)
        guard let r = t.reasoning else { return t.content }
        return "<think>\n" + r + (t.closed ? "\n</think>\n\n" + t.content : "")
    }
}
