import Foundation

/// The models the app runs: Qwen3.6-35B-A3B, Inkling 2 Mini and Qwen4-35B-A3B. One is loaded at a time;
/// each has its own folder, Hub repo, prefix-cache folder, mode setting and front end (TextCodec picks the front end from
/// the folder's moved-store.json `family`).
///
/// - Selection: the first-run screen, then Settings > Model (only models whose files are present), stored in
///   `engine.model`. At launch a selected model whose files are missing gives way to another one whose files are
///   complete, the first in this order (resolveAtLaunch).
/// - Chats remember the model they were made with (Conversation.model); a chat made with another model opens read-only
///   with a one-line notice (ChatView), so a model switch never re-renders one model's history with another's tokens.
/// - Thinking: Inkling has no thinking switch but a reasoning effort; the chat's thinking toggle maps to effort "none"
///   when off and the template's default 0.9 when on (TextCodec.inklingEffortOn / inklingEffortOff), and the thinking
///   limit setting ends a long reasoning segment as it does Qwen's think block. Qwen4 likewise: effort "high" (the
///   template's default) when on, "off" when off (TextCodec.qwen4EffortOn / qwen4EffortOff).
enum ModelKind: String, CaseIterable, Identifiable, Codable {
    case qwen36, inkling, qwen4
    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .qwen36: return "Qwen3.6 35B"
        case .inkling: return "Inkling 2 Mini"
        case .qwen4: return "Qwen4 35B"
        }
    }
    /// The Model files footer: who made it, the license (Qwen4: left out until the release's own LICENSE is checked).
    var credit: String {
        switch self {
        case .qwen36: return "Qwen3.6-35B-A3B by the Qwen team, Apache 2.0."
        case .inkling: return "Inkling 2 Mini by Thinking Machines, Apache 2.0."
        case .qwen4: return "Qwen4-35B-A3B by the Qwen team."
        }
    }
    /// Documents/<folder>: the Hub layout (moved-store.json, store/, ngram/ (Qwen4), derived/, the small files).
    var folderName: String {
        switch self {
        case .qwen36: return "dmeng-model"
        case .inkling: return "dmeng-model-inkling"
        case .qwen4: return "dmeng-model-qwen4"
        }
    }
    var folder: URL { docsURL.appendingPathComponent(folderName, isDirectory: true) }
    var hubRepo: String {
        switch self {
        case .qwen36: return "jalenluorion/Qwen3.6-35B-A3B-prefetchable-store"
        case .inkling: return "jalenluorion/Inkling-2-Mini-prefetchable-store"
        case .qwen4: return "jalenluorion/Qwen4-35B-A3B-prefetchable-store"
        }
    }
    /// The engine's saved states (Application Support/<bundle>/<name>): one folder per model, so a state computed with
    /// one model's weights is never offered to another.
    var prefixDirName: String {
        switch self {
        case .qwen36: return "dmeng-prefix"
        case .inkling: return "dmeng-prefix-inkling"
        case .qwen4: return "dmeng-prefix-qwen4"
        }
    }
    /// The mode setting's key: one per model (each model has its default per profile).
    var modeKey: String {
        switch self {
        case .qwen36: return "engine.mode"
        case .inkling: return "engine.mode.inkling"
        case .qwen4: return "engine.mode.qwen4"
        }
    }
    /// The engine's mode string for the app's Fast: "fast", the manifest's own definition for every model (modes.fast,
    /// or a profile's own modes.fast where one declares it; the threshold is the manifest's to set).
    var fastEngineMode: String { "fast" }
    /// The download's size before the manifest is in (the Hub manifest's profile bytes). Qwen4: the bundled manifest's
    /// profiles.<profile>.bytes, nil while it states none (the store is not converted yet).
    func approxBytes(profile: String) -> Int64? {
        switch self {
        case .qwen36: return profile == "phone-small" ? 20_352_447_020 : 21_309_272_620
        case .inkling: return profile == "phone-small" ? 15_526_167_637 : 17_992_385_621
        case .qwen4:
            guard let u = ManifestChoice.bundledURL(self), let d = try? Data(contentsOf: u),
                  let j = (try? JSONSerialization.jsonObject(with: d)) as? [String: Any],
                  let p = (j["profiles"] as? [String: Any])?[profile] as? [String: Any] else { return nil }
            return (p["bytes"] as? NSNumber)?.int64Value
        }
    }
    /// Decode speed measured on the iPhone 15 Plus (phone-small), tokens/s; nil elsewhere and in Fast (not measured
    /// under the Fast rules the manifests declare now).
    func tokensPerSec(profile: String, fast: Bool) -> Double? {
        guard profile == "phone-small", !fast else { return nil }
        switch self {
        case .qwen36: return 3.1
        case .inkling: return 1.5
        case .qwen4: return nil
        }
    }

    // MARK: selection

    static let selectedKey = "engine.model"
    /// A switch in this process (switchModel).
    private static var switched: ModelKind?
    static var selected: ModelKind {
        get { switched ?? UserDefaults.standard.string(forKey: selectedKey).flatMap(ModelKind.init(rawValue:)) ?? .qwen36 }
        set {
            switched = newValue
            UserDefaults.standard.set(newValue.rawValue, forKey: selectedKey)
        }
    }
    /// The other models, in this order.
    var others: [ModelKind] { Self.allCases.filter { $0 != self } }
    /// Another model whose files are complete (the first in this order), nil when there is none.
    var completeOther: ModelKind? { others.first { $0.isComplete } }
    /// What is missing in this model's folder for the device's profile (empty: complete).
    var problems: [String] { DmengLaunch.completeness(folder, kind: self) }
    var isComplete: Bool { problems.isEmpty }
    /// Bytes of this model's files on the phone (its folder, the download's partial files included).
    var presentBytes: Int64 {
        guard let e = FileManager.default.enumerator(at: folder, includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey]) else { return 0 }
        var n: Int64 = 0
        for case let u as URL in e {
            if let v = try? u.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey]), v.isRegularFile == true { n += Int64(v.fileSize ?? 0) }
        }
        return n
    }
    /// Models whose files are present (the Model choice in Settings).
    static var present: [ModelKind] { allCases.filter { $0.isComplete } }

    /// At launch: the selected model's files are missing but another model's are complete: select that one.
    static func resolveAtLaunch() {
        let s = selected
        if !s.isComplete, let o = s.completeOther {
            log("MODEL \(s.displayName) is not complete here; \(o.displayName) is: selected")
            selected = o
        }
    }
}
