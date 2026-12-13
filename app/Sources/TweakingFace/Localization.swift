import Foundation
import SwiftUI

/// Languages selectable in Settings.
enum AppLanguage: String, CaseIterable, Identifiable {
    case system, fr, en, es
    var id: String { rawValue }
}

/// Thread-safe loader of `<lang>.lproj/Localizable.strings`.
final class L10nStore: @unchecked Sendable {
    static let shared = L10nStore()
    private let lock = NSLock()
    private var cache: [String: [String: String]] = [:]

    static let supported = ["en", "fr", "es"]

    /// Language code currently in use (resolves "system").
    static var currentCode: String {
        let sel = UserDefaults.standard.string(forKey: "language") ?? "system"
        if supported.contains(sel) { return sel }
        for pref in Locale.preferredLanguages {
            let code = String(pref.prefix(2)).lowercased()
            if supported.contains(code) { return code }
        }
        return "en"
    }

    func table(_ lang: String) -> [String: String] {
        lock.lock(); defer { lock.unlock() }
        if let t = cache[lang] { return t }
        let t = Self.load(lang)
        cache[lang] = t
        return t
    }

    func invalidate() {
        lock.lock(); cache.removeAll(); lock.unlock()
    }

    private static func load(_ lang: String) -> [String: String] {
        var candidates: [URL] = []
        if let res = Bundle.main.resourceURL {
            candidates.append(res.appendingPathComponent("\(lang).lproj/Localizable.strings"))
        }
        // Dev fallback: app/Resources relative to this source file.
        let appDir = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        candidates.append(appDir.appendingPathComponent("Resources/\(lang).lproj/Localizable.strings"))
        for url in candidates where FileManager.default.fileExists(atPath: url.path) {
            if let d = NSDictionary(contentsOf: url) as? [String: String] { return d }
        }
        return [:]
    }
}

/// Localized string lookup: current language, then "en", then the key itself.
func L(_ key: String) -> String {
    let store = L10nStore.shared
    if let s = store.table(L10nStore.currentCode)[key] { return s }
    if let s = store.table("en")[key] { return s }
    return key
}

func L(_ key: String, _ args: CVarArg...) -> String {
    String(format: L(key), arguments: args)
}

/// Observable language selection; the root view uses `.id(selection)` to refresh live.
@MainActor
final class LocalizationManager: ObservableObject {
    @Published var selection: String {
        didSet {
            UserDefaults.standard.set(selection, forKey: "language")
            L10nStore.shared.invalidate()
        }
    }
    init() {
        selection = UserDefaults.standard.string(forKey: "language") ?? "system"
    }
}
