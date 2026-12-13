import Foundation
import SwiftUI
import AppKit

enum HubSort: String, CaseIterable, Identifiable {
    case trending, downloads, likes, updated
    var id: String { rawValue }
    var title: String {
        switch self {
        case .trending: return L("hub.sort.trending")
        case .downloads: return L("hub.sort.downloads")
        case .likes: return L("hub.sort.likes")
        case .updated: return L("hub.sort.updated")
        }
    }
}

/// State of a download started from the detail pane.
struct HubDownload: Equatable {
    var jobId: String
    var status = "queued"
    var progress = 0.0
    var stage: String?
    var outputPath: String?
    var error: String?
    var isActive: Bool { status == "queued" || status == "running" }
}

/// Backing store of the Model Search screen. Lives in AppModel so state survives sidebar switches.
@MainActor
final class HubStore: ObservableObject {
    weak var app: AppModel?

    // Filters
    @Published var query = ""
    @Published var formats: Set<String> = ["gguf", "mlx", "safetensors"]
    @Published var fitsOnly = false
    @Published var sort: HubSort = .trending

    // Results
    @Published var results: [HubModel] = []
    @Published var loading = false
    @Published var error: String?
    @Published var fitBudget: Int64?
    @Published var hasSearched = false

    // Detail
    @Published var selectedRepo: String?
    @Published var detail: HubModelDetail?
    @Published var detailLoading = false
    @Published var detailError: String?

    @Published var downloads: [String: HubDownload] = [:]
    @Published private(set) var avatars: [String: URL?] = [:]

    private var searchTask: Task<Void, Never>?
    private var detailTask: Task<Void, Never>?
    private var avatarInFlight = Set<String>()
    private var detailCache: [String: HubModelDetail] = [:]
    private var pollers: [String: Task<Void, Never>] = [:]

    private var client: EngineClient? { app?.client }

    /// Empty set sent when every format is selected (no filtering).
    private var formatFilter: [String] {
        formats.count == 3 || formats.isEmpty ? [] : formats.sorted()
    }

    func scheduleSearch(delayMs: UInt64 = 350) {
        searchTask?.cancel()
        searchTask = Task { [weak self] in
            if delayMs > 0 { try? await Task.sleep(nanoseconds: delayMs * 1_000_000) }
            guard !Task.isCancelled else { return }
            await self?.runSearch()
        }
    }

    private func runSearch() async {
        guard let client else { return }
        loading = true
        error = nil
        defer { if !Task.isCancelled { loading = false } }
        do {
            let r = try await client.hubSearch(query: query.trimmingCharacters(in: .whitespaces),
                                               sort: sort.rawValue, formats: formatFilter, fitsOnly: fitsOnly)
            guard !Task.isCancelled else { return }
            results = r.results
            if let b = r.fitBudgetBytes { fitBudget = b }
            hasSearched = true
            if selectedRepo == nil, let first = r.results.first { select(first.repoId) }
        } catch {
            guard !Task.isCancelled, !(error is CancellationError), (error as? URLError)?.code != .cancelled else { return }
            self.error = error.localizedDescription
            hasSearched = true
        }
    }

    func select(_ repo: String) {
        selectedRepo = repo
        detailTask?.cancel()
        detailError = nil
        if let cached = detailCache[repo] {
            detail = cached
            detailLoading = false
            return
        }
        detail = nil
        detailLoading = true
        detailTask = Task { [weak self] in
            guard let self, let client = self.client else { return }
            do {
                let d = try await client.hubModel(repoId: repo)
                guard !Task.isCancelled else { return }
                self.detailCache[repo] = d
                self.detail = d
                self.detailLoading = false
            } catch {
                guard !Task.isCancelled, (error as? URLError)?.code != .cancelled else { return }
                self.detailError = error.localizedDescription
                self.detailLoading = false
            }
        }
    }

    func retryDetail() { if let r = selectedRepo { detailCache[r] = nil; select(r) } }

    // MARK: Avatars

    func avatarURL(for author: String) -> URL? { avatars[author] ?? nil }

    func loadAvatar(for author: String) {
        guard !author.isEmpty, avatars[author] == nil, !avatarInFlight.contains(author), let client else { return }
        avatarInFlight.insert(author)
        Task { [weak self] in
            let url = (try? await client.hubAvatar(author: author)) ?? nil
            guard let self else { return }
            self.avatars[author] = .some(url)
            self.avatarInFlight.remove(author)
        }
    }

    // MARK: Download

    func startDownload(repo: String, variant: HubVariant) async {
        guard let client else { return }
        let dest = variant.format == "safetensors" ? "hf_cache" : "lmstudio"
        let params: [String: JSONValue] = [
            "repo_id": .string(repo),
            "variant_files": .array(variant.files.map { .string($0) }),
            "destination": .string(dest),
        ]
        do {
            let id = try await client.startJob(kind: "download", params: params)
            downloads[repo] = HubDownload(jobId: id)
            await app?.refreshJobs()
            poll(repo: repo, jobId: id)
        } catch {
            downloads[repo] = HubDownload(jobId: "", status: "failed", error: error.localizedDescription)
        }
    }

    private func poll(repo: String, jobId: String) {
        pollers[repo]?.cancel()
        pollers[repo] = Task { [weak self] in
            while !Task.isCancelled {
                guard let self, let client = self.client else { return }
                if let j = try? await client.job(id: jobId) {
                    var d = HubDownload(jobId: jobId)
                    d.status = j.status; d.progress = j.progress; d.stage = j.stage
                    d.outputPath = j.outputPath; d.error = j.error
                    self.downloads[repo] = d
                    if !j.isActive {
                        await self.app?.refreshModels(force: true)
                        await self.app?.refreshJobs()
                        return
                    }
                }
                try? await Task.sleep(nanoseconds: 800_000_000)
            }
        }
    }

    func cancelDownload(repo: String) async {
        guard let d = downloads[repo], !d.jobId.isEmpty else { return }
        await app?.cancelJob(d.jobId)
    }

    func dismissDownload(repo: String) { downloads[repo] = nil }
}

// MARK: - Formatting helpers

enum HubFormat {
    static func compact(_ n: Int64?) -> String {
        guard let n else { return "—" }
        return n.formatted(.number.notation(.compactName).locale(Locale(identifier: L10nStore.currentCode)))
    }

    static func relative(_ iso: String?) -> String? {
        guard let iso, let date = parse(iso) else { return nil }
        let f = RelativeDateTimeFormatter()
        f.locale = Locale(identifier: L10nStore.currentCode)
        f.unitsStyle = .full
        return f.localizedString(for: date, relativeTo: Date())
    }

    private static func parse(_ s: String) -> Date? {
        let a = ISO8601DateFormatter()
        a.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        if let d = a.date(from: s) { return d }
        let b = ISO8601DateFormatter()
        b.formatOptions = [.withInternetDateTime]
        if let d = b.date(from: s) { return d }
        let c = DateFormatter()
        c.locale = Locale(identifier: "en_US_POSIX")
        c.timeZone = TimeZone(identifier: "UTC")
        for fmt in ["yyyy-MM-dd'T'HH:mm:ss.SSSSSS", "yyyy-MM-dd'T'HH:mm:ss", "yyyy-MM-dd HH:mm:ss"] {
            c.dateFormat = fmt
            if let d = c.date(from: s) { return d }
        }
        return nil
    }
}
