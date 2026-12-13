import Foundation
import SwiftUI
import Combine
import AppKit
import UniformTypeIdentifiers

enum SidebarItem: String, CaseIterable, Identifiable, Hashable {
    case search, library, abliterate, finetune, merge, quantize, prune, distill, persona, chat, jobs, settings
    var id: String { rawValue }

    var title: String {
        switch self {
        case .search: return L("sidebar.search")
        case .library: return L("sidebar.library")
        case .abliterate: return L("sidebar.abliterate")
        case .finetune: return L("sidebar.finetune")
        case .merge: return L("sidebar.merge")
        case .quantize: return L("sidebar.quantize")
        case .prune: return L("sidebar.prune")
        case .distill: return L("sidebar.distill")
        case .persona: return L("sidebar.persona")
        case .chat: return L("sidebar.chat")
        case .jobs: return L("sidebar.jobs")
        case .settings: return L("sidebar.settings")
        }
    }

    var icon: String {
        switch self {
        case .search: return "sparkle.magnifyingglass"
        case .library: return "books.vertical"
        case .abliterate: return "wand.and.stars"
        case .finetune: return "slider.horizontal.3"
        case .merge: return "arrow.triangle.merge"
        case .quantize: return "square.stack.3d.down.right"
        case .prune: return "scissors"
        case .distill: return "drop.halffull"
        case .persona: return "theatermasks"
        case .chat: return "bubble.left.and.bubble.right"
        case .jobs: return "list.bullet.rectangle"
        case .settings: return "gearshape"
        }
    }
}

@MainActor
final class AppModel: ObservableObject {
    @Published var selection: SidebarItem = .library
    @Published var models: [Model] = []
    @Published var jobs: [Job] = []
    @Published var settings: EngineSettings?
    @Published var selectedJobId: String?
    @Published var lastError: String?
    @Published var loadingModels = false
    @Published var chatModelA = ""
    @Published var chatModelB = ""
    /// Model chosen elsewhere (Library "Modify…" menu, file import) to preselect on a tool page.
    @Published var pendingModel: (item: SidebarItem, modelId: String)?

    /// Navigate to a tool with a model preselected.
    func open(_ item: SidebarItem, with modelId: String) {
        pendingModel = (item, modelId)
        selection = item
    }

    /// Called by a tool page on appear: returns the preselected model for that page once.
    func takePendingModel(for item: SidebarItem) -> String? {
        guard let p = pendingModel, p.item == item else { return nil }
        pendingModel = nil
        return p.modelId
    }

    let engine: EngineManager
    let hub = HubStore()
    private var cancellables = Set<AnyCancellable>()
    private var pollTask: Task<Void, Never>?
    private var activeIds = Set<String>()

    var client: EngineClient { engine.client }
    var runningJobCount: Int { jobs.filter { $0.isActive }.count }

    init(engine: EngineManager) {
        self.engine = engine
        hub.app = self
        engine.$state
            .removeDuplicates()
            .sink { [weak self] st in
                if st == .ready { Task { await self?.onEngineReady() } }
            }
            .store(in: &cancellables)
        startPolling()
    }

    func report(_ error: Error) { lastError = error.localizedDescription }

    private func onEngineReady() async {
        await loadSettings()
        if let token = Keychain.get("hf_token"), !token.isEmpty {
            _ = try? await client.updateSettings(["hf_token": .string(token)])
        }
        await refreshModels()
        await refreshJobs()
    }

    func loadSettings() async {
        do { settings = try await client.settings() } catch { report(error) }
    }

    func refreshModels(force: Bool = false) async {
        loadingModels = true
        defer { loadingModels = false }
        do { models = try await client.models(refresh: force) } catch { report(error) }
    }

    func refreshJobs() async {
        guard let list = try? await client.jobs() else { return }
        let sorted = list.sorted { ($0.createdAt ?? "") > ($1.createdAt ?? "") }
        var becameDone = false
        for j in sorted {
            if activeIds.contains(j.id) && !j.isActive { becameDone = true }
        }
        activeIds = Set(sorted.filter { $0.isActive }.map { $0.id })
        jobs = sorted
        if becameDone { await refreshModels(force: true) }
    }

    /// Polls every second while a job is running, otherwise every 3 seconds.
    private func startPolling() {
        pollTask = Task { [weak self] in
            var idle = 0
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 1_000_000_000)
                guard let self else { return }
                guard self.engine.state == .ready else { continue }
                idle += 1
                if self.runningJobCount > 0 || idle >= 3 {
                    idle = 0
                    await self.refreshJobs()
                }
            }
        }
    }

    @discardableResult
    func startJob(kind: String, params: [String: JSONValue]) async -> Bool {
        do {
            let id = try await client.startJob(kind: kind, params: params)
            await refreshJobs()
            selectedJobId = id
            selection = .jobs
            return true
        } catch {
            report(error)
            return false
        }
    }

    func cancelJob(_ id: String) async {
        do { try await client.cancelJob(id: id); await refreshJobs() } catch { report(error) }
    }

    func importFolder() async {
        guard let path = FilePicker.choose(directories: true, prompt: L("library.import")) else { return }
        do {
            _ = try await client.importModel(path: path)
            await refreshModels(force: true)
        } catch { report(error) }
    }

    func importGGUF() async {
        guard let path = FilePicker.chooseGGUF() else { return }
        do {
            _ = try await client.importModel(path: path)
            await refreshModels(force: true)
        } catch { report(error) }
    }

    func deleteModel(_ m: Model) async {
        do { try await client.deleteModel(id: m.id); await refreshModels(force: true) } catch { report(error) }
    }
}

enum FilePicker {
    @MainActor
    static func choose(directories: Bool, prompt: String? = nil) -> String? {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = directories
        panel.canChooseFiles = !directories
        panel.allowsMultipleSelection = false
        if let prompt { panel.prompt = prompt }
        return panel.runModal() == .OK ? panel.url?.path : nil
    }
}

extension FilePicker {
    @MainActor
    static func chooseGGUF() -> String? {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [UTType(filenameExtension: "gguf") ?? .data]
        panel.prompt = L("library.import_gguf")
        return panel.runModal() == .OK ? panel.url?.path : nil
    }
}

enum Finder {
    static func reveal(_ path: String) {
        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)])
    }
}
