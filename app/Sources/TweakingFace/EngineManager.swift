import Foundation
import AppKit

/// Thread-safe line splitter for pipe output.
final class LineSplitter: @unchecked Sendable {
    private let lock = NSLock()
    private var partial = ""
    func feed(_ data: Data) -> [String] {
        lock.lock(); defer { lock.unlock() }
        partial += String(decoding: data, as: UTF8.self)
        var parts = partial.components(separatedBy: CharacterSet.newlines)
        partial = parts.removeLast()
        return parts.filter { !$0.isEmpty }
    }
}

/// Launches and supervises the Python engine subprocess.
@MainActor
final class EngineManager: ObservableObject {
    enum State: Equatable {
        case stopped, installing, starting, ready
        case failed(String)
    }

    static let shared = EngineManager()

    @Published private(set) var state: State = .stopped
    @Published private(set) var logs: [String] = []
    @Published private(set) var health: Health?
    @Published private(set) var usingExternalEngine = false
    @Published private(set) var resolvedUV: String?
    @Published private(set) var resolvedEngineDir: String?

    @Published var port: Int {
        didSet { UserDefaults.standard.set(port, forKey: "enginePort") }
    }
    @Published var enginePathOverride: String {
        didSet { UserDefaults.standard.set(enginePathOverride, forKey: "enginePath") }
    }

    private var process: Process?
    private var supervisor: Task<Void, Never>?
    private var intentionalStop = false

    init() {
        let p = UserDefaults.standard.integer(forKey: "enginePort")
        port = p > 0 ? p : 8765
        enginePathOverride = UserDefaults.standard.string(forKey: "enginePath") ?? ""
    }

    var client: EngineClient { EngineClient(port: port) }

    // MARK: Locating uv and the engine

    static func findUV() -> String? {
        let fm = FileManager.default
        let home = fm.homeDirectoryForCurrentUser.path
        var candidates = ["\(home)/.local/bin/uv", "/opt/homebrew/bin/uv", "/usr/local/bin/uv"]
        let path = ProcessInfo.processInfo.environment["PATH"] ?? ""
        candidates += path.split(separator: ":").map { "\($0)/uv" }
        return candidates.first { fm.isExecutableFile(atPath: $0) }
    }

    func findEngineDir() -> String? {
        let fm = FileManager.default
        func valid(_ url: URL) -> String? {
            fm.fileExists(atPath: url.appendingPathComponent("pyproject.toml").path) ? url.path : nil
        }
        let override = enginePathOverride.trimmingCharacters(in: .whitespaces)
        if !override.isEmpty, let v = valid(URL(fileURLWithPath: (override as NSString).expandingTildeInPath)) { return v }
        if let res = Bundle.main.resourceURL, let v = valid(res.appendingPathComponent("engine")) { return v }
        let repo = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        return valid(repo.appendingPathComponent("engine"))
    }

    private func venvDir(for engineDir: String) -> String {
        if engineDir.hasPrefix(Bundle.main.bundlePath) {
            let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            return base.appendingPathComponent("TweakingFace/venv").path
        }
        return engineDir + "/.venv"
    }

    // MARK: Lifecycle

    func start() {
        guard supervisor == nil else { return }
        intentionalStop = false
        supervisor = Task { [weak self] in await self?.bootstrap() }
    }

    func restart() {
        stop()
        Task {
            try? await Task.sleep(nanoseconds: 800_000_000)
            start()
        }
    }

    func stop() {
        intentionalStop = true
        supervisor?.cancel()
        supervisor = nil
        killProcess()
        usingExternalEngine = false
        health = nil
        state = .stopped
    }

    /// Synchronous shutdown used on app quit.
    func terminateNow() {
        intentionalStop = true
        supervisor?.cancel()
        killProcess(wait: true)
    }

    private func killProcess(wait: Bool = false) {
        guard let p = process else { return }
        process = nil
        guard p.isRunning else { return }
        let pid = p.processIdentifier
        // uv spawns python as a child: stop the children first, then uv.
        let pk = Process()
        pk.executableURL = URL(fileURLWithPath: "/usr/bin/pkill")
        pk.arguments = ["-TERM", "-P", String(pid)]
        try? pk.run()
        if wait { pk.waitUntilExit() }
        p.terminate()
        if wait {
            let deadline = Date().addingTimeInterval(3)
            while p.isRunning && Date() < deadline { usleep(50_000) }
            if p.isRunning { kill(pid, SIGKILL) }
        } else {
            DispatchQueue.global().asyncAfter(deadline: .now() + 4) {
                if p.isRunning { kill(pid, SIGKILL) }
            }
        }
    }

    private func appendLog(_ line: String) {
        logs.append(line)
        if logs.count > 3000 { logs.removeFirst(logs.count - 3000) }
    }

    func clearLogs() { logs.removeAll() }

    private func bootstrap() async {
        let client = self.client
        // Adopt an engine that is already running on this port.
        if let h = try? await client.health() {
            usingExternalEngine = true
            health = h
            appendLog("[app] engine already running on port \(port)")
            state = .ready
            await monitor(client: client)
            return
        }
        usingExternalEngine = false

        guard let uv = Self.findUV() else {
            state = .failed(L("engine.error.no_uv"))
            supervisor = nil
            return
        }
        guard let dir = findEngineDir() else {
            state = .failed(L("engine.error.no_engine"))
            supervisor = nil
            return
        }
        resolvedUV = uv
        resolvedEngineDir = dir

        let venv = venvDir(for: dir)
        let firstRun = !FileManager.default.fileExists(atPath: venv)
        state = firstRun ? .installing : .starting

        let p = Process()
        p.executableURL = URL(fileURLWithPath: uv)
        p.arguments = ["run", "--project", dir, "tweakingface-engine", "--port", String(port)]
        p.currentDirectoryURL = URL(fileURLWithPath: dir)
        var env = ProcessInfo.processInfo.environment
        let home = NSHomeDirectory()
        env["PATH"] = ["\(home)/.local/bin", "/opt/homebrew/bin", "/usr/local/bin", env["PATH"] ?? "/usr/bin:/bin"].joined(separator: ":")
        env["PYTHONUNBUFFERED"] = "1"
        if dir.hasPrefix(Bundle.main.bundlePath) { env["UV_PROJECT_ENVIRONMENT"] = venv }
        p.environment = env

        let out = Pipe(), err = Pipe()
        p.standardOutput = out
        p.standardError = err
        for pipe in [out, err] {
            let splitter = LineSplitter()
            pipe.fileHandleForReading.readabilityHandler = { [weak self] h in
                let data = h.availableData
                if data.isEmpty { h.readabilityHandler = nil; return }
                let lines = splitter.feed(data)
                if lines.isEmpty { return }
                Task { @MainActor in lines.forEach { self?.appendLog($0) } }
            }
        }
        p.terminationHandler = { [weak self] proc in
            let code = proc.terminationStatus
            Task { @MainActor in self?.handleTermination(code: code) }
        }
        appendLog("[app] \(uv) run --project \(dir) tweakingface-engine --port \(port)")
        do {
            try p.run()
            process = p
        } catch {
            state = .failed(error.localizedDescription)
            supervisor = nil
            return
        }

        // Wait for /health.
        while !Task.isCancelled {
            if let h = try? await client.health() {
                health = h
                state = .ready
                break
            }
            try? await Task.sleep(nanoseconds: 1_000_000_000)
        }
        await monitor(client: client)
    }

    private func monitor(client: EngineClient) async {
        var failures = 0
        while !Task.isCancelled {
            try? await Task.sleep(nanoseconds: 4_000_000_000)
            if Task.isCancelled { break }
            if let h = try? await client.health() {
                failures = 0
                health = h
                if state != .ready { state = .ready }
            } else {
                failures += 1
                if failures >= 3, state == .ready {
                    state = .failed(L("engine.error.lost"))
                }
            }
        }
    }

    private func handleTermination(code: Int32) {
        process = nil
        guard !intentionalStop else { return }
        appendLog("[app] engine exited with code \(code)")
        supervisor?.cancel()
        supervisor = nil
        health = nil
        state = .failed(L("engine.error.exited", Int(code)))
    }
}
