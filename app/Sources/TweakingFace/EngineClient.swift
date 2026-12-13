import Foundation

/// HTTP client for the Python engine (SPEC section 2).
struct EngineClient: Sendable {
    let baseURL: URL
    private let session: URLSession

    init(port: Int) {
        baseURL = URL(string: "http://127.0.0.1:\(port)")!
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 600
        cfg.timeoutIntervalForResource = 24 * 3600
        session = URLSession(configuration: cfg)
    }

    private static var decoder: JSONDecoder {
        let d = JSONDecoder()
        d.keyDecodingStrategy = .convertFromSnakeCase
        return d
    }

    private func url(_ path: String, _ query: [URLQueryItem] = []) -> URL {
        var comps = URLComponents(url: baseURL.appendingPathComponent(path), resolvingAgainstBaseURL: false)!
        if !query.isEmpty { comps.queryItems = query }
        return comps.url!
    }

    private static func detail(from data: Data, status: Int) -> String {
        if let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            if let s = obj["detail"] as? String { return s }
            if let arr = obj["detail"] as? [[String: Any]] {
                return arr.compactMap { $0["msg"] as? String }.joined(separator: "; ")
            }
        }
        let text = String(data: data, encoding: .utf8) ?? ""
        return text.isEmpty ? "HTTP \(status)" : text
    }

    private func send(_ method: String, _ path: String, query: [URLQueryItem] = [],
                      body: Data? = nil, timeout: TimeInterval? = nil) async throws -> Data {
        var req = URLRequest(url: url(path, query))
        req.httpMethod = method
        if let timeout { req.timeoutInterval = timeout }
        if let body {
            req.httpBody = body
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        let (data, resp) = try await session.data(for: req)
        if let http = resp as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
            throw EngineError(message: Self.detail(from: data, status: http.statusCode))
        }
        return data
    }

    private func get<T: Decodable>(_ path: String, query: [URLQueryItem] = [], timeout: TimeInterval? = nil) async throws -> T {
        let data = try await send("GET", path, query: query, timeout: timeout)
        return try Self.decoder.decode(T.self, from: data)
    }

    // MARK: System

    func health() async throws -> Health { try await get("health", timeout: 3) }

    func settings() async throws -> EngineSettings { try await get("settings") }

    func updateSettings(_ values: [String: JSONValue]) async throws -> EngineSettings {
        let body = try JSONEncoder().encode(values)
        let data = try await send("PUT", "settings", body: body)
        return try Self.decoder.decode(EngineSettings.self, from: data)
    }

    // MARK: Models

    func models(refresh: Bool = false) async throws -> [Model] {
        try await get("models", query: refresh ? [URLQueryItem(name: "refresh", value: "true")] : [], timeout: 300)
    }

    func importModel(path: String) async throws -> Model {
        let body = try JSONEncoder().encode(["path": path])
        let data = try await send("POST", "models/import", body: body, timeout: 300)
        return try Self.decoder.decode(Model.self, from: data)
    }

    func source(modelId: String) async throws -> [String] {
        struct R: Decodable { let candidates: [String] }
        let r: R = try await get("models/\(modelId)/source")
        return r.candidates
    }

    func deleteModel(id: String) async throws {
        _ = try await send("DELETE", "models/\(id)")
    }

    // MARK: Jobs

    func startJob(kind: String, params: [String: JSONValue]) async throws -> String {
        struct R: Decodable { let jobId: String }
        let body = try JSONEncoder().encode(params)
        let data = try await send("POST", "jobs/\(kind)", body: body)
        return try Self.decoder.decode(R.self, from: data).jobId
    }

    func jobs() async throws -> [Job] { try await get("jobs") }
    func job(id: String) async throws -> Job { try await get("jobs/\(id)") }
    func cancelJob(id: String) async throws { _ = try await send("POST", "jobs/\(id)/cancel") }

    // MARK: Hugging Face search

    func hubSearch(query: String, sort: String, formats: [String], fitsOnly: Bool, limit: Int = 40) async throws -> HubSearchResponse {
        var items = [
            URLQueryItem(name: "q", value: query),
            URLQueryItem(name: "sort", value: sort),
            URLQueryItem(name: "fits_only", value: fitsOnly ? "true" : "false"),
            URLQueryItem(name: "limit", value: String(limit)),
        ]
        if !formats.isEmpty { items.append(URLQueryItem(name: "formats", value: formats.joined(separator: ","))) }
        return try await get("hub/search", query: items, timeout: 60)
    }

    func hubModel(repoId: String) async throws -> HubModelDetail {
        try await get("hub/model/\(repoId)", timeout: 60)
    }

    func hubAvatar(author: String) async throws -> URL? {
        struct R: Decodable { let url: String? }
        let enc = author.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? author
        let r: R = try await get("hub/avatar/\(enc)", timeout: 20)
        return r.url.flatMap { URL(string: $0) }
    }

    // MARK: Chat (SSE)

    func chat(modelId: String, messages: [ChatMessage], system: String?,
              maxTokens: Int, temperature: Double) -> AsyncThrowingStream<ChatEvent, Error> {
        let session = self.session
        var req = URLRequest(url: url("chat"))
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        req.timeoutInterval = 900
        let payload: [String: JSONValue] = [
            "model_id": .string(modelId),
            "messages": .array(messages.map { .object(["role": .string($0.role), "content": .string($0.content)]) }),
            "system": .opt(system),
            "max_tokens": .int(maxTokens),
            "temperature": .double(temperature),
        ]
        req.httpBody = try? JSONEncoder().encode(payload)
        let request = req

        return AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let (bytes, resp) = try await session.bytes(for: request)
                    if let http = resp as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
                        var buf = Data()
                        for try await b in bytes { buf.append(b) }
                        throw EngineError(message: Self.detail(from: buf, status: http.statusCode))
                    }
                    for try await line in bytes.lines {
                        guard line.hasPrefix("data:") else { continue }
                        let raw = line.dropFirst(5).trimmingCharacters(in: .whitespaces)
                        if raw.isEmpty || raw == "[DONE]" { continue }
                        guard let d = raw.data(using: .utf8),
                              let obj = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else { continue }
                        if let err = obj["error"] as? String { throw EngineError(message: err) }
                        if let delta = obj["delta"] as? String { continuation.yield(.delta(delta)) }
                        if (obj["done"] as? Bool) == true {
                            continuation.yield(.done(tokensPerSecond: (obj["tokens_per_s"] as? NSNumber)?.doubleValue))
                            break
                        }
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}
