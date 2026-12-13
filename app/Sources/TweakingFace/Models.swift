import Foundation

/// Minimal Sendable JSON value, used for free-form job params / results and request bodies.
enum JSONValue: Codable, Hashable, Sendable {
    case string(String), int(Int), double(Double), bool(Bool)
    case array([JSONValue]), object([String: JSONValue]), null

    init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        if c.decodeNil() { self = .null }
        else if let v = try? c.decode(Bool.self) { self = .bool(v) }
        else if let v = try? c.decode(Int.self) { self = .int(v) }
        else if let v = try? c.decode(Double.self) { self = .double(v) }
        else if let v = try? c.decode(String.self) { self = .string(v) }
        else if let v = try? c.decode([JSONValue].self) { self = .array(v) }
        else if let v = try? c.decode([String: JSONValue].self) { self = .object(v) }
        else { self = .null }
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.singleValueContainer()
        switch self {
        case .string(let v): try c.encode(v)
        case .int(let v): try c.encode(v)
        case .double(let v): try c.encode(v)
        case .bool(let v): try c.encode(v)
        case .array(let v): try c.encode(v)
        case .object(let v): try c.encode(v)
        case .null: try c.encodeNil()
        }
    }

    var stringValue: String? {
        switch self {
        case .string(let s): return s
        case .int(let i): return String(i)
        case .double(let d): return String(d)
        case .bool(let b): return String(b)
        default: return nil
        }
    }

    /// Optional string -> .null when nil/empty.
    static func opt(_ s: String?) -> JSONValue {
        guard let s = s?.trimmingCharacters(in: .whitespacesAndNewlines), !s.isEmpty else { return .null }
        return .string(s)
    }
}

struct Model: Codable, Identifiable, Hashable, Sendable {
    let id: String
    let name: String
    let source: String
    let format: String
    let path: String
    let sizeBytes: Int64
    let architecture: String?
    let parameters: String?
    let quantization: String?
    let editable: Bool
    let notes: String?
    /// Not directly editable, but the engine converts it automatically (GGUF / quantized MLX → full precision).
    var convertible: Bool? = nil
    var conversionNote: String? = nil

    var isTweakingFaceOutput: Bool { source == "tweakingface" }
    /// Usable as input of weight operations (abliterate, finetune, merge, prune, distill, quantize).
    var usableForWeights: Bool { editable || (convertible ?? false) }
}

struct Job: Codable, Identifiable, Hashable, Sendable {
    let id: String
    let kind: String
    var status: String
    var progress: Double
    var stage: String?
    var logs: [String]
    var result: [String: JSONValue]?
    var error: String?
    var createdAt: String?
    var params: [String: JSONValue]?

    enum CodingKeys: String, CodingKey {
        case id, kind, status, progress, stage, logs, result, error, createdAt, params
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        kind = try c.decode(String.self, forKey: .kind)
        status = try c.decode(String.self, forKey: .status)
        progress = (try? c.decodeIfPresent(Double.self, forKey: .progress)) ?? 0
        stage = try? c.decodeIfPresent(String.self, forKey: .stage)
        logs = (try? c.decodeIfPresent([String].self, forKey: .logs)) ?? []
        result = try? c.decodeIfPresent([String: JSONValue].self, forKey: .result)
        error = try? c.decodeIfPresent(String.self, forKey: .error)
        createdAt = try? c.decodeIfPresent(String.self, forKey: .createdAt)
        params = try? c.decodeIfPresent([String: JSONValue].self, forKey: .params)
    }

    var isActive: Bool { status == "queued" || status == "running" }

    /// The snake_case key strategy also rewrites dictionary keys, so accept both spellings.
    var outputPath: String? {
        (result?["output_path"] ?? result?["outputPath"])?.stringValue
    }
}

struct Health: Codable, Hashable, Sendable {
    struct Backends: Codable, Hashable, Sendable {
        let torch: Bool
        let mlx: Bool
        let llamaCpp: Bool
        let ollama: Bool
    }
    let status: String
    let version: String
    let device: String
    let backends: Backends
    let outputDir: String
    var memoryBytes: Int64?
    var fitBudgetBytes: Int64?
}

struct EngineSettings: Codable, Hashable, Sendable {
    var outputDir: String
    var hfToken: String?
    var llamaCppDir: String?
    var lmstudioDir: String
    var ollamaDir: String
}

struct ChatMessage: Codable, Hashable, Sendable {
    let role: String
    let content: String
}

enum ChatEvent: Sendable {
    case delta(String)
    case done(tokensPerSecond: Double?)
}

struct EngineError: LocalizedError, Sendable {
    let message: String
    var errorDescription: String? { message }
}


// MARK: - Hugging Face search (SPEC "Recherche Hugging Face")

struct HubCapabilities: Codable, Hashable, Sendable {
    var vision = false
    var toolUse = false
    var reasoning = false

    init() {}
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        vision = (try? c.decodeIfPresent(Bool.self, forKey: .vision)) ?? false
        toolUse = (try? c.decodeIfPresent(Bool.self, forKey: .toolUse)) ?? false
        reasoning = (try? c.decodeIfPresent(Bool.self, forKey: .reasoning)) ?? false
    }
    var any: Bool { vision || toolUse || reasoning }
}

struct HubModel: Codable, Identifiable, Hashable, Sendable {
    var repoId: String
    var author: String
    var name: String
    var downloads: Int64?
    var likes: Int64?
    var lastModified: String?
    var pipelineTag: String?
    var formats: [String]
    var parameters: String?
    var gated: Bool
    var capabilities: HubCapabilities
    var summary: String?
    var minSizeBytes: Int64?
    var fits: Bool?

    var id: String { repoId }

    enum CodingKeys: String, CodingKey {
        case repoId, author, name, downloads, likes, lastModified, pipelineTag, formats, parameters
        case gated, capabilities, summary, minSizeBytes, fits
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        repoId = try c.decode(String.self, forKey: .repoId)
        let parts = repoId.split(separator: "/", maxSplits: 1).map(String.init)
        author = (try? c.decodeIfPresent(String.self, forKey: .author)) ?? (parts.count > 1 ? parts[0] : "")
        name = (try? c.decodeIfPresent(String.self, forKey: .name)) ?? (parts.last ?? repoId)
        downloads = try? c.decodeIfPresent(Int64.self, forKey: .downloads)
        likes = try? c.decodeIfPresent(Int64.self, forKey: .likes)
        lastModified = try? c.decodeIfPresent(String.self, forKey: .lastModified)
        pipelineTag = try? c.decodeIfPresent(String.self, forKey: .pipelineTag)
        formats = (try? c.decodeIfPresent([String].self, forKey: .formats)) ?? []
        parameters = try? c.decodeIfPresent(String.self, forKey: .parameters)
        gated = (try? c.decodeIfPresent(Bool.self, forKey: .gated)) ?? false
        capabilities = (try? c.decodeIfPresent(HubCapabilities.self, forKey: .capabilities)) ?? HubCapabilities()
        summary = try? c.decodeIfPresent(String.self, forKey: .summary)
        minSizeBytes = try? c.decodeIfPresent(Int64.self, forKey: .minSizeBytes)
        fits = try? c.decodeIfPresent(Bool.self, forKey: .fits)
    }
}

struct HubVariant: Codable, Identifiable, Hashable, Sendable {
    var id: String
    var label: String
    var format: String
    var quantization: String?
    var files: [String]
    var sizeBytes: Int64
    var fits: Bool
    var editable: Bool
    var recommended: Bool

    enum CodingKeys: String, CodingKey {
        case id, label, format, quantization, files, sizeBytes, fits, editable, recommended
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        label = (try? c.decodeIfPresent(String.self, forKey: .label)) ?? ""
        format = (try? c.decodeIfPresent(String.self, forKey: .format)) ?? ""
        quantization = try? c.decodeIfPresent(String.self, forKey: .quantization)
        id = (try? c.decodeIfPresent(String.self, forKey: .id)) ?? (format + ":" + label)
        files = (try? c.decodeIfPresent([String].self, forKey: .files)) ?? []
        sizeBytes = (try? c.decodeIfPresent(Int64.self, forKey: .sizeBytes)) ?? 0
        fits = (try? c.decodeIfPresent(Bool.self, forKey: .fits)) ?? false
        editable = (try? c.decodeIfPresent(Bool.self, forKey: .editable)) ?? false
        recommended = (try? c.decodeIfPresent(Bool.self, forKey: .recommended)) ?? false
    }
}

struct HubRelated: Codable, Identifiable, Hashable, Sendable {
    var repoId: String
    var formats: [String]
    var downloads: Int64?
    var id: String { repoId }

    enum CodingKeys: String, CodingKey { case repoId, formats, downloads }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        repoId = try c.decode(String.self, forKey: .repoId)
        formats = (try? c.decodeIfPresent([String].self, forKey: .formats)) ?? []
        downloads = try? c.decodeIfPresent(Int64.self, forKey: .downloads)
    }
}

struct HubModelDetail: Codable, Hashable, Sendable {
    var model: HubModel
    var architecture: String?
    var contextLength: Int64?
    var license: String?
    var readme: String?
    var variants: [HubVariant]
    var related: [HubRelated]

    enum CodingKeys: String, CodingKey { case architecture, contextLength, license, readme, variants, related }

    init(from decoder: Decoder) throws {
        model = try HubModel(from: decoder)
        let c = try decoder.container(keyedBy: CodingKeys.self)
        architecture = try? c.decodeIfPresent(String.self, forKey: .architecture)
        contextLength = try? c.decodeIfPresent(Int64.self, forKey: .contextLength)
        license = try? c.decodeIfPresent(String.self, forKey: .license)
        readme = try? c.decodeIfPresent(String.self, forKey: .readme)
        variants = (try? c.decodeIfPresent([HubVariant].self, forKey: .variants)) ?? []
        related = (try? c.decodeIfPresent([HubRelated].self, forKey: .related)) ?? []
    }

    func encode(to encoder: Encoder) throws {
        try model.encode(to: encoder)
    }

    var recommendedVariant: HubVariant? { variants.first { $0.recommended } ?? variants.first }
}

struct HubSearchResponse: Codable, Hashable, Sendable {
    var results: [HubModel]
    var fitBudgetBytes: Int64?

    enum CodingKeys: String, CodingKey { case results, fitBudgetBytes }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        // Skip malformed entries instead of failing the whole list.
        struct Lossy: Decodable {
            let value: HubModel?
            init(from decoder: Decoder) throws { value = try? HubModel(from: decoder) }
        }
        results = ((try? c.decodeIfPresent([Lossy].self, forKey: .results)) ?? []).compactMap(\.value)
        fitBudgetBytes = try? c.decodeIfPresent(Int64.self, forKey: .fitBudgetBytes)
    }
}
