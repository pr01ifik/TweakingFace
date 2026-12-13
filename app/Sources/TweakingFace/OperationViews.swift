import SwiftUI

private let dtypes = ["bfloat16", "float16", "float32"]

// MARK: - Private building blocks (LM Studio-like settings pages)

fileprivate func opts(_ a: [String]) -> [(String, String)] { a.map { ($0, $0) } }

fileprivate struct ToolPage<Content: View>: View {
    @EnvironmentObject var engine: EngineManager
    let title: String
    let subtitle: String
    let runTitle: String
    let canRun: Bool
    let onRun: () -> Void
    @ViewBuilder var content: Content

    var body: some View {
        VStack(spacing: 0) {
            HStack(alignment: .center, spacing: 16) {
                VStack(alignment: .leading, spacing: 3) {
                    Text(title).font(.system(size: 22, weight: .semibold)).foregroundStyle(Theme.text).lineLimit(1)
                    Text(subtitle).font(.system(size: 13)).foregroundStyle(Theme.text2).lineLimit(1).truncationMode(.tail)
                }
                .layoutPriority(1)
                Spacer(minLength: 12)
                if engine.state != .ready {
                    TFChip(text: L("common.engine_not_ready"), icon: "exclamationmark.triangle", color: Theme.orange).lineLimit(1)
                } else if !canRun {
                    Text(L("common.fill_required")).font(.system(size: 11.5)).foregroundStyle(Theme.text3)
                        .lineLimit(1).truncationMode(.tail)
                }
                Button(action: onRun) { Label(runTitle, systemImage: "play.fill").lineLimit(1) }
                    .buttonStyle(TFPrimaryButtonStyle(large: true))
                    .disabled(!canRun || engine.state != .ready)
                    .keyboardShortcut(.return, modifiers: .command)
                    .fixedSize()
            }
            .padding(.horizontal, 28).padding(.vertical, 16)
            Rectangle().fill(Theme.stroke).frame(height: 1)
            ScrollView {
                VStack(spacing: 14) { content }
                    .frame(maxWidth: 820)
                    .padding(24)
                    .frame(maxWidth: .infinity)
            }
        }
        .background(Theme.bg)
    }
}

fileprivate struct Card<Content: View>: View {
    let title: String
    @ViewBuilder var content: Content
    var body: some View {
        TFCard {
            TFSectionLabel(title)
            content
        }
    }
}

fileprivate struct AdvancedCard<Content: View>: View {
    @State private var open = false
    @ViewBuilder var content: Content
    var body: some View {
        TFCard {
            Button { withAnimation(.easeInOut(duration: 0.15)) { open.toggle() } } label: {
                HStack {
                    TFSectionLabel(L("tools.section.advanced"))
                    Spacer()
                    Image(systemName: "chevron.right").font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(Theme.text2).rotationEffect(.degrees(open ? 90 : 0))
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            if open { content }
        }
    }
}

fileprivate struct Sep: View {
    var body: some View { Rectangle().fill(Theme.stroke).frame(height: 1) }
}

fileprivate struct Seg<T: Hashable>: View {
    @Binding var selection: T
    let options: [(T, String)]
    var width: CGFloat = 240
    var body: some View {
        Picker("", selection: $selection) {
            ForEach(options.indices, id: \.self) { Text(options[$0].1).tag(options[$0].0) }
        }
        .pickerStyle(.segmented).labelsHidden().frame(width: width)
    }
}

fileprivate struct Drop<T: Hashable>: View {
    @Binding var selection: T
    let options: [(T, String)]
    var width: CGFloat = 160
    var body: some View {
        Picker("", selection: $selection) {
            ForEach(options.indices, id: \.self) { Text(options[$0].1).tag(options[$0].0) }
        }
        .pickerStyle(.menu).labelsHidden().frame(width: width)
    }
}

fileprivate struct NInt: View {
    @Binding var value: Int
    var width: CGFloat = 90
    var body: some View {
        TextField("", value: $value, format: .number.grouping(.never))
            .multilineTextAlignment(.trailing).tfInput(width: width)
    }
}

fileprivate struct NDouble: View {
    @Binding var value: Double
    var width: CGFloat = 90
    var body: some View {
        TextField("", value: $value, format: .number.precision(.significantDigits(1...8)).grouping(.never))
            .multilineTextAlignment(.trailing).tfInput(width: width)
    }
}

fileprivate struct NText: View {
    @Binding var text: String
    var placeholder = ""
    var width: CGFloat = 280
    var body: some View { TextField(placeholder, text: $text).tfInput(width: width) }
}

fileprivate struct NPath: View {
    @Binding var text: String
    var directories = false
    var placeholder = ""
    var body: some View {
        HStack(spacing: 6) {
            NText(text: $text, placeholder: placeholder, width: 250)
            Button { if let p = FilePicker.choose(directories: directories) { text = p } } label: {
                Image(systemName: "folder")
            }
            .buttonStyle(TFSecondaryButtonStyle()).help(L("common.browse"))
        }
    }
}

fileprivate struct SliderField: View {
    @Binding var value: Double
    let range: ClosedRange<Double>
    var body: some View {
        HStack(spacing: 10) {
            Slider(value: $value, in: range).tint(Theme.accent).frame(width: 170)
            NDouble(value: $value, width: 64)
        }
    }
}

fileprivate struct SwitchField: View {
    @Binding var isOn: Bool
    var body: some View {
        Toggle("", isOn: $isOn).labelsHidden().toggleStyle(.switch).tint(Theme.accent)
    }
}

fileprivate struct TextArea: View {
    let label: String
    var help: String? = nil
    @Binding var text: String
    var minHeight: CGFloat = 110
    var mono = false
    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            VStack(alignment: .leading, spacing: 3) {
                Text(label).font(.system(size: 13, weight: .medium)).foregroundStyle(Theme.text)
                if let help { Text(help).font(.system(size: 11.5)).foregroundStyle(Theme.text2).fixedSize(horizontal: false, vertical: true) }
            }
            TextEditor(text: $text)
                .font(.system(size: 13, design: mono ? .monospaced : .default))
                .scrollContentBackground(.hidden)
                .padding(8)
                .frame(minHeight: minHeight)
                .background(Theme.field, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).stroke(Theme.stroke))
        }
        .padding(.vertical, 6)
    }
}

/// Model picker row + summary line (format badge, params, size, auto-dequantize chip).
fileprivate struct ModelField: View {
    @EnvironmentObject var app: AppModel
    @Binding var selection: String
    var label = L("common.model")
    let help: String
    var weights = true
    var allowNone = false

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            TFFieldRow(label: label, help: help) {
                ModelPicker(selection: $selection, editableOnly: weights, allowNone: allowNone)
            }
            if let m = app.models.first(where: { $0.id == selection }) {
                HStack(spacing: 14) {
                    TFFormatBadge(format: m.format)
                    if let p = m.parameters { TFMetaItem(key: "Params", value: p) }
                    TFMetaItem(key: "Size", value: formatBytes(m.sizeBytes))
                    if weights && !m.editable && m.usableForWeights {
                        TFChip(text: L("tools.dequantize"), icon: "arrow.triangle.2.circlepath", color: Theme.orange)
                    }
                    Spacer(minLength: 0)
                }
                .lineLimit(1)
                .padding(.bottom, 4)
            }
        }
    }
}

fileprivate struct OutputRow: View {
    @Binding var name: String
    var body: some View {
        TFFieldRow(label: L("common.output_name"), help: L("common.output_name.help")) {
            NText(text: $name, placeholder: "my-model")
        }
    }
}

fileprivate extension View {
    func takePending(_ app: AppModel, _ item: SidebarItem, _ set: @escaping (String) -> Void) -> some View {
        self.onAppear { if let m = app.takePendingModel(for: item) { set(m) } }
    }
}

// MARK: - Abliteration

struct AbliterateView: View {
    @EnvironmentObject var app: AppModel
    @State private var modelId = ""
    @State private var outputName = ""
    @State private var harmful = "mlabonne/harmful_behaviors"
    @State private var harmless = "mlabonne/harmless_alpaca"
    @State private var nSamples = 128
    @State private var autoLayer = true
    @State private var layer = 16
    @State private var layerFraction = 0.6
    @State private var scale = 1.0
    @State private var method = "projection"
    @State private var tEmbed = true
    @State private var tO = true
    @State private var tDown = true
    @State private var dtype = "bfloat16"

    var body: some View {
        ToolPage(title: L("abliterate.title"), subtitle: L("abliterate.subtitle"),
                 runTitle: L("abliterate.run"), canRun: !modelId.isEmpty && !outputName.isEmpty, onRun: run) {
            Card(title: L("common.section.model")) {
                ModelField(selection: $modelId, help: L("abliterate.model.help"))
            }
            Card(title: L("abliterate.section.data")) {
                TFFieldRow(label: L("abliterate.harmful"), help: L("abliterate.harmful.help")) { NText(text: $harmful) }
                Sep()
                TFFieldRow(label: L("abliterate.harmless"), help: L("abliterate.harmless.help")) { NText(text: $harmless) }
                Sep()
                TFFieldRow(label: L("abliterate.n_samples"), help: L("abliterate.n_samples.help")) { NInt(value: $nSamples) }
            }
            Card(title: L("tools.section.parameters")) {
                TFFieldRow(label: L("abliterate.method"), help: L("abliterate.method.help")) {
                    Seg(selection: $method, options: opts(["projection", "norm_preserving"]), width: 260)
                }
                Sep()
                TFFieldRow(label: L("abliterate.layer_fraction"), help: L("abliterate.layer_fraction.help")) {
                    SliderField(value: $layerFraction, range: 0.2...0.95)
                }
                Sep()
                TFFieldRow(label: L("abliterate.scale"), help: L("abliterate.scale.help")) {
                    SliderField(value: $scale, range: 0...2)
                }
            }
            Card(title: L("tools.section.output")) { OutputRow(name: $outputName) }
            AdvancedCard {
                TFFieldRow(label: L("abliterate.auto_layer"), help: L("abliterate.auto_layer.help")) { SwitchField(isOn: $autoLayer) }
                if !autoLayer {
                    Sep()
                    TFFieldRow(label: L("abliterate.layer"), help: L("abliterate.layer.help")) { NInt(value: $layer) }
                }
                Sep()
                TFFieldRow(label: L("abliterate.targets"), help: L("abliterate.targets.help")) {
                    HStack(spacing: 14) {
                        Toggle("embed", isOn: $tEmbed); Toggle("o_proj", isOn: $tO); Toggle("down_proj", isOn: $tDown)
                    }
                    .toggleStyle(.switch).tint(Theme.accent).controlSize(.small).lineLimit(1)
                }
                Sep()
                TFFieldRow(label: L("common.dtype"), help: L("common.dtype.help")) {
                    Seg(selection: $dtype, options: opts(dtypes), width: 260)
                }
            }
        }
        .suggestName($outputName, from: modelId, suffix: "abliterated")
        .takePending(app, .abliterate) { modelId = $0 }
    }

    private func run() {
        var targets: [JSONValue] = []
        if tEmbed { targets.append("embed") }
        if tO { targets.append("o_proj") }
        if tDown { targets.append("down_proj") }
        let body: [String: JSONValue] = [
            "model_id": .string(modelId), "output_name": .string(outputName),
            "harmful_dataset": .string(harmful), "harmless_dataset": .string(harmless),
            "n_samples": .int(nSamples),
            "layer": autoLayer ? .null : .int(layer),
            "layer_fraction": .double(layerFraction), "scale": .double(scale),
            "method": .string(method), "targets": .array(targets), "dtype": .string(dtype),
        ]
        Task { await app.startJob(kind: "abliterate", params: body) }
    }
}

extension JSONValue: ExpressibleByStringLiteral {
    init(stringLiteral value: String) { self = .string(value) }
}

// MARK: - Fine-tuning

struct FinetuneView: View {
    @EnvironmentObject var app: AppModel
    @State private var modelId = ""
    @State private var outputName = ""
    @State private var dataset = ""
    @State private var datasetFormat = "auto"
    @State private var method = "lora"
    @State private var backend = "auto"
    @State private var rank = 16
    @State private var alpha = 32
    @State private var dropout = 0.05
    @State private var lr = 1e-4
    @State private var epochs = 1
    @State private var limitSteps = false
    @State private var maxSteps = 200
    @State private var batch = 1
    @State private var gradAccum = 4
    @State private var maxSeq = 2048
    @State private var targetModules = "all-linear"
    @State private var fuse = true

    var body: some View {
        ToolPage(title: L("finetune.title"), subtitle: L("finetune.subtitle"),
                 runTitle: L("finetune.run"), canRun: !modelId.isEmpty && !outputName.isEmpty && !dataset.isEmpty, onRun: run) {
            Card(title: L("common.section.model")) {
                ModelField(selection: $modelId, help: L("finetune.model.help"))
            }
            Card(title: L("finetune.section.data")) {
                TFFieldRow(label: L("finetune.dataset"), help: L("finetune.dataset.help")) {
                    NPath(text: $dataset, placeholder: "data.jsonl / org/dataset")
                }
                Sep()
                TFFieldRow(label: L("finetune.dataset_format"), help: L("finetune.dataset_format.help")) {
                    Drop(selection: $datasetFormat, options: opts(["auto", "chat", "alpaca", "text", "preference"]))
                }
            }
            Card(title: L("tools.section.parameters")) {
                TFFieldRow(label: L("finetune.method"), help: L("finetune.method.help")) {
                    Drop(selection: $method, options: opts(["lora", "qlora", "dora", "full", "dpo"]))
                }
                Sep()
                TFFieldRow(label: L("finetune.rank"), help: L("finetune.rank.help")) { NInt(value: $rank) }
                Sep()
                TFFieldRow(label: L("finetune.alpha"), help: L("finetune.alpha.help")) { NInt(value: $alpha) }
                Sep()
                TFFieldRow(label: L("finetune.learning_rate"), help: L("finetune.learning_rate.help")) { NDouble(value: $lr) }
                Sep()
                TFFieldRow(label: L("finetune.epochs"), help: L("finetune.epochs.help")) { NInt(value: $epochs) }
            }
            Card(title: L("tools.section.output")) { OutputRow(name: $outputName) }
            AdvancedCard {
                TFFieldRow(label: L("finetune.backend"), help: L("finetune.backend.help")) {
                    Seg(selection: $backend, options: opts(["auto", "mlx", "torch"]), width: 220)
                }
                Sep()
                TFFieldRow(label: L("finetune.dropout"), help: L("finetune.dropout.help")) { NDouble(value: $dropout) }
                Sep()
                TFFieldRow(label: L("finetune.target_modules"), help: L("finetune.target_modules.help")) { NText(text: $targetModules, width: 180) }
                Sep()
                TFFieldRow(label: L("finetune.fuse"), help: L("finetune.fuse.help")) { SwitchField(isOn: $fuse) }
                Sep()
                TFFieldRow(label: L("finetune.limit_steps"), help: L("finetune.limit_steps.help")) { SwitchField(isOn: $limitSteps) }
                if limitSteps {
                    Sep()
                    TFFieldRow(label: L("finetune.max_steps"), help: L("finetune.max_steps.help")) { NInt(value: $maxSteps) }
                }
                Sep()
                TFFieldRow(label: L("finetune.batch_size"), help: L("finetune.batch_size.help")) { NInt(value: $batch) }
                Sep()
                TFFieldRow(label: L("finetune.grad_accum"), help: L("finetune.grad_accum.help")) { NInt(value: $gradAccum) }
                Sep()
                TFFieldRow(label: L("finetune.max_seq_len"), help: L("finetune.max_seq_len.help")) { NInt(value: $maxSeq) }
            }
        }
        .suggestName($outputName, from: modelId, suffix: "ft")
        .takePending(app, .finetune) { modelId = $0 }
    }

    private func run() {
        let body: [String: JSONValue] = [
            "model_id": .string(modelId), "output_name": .string(outputName),
            "dataset": .string(dataset), "dataset_format": .string(datasetFormat),
            "method": .string(method), "backend": .string(backend),
            "rank": .int(rank), "alpha": .int(alpha), "dropout": .double(dropout),
            "learning_rate": .double(lr), "epochs": .int(epochs),
            "max_steps": limitSteps ? .int(maxSteps) : .null,
            "batch_size": .int(batch), "grad_accum": .int(gradAccum), "max_seq_len": .int(maxSeq),
            "target_modules": .string(targetModules), "fuse": .bool(fuse),
        ]
        Task { await app.startJob(kind: "finetune", params: body) }
    }
}

// MARK: - Merge

struct MergeView: View {
    struct Entry: Identifiable { let id = UUID(); var modelId = ""; var weight = 1.0 }
    @EnvironmentObject var app: AppModel
    @State private var entries = [Entry(), Entry()]
    @State private var baseId = ""
    @State private var method = "linear"
    @State private var t = 0.5
    @State private var density = 0.5
    @State private var outputName = ""

    private var canRun: Bool {
        !outputName.isEmpty && entries.count >= 2 && entries.allSatisfy { !$0.modelId.isEmpty }
    }

    var body: some View {
        ToolPage(title: L("merge.title"), subtitle: L("merge.subtitle"),
                 runTitle: L("merge.run"), canRun: canRun, onRun: run) {
            Card(title: L("merge.section.models")) {
                ForEach($entries) { $e in
                    VStack(alignment: .leading, spacing: 8) {
                        HStack(spacing: 10) {
                            ModelPicker(selection: $e.modelId, editableOnly: true)
                            Spacer(minLength: 8)
                            Button { entries.removeAll { $0.id == e.id } } label: { Image(systemName: "minus.circle") }
                                .buttonStyle(.plain).foregroundStyle(entries.count <= 2 ? Theme.text3 : Theme.red)
                                .disabled(entries.count <= 2)
                        }
                        HStack(spacing: 10) {
                            Text(L("merge.weight")).font(.system(size: 12.5)).foregroundStyle(Theme.text2).lineLimit(1)
                            Slider(value: $e.weight, in: 0...2).tint(Theme.accent)
                            NDouble(value: $e.weight, width: 64)
                        }
                    }
                    .padding(12)
                    .background(Theme.field.opacity(0.6), in: RoundedRectangle(cornerRadius: Theme.radius, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: Theme.radius, style: .continuous).stroke(Theme.stroke))
                }
                Button { entries.append(Entry()) } label: { Label(L("merge.add_model"), systemImage: "plus").lineLimit(1) }
                    .buttonStyle(TFSecondaryButtonStyle())
                Sep()
                TFFieldRow(label: L("merge.base"), help: L("merge.base.help")) {
                    ModelPicker(selection: $baseId, editableOnly: true, allowNone: true)
                }
            }
            Card(title: L("merge.section.method")) {
                TFFieldRow(label: L("merge.method"), help: L("merge.method.help")) {
                    Drop(selection: $method, options: opts(["linear", "slerp", "task_arithmetic", "ties", "dare_ties"]), width: 180)
                }
                Sep()
                TFFieldRow(label: L("merge.t"), help: L("merge.t.help")) { SliderField(value: $t, range: 0...1) }
                Sep()
                TFFieldRow(label: L("merge.density"), help: L("merge.density.help")) { SliderField(value: $density, range: 0.05...1) }
            }
            Card(title: L("tools.section.output")) { OutputRow(name: $outputName) }
        }
        .takePending(app, .merge) { if let i = entries.indices.first { entries[i].modelId = $0 } }
    }

    private func run() {
        let list: [JSONValue] = entries.map { .object(["model_id": .string($0.modelId), "weight": .double($0.weight)]) }
        let body: [String: JSONValue] = [
            "models": .array(list), "base_model_id": baseId.isEmpty ? .null : .string(baseId),
            "method": .string(method), "t": .double(t), "density": .double(density),
            "output_name": .string(outputName),
        ]
        Task { await app.startJob(kind: "merge", params: body) }
    }
}

// MARK: - Quantization

struct QuantizeView: View {
    @EnvironmentObject var app: AppModel
    @State private var modelId = ""
    @State private var outputName = ""
    @State private var target = "mlx"
    @State private var bits = 4
    @State private var ggufType = "Q4_K_M"
    @State private var groupSize = 64

    var body: some View {
        ToolPage(title: L("quantize.title"), subtitle: L("quantize.subtitle"),
                 runTitle: L("quantize.run"), canRun: !modelId.isEmpty && !outputName.isEmpty, onRun: run) {
            Card(title: L("common.section.model")) {
                ModelField(selection: $modelId, help: L("quantize.model.help"))
            }
            Card(title: L("quantize.section.settings")) {
                TFFieldRow(label: L("quantize.target"), help: L("quantize.target.help")) {
                    Seg(selection: $target, options: [("mlx", "MLX"), ("gguf", "GGUF")], width: 180)
                }
                Sep()
                if target == "mlx" {
                    TFFieldRow(label: L("quantize.bits"), help: L("quantize.bits.help")) {
                        Seg(selection: $bits, options: [2, 3, 4, 6, 8].map { ($0, "\($0)") }, width: 220)
                    }
                    Sep()
                    TFFieldRow(label: L("quantize.group_size"), help: L("quantize.group_size.help")) {
                        Seg(selection: $groupSize, options: [32, 64, 128].map { ($0, "\($0)") }, width: 220)
                    }
                } else {
                    TFFieldRow(label: L("quantize.gguf_type"), help: L("quantize.gguf_type.help")) {
                        Drop(selection: $ggufType, options: opts(["Q2_K", "Q3_K_M", "Q4_0", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "F16"]), width: 140)
                    }
                    Text(L("quantize.gguf_note")).font(.system(size: 11.5)).foregroundStyle(Theme.text2)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            Card(title: L("tools.section.output")) { OutputRow(name: $outputName) }
        }
        .suggestName($outputName, from: modelId, suffix: target == "mlx" ? "\(bits)bit" : ggufType)
        .takePending(app, .quantize) { modelId = $0 }
    }

    private func run() {
        let body: [String: JSONValue] = [
            "model_id": .string(modelId), "target": .string(target), "bits": .int(bits),
            "gguf_type": .string(ggufType), "group_size": .int(groupSize), "output_name": .string(outputName),
        ]
        Task { await app.startJob(kind: "quantize", params: body) }
    }
}

// MARK: - Pruning

struct PruneView: View {
    @EnvironmentObject var app: AppModel
    @State private var modelId = ""
    @State private var outputName = ""
    @State private var nLayers = 4
    @State private var autoLayers = true
    @State private var layersText = ""
    @State private var calib = 64

    private var parsedLayers: [Int] {
        layersText.split(whereSeparator: { ", ;".contains($0) }).compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
    }

    var body: some View {
        ToolPage(title: L("prune.title"), subtitle: L("prune.subtitle"),
                 runTitle: L("prune.run"),
                 canRun: !modelId.isEmpty && !outputName.isEmpty && (autoLayers || !parsedLayers.isEmpty), onRun: run) {
            Card(title: L("common.section.model")) {
                ModelField(selection: $modelId, help: L("prune.model.help"))
            }
            Card(title: L("prune.section.settings")) {
                TFFieldRow(label: L("prune.method"), help: L("prune.method.help")) {
                    TFChip(text: "layer_drop", color: Theme.text2, mono: true)
                }
                Sep()
                TFFieldRow(label: L("prune.auto"), help: L("prune.auto.help")) { SwitchField(isOn: $autoLayers) }
                Sep()
                if autoLayers {
                    TFFieldRow(label: L("prune.n_layers"), help: L("prune.n_layers.help")) { NInt(value: $nLayers) }
                    Sep()
                    TFFieldRow(label: L("prune.calibration"), help: L("prune.calibration.help")) { NInt(value: $calib) }
                } else {
                    TFFieldRow(label: L("prune.layers"), help: L("prune.layers.help")) { NText(text: $layersText, placeholder: "20, 21, 22") }
                }
            }
            Card(title: L("tools.section.output")) { OutputRow(name: $outputName) }
        }
        .suggestName($outputName, from: modelId, suffix: "pruned")
        .takePending(app, .prune) { modelId = $0 }
    }

    private func run() {
        let body: [String: JSONValue] = [
            "model_id": .string(modelId), "output_name": .string(outputName), "method": "layer_drop",
            "n_layers": .int(autoLayers ? nLayers : parsedLayers.count),
            "layers": autoLayers ? .null : .array(parsedLayers.map { .int($0) }),
            "calibration_samples": .int(calib),
        ]
        Task { await app.startJob(kind: "prune", params: body) }
    }
}

// MARK: - Distillation

struct DistillView: View {
    @EnvironmentObject var app: AppModel
    @State private var teacher = ""
    @State private var student = ""
    @State private var dataset = ""
    @State private var temperature = 2.0
    @State private var alpha = 0.5
    @State private var maxSteps = 500
    @State private var lr = 5e-5
    @State private var lora = true
    @State private var outputName = ""

    var body: some View {
        ToolPage(title: L("distill.title"), subtitle: L("distill.subtitle"),
                 runTitle: L("distill.run"),
                 canRun: !teacher.isEmpty && !student.isEmpty && !dataset.isEmpty && !outputName.isEmpty, onRun: run) {
            Card(title: L("distill.section.models")) {
                ModelField(selection: $teacher, label: L("distill.teacher"), help: L("distill.teacher.help"))
                Sep()
                ModelField(selection: $student, label: L("distill.student"), help: L("distill.student.help"))
            }
            Card(title: L("finetune.section.data")) {
                TFFieldRow(label: L("distill.dataset"), help: L("distill.dataset.help")) {
                    NPath(text: $dataset, placeholder: "data.jsonl / org/dataset")
                }
            }
            Card(title: L("tools.section.parameters")) {
                TFFieldRow(label: L("distill.temperature"), help: L("distill.temperature.help")) {
                    SliderField(value: $temperature, range: 0.5...10)
                }
                Sep()
                TFFieldRow(label: L("distill.alpha"), help: L("distill.alpha.help")) { SliderField(value: $alpha, range: 0...1) }
                Sep()
                TFFieldRow(label: L("distill.max_steps"), help: L("distill.max_steps.help")) { NInt(value: $maxSteps) }
                Sep()
                TFFieldRow(label: L("distill.learning_rate"), help: L("distill.learning_rate.help")) { NDouble(value: $lr) }
            }
            Card(title: L("tools.section.output")) { OutputRow(name: $outputName) }
            AdvancedCard {
                TFFieldRow(label: L("distill.lora"), help: L("distill.lora.help")) { SwitchField(isOn: $lora) }
            }
        }
        .suggestName($outputName, from: student, suffix: "distilled")
        .takePending(app, .distill) { student = $0 }
    }

    private func run() {
        let body: [String: JSONValue] = [
            "teacher_id": .string(teacher), "student_id": .string(student), "dataset": .string(dataset),
            "temperature": .double(temperature), "alpha": .double(alpha), "max_steps": .int(maxSteps),
            "learning_rate": .double(lr), "lora": .bool(lora), "output_name": .string(outputName),
        ]
        Task { await app.startJob(kind: "distill", params: body) }
    }
}

// MARK: - Persona + Export

struct PersonaView: View {
    @EnvironmentObject var app: AppModel
    @EnvironmentObject var engine: EngineManager
    @State private var modelId = ""
    @State private var name = ""
    @State private var systemPrompt = ""
    @State private var temperature = 0.8
    @State private var topP = 0.9
    @State private var topK = 40
    @State private var repeatPenalty = 1.1
    @State private var numCtx = 4096
    @State private var template = ""
    @State private var target = "ollama"

    @State private var exportModel = ""
    @State private var exportTarget = "ollama"
    @State private var exportType = "Q8_0"

    var body: some View {
        ToolPage(title: L("persona.title"), subtitle: L("persona.subtitle"),
                 runTitle: L("persona.run"), canRun: !modelId.isEmpty && !name.isEmpty, onRun: runPersona) {
            Card(title: L("common.section.model")) {
                ModelField(selection: $modelId, help: L("persona.model.help"), weights: false)
                Sep()
                TFFieldRow(label: L("persona.name"), help: L("persona.name.help")) { NText(text: $name, placeholder: "my-persona") }
                Sep()
                TFFieldRow(label: L("persona.target"), help: L("persona.target.help")) {
                    Seg(selection: $target, options: [("ollama", "Ollama"), ("lmstudio", "LM Studio"), ("file", L("persona.target.file"))], width: 300)
                }
            }
            Card(title: L("persona.system_prompt")) {
                TextArea(label: L("persona.system_prompt"), help: L("persona.system_prompt.help"), text: $systemPrompt, minHeight: 130)
            }
            Card(title: L("persona.section.params")) {
                TFFieldRow(label: L("persona.temperature"), help: L("persona.temperature.help")) { SliderField(value: $temperature, range: 0...2) }
                Sep()
                TFFieldRow(label: L("persona.top_p"), help: L("persona.top_p.help")) { SliderField(value: $topP, range: 0...1) }
                Sep()
                TFFieldRow(label: L("persona.top_k"), help: L("persona.top_k.help")) { NInt(value: $topK) }
                Sep()
                TFFieldRow(label: L("persona.repeat_penalty"), help: L("persona.repeat_penalty.help")) { SliderField(value: $repeatPenalty, range: 0.8...2) }
                Sep()
                TFFieldRow(label: L("persona.num_ctx"), help: L("persona.num_ctx.help")) { NInt(value: $numCtx) }
            }
            AdvancedCard {
                TextArea(label: L("persona.template"), help: L("persona.template.help"), text: $template, minHeight: 90, mono: true)
            }
            Card(title: L("export.title")) {
                Text(L("export.subtitle")).font(.system(size: 12)).foregroundStyle(Theme.text2)
                    .fixedSize(horizontal: false, vertical: true)
                ModelField(selection: $exportModel, help: L("export.model.help"), weights: false)
                Sep()
                TFFieldRow(label: L("export.target"), help: L("export.target.help")) {
                    Seg(selection: $exportTarget, options: [("ollama", "Ollama"), ("lmstudio", "LM Studio"), ("gguf", "GGUF")], width: 300)
                }
                if exportTarget == "gguf" || exportTarget == "ollama" {
                    Sep()
                    TFFieldRow(label: L("quantize.gguf_type"), help: L("quantize.gguf_type.help")) {
                        Drop(selection: $exportType, options: opts(["Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "F16"]), width: 140)
                    }
                }
                HStack {
                    Spacer()
                    Button(action: runExport) { Label(L("export.run"), systemImage: "square.and.arrow.up").lineLimit(1) }
                        .buttonStyle(TFPrimaryButtonStyle())
                        .disabled(exportModel.isEmpty || engine.state != .ready)
                }
            }
        }
        .takePending(app, .persona) { modelId = $0; exportModel = $0 }
    }

    private func runPersona() {
        let body: [String: JSONValue] = [
            "model_id": .string(modelId), "name": .string(name), "system_prompt": .string(systemPrompt),
            "parameters": .object([
                "temperature": .double(temperature), "top_p": .double(topP), "top_k": .int(topK),
                "repeat_penalty": .double(repeatPenalty), "num_ctx": .int(numCtx),
            ]),
            "template": .opt(template), "target": .string(target),
        ]
        Task { await app.startJob(kind: "persona", params: body) }
    }

    private func runExport() {
        let body: [String: JSONValue] = [
            "model_id": .string(exportModel), "target": .string(exportTarget), "gguf_type": .string(exportType),
        ]
        Task { await app.startJob(kind: "export", params: body) }
    }
}
