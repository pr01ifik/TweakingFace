import SwiftUI

/// Legacy badge API, now rendered as a TFChip.
struct Badge: View {
    let text: String
    var color: Color = Theme.text2
    var body: some View { TFChip(text: text, color: color) }
}

func sourceColor(_ s: String) -> Color {
    switch s {
    case "ollama": return Theme.blue
    case "lmstudio": return Theme.accent
    case "huggingface": return Theme.amber
    case "tweakingface": return Theme.green
    default: return Theme.text2
    }
}

func formatColor(_ f: String) -> Color {
    switch f {
    case "safetensors": return Theme.green
    case "mlx": return Theme.text
    case "gguf": return Theme.accent
    default: return Theme.text2
    }
}

func formatBytes(_ n: Int64) -> String {
    ByteCountFormatter.string(fromByteCount: n, countStyle: .file)
}

/// Simple large page title + subtitle (no icon tile). `icon` is kept for API compatibility.
struct PageHeader: View {
    let icon: String
    let title: String
    var subtitle: String? = nil
    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.system(size: 26, weight: .bold)).foregroundStyle(Theme.text)
            if let subtitle { Text(subtitle).font(.system(size: 13)).foregroundStyle(Theme.text2).lineLimit(2) }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 24).padding(.top, 22).padding(.bottom, 14)
        .background(Theme.bg)
    }
}

struct InfoButton: View {
    let help: String
    @State private var shown = false
    var body: some View {
        Button { shown.toggle() } label: {
            Image(systemName: "info.circle").foregroundStyle(Theme.text3)
        }
        .buttonStyle(.plain)
        .help(help)
        .popover(isPresented: $shown) {
            Text(help).font(.callout).padding(12).frame(width: 280, alignment: .leading)
        }
    }
}

struct ParamRow<Content: View>: View {
    let label: String
    let help: String
    @ViewBuilder var content: Content
    init(_ label: String, _ help: String, @ViewBuilder content: () -> Content) {
        self.label = label; self.help = help; self.content = content()
    }
    var body: some View {
        HStack(alignment: .center, spacing: 6) {
            Text(label).font(.system(size: 13, weight: .medium))
            InfoButton(help: help)
            Spacer(minLength: 16)
            content
        }
    }
}

struct IntField: View {
    @Binding var value: Int
    var width: CGFloat = 90
    var body: some View {
        TextField("", value: $value, format: .number.grouping(.never))
            .multilineTextAlignment(.trailing).tfInput(width: width)
    }
}

struct DoubleField: View {
    @Binding var value: Double
    var width: CGFloat = 90
    var body: some View {
        TextField("", value: $value, format: .number.precision(.significantDigits(1...8)).grouping(.never))
            .multilineTextAlignment(.trailing).tfInput(width: width)
    }
}

struct TextFieldRow: View {
    @Binding var text: String
    var placeholder = ""
    var width: CGFloat = 260
    var body: some View {
        TextField(placeholder, text: $text)
            .multilineTextAlignment(.trailing).tfInput(width: width)
    }
}

struct PathField: View {
    @Binding var text: String
    var directories: Bool
    var placeholder = ""
    var width: CGFloat = 260
    var body: some View {
        HStack(spacing: 6) {
            TextField(placeholder, text: $text).tfInput(width: width)
            Button { if let p = FilePicker.choose(directories: directories) { text = p } } label: {
                Image(systemName: "folder")
            }
            .buttonStyle(TFSecondaryButtonStyle())
            .help(L("common.browse"))
        }
    }
}

/// LM Studio-like model selector. With `editableOnly`, lists every model usable as weights input
/// (editable or auto-convertible), grouped; otherwise lists all models.
struct ModelPicker: View {
    @EnvironmentObject var app: AppModel
    @Binding var selection: String
    var editableOnly = true
    var allowNone = false

    private var ready: [Model] { app.models.filter { $0.editable } }
    private var converted: [Model] { app.models.filter { !$0.editable && ($0.convertible ?? false) } }
    private var current: Model? { app.models.first { $0.id == selection } }

    private func itemLabel(_ m: Model) -> String {
        var parts = [m.name, m.format.uppercased()]
        if let p = m.parameters { parts.append(p) }
        parts.append(formatBytes(m.sizeBytes))
        return parts.joined(separator: " · ")
    }

    private func item(_ m: Model) -> some View {
        Button { selection = m.id } label: { Text(itemLabel(m)) }
    }

    var body: some View {
        VStack(alignment: .trailing, spacing: 4) {
            Menu {
                if allowNone {
                    Button { selection = "" } label: { Text(L("common.none")) }
                }
                if editableOnly {
                    if !ready.isEmpty {
                        Section(L("picker.ready")) { ForEach(ready) { item($0) } }
                    }
                    if !converted.isEmpty {
                        Section(L("picker.autoconvert")) { ForEach(converted) { item($0) } }
                    }
                } else {
                    ForEach(app.models) { item($0) }
                }
                Divider()
                Button { Task { await chooseGGUF() } } label: { Label(L("picker.choose_gguf"), systemImage: "doc.badge.plus") }
            } label: {
                HStack(spacing: 8) {
                    if let m = current {
                        Text(m.name).font(.system(size: 13, weight: .medium)).lineLimit(1).truncationMode(.middle)
                        TFFormatBadge(format: m.format)
                        Text(formatBytes(m.sizeBytes)).font(.system(size: 11.5, design: .monospaced)).foregroundStyle(Theme.text2)
                    } else {
                        Text(allowNone ? L("common.none") : L("common.select_model"))
                            .font(.system(size: 13)).foregroundStyle(Theme.text2)
                    }
                    Spacer(minLength: 6)
                    Image(systemName: "chevron.up.chevron.down").font(.system(size: 10, weight: .semibold)).foregroundStyle(Theme.text2)
                }
                .foregroundStyle(Theme.text)
                .padding(.horizontal, 10).padding(.vertical, 7)
                .frame(width: 340)
                .background(Theme.field, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).stroke(Theme.stroke))
                .contentShape(Rectangle())
            }
            .menuStyle(.borderlessButton)
            .menuIndicator(.hidden)
            .frame(width: 340)

            if let m = current, editableOnly, !m.editable, m.convertible ?? false {
                Text(m.conversionNote ?? L("picker.will_convert"))
                    .font(.system(size: 11.5)).foregroundStyle(Theme.orange)
                    .multilineTextAlignment(.trailing)
                    .frame(maxWidth: 340, alignment: .trailing)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if editableOnly && ready.isEmpty && converted.isEmpty {
                Text(L("common.no_editable")).font(.system(size: 11.5)).foregroundStyle(Theme.orange)
                    .multilineTextAlignment(.trailing).frame(maxWidth: 340, alignment: .trailing)
            }
        }
    }

    private func chooseGGUF() async {
        guard let path = FilePicker.chooseGGUF() else { return }
        do {
            let m = try await app.client.importModel(path: path)
            await app.refreshModels(force: true)
            selection = m.id
        } catch { app.report(error) }
    }
}

/// Fills `name` with `<model>-<suffix>` when the model changes and the user has not typed their own.
struct SuggestName: ViewModifier {
    @EnvironmentObject var app: AppModel
    @Binding var name: String
    let modelId: String
    let suffix: String
    @State private var last = ""

    func body(content: Content) -> some View {
        content.onChange(of: modelId) { _, new in
            guard let m = app.models.first(where: { $0.id == new }) else { return }
            if name.isEmpty || name == last {
                last = m.name + "-" + suffix
                name = last
            }
        }
    }
}

extension View {
    func suggestName(_ name: Binding<String>, from modelId: String, suffix: String) -> some View {
        modifier(SuggestName(name: name, modelId: modelId, suffix: suffix))
    }
}

/// Standard page for an operation: header, grouped form, Run button.
struct OperationPage<Content: View>: View {
    @EnvironmentObject var engine: EngineManager
    let icon: String
    let title: String
    let subtitle: String
    let runTitle: String
    let canRun: Bool
    let onRun: () -> Void
    @ViewBuilder var content: Content

    var body: some View {
        VStack(spacing: 0) {
            PageHeader(icon: icon, title: title, subtitle: subtitle)
            Form { content }
                .formStyle(.grouped)
                .scrollContentBackground(.hidden)
                .background(Theme.bg)
            Divider().overlay(Theme.stroke)
            HStack {
                if engine.state != .ready {
                    Label(L("common.engine_not_ready"), systemImage: "exclamationmark.triangle")
                        .font(.system(size: 12)).foregroundStyle(Theme.orange)
                } else if !canRun {
                    Text(L("common.fill_required")).font(.system(size: 12)).foregroundStyle(Theme.text2)
                }
                Spacer()
                Button(action: onRun) { Label(runTitle, systemImage: "play.fill") }
                    .buttonStyle(TFPrimaryButtonStyle(large: true))
                    .disabled(!canRun || engine.state != .ready)
                    .keyboardShortcut(.return, modifiers: .command)
            }
            .padding(14)
            .background(Theme.panel)
        }
        .background(Theme.bg)
    }
}
