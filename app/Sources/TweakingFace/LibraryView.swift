import SwiftUI

struct LibraryView: View {
    @EnvironmentObject var app: AppModel
    @State private var search = ""
    @State private var showDownload = false
    @State private var deleteTarget: Model?
    @State private var candidates: [String] = []
    @State private var candidatesFor: Model.ID?
    @State private var lookingUp = false

    private var filtered: [Model] {
        let q = search.trimmingCharacters(in: .whitespaces).lowercased()
        guard !q.isEmpty else { return app.models }
        return app.models.filter {
            $0.name.lowercased().contains(q) || $0.source.contains(q) || $0.format.contains(q)
                || ($0.architecture?.lowercased().contains(q) ?? false) || $0.path.lowercased().contains(q)
        }
    }

    private var totalSize: Int64 { app.models.reduce(0) { $0 + $1.sizeBytes } }

    var body: some View {
        VStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 14) {
                HStack(alignment: .firstTextBaseline, spacing: 12) {
                    Text(L("library.title")).font(.system(size: 26, weight: .bold))
                    Text(L("library.count", app.models.count, formatBytes(totalSize)))
                        .font(.system(size: 12.5, design: .monospaced)).foregroundStyle(Theme.text2)
                    if app.loadingModels { ProgressView().controlSize(.small) }
                    Spacer()
                }
                HStack(spacing: 10) {
                    TFSearchField(placeholder: L("library.search"), text: $search).frame(maxWidth: 360)
                    Spacer()
                    Button { Task { await app.refreshModels(force: true) } } label: { Image(systemName: "arrow.clockwise") }
                        .buttonStyle(TFSecondaryButtonStyle()).help(L("library.refresh"))
                    Button { Task { await app.importFolder() } } label: { Label(L("library.import_folder"), systemImage: "folder.badge.plus") }
                        .buttonStyle(TFSecondaryButtonStyle())
                    Button { Task { await app.importGGUF() } } label: { Label(L("library.import_gguf"), systemImage: "doc.badge.plus") }
                        .buttonStyle(TFSecondaryButtonStyle())
                    Button { app.selection = .search } label: { Label(L("library.download"), systemImage: "arrow.down.circle") }
                        .buttonStyle(TFPrimaryButtonStyle())
                }
            }
            .padding(.horizontal, 24).padding(.top, 22).padding(.bottom, 14)

            if filtered.isEmpty {
                VStack(spacing: 10) {
                    Image(systemName: "books.vertical").font(.system(size: 40)).foregroundStyle(Theme.text3)
                    Text(app.models.isEmpty ? L("library.empty") : L("library.no_match"))
                        .font(.system(size: 13.5)).foregroundStyle(Theme.text2)
                }.frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                ScrollView {
                    LazyVStack(spacing: 8) {
                        ForEach(filtered) { m in row(m) }
                    }
                    .padding(.horizontal, 24).padding(.bottom, 20)
                }
            }
        }
        .background(Theme.bg)
        .sheet(isPresented: $showDownload) { DownloadSheet() }
        .confirmationDialog(L("library.delete.title"), isPresented: Binding(get: { deleteTarget != nil }, set: { if !$0 { deleteTarget = nil } }), presenting: deleteTarget) { m in
            Button(L("library.delete"), role: .destructive) { Task { await app.deleteModel(m) } }
        } message: { m in
            Text(L("library.delete.message", m.name))
        }
    }

    private func stat(_ text: String?) -> some View {
        Text(text ?? "—").font(.system(size: 12.5, design: .monospaced)).foregroundStyle(Theme.text2).lineLimit(1)
    }

    @ViewBuilder
    private func editState(_ m: Model) -> some View {
        if m.editable {
            TFChip(text: L("library.state.editable"), icon: "checkmark.circle.fill", color: Theme.green)
                .help(m.notes ?? L("library.editable.yes"))
        } else if m.convertible ?? false {
            TFChip(text: L("library.state.convert"), icon: "arrow.triangle.2.circlepath", color: Theme.blue)
                .help(m.conversionNote ?? L("library.state.convert.help"))
        } else {
            TFChip(text: L("library.state.readonly"), icon: "lock.fill", color: Theme.orange)
                .help(m.notes ?? L("library.editable.no"))
        }
    }

    private func modifyButton(_ m: Model, _ title: String, _ icon: String, _ item: SidebarItem) -> some View {
        Button { app.open(item, with: m.id) } label: { Label(title, systemImage: icon) }
    }

    private func row(_ m: Model) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 14) {
                VStack(alignment: .leading, spacing: 3) {
                    Text(m.name).font(.system(size: 14.5, weight: .semibold)).lineLimit(1).truncationMode(.middle)
                    Text(m.architecture ?? m.path).font(.system(size: 11.5)).foregroundStyle(Theme.text2)
                        .lineLimit(1).truncationMode(.middle)
                }
                Spacer(minLength: 8)
                TFFormatBadge(format: m.format)
                stat(m.parameters).frame(width: 56, alignment: .trailing)
                stat(m.quantization).frame(width: 64, alignment: .trailing)
                Text(formatBytes(m.sizeBytes)).font(.system(size: 12.5, weight: .semibold, design: .monospaced))
                    .frame(width: 74, alignment: .trailing)
                TFChip(text: m.source, color: sourceColor(m.source))
                editState(m)
                Menu {
                    modifyButton(m, L("sidebar.abliterate"), SidebarItem.abliterate.icon, .abliterate)
                    modifyButton(m, L("sidebar.finetune"), SidebarItem.finetune.icon, .finetune)
                    modifyButton(m, L("sidebar.merge"), SidebarItem.merge.icon, .merge)
                    modifyButton(m, L("sidebar.quantize"), SidebarItem.quantize.icon, .quantize)
                    modifyButton(m, L("sidebar.prune"), SidebarItem.prune.icon, .prune)
                    modifyButton(m, L("sidebar.distill"), SidebarItem.distill.icon, .distill)
                    modifyButton(m, L("sidebar.persona"), SidebarItem.persona.icon, .persona)
                    Divider()
                    modifyButton(m, L("sidebar.chat"), SidebarItem.chat.icon, .chat)
                } label: {
                    HStack(spacing: 6) {
                        Text(L("library.modify")).font(.system(size: 13, weight: .semibold))
                        Image(systemName: "chevron.down").font(.system(size: 10, weight: .bold))
                    }
                    .foregroundStyle(.white)
                    .padding(.horizontal, 14).padding(.vertical, 7)
                    .background(Theme.accent, in: RoundedRectangle(cornerRadius: Theme.radius, style: .continuous))
                }
                .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize()
                Menu {
                    Button { Finder.reveal(m.path) } label: { Label(L("library.reveal"), systemImage: "folder") }
                    if m.format == "gguf" {
                        Button { Task { await findSource(m) } } label: { Label(L("library.find_source"), systemImage: "magnifyingglass") }
                    }
                    if m.isTweakingFaceOutput {
                        Divider()
                        Button(role: .destructive) { deleteTarget = m } label: { Label(L("library.delete"), systemImage: "trash") }
                    }
                } label: {
                    Image(systemName: "ellipsis").font(.system(size: 14, weight: .bold)).foregroundStyle(Theme.text2)
                        .frame(width: 28, height: 28).contentShape(Rectangle())
                }
                .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize()
            }
            if m.format == "gguf" && (lookingUp || candidatesFor == m.id) { sourcePanel(m) }
        }
        .padding(.horizontal, 16).padding(.vertical, 12)
        .background(Theme.card, in: RoundedRectangle(cornerRadius: Theme.radiusLarge, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: Theme.radiusLarge, style: .continuous).stroke(Theme.stroke))
        .contentShape(Rectangle())
        .onTapGesture(count: 2) { app.chatModelA = m.id; app.selection = .chat }
        .contextMenu {
            Button(L("library.reveal")) { Finder.reveal(m.path) }
            Button(L("library.chat_with")) { app.chatModelA = m.id; app.selection = .chat }
            if m.isTweakingFaceOutput {
                Divider()
                Button(L("library.delete"), role: .destructive) { deleteTarget = m }
            }
        }
    }

    @ViewBuilder
    private func sourcePanel(_ m: Model) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            if !m.editable {
                Text(m.conversionNote ?? L("library.gguf_hint")).font(.system(size: 12.5)).foregroundStyle(Theme.text2)
            }
            if lookingUp { ProgressView().controlSize(.small) }
            if candidatesFor == m.id {
                if candidates.isEmpty {
                    Text(L("library.no_source")).font(.system(size: 12)).foregroundStyle(Theme.text2)
                }
                ForEach(candidates, id: \.self) { repo in
                    HStack {
                        Text(repo).font(.system(size: 12.5, design: .monospaced))
                        Spacer()
                        Button(L("library.download")) {
                            Task { await app.startJob(kind: "download", params: ["repo_id": .string(repo), "revision": .null, "allow_patterns": .null]) }
                        }.buttonStyle(TFSecondaryButtonStyle())
                    }
                }
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Theme.amber.opacity(0.1), in: RoundedRectangle(cornerRadius: Theme.radius, style: .continuous))
    }

    private func findSource(_ m: Model) async {
        lookingUp = true
        candidatesFor = m.id
        candidates = []
        defer { lookingUp = false }
        do {
            candidates = try await app.client.source(modelId: m.id)
            candidatesFor = m.id
        } catch { app.report(error) }
    }
}

struct DownloadSheet: View {
    @EnvironmentObject var app: AppModel
    @Environment(\.dismiss) private var dismiss
    @State private var repo = ""
    @State private var revision = ""
    @State private var patterns = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text(L("download.title")).font(.system(size: 18, weight: .bold))
            Text(L("download.subtitle")).font(.system(size: 13)).foregroundStyle(Theme.text2)
            Form {
                ParamRow(L("download.repo"), L("download.repo.help")) { TextFieldRow(text: $repo, placeholder: "org/name") }
                ParamRow(L("download.revision"), L("download.revision.help")) { TextFieldRow(text: $revision, placeholder: L("common.optional")) }
                ParamRow(L("download.patterns"), L("download.patterns.help")) { TextFieldRow(text: $patterns, placeholder: "*.safetensors, *.json") }
            }.formStyle(.grouped).scrollContentBackground(.hidden)
            HStack {
                Spacer()
                Button(L("common.cancel")) { dismiss() }.buttonStyle(TFSecondaryButtonStyle()).keyboardShortcut(.cancelAction)
                Button(L("download.start")) {
                    let pats = patterns.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
                    let body: [String: JSONValue] = [
                        "repo_id": .string(repo.trimmingCharacters(in: .whitespaces)),
                        "revision": .opt(revision),
                        "allow_patterns": pats.isEmpty ? .null : .array(pats.map { .string($0) }),
                    ]
                    Task { if await app.startJob(kind: "download", params: body) { dismiss() } }
                }
                .buttonStyle(TFPrimaryButtonStyle())
                .keyboardShortcut(.defaultAction)
                .disabled(repo.trimmingCharacters(in: .whitespaces).isEmpty)
            }
        }
        .padding(20)
        .frame(width: 560)
        .background(Theme.bg)
        .preferredColorScheme(.dark)
    }
}
