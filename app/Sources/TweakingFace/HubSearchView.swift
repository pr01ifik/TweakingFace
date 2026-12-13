import SwiftUI
import AppKit

private let capVision = Theme.amber
private let capTool = Theme.blue
private let capReason = Theme.green

private let verifiedOrgs: Set<String> = [
    "google", "meta-llama", "microsoft", "mistralai", "qwen", "deepseek-ai", "nvidia", "openai",
    "lmstudio-community", "mlx-community", "unsloth", "bartowski", "ibm-granite", "huggingfacetb", "allenai", "cohereforai", "tiiuae"
]

struct HubSearchView: View {
    @EnvironmentObject var app: AppModel
    @EnvironmentObject var engine: EngineManager

    var body: some View {
        HubSearchContent(hub: app.hub)
            .task(id: engine.state == .ready) {
                guard engine.state == .ready else { return }
                if !app.hub.hasSearched { app.hub.scheduleSearch(delayMs: 0) }
            }
    }
}

private struct HubSearchContent: View {
    @ObservedObject var hub: HubStore

    var body: some View {
        HStack(spacing: 0) {
            HubFilterColumn(hub: hub).frame(width: 200)
            Rectangle().fill(Theme.stroke).frame(width: 1)
            HubResultsColumn(hub: hub).frame(width: 360)
            Rectangle().fill(Theme.stroke).frame(width: 1)
            HubDetailPane(hub: hub).frame(minWidth: 340, maxWidth: .infinity)
        }
        .background(Theme.bg)
        .onChange(of: hub.query) { _, _ in hub.scheduleSearch() }
        .onChange(of: hub.formats) { _, _ in hub.scheduleSearch(delayMs: 80) }
        .onChange(of: hub.fitsOnly) { _, _ in hub.scheduleSearch(delayMs: 80) }
        .onChange(of: hub.sort) { _, _ in hub.scheduleSearch(delayMs: 80) }
    }
}

// MARK: - Filters

private struct HubFilterColumn: View {
    @ObservedObject var hub: HubStore

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 24) {
                VStack(alignment: .leading, spacing: 6) {
                    TFSectionLabel(L("hub.filter.format"))
                    ForEach([("gguf", "GGUF"), ("mlx", "MLX"), ("safetensors", "Safetensors")], id: \.0) { key, title in
                        TFCheckbox(title: title, isOn: Binding(
                            get: { hub.formats.contains(key) },
                            set: { on in if on { hub.formats.insert(key) } else { hub.formats.remove(key) } }
                        ))
                    }
                }
                VStack(alignment: .leading, spacing: 6) {
                    TFSectionLabel(L("hub.filter.hardware"))
                    TFCheckbox(title: L("hub.filter.fits"), isOn: $hub.fitsOnly)
                    if let b = hub.fitBudget {
                        Text(L("hub.filter.fits_caption", formatBytes(b)))
                            .font(.system(size: 11.5)).foregroundStyle(Theme.text2)
                    }
                }
                VStack(alignment: .leading, spacing: 4) {
                    TFSectionLabel(L("hub.filter.sort")).padding(.bottom, 2)
                    ForEach(HubSort.allCases) { s in
                        TFSelectableRow(selected: hub.sort == s, action: { hub.sort = s }) {
                            Text(s.title).font(.system(size: 13.5)).lineLimit(1)
                            Spacer(minLength: 0)
                            if hub.sort == s { Image(systemName: "checkmark").font(.system(size: 11, weight: .bold)) }
                        }
                    }
                }
            }
            .padding(16)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .background(Theme.panel)
    }
}

// MARK: - Results

private struct HubResultsColumn: View {
    @ObservedObject var hub: HubStore

    var body: some View {
        VStack(spacing: 0) {
            TFSearchField(placeholder: L("hub.search.placeholder"), text: $hub.query)
                .padding(.horizontal, 14).padding(.top, 14).padding(.bottom, 10)

            HStack {
                Text(hub.query.trimmingCharacters(in: .whitespaces).isEmpty ? L("hub.header.trending") : L("hub.header.results"))
                    .font(.system(size: 16, weight: .bold))
                if hub.loading { ProgressView().controlSize(.small) }
                Spacer()
                Button { hub.scheduleSearch(delayMs: 0) } label: { Image(systemName: "arrow.clockwise").font(.system(size: 13, weight: .medium)) }
                    .buttonStyle(TFIconButtonStyle()).help(L("hub.refresh"))
            }
            .padding(.horizontal, 16).padding(.bottom, 8)

            if let err = hub.error, hub.results.isEmpty {
                HubMessage(icon: "exclamationmark.triangle", text: err, tint: Theme.orange, action: (L("hub.retry"), { hub.scheduleSearch(delayMs: 0) }))
            } else if hub.results.isEmpty && (hub.loading || !hub.hasSearched) {
                VStack(spacing: 0) { ForEach(0..<8, id: \.self) { _ in HubSkeletonRow() }; Spacer() }
            } else if hub.results.isEmpty {
                HubMessage(icon: "magnifyingglass", text: L("hub.empty"), tint: Theme.text2, action: nil)
            } else {
                ScrollView {
                    LazyVStack(spacing: 6) {
                        ForEach(hub.results) { m in
                            HubResultRow(hub: hub, model: m, selected: hub.selectedRepo == m.repoId)
                                .onTapGesture { hub.select(m.repoId) }
                        }
                    }
                    .padding(.horizontal, 10).padding(.bottom, 10)
                    .opacity(hub.loading ? 0.55 : 1)
                }
            }
        }
        .background(Theme.bg)
    }
}

private struct HubMessage: View {
    let icon: String
    let text: String
    let tint: Color
    let action: (String, () -> Void)?
    var body: some View {
        VStack(spacing: 10) {
            Image(systemName: icon).font(.system(size: 30)).foregroundStyle(tint)
            Text(text).font(.system(size: 13.5)).foregroundStyle(Theme.text2).multilineTextAlignment(.center)
            if let action { Button(action.0, action: action.1).buttonStyle(TFPrimaryButtonStyle()) }
        }
        .padding(24)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

private struct HubSkeletonRow: View {
    var body: some View {
        HStack(spacing: 10) {
            RoundedRectangle(cornerRadius: 10).fill(Theme.card).frame(width: 44, height: 44)
            VStack(alignment: .leading, spacing: 6) {
                RoundedRectangle(cornerRadius: 4).fill(Theme.card).frame(width: 150, height: 11)
                RoundedRectangle(cornerRadius: 4).fill(Theme.card.opacity(0.6)).frame(width: 220, height: 9)
            }
            Spacer()
        }
        .padding(.horizontal, 16).padding(.vertical, 10)
    }
}

struct HubAvatar: View {
    @ObservedObject var hub: HubStore
    let author: String
    var size: CGFloat = 44

    private var initials: String {
        let letters = author.filter { $0.isLetter || $0.isNumber }
        return String(letters.prefix(2)).uppercased()
    }
    private var tint: Color {
        let h = author.unicodeScalars.reduce(0) { ($0 &* 31 &+ Int($1.value)) % 360 }
        return Color(hue: Double(h) / 360, saturation: 0.55, brightness: 0.75)
    }

    var body: some View {
        ZStack {
            Rectangle().fill(tint.gradient)
            Text(initials).font(.system(size: size * 0.38, weight: .bold)).foregroundStyle(.white)
            if let url = hub.avatarURL(for: author) {
                AsyncImage(url: url) { phase in
                    if let img = phase.image { img.resizable().scaledToFill() }
                    else { Color.clear }
                }
                .background(Theme.card)
            }
        }
        .frame(width: size, height: size)
        .clipShape(RoundedRectangle(cornerRadius: size * 0.24, style: .continuous))
        .onAppear { hub.loadAvatar(for: author) }
    }
}

private struct CapCircle: View {
    let icon: String
    let color: Color
    let help: String
    var body: some View {
        Image(systemName: icon)
            .font(.system(size: 11, weight: .semibold))
            .foregroundStyle(color)
            .frame(width: 24, height: 24)
            .background(color.opacity(0.18), in: Circle())
            .help(help)
    }
}

private struct HubCapIcons: View {
    let caps: HubCapabilities
    var body: some View {
        HStack(spacing: 5) {
            if caps.vision { CapCircle(icon: "eye", color: capVision, help: L("hub.cap.vision")) }
            if caps.toolUse { CapCircle(icon: "hammer", color: capTool, help: L("hub.cap.tool")) }
            if caps.reasoning { CapCircle(icon: "brain", color: capReason, help: L("hub.cap.reasoning")) }
        }
    }
}

private struct HubResultRow: View {
    @ObservedObject var hub: HubStore
    let model: HubModel
    let selected: Bool

    private var secondary: String {
        if let s = model.summary, !s.isEmpty { return s }
        var parts = [model.author]
        if let p = model.parameters { parts.append(p) }
        if let d = model.downloads { parts.append(HubFormat.compact(d)) }
        return parts.joined(separator: " · ")
    }

    var body: some View {
        HStack(spacing: 11) {
            HubAvatar(hub: hub, author: model.author, size: 44)
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 5) {
                    Text(model.name).font(.system(size: 14, weight: .bold)).lineLimit(1)
                    if verifiedOrgs.contains(model.author.lowercased()) {
                        Image(systemName: "checkmark.seal.fill").font(.system(size: 11))
                            .foregroundStyle(selected ? Color.white : Theme.accent)
                    }
                    if model.gated { Image(systemName: "lock.fill").font(.system(size: 10)).foregroundStyle(Theme.orange) }
                }
                Text(secondary).font(.system(size: 12))
                    .foregroundStyle(selected ? Color.white.opacity(0.8) : Theme.text2).lineLimit(1)
            }
            Spacer(minLength: 4)
            VStack(alignment: .trailing, spacing: 5) {
                HubCapIcons(caps: model.capabilities)
                if let rel = HubFormat.relative(model.lastModified) {
                    Text(rel).font(.system(size: 10.5))
                        .foregroundStyle(selected ? Color.white.opacity(0.75) : Theme.text3).lineLimit(1)
                }
            }
        }
        .foregroundStyle(selected ? Color.white : Theme.text)
        .padding(.horizontal, 11).padding(.vertical, 9)
        .background(selected ? Theme.accent : Theme.card, in: RoundedRectangle(cornerRadius: Theme.radius, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: Theme.radius, style: .continuous).stroke(selected ? Color.clear : Theme.stroke))
        .contentShape(Rectangle())
    }
}

// MARK: - Detail

private struct HubDetailPane: View {
    @ObservedObject var hub: HubStore

    var body: some View {
        Group {
            if hub.selectedRepo == nil {
                HubMessage(icon: "sparkle.magnifyingglass", text: L("hub.select_prompt"), tint: Theme.accent, action: nil)
            } else if let d = hub.detail, d.model.repoId == hub.selectedRepo {
                HubDetailContent(hub: hub, detail: d)
            } else if let e = hub.detailError {
                HubMessage(icon: "exclamationmark.triangle", text: e, tint: Theme.orange, action: (L("hub.retry"), { hub.retryDetail() }))
            } else {
                VStack(spacing: 10) {
                    ProgressView()
                    Text(hub.selectedRepo ?? "").font(.system(size: 13)).foregroundStyle(Theme.text2)
                }.frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .background(Theme.bg)
    }
}

private struct HubDetailContent: View {
    @ObservedObject var hub: HubStore
    let detail: HubModelDetail
    @State private var variantId: String?
    @State private var copied = false
    @State private var showVariants = false

    private var m: HubModel { detail.model }
    private var variant: HubVariant? {
        detail.variants.first { $0.id == variantId } ?? detail.recommendedVariant
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                header
                if let s = m.summary, !s.isEmpty {
                    TFCard {
                        Text(s).font(.system(size: 13.5)).foregroundStyle(Theme.accent)
                            .fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
                    }
                }
                metadata
                if m.capabilities.any { capabilities }
                downloadCard
                if !detail.related.isEmpty { related }
                if let r = detail.readme, !r.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { readme(r) }
            }
            .padding(24)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .id(m.repoId)
        .onChange(of: m.repoId, initial: true) { _, _ in variantId = detail.recommendedVariant?.id }
    }

    // Header
    private var header: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .center, spacing: 10) {
                HubAvatar(hub: hub, author: m.author, size: 40)
                Text(m.repoId)
                    .font(.system(size: 22, weight: .semibold, design: .monospaced))
                    .lineLimit(2).minimumScaleFactor(0.6)
                    .textSelection(.enabled)
                Button {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(m.repoId, forType: .string)
                    copied = true
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { copied = false }
                } label: { Image(systemName: copied ? "checkmark" : "doc.on.doc").font(.system(size: 14)) }
                .buttonStyle(TFIconButtonStyle()).help(L("hub.copy"))
                Spacer(minLength: 0)
            }
            HStack(alignment: .top, spacing: 8) {
              TFFlow {
                chip("arrow.down.circle", HubFormat.compact(m.downloads), Theme.blue)
                chip("heart", HubFormat.compact(m.likes), Theme.amber)
                if let rel = HubFormat.relative(m.lastModified) { chip("clock", L("hub.updated", rel), Theme.text2) }
                if m.gated { chip("lock.fill", L("hub.gated"), Theme.orange) }
                if let l = detail.license, !l.isEmpty { chip("doc.text", l, Theme.text2) }
              }
                Spacer(minLength: 8)
                Button {
                    if let u = URL(string: "https://huggingface.co/\(m.repoId)") { NSWorkspace.shared.open(u) }
                } label: { Label(L("hub.open_hf"), systemImage: "arrow.up.right.square").lineLimit(1) }
                .buttonStyle(TFSecondaryButtonStyle())
                .fixedSize()
            }
        }
    }

    private func chip(_ icon: String, _ text: String, _ color: Color) -> some View {
        TFChip(text: text, icon: icon, color: color).lineLimit(1).fixedSize()
    }

    private var metadata: some View {
        TFFlow(spacing: 22, lineSpacing: 10) {
            TFMetaItem(key: L("hub.meta.params"), value: m.parameters ?? "—")
            TFMetaItem(key: L("hub.meta.arch"), value: detail.architecture ?? "—")
            TFMetaItem(key: L("hub.meta.context"), value: detail.contextLength.map { $0.formatted(.number.grouping(.never)) } ?? "—")
            HStack(spacing: 7) {
                Text(L("hub.meta.format")).font(.system(size: 11, weight: .semibold)).tracking(0.6).foregroundStyle(Theme.text2)
                ForEach(m.formats, id: \.self) { TFFormatBadge(format: $0) }
            }
        }
        .lineLimit(1)
    }

    private var capabilities: some View {
        VStack(alignment: .leading, spacing: 8) {
            TFSectionLabel(L("hub.meta.capabilities"))
            TFFlow {
                if m.capabilities.vision { chip("eye", L("hub.cap.vision"), capVision) }
                if m.capabilities.toolUse { chip("hammer", L("hub.cap.tool"), capTool) }
                if m.capabilities.reasoning { chip("brain", L("hub.cap.reasoning"), capReason) }
            }
        }
    }

    // Download
    private var downloadCard: some View {
        TFCard {
            Text(L("hub.download_options")).font(.system(size: 15, weight: .bold))
            if detail.variants.isEmpty {
                Text(L("hub.no_variants")).font(.system(size: 13)).foregroundStyle(Theme.text2)
            } else if let v = variant {
                variantMenu(v)
                HStack(alignment: .center, spacing: 8) {
                  TFFlow {
                    if v.fits {
                        TFChip(text: L("hub.fits"), icon: "checkmark.circle", color: Theme.accent)
                    } else {
                        TFChip(text: L("hub.may_not_fit"), icon: "exclamationmark.triangle.fill", color: Theme.orange)
                    }
                    if v.editable {
                        TFChip(text: L("hub.editable"), icon: "pencil", color: Theme.green)
                    } else {
                        TFChip(text: L("hub.auto_converted"), icon: "arrow.triangle.2.circlepath", color: Theme.blue)
                    }
                    if v.recommended { TFChip(text: L("hub.recommended"), color: Theme.green) }
                  }
                    Spacer(minLength: 8)
                    downloadButton(v).fixedSize()
                }
                .lineLimit(1)
                downloadStatus(v)
            }
        }
    }

    private func variantLabel(_ v: HubVariant) -> String {
        var parts = [v.label]
        if let q = v.quantization, !q.isEmpty, q != v.label { parts.append(q) }
        parts.append(formatBytes(v.sizeBytes))
        return parts.joined(separator: " · ")
    }

    private func variantMenu(_ v: HubVariant) -> some View {
        Button { showVariants.toggle() } label: {
            HStack(spacing: 10) {
                TFFormatBadge(format: v.format)
                Text(v.label).font(.system(size: 13.5, weight: .semibold)).lineLimit(1)
                if let q = v.quantization, !q.isEmpty, q != v.label {
                    Text(q).font(.system(size: 12, design: .monospaced)).foregroundStyle(Theme.text2)
                }
                Spacer()
                Text(formatBytes(v.sizeBytes)).font(.system(size: 12.5, weight: .medium, design: .monospaced)).foregroundStyle(Theme.text2)
                Image(systemName: "chevron.up.chevron.down").font(.system(size: 10, weight: .semibold)).foregroundStyle(Theme.text2)
            }
            .foregroundStyle(Theme.text)
            .padding(.horizontal, 12).padding(.vertical, 10)
            .background(Theme.field, in: RoundedRectangle(cornerRadius: Theme.radius, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: Theme.radius, style: .continuous).stroke(Theme.stroke))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .popover(isPresented: $showVariants, arrowEdge: .bottom) {
            ScrollView {
                VStack(spacing: 2) {
                    ForEach(detail.variants) { o in
                        TFSelectableRow(selected: o.id == v.id, action: { variantId = o.id; showVariants = false }) {
                            TFFormatBadge(format: o.format)
                            Text(o.label).font(.system(size: 13, weight: .semibold)).lineLimit(1)
                            if let q = o.quantization, !q.isEmpty, q != o.label {
                                Text(q).font(.system(size: 11.5, design: .monospaced)).opacity(0.7)
                            }
                            if o.recommended { Image(systemName: "star.fill").font(.system(size: 10)).foregroundStyle(Theme.amber) }
                            Spacer(minLength: 16)
                            Image(systemName: o.fits ? "checkmark.circle" : "exclamationmark.triangle.fill")
                                .font(.system(size: 11)).foregroundStyle(o.fits ? Theme.green : Theme.orange)
                            Text(formatBytes(o.sizeBytes)).font(.system(size: 12, design: .monospaced)).opacity(0.8)
                        }
                    }
                }
                .padding(6)
            }
            .frame(width: 420, height: min(CGFloat(detail.variants.count) * 38 + 14, 360))
            .background(Theme.panel)
        }
    }

    @ViewBuilder
    private func downloadButton(_ v: HubVariant) -> some View {
        let dl = hub.downloads[m.repoId]
        if dl?.isActive == true {
            Button(L("common.cancel")) { Task { await hub.cancelDownload(repo: m.repoId) } }
                .buttonStyle(TFSecondaryButtonStyle())
        } else if dl?.status == "done" {
            Button { hub.app?.selection = .library } label: { Label(L("hub.show_library"), systemImage: "books.vertical") }
                .buttonStyle(TFPrimaryButtonStyle(large: true))
        } else {
            Button {
                Task { await hub.startDownload(repo: m.repoId, variant: v) }
            } label: {
                HStack(spacing: 10) {
                    Text(L("hub.download")).lineLimit(1)
                    Text(formatBytes(v.sizeBytes)).font(.system(size: 15, weight: .semibold, design: .monospaced))
                }
            }
            .buttonStyle(TFPrimaryButtonStyle(large: true))
            .disabled(v.files.isEmpty)
        }
    }

    @ViewBuilder
    private func downloadStatus(_ v: HubVariant) -> some View {
        let dl = hub.downloads[m.repoId]
        if let dl, dl.isActive {
            VStack(alignment: .leading, spacing: 6) {
                TFProgressBar(value: dl.progress)
                HStack {
                    if let s = dl.stage, !s.isEmpty { Text(s).font(.system(size: 11.5, design: .monospaced)).foregroundStyle(Theme.text2).lineLimit(1) }
                    Spacer()
                    Text("\(Int(dl.progress * 100))%").font(.system(size: 12, weight: .semibold, design: .monospaced))
                }
            }
        } else if let dl, dl.status == "done" {
            HStack(spacing: 10) {
                Label(L("hub.downloaded"), systemImage: "checkmark.circle.fill").font(.system(size: 13, weight: .semibold)).foregroundStyle(Theme.green)
                if let p = dl.outputPath {
                    Button { Finder.reveal(p) } label: { Label(L("library.reveal"), systemImage: "folder") }
                        .buttonStyle(TFSecondaryButtonStyle())
                }
                Spacer()
                Button(L("hub.download_again")) { hub.dismissDownload(repo: m.repoId) }
                    .buttonStyle(.plain).font(.system(size: 12)).foregroundStyle(Theme.text2)
            }
        } else if let dl, dl.status == "failed" || dl.status == "cancelled" {
            Label(dl.error ?? L("hub.download_failed"), systemImage: "exclamationmark.triangle.fill")
                .font(.system(size: 12)).foregroundStyle(Theme.orange)
        }
    }

    // Related
    private var related: some View {
        VStack(alignment: .leading, spacing: 8) {
            TFSectionLabel(L("hub.related"))
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(detail.related) { r in
                        Button { hub.select(r.repoId) } label: {
                            VStack(alignment: .leading, spacing: 5) {
                                Text(r.repoId).font(.system(size: 13, weight: .semibold)).lineLimit(1)
                                HStack(spacing: 5) {
                                    ForEach(r.formats, id: \.self) { TFFormatBadge(format: $0) }
                                    if let d = r.downloads {
                                        Label(HubFormat.compact(d), systemImage: "arrow.down.circle").font(.system(size: 11)).foregroundStyle(Theme.text2)
                                    }
                                }
                            }
                            .foregroundStyle(Theme.text)
                            .padding(.horizontal, 12).padding(.vertical, 9)
                            .background(Theme.card, in: RoundedRectangle(cornerRadius: Theme.radius, style: .continuous))
                            .overlay(RoundedRectangle(cornerRadius: Theme.radius, style: .continuous).stroke(Theme.stroke))
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
        }
    }

    private func readme(_ text: String) -> some View {
        TFCard {
            TFSectionLabel(L("hub.readme"))
            MarkdownView(source: text)
        }
    }
}
