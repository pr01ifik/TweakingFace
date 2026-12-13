import SwiftUI

struct ContentView: View {
    @EnvironmentObject var app: AppModel
    @EnvironmentObject var engine: EngineManager

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 0) {
                SidebarView().frame(width: 224)
                Rectangle().fill(Theme.stroke).frame(width: 1)
                DetailRouter()
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .background(Theme.bg)
            }
            Rectangle().fill(Theme.stroke).frame(height: 1)
            StatusBar()
        }
        .background(Theme.bg)
        .ignoresSafeArea(.container, edges: .top)
        .preferredColorScheme(.dark)
        .tint(Theme.accent)
        .alert(L("common.error"), isPresented: Binding(get: { app.lastError != nil }, set: { if !$0 { app.lastError = nil } })) {
            Button(L("common.ok")) { app.lastError = nil }
        } message: {
            Text(app.lastError ?? "")
        }
    }
}

struct DetailRouter: View {
    @EnvironmentObject var app: AppModel
    var body: some View {
        switch app.selection {
        case .search: HubSearchView()
        case .library: LibraryView()
        case .abliterate: AbliterateView()
        case .finetune: FinetuneView()
        case .merge: MergeView()
        case .quantize: QuantizeView()
        case .prune: PruneView()
        case .distill: DistillView()
        case .persona: PersonaView()
        case .chat: ChatView()
        case .jobs: JobsView()
        case .settings: SettingsView()
        }
    }
}

struct SidebarView: View {
    @EnvironmentObject var app: AppModel

    private func row(_ item: SidebarItem) -> some View {
        TFSelectableRow(selected: app.selection == item, action: { app.selection = item }) {
            Image(systemName: item.icon).font(.system(size: 18)).frame(width: 24)
            Text(item.title).font(.system(size: 15)).lineLimit(1)
            Spacer(minLength: 0)
            if item == .jobs, app.runningJobCount > 0 {
                Text("\(app.runningJobCount)")
                    .font(.system(size: 11, weight: .bold)).foregroundStyle(.white)
                    .padding(.horizontal, 7).padding(.vertical, 2)
                    .background(app.selection == item ? Color.white.opacity(0.25) : Theme.accent, in: Capsule())
            }
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 9) {
                if let icon = NSApp.applicationIconImage {
                    Image(nsImage: icon).resizable().frame(width: 28, height: 28)
                }
                Text("TweakingFace").font(.system(size: 15, weight: .bold)).foregroundStyle(Theme.text)
                Spacer()
            }
            .padding(.horizontal, 14).padding(.top, 38).padding(.bottom, 14)

            ScrollView {
                VStack(alignment: .leading, spacing: 2) {
                    row(.chat)
                    row(.search)
                    row(.library)
                    TFSectionLabel(L("sidebar.section.tools"))
                        .padding(.horizontal, 10).padding(.top, 18).padding(.bottom, 6)
                    ForEach([SidebarItem.abliterate, .finetune, .merge, .quantize, .prune, .distill, .persona], id: \.self) { row($0) }
                    Spacer().frame(height: 14)
                    row(.jobs)
                }
                .padding(.horizontal, 10)
            }

            Spacer(minLength: 0)
            Rectangle().fill(Theme.stroke).frame(height: 1)
            HStack {
                Button { app.selection = .settings } label: {
                    Image(systemName: "gearshape").font(.system(size: 18))
                        .foregroundStyle(app.selection == .settings ? Color.white : Theme.text2)
                        .frame(width: 36, height: 34)
                        .background(RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .fill(app.selection == .settings ? Theme.accent : Color.clear))
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help(L("sidebar.settings"))
                Spacer()
            }
            .padding(.horizontal, 10).padding(.vertical, 8)
        }
        .frame(maxHeight: .infinity)
        .background(Theme.panel)
    }
}

struct StatusBar: View {
    @EnvironmentObject var engine: EngineManager
    @State private var showLogs = false

    private var color: Color {
        switch engine.state {
        case .ready: return Theme.green
        case .failed: return Theme.red
        case .stopped: return Theme.text3
        default: return Theme.orange
        }
    }

    private var text: String {
        switch engine.state {
        case .stopped: return L("engine.stopped")
        case .installing: return L("engine.installing")
        case .starting: return L("engine.starting")
        case .ready: return L("engine.ready")
        case .failed(let m): return m
        }
    }

    private func subtle(_ title: String, _ icon: String, _ action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Label(title, systemImage: icon).font(.system(size: 11.5)).foregroundStyle(Theme.text2)
        }
        .buttonStyle(.plain)
    }

    var body: some View {
        HStack(spacing: 8) {
            Circle().fill(color).frame(width: 7, height: 7)
            if engine.state == .installing || engine.state == .starting {
                ProgressView().controlSize(.mini)
            }
            Text(text).font(.system(size: 11.5)).foregroundStyle(Theme.text).lineLimit(1)
            if engine.state == .ready, let h = engine.health {
                Text("v\(h.version) · \(h.device) · :" + String(engine.port))
                    .font(.system(size: 11, design: .monospaced)).foregroundStyle(Theme.text3)
            }
            Spacer()
            subtle(L("engine.logs"), "terminal") { showLogs = true }
            if engine.state == .stopped {
                subtle(L("engine.start"), "play.fill") { engine.start() }
            } else {
                subtle(L("engine.restart"), "arrow.clockwise") { engine.restart() }
            }
        }
        .padding(.horizontal, 12).padding(.vertical, 5)
        .background(Theme.panel)
        .sheet(isPresented: $showLogs) { EngineLogsSheet() }
    }
}

struct EngineLogsSheet: View {
    @EnvironmentObject var engine: EngineManager
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text(L("engine.logs.title")).font(.system(size: 15, weight: .semibold))
                Spacer()
                Button(L("engine.logs.copy")) {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(engine.logs.joined(separator: "\n"), forType: .string)
                }
                Button(L("engine.logs.clear")) { engine.clearLogs() }
                Button(L("common.close")) { dismiss() }.keyboardShortcut(.cancelAction)
            }
            .buttonStyle(TFSecondaryButtonStyle())
            .padding(12)
            LogView(lines: engine.logs)
        }
        .frame(width: 760, height: 480)
        .background(Theme.bg)
        .preferredColorScheme(.dark)
    }
}

/// Auto-scrolling monospaced log.
struct LogView: View {
    let lines: [String]
    var body: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 1) {
                    ForEach(Array(lines.enumerated()), id: \.offset) { i, l in
                        Text(l).font(.system(size: 11.5, design: .monospaced)).foregroundStyle(Theme.text.opacity(0.85)).textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading).id(i)
                    }
                }
                .padding(8)
            }
            .background(Color.black.opacity(0.25))
            .onChange(of: lines.count) { _, n in
                if n > 0 { proxy.scrollTo(n - 1, anchor: .bottom) }
            }
            .onAppear { if !lines.isEmpty { proxy.scrollTo(lines.count - 1, anchor: .bottom) } }
        }
    }
}
