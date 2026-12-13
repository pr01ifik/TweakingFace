import SwiftUI

@MainActor
final class ChatSession: ObservableObject {
    struct Msg: Identifiable { let id = UUID(); var role: String; var content: String }
    @Published var messages: [Msg] = []
    @Published var streaming = false
    @Published var tps: Double?
    @Published var error: String?

    func clear() { messages.removeAll(); tps = nil; error = nil }

    func send(_ text: String, modelId: String, client: EngineClient, system: String?, maxTokens: Int, temperature: Double) async {
        error = nil; tps = nil
        let history = messages.map { ChatMessage(role: $0.role, content: $0.content) } + [ChatMessage(role: "user", content: text)]
        messages.append(Msg(role: "user", content: text))
        messages.append(Msg(role: "assistant", content: ""))
        streaming = true
        defer { streaming = false }
        do {
            for try await ev in client.chat(modelId: modelId, messages: history, system: system, maxTokens: maxTokens, temperature: temperature) {
                switch ev {
                case .delta(let d): messages[messages.count - 1].content += d
                case .done(let t): tps = t
                }
            }
        } catch is CancellationError {
        } catch {
            self.error = error.localizedDescription
        }
        if let last = messages.last, last.role == "assistant", last.content.isEmpty, self.error != nil {
            messages.removeLast()
        }
    }
}

// MARK: - Chat UI

fileprivate struct ModelPill: View {
    @EnvironmentObject var app: AppModel
    @Binding var selection: String
    var body: some View {
        let m = app.models.first { $0.id == selection }
        Menu {
            ForEach(app.models) { mm in
                Button { selection = mm.id } label: { Text(mm.name + " · " + mm.format) }
            }
        } label: {
            HStack(spacing: 8) {
                Image(systemName: "cube").font(.system(size: 12)).foregroundStyle(Theme.text2)
                Text(m?.name ?? L("chat.select_model"))
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(m == nil ? Theme.text2 : Theme.text)
                    .lineLimit(1).truncationMode(.middle)
                if let m { TFFormatBadge(format: m.format) }
                Image(systemName: "chevron.up.chevron.down").font(.system(size: 9, weight: .semibold)).foregroundStyle(Theme.text3)
            }
            .padding(.horizontal, 12).padding(.vertical, 7)
            .background(Theme.field, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).stroke(Theme.stroke))
            .contentShape(Rectangle())
        }
        .menuStyle(.button).buttonStyle(.plain).menuIndicator(.hidden)
        .frame(maxWidth: 320)
    }
}

/// Assistant text with fenced code blocks rendered monospaced, and an optional streaming caret.
fileprivate struct RichText: View {
    let content: String
    let caret: Bool

    private var parts: [(code: Bool, text: String)] {
        let seg = content.components(separatedBy: "```")
        return seg.enumerated().map { (i, t) in
            if i % 2 == 1 {
                var body = t
                if let nl = body.firstIndex(of: "\n"), !body[..<nl].contains(" ") { body = String(body[body.index(after: nl)...]) }
                return (true, body.trimmingCharacters(in: .newlines))
            }
            return (false, t)
        }.filter { !$0.text.isEmpty || $0.code }
    }

    var body: some View {
        let ps = parts
        VStack(alignment: .leading, spacing: 8) {
            ForEach(Array(ps.enumerated()), id: \.offset) { i, p in
                let last = i == ps.count - 1
                if p.code {
                    ScrollView(.horizontal, showsIndicators: false) {
                        (Text(p.text.isEmpty ? " " : p.text) + (last && caret ? Text("▍").foregroundColor(Theme.accent) : Text("")))
                            .font(.system(size: 12.5, design: .monospaced)).foregroundStyle(Theme.text)
                            .padding(12)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(Color.black.opacity(0.32), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).stroke(Theme.stroke))
                } else {
                    (Text(p.text.trimmingCharacters(in: .newlines)) + (last && caret ? Text("▍").foregroundColor(Theme.accent) : Text("")))
                        .font(.system(size: 14.5)).foregroundStyle(Theme.text)
                        .lineSpacing(3)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            if ps.isEmpty && caret {
                Text("▍").foregroundStyle(Theme.accent).font(.system(size: 14.5))
            }
        }
        .textSelection(.enabled)
    }
}

struct ChatView: View {
    @EnvironmentObject var app: AppModel
    @EnvironmentObject var engine: EngineManager
    @StateObject private var sessionA = ChatSession()
    @StateObject private var sessionB = ChatSession()
    @State private var compare = false
    @State private var system = ""
    @State private var maxTokens = 512
    @State private var temperature = 0.7
    @State private var input = ""
    @State private var runTask: Task<Void, Never>?
    @State private var showSettings = false
    @State private var showSystem = false

    private var busy: Bool { sessionA.streaming || sessionB.streaming || runTask != nil }
    private var canSend: Bool {
        !input.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && !app.chatModelA.isEmpty
            && (!compare || !app.chatModelB.isEmpty) && engine.state == .ready && !busy
    }

    var body: some View {
        VStack(spacing: 0) {
            topBar
            Rectangle().fill(Theme.stroke).frame(height: 1)
            if showSystem {
                TFCard(padding: 12) {
                    TFSectionLabel(L("chat.system"))
                    TextField(L("chat.system"), text: $system, axis: .vertical)
                        .lineLimit(2...6).tfInput()
                }
                .padding(.horizontal, 20).padding(.top, 12)
            }
            HStack(spacing: 0) {
                pane(session: sessionA, model: $app.chatModelA)
                if compare {
                    Rectangle().fill(Theme.stroke).frame(width: 1)
                    pane(session: sessionB, model: $app.chatModelB)
                }
            }
            composer
        }
        .background(Theme.bg)
        .onAppear { if let m = app.takePendingModel(for: .chat) { app.chatModelA = m } }
    }

    private var topBar: some View {
        HStack(spacing: 10) {
            HStack(spacing: 8) {
                Toggle(isOn: $compare) { Text(L("chat.compare")).font(.system(size: 12.5)).lineLimit(1) }
                    .toggleStyle(.switch).tint(Theme.accent).controlSize(.small)
                    .help(L("chat.compare.help"))
            }
            .frame(minWidth: 130, alignment: .leading)
            Spacer(minLength: 8)
            ModelPill(selection: $app.chatModelA)
            if compare {
                Text(L("chat.vs")).font(.system(size: 12, weight: .semibold)).foregroundStyle(Theme.text3)
                ModelPill(selection: $app.chatModelB)
            }
            Spacer(minLength: 8)
            HStack(spacing: 6) {
                if engine.state != .ready {
                    TFChip(text: L("common.engine_not_ready"), icon: "exclamationmark.triangle", color: Theme.orange).lineLimit(1)
                }
                iconButton("text.alignleft", help: L("chat.system"), active: showSystem || !system.isEmpty) { showSystem.toggle() }
                iconButton("slider.horizontal.3", help: L("chat.settings"), active: showSettings) { showSettings.toggle() }
                    .popover(isPresented: $showSettings, arrowEdge: .bottom) { settingsPopover }
                iconButton("trash", help: L("chat.clear"), active: false) { sessionA.clear(); sessionB.clear() }
            }
            .frame(minWidth: 130, alignment: .trailing)
        }
        .padding(.horizontal, 20).padding(.vertical, 10)
    }

    private func iconButton(_ icon: String, help: String, active: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: icon).font(.system(size: 13, weight: .medium))
                .foregroundStyle(active ? Theme.accent : Theme.text2)
                .frame(width: 30, height: 28)
                .background(active ? Theme.accentSoft : Color.clear, in: RoundedRectangle(cornerRadius: 7, style: .continuous))
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain).help(help)
    }

    private var composer: some View {
        HStack(alignment: .bottom, spacing: 10) {
            TextField(L("chat.placeholder"), text: $input, axis: .vertical)
                .lineLimit(1...8).textFieldStyle(.plain)
                .font(.system(size: 14.5))
                .padding(.leading, 6).padding(.vertical, 8)
                .onSubmit { if canSend { send() } }
            if busy {
                Button { stop() } label: {
                    Image(systemName: "stop.fill").font(.system(size: 12, weight: .bold)).foregroundStyle(.white)
                        .frame(width: 32, height: 32).background(Theme.red, in: Circle())
                }
                .buttonStyle(.plain).help(L("chat.stop"))
            } else {
                Button { send() } label: {
                    Image(systemName: "arrow.up").font(.system(size: 14, weight: .bold)).foregroundStyle(.white)
                        .frame(width: 32, height: 32)
                        .background(canSend ? Theme.accent : Color.white.opacity(0.14), in: Circle())
                }
                .buttonStyle(.plain).disabled(!canSend).help(L("chat.send"))
            }
        }
        .padding(.horizontal, 12).padding(.vertical, 6)
        .background(Theme.card, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 18, style: .continuous).stroke(Theme.strokeStrong))
        .frame(maxWidth: 820)
        .padding(.horizontal, 20).padding(.vertical, 14)
        .frame(maxWidth: .infinity)
    }

    private var settingsPopover: some View {
        VStack(alignment: .leading, spacing: 14) {
            TFSectionLabel(L("chat.settings"))
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text(L("chat.temperature")).font(.system(size: 12.5)).foregroundStyle(Theme.text)
                    Spacer()
                    Text(String(format: "%.2f", temperature)).font(.system(size: 12, design: .monospaced)).foregroundStyle(Theme.text2)
                }
                Slider(value: $temperature, in: 0...2).tint(Theme.accent)
            }
            HStack {
                Text(L("chat.max_tokens")).font(.system(size: 12.5)).foregroundStyle(Theme.text).lineLimit(1)
                Spacer()
                TextField("", value: $maxTokens, format: .number.grouping(.never))
                    .multilineTextAlignment(.trailing).tfInput(width: 90)
            }
        }
        .padding(16).frame(width: 300)
        .background(Theme.panel)
    }

    private func pane(session: ChatSession, model: Binding<String>) -> some View {
        let name = app.models.first { $0.id == model.wrappedValue }?.name ?? ""
        return ScrollView {
            LazyVStack(alignment: .leading, spacing: 22) {
                if session.messages.isEmpty && session.error == nil {
                    VStack(spacing: 10) {
                        Image(systemName: "bubble.left.and.text.bubble.right").font(.system(size: 30)).foregroundStyle(Theme.text3)
                        Text(L("chat.empty")).font(.system(size: 13)).foregroundStyle(Theme.text3)
                    }
                    .frame(maxWidth: .infinity).padding(.top, 80)
                }
                ForEach(Array(session.messages.enumerated()), id: \.element.id) { idx, m in
                    row(m, session: session, name: name, isLast: idx == session.messages.count - 1)
                }
                if let e = session.error {
                    Label(e, systemImage: "exclamationmark.triangle.fill").font(.system(size: 13)).foregroundStyle(Theme.red)
                }
            }
            .frame(maxWidth: compare ? .infinity : 820)
            .padding(.horizontal, 24).padding(.vertical, 20)
            .frame(maxWidth: .infinity)
        }
        .defaultScrollAnchor(.bottom)
        .frame(maxWidth: .infinity)
    }

    @ViewBuilder
    private func row(_ m: ChatSession.Msg, session: ChatSession, name: String, isLast: Bool) -> some View {
        if m.role == "user" {
            HStack {
                Spacer(minLength: 60)
                Text(m.content)
                    .font(.system(size: 14.5)).foregroundStyle(Theme.text)
                    .textSelection(.enabled)
                    .padding(.horizontal, 14).padding(.vertical, 10)
                    .background(Theme.card, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).stroke(Theme.stroke))
            }
        } else {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    Text(name.isEmpty ? L("chat.model") : name)
                        .font(.system(size: 11.5, weight: .semibold)).foregroundStyle(Theme.text2)
                        .lineLimit(1).truncationMode(.middle)
                    if isLast, !session.streaming, let t = session.tps {
                        TFChip(text: String(format: "%.1f tok/s", t), color: Theme.green, mono: true)
                    }
                }
                RichText(content: m.content, caret: isLast && session.streaming)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func send() {
        let text = input.trimmingCharacters(in: .whitespacesAndNewlines)
        input = ""
        let sys = system.isEmpty ? nil : system
        let client = app.client
        let a = app.chatModelA, b = app.chatModelB
        let mt = maxTokens, temp = temperature, cmp = compare
        // Sequential: the engine keeps only one model loaded at a time.
        runTask = Task {
            await sessionA.send(text, modelId: a, client: client, system: sys, maxTokens: mt, temperature: temp)
            if cmp && !Task.isCancelled {
                await sessionB.send(text, modelId: b, client: client, system: sys, maxTokens: mt, temperature: temp)
            }
            runTask = nil
        }
    }

    private func stop() {
        runTask?.cancel()
        runTask = nil
    }
}
