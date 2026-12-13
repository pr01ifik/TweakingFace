import SwiftUI

struct SettingsView: View {
    @EnvironmentObject var app: AppModel
    @EnvironmentObject var engine: EngineManager
    @EnvironmentObject var loc: LocalizationManager

    @State private var outputDir = ""
    @State private var llamaDir = ""
    @State private var token = ""
    @State private var tokenSaved = false
    @State private var enginePath = ""
    @State private var port = 8765
    @State private var savedFlash = false

    var body: some View {
        VStack(spacing: 0) {
            PageHeader(icon: "gearshape", title: L("settings.title"), subtitle: L("settings.subtitle"))
            ScrollView {
                VStack(alignment: .leading, spacing: 22) {
                    VStack(alignment: .leading, spacing: 8) {
                        TFSectionLabel(L("settings.section.general"))
                        TFCard {
                            TFFieldRow(label: L("settings.language"), help: L("settings.language.help")) {
                                Picker("", selection: $loc.selection) {
                                    Text(L("settings.language.system")).tag("system")
                                    Text("Français").tag("fr")
                                    Text("English").tag("en")
                                    Text("Español").tag("es")
                                }.labelsHidden().frame(width: 200)
                            }
                        }
                    }
                    VStack(alignment: .leading, spacing: 8) {
                        TFSectionLabel(L("settings.section.engine_data"))
                        TFCard {
                            TFFieldRow(label: L("settings.output_dir"), help: L("settings.output_dir.help")) {
                                PathField(text: $outputDir, directories: true)
                            }
                            TFFieldRow(label: L("settings.llama_dir"), help: L("settings.llama_dir.help")) {
                                PathField(text: $llamaDir, directories: true, placeholder: L("common.optional"))
                            }
                            TFFieldRow(label: L("settings.hf_token"), help: L("settings.hf_token.help")) {
                                HStack {
                                    SecureField(tokenSaved ? L("settings.hf_token.saved") : "hf_…", text: $token).tfInput(width: 260)
                                    if tokenSaved {
                                        Button(L("settings.hf_token.remove")) { removeToken() }.buttonStyle(TFSecondaryButtonStyle())
                                    }
                                }
                            }
                            HStack {
                                if savedFlash { Label(L("settings.saved"), systemImage: "checkmark.circle.fill").foregroundStyle(Theme.green) }
                                Spacer()
                                Button(L("settings.save")) { Task { await save() } }
                                    .buttonStyle(TFPrimaryButtonStyle())
                                    .disabled(engine.state != .ready)
                            }
                        }
                    }
                    VStack(alignment: .leading, spacing: 8) {
                        TFSectionLabel(L("settings.section.engine"))
                        TFCard {
                            TFFieldRow(label: L("settings.engine_path"), help: L("settings.engine_path.help")) {
                                PathField(text: $enginePath, directories: true, placeholder: L("settings.engine_path.auto"))
                            }
                            TFFieldRow(label: L("settings.port"), help: L("settings.port.help")) { IntField(value: $port) }
                            TFFieldRow(label: L("settings.engine_resolved")) {
                                Text(engine.resolvedEngineDir ?? engine.findEngineDir() ?? L("settings.not_found"))
                                    .font(.system(size: 12, design: .monospaced)).foregroundStyle(Theme.text2).textSelection(.enabled)
                            }
                            TFFieldRow(label: "uv") {
                                Text(engine.resolvedUV ?? EngineManager.findUV() ?? L("settings.not_found"))
                                    .font(.system(size: 12, design: .monospaced)).foregroundStyle(Theme.text2).textSelection(.enabled)
                            }
                            HStack {
                                Spacer()
                                Button(L("settings.apply_restart")) {
                                    engine.enginePathOverride = enginePath
                                    engine.port = port
                                    engine.restart()
                                }.buttonStyle(TFSecondaryButtonStyle())
                            }
                        }
                    }
                }
                .padding(.horizontal, 24).padding(.bottom, 24)
                .frame(maxWidth: 860, alignment: .leading)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .background(Theme.bg)
        .onAppear(perform: load)
        .onChange(of: app.settings) { _, _ in load() }
    }

    private func load() {
        if let s = app.settings {
            outputDir = s.outputDir
            llamaDir = s.llamaCppDir ?? ""
        }
        enginePath = engine.enginePathOverride
        port = engine.port
        tokenSaved = !(Keychain.get("hf_token") ?? "").isEmpty
    }

    private func save() async {
        var body: [String: JSONValue] = [
            "output_dir": .string(outputDir),
            "llama_cpp_dir": .opt(llamaDir),
        ]
        if let s = app.settings {
            body["lmstudio_dir"] = .string(s.lmstudioDir)
            body["ollama_dir"] = .string(s.ollamaDir)
        }
        if !token.isEmpty {
            Keychain.set(token, for: "hf_token")
            body["hf_token"] = .string(token)
        }
        do {
            app.settings = try await app.client.updateSettings(body)
            token = ""
            tokenSaved = !(Keychain.get("hf_token") ?? "").isEmpty
            savedFlash = true
            try? await Task.sleep(nanoseconds: 2_000_000_000)
            savedFlash = false
        } catch { app.report(error) }
    }

    private func removeToken() {
        Keychain.set("", for: "hf_token")
        tokenSaved = false
        Task { _ = try? await app.client.updateSettings(["hf_token": .null]) }
    }
}
