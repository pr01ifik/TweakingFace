import SwiftUI
import AppKit

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
    }
    @MainActor
    func applicationWillTerminate(_ notification: Notification) {
        EngineManager.shared.terminateNow()
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}

@main
struct TweakingFaceApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @StateObject private var engine = EngineManager.shared
    @StateObject private var loc = LocalizationManager()
    @StateObject private var app = AppModel(engine: EngineManager.shared)

    var body: some Scene {
        WindowGroup("TweakingFace") {
            ContentView()
                .environmentObject(engine)
                .environmentObject(loc)
                .environmentObject(app)
                .id(loc.selection)
                .frame(minWidth: 1100, minHeight: 680)
                .preferredColorScheme(.dark)
                .tint(Theme.accent)
                .background(Theme.bg)
                .onAppear { engine.start() }
        }
        .windowStyle(.hiddenTitleBar)
        .defaultSize(width: 1280, height: 820)
    }
}
