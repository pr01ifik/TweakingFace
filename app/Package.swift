// swift-tools-version:5.10
import PackageDescription

let package = Package(
    name: "TweakingFace",
    platforms: [.macOS(.v14)],
    products: [
        .executable(name: "TweakingFace", targets: ["TweakingFace"])
    ],
    targets: [
        // Localizable.strings are deliberately NOT SwiftPM resources (see scripts/build_app.sh).
        .executableTarget(name: "TweakingFace", path: "Sources/TweakingFace")
    ]
)
