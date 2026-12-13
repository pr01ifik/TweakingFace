import SwiftUI

// MARK: - Design tokens (LM Studio-like dark UI, violet brand accent)
//
// Rules for every screen:
// • The app is always dark (`.preferredColorScheme(.dark)` at the root).
// • Window background = Theme.bg, side columns = Theme.panel, cards = Theme.card.
// • One accent: Theme.accent (violet). Selected rows are a filled accent pill with white text.
// • Section labels: TFSectionLabel (UPPERCASE, small, tracked, secondary).
// • Metadata keys are UPPERCASE secondary, values monospaced (TFMetaItem).
// • Capabilities / statuses are tinted chips (TFChip); formats use TFFormatBadge.
// • Primary actions use .buttonStyle(TFPrimaryButtonStyle()), others TFSecondaryButtonStyle.
// • No system Form(.grouped) look, no default List/Table chrome: build rows by hand.

enum Theme {
    static let bg        = Color(hex: 0x161618)
    static let panel     = Color(hex: 0x1C1C1F)
    static let card      = Color(hex: 0x232327)
    static let cardHover = Color(hex: 0x2A2A2F)
    static let field     = Color(hex: 0x2B2B30)
    static let stroke    = Color.white.opacity(0.07)
    static let strokeStrong = Color.white.opacity(0.12)

    static let text      = Color.white.opacity(0.92)
    static let text2     = Color.white.opacity(0.58)
    static let text3     = Color.white.opacity(0.38)

    static let accent    = Color(hex: 0x7C5CFF)   // brand violet (matches the icon)
    static let accentSoft = Color(hex: 0x7C5CFF).opacity(0.18)

    static let amber  = Color(hex: 0xE5A63B)   // vision
    static let blue   = Color(hex: 0x5B8DEF)   // tool use
    static let green  = Color(hex: 0x4CC38A)   // reasoning / success / fits
    static let orange = Color(hex: 0xF08A4B)   // warnings
    static let red    = Color(hex: 0xEF5A5A)   // errors / destructive

    static let radius: CGFloat = 10
    static let radiusLarge: CGFloat = 14

    // Legacy aliases kept so older code compiles while screens are migrated.
    static let yellow = amber
    static var gradient: LinearGradient {
        LinearGradient(colors: [Color(hex: 0x9B7BFF), accent], startPoint: .topLeading, endPoint: .bottomTrailing)
    }
}

extension Color {
    init(hex: UInt32, alpha: Double = 1) {
        self.init(.sRGB,
                  red: Double((hex >> 16) & 0xFF) / 255,
                  green: Double((hex >> 8) & 0xFF) / 255,
                  blue: Double(hex & 0xFF) / 255,
                  opacity: alpha)
    }
}

// MARK: - Building blocks

struct TFCard<Content: View>: View {
    var padding: CGFloat = 16
    @ViewBuilder var content: Content
    var body: some View {
        VStack(alignment: .leading, spacing: 12) { content }
            .padding(padding)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Theme.card, in: RoundedRectangle(cornerRadius: Theme.radiusLarge, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: Theme.radiusLarge, style: .continuous).stroke(Theme.stroke))
    }
}

struct TFSectionLabel: View {
    let text: String
    init(_ text: String) { self.text = text }
    var body: some View {
        Text(text.uppercased())
            .font(.system(size: 11, weight: .semibold))
            .tracking(0.8)
            .foregroundStyle(Theme.text2)
    }
}

struct TFChip: View {
    let text: String
    var icon: String? = nil
    var color: Color = Theme.text2
    var mono = false
    var body: some View {
        HStack(spacing: 5) {
            if let icon { Image(systemName: icon).font(.system(size: 11, weight: .semibold)) }
            Text(text).font(mono ? .system(size: 11.5, weight: .medium, design: .monospaced) : .system(size: 11.5, weight: .medium))
        }
        .foregroundStyle(color)
        .padding(.horizontal, 9).padding(.vertical, 4)
        .background(color.opacity(0.14), in: Capsule())
        .overlay(Capsule().stroke(color.opacity(0.25)))
    }
}

/// GGUF = filled accent, MLX = light grey, Safetensors = green outline.
struct TFFormatBadge: View {
    let format: String
    var body: some View {
        let f = format.lowercased()
        let label = f == "safetensors" ? "SAFETENSORS" : f.uppercased()
        Text(label)
            .font(.system(size: 10.5, weight: .bold, design: .monospaced))
            .padding(.horizontal, 7).padding(.vertical, 3)
            .foregroundStyle(f == "gguf" ? .white : (f == "mlx" ? Color.black.opacity(0.8) : Theme.green))
            .background(
                RoundedRectangle(cornerRadius: 5, style: .continuous)
                    .fill(f == "gguf" ? Theme.accent : (f == "mlx" ? Color.white.opacity(0.75) : Theme.green.opacity(0.12)))
            )
            .overlay(RoundedRectangle(cornerRadius: 5, style: .continuous).stroke(f == "safetensors" ? Theme.green.opacity(0.5) : .clear))
    }
}

/// "PARAMS 26.4B" style metadata item.
struct TFMetaItem: View {
    let key: String
    let value: String
    var body: some View {
        HStack(spacing: 7) {
            Text(key.uppercased()).font(.system(size: 11, weight: .semibold)).tracking(0.6).foregroundStyle(Theme.text2)
            Text(value).font(.system(size: 13, weight: .semibold, design: .monospaced)).foregroundStyle(Theme.text)
        }
    }
}

struct TFPrimaryButtonStyle: ButtonStyle {
    var large = false
    @Environment(\.isEnabled) private var enabled
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: large ? 15 : 13, weight: .semibold))
            .foregroundStyle(.white)
            .padding(.horizontal, large ? 22 : 14).padding(.vertical, large ? 11 : 7)
            .background(
                RoundedRectangle(cornerRadius: Theme.radius, style: .continuous)
                    .fill(enabled ? Theme.accent.opacity(configuration.isPressed ? 0.8 : 1) : Color.white.opacity(0.12))
            )
            .opacity(enabled ? 1 : 0.6)
            .contentShape(Rectangle())
    }
}

struct TFSecondaryButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 12.5, weight: .medium))
            .foregroundStyle(Theme.text)
            .padding(.horizontal, 11).padding(.vertical, 6)
            .background(RoundedRectangle(cornerRadius: 8, style: .continuous)
                .fill(configuration.isPressed ? Theme.cardHover : Theme.field))
            .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).stroke(Theme.stroke))
            .contentShape(Rectangle())
    }
}

/// Rounded dark search field with a magnifying glass, like LM Studio.
struct TFSearchField: View {
    let placeholder: String
    @Binding var text: String
    var body: some View {
        HStack(spacing: 8) {
            Image(systemName: "magnifyingglass").foregroundStyle(Theme.text2)
            TextField(placeholder, text: $text).textFieldStyle(.plain).font(.system(size: 14))
            if !text.isEmpty {
                Button { text = "" } label: { Image(systemName: "xmark.circle.fill").foregroundStyle(Theme.text3) }
                    .buttonStyle(.plain)
            }
        }
        .padding(.horizontal, 12).padding(.vertical, 10)
        .background(Theme.field, in: RoundedRectangle(cornerRadius: Theme.radius, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: Theme.radius, style: .continuous).stroke(Theme.stroke))
    }
}

/// Selectable row used in sidebars and filter lists: filled accent when selected.
struct TFSelectableRow<Content: View>: View {
    let selected: Bool
    let action: () -> Void
    @ViewBuilder var content: Content
    @State private var hover = false
    var body: some View {
        Button(action: action) {
            HStack(spacing: 10) { content }
                .padding(.horizontal, 10).padding(.vertical, 8)
                .frame(maxWidth: .infinity, alignment: .leading)
                .foregroundStyle(selected ? Color.white : Theme.text)
                .background(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .fill(selected ? Theme.accent : (hover ? Color.white.opacity(0.05) : .clear))
                )
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { hover = $0 }
    }
}

/// Labelled form row for operation pages: label + help on the left, control on the right.
struct TFFieldRow<Content: View>: View {
    let label: String
    var help: String? = nil
    @ViewBuilder var content: Content
    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 16) {
            VStack(alignment: .leading, spacing: 3) {
                Text(label).font(.system(size: 13, weight: .medium)).foregroundStyle(Theme.text)
                if let help { Text(help).font(.system(size: 11.5)).foregroundStyle(Theme.text2).fixedSize(horizontal: false, vertical: true) }
            }
            .frame(maxWidth: 280, alignment: .leading)
            Spacer(minLength: 12)
            content
        }
        .padding(.vertical, 8)
    }
}

extension View {
    /// Dark rounded input look for TextFields used with `.textFieldStyle(.plain)`.
    func tfInput(width: CGFloat? = nil) -> some View {
        self.textFieldStyle(.plain)
            .font(.system(size: 13, design: .monospaced))
            .padding(.horizontal, 10).padding(.vertical, 7)
            .frame(width: width)
            .background(Theme.field, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).stroke(Theme.stroke))
    }
}

// MARK: - Extra components (UI shell)

/// Slim accent progress bar.
struct TFProgressBar: View {
    let value: Double
    var color: Color = Theme.accent
    var body: some View {
        GeometryReader { g in
            ZStack(alignment: .leading) {
                Capsule().fill(Color.white.opacity(0.1))
                Capsule().fill(color).frame(width: max(0, g.size.width * min(max(value, 0), 1)))
            }
        }
        .frame(height: 5)
    }
}

/// Small outlined icon button (copy, refresh…).
struct TFIconButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .foregroundStyle(configuration.isPressed ? Theme.text : Theme.text2)
            .padding(6)
            .background(Circle().fill(configuration.isPressed ? Theme.cardHover : Color.clear))
            .contentShape(Rectangle())
    }
}

/// Square accent checkbox row.
struct TFCheckbox: View {
    let title: String
    @Binding var isOn: Bool
    var body: some View {
        Button { isOn.toggle() } label: {
            HStack(spacing: 10) {
                ZStack {
                    RoundedRectangle(cornerRadius: 4, style: .continuous)
                        .fill(isOn ? Theme.accent : Color.clear)
                    RoundedRectangle(cornerRadius: 4, style: .continuous)
                        .stroke(isOn ? Theme.accent : Theme.strokeStrong, lineWidth: 1.5)
                    if isOn { Image(systemName: "checkmark").font(.system(size: 9, weight: .heavy)).foregroundStyle(.white) }
                }
                .frame(width: 16, height: 16)
                Text(title).font(.system(size: 13.5)).foregroundStyle(Theme.text)
                Spacer(minLength: 0)
            }
            .padding(.vertical, 3)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }
}

/// Dark monospaced log card used by job logs and engine logs.
struct TFLogCard: View {
    let lines: [String]
    var body: some View {
        LogView(lines: lines)
            .background(Color.black.opacity(0.3))
            .clipShape(RoundedRectangle(cornerRadius: Theme.radius, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: Theme.radius, style: .continuous).stroke(Theme.stroke))
    }
}

/// Wrapping row: lays children left-to-right and wraps to new lines instead of overflowing.
struct TFFlow: Layout {
    var spacing: CGFloat = 8
    var lineSpacing: CGFloat = 8

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let maxW = proposal.width ?? .infinity
        var x: CGFloat = 0, y: CGFloat = 0, lineH: CGFloat = 0, widest: CGFloat = 0
        for s in subviews {
            let sz = s.sizeThatFits(.unspecified)
            let w = min(sz.width, maxW)
            if x > 0 && x + w > maxW { y += lineH + lineSpacing; x = 0; lineH = 0 }
            x += w + spacing; lineH = max(lineH, sz.height); widest = max(widest, x - spacing)
        }
        return CGSize(width: proposal.width ?? widest, height: y + lineH)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var x = bounds.minX, y = bounds.minY, lineH: CGFloat = 0
        for s in subviews {
            let sz = s.sizeThatFits(.unspecified)
            let w = min(sz.width, bounds.width)
            if x > bounds.minX && x + w > bounds.maxX { y += lineH + lineSpacing; x = bounds.minX; lineH = 0 }
            s.place(at: CGPoint(x: x, y: y), proposal: ProposedViewSize(width: w, height: sz.height))
            x += w + spacing; lineH = max(lineH, sz.height)
        }
    }
}
