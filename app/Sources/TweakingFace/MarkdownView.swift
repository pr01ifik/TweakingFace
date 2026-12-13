import SwiftUI

/// Small block-level Markdown renderer (README display). Not a full CommonMark implementation.
enum MDBlock {
    case heading(Int, String)
    case paragraph(String)
    case list([(level: Int, marker: String, text: String)])
    case code(String)
    case quote(String)
    case rule
    case table(String)

}

enum MarkdownParser {
    static func stripHTML(_ s: String) -> String {
        var t = s
        t = t.replacingOccurrences(of: "<!--[\\s\\S]*?-->", with: "", options: .regularExpression)
        t = t.replacingOccurrences(of: "!\\[[^\\]]*\\]\\([^)]*\\)", with: "", options: .regularExpression)
        t = t.replacingOccurrences(of: "</?[A-Za-z][^>]*>", with: "", options: .regularExpression)
        return t
    }

    static func parse(_ source: String, maxBlocks: Int = 400) -> [MDBlock] {
        // Remove multi-line HTML comments first.
        let text = source.replacingOccurrences(of: "<!--[\\s\\S]*?-->", with: "", options: .regularExpression)
        let lines = text.replacingOccurrences(of: "\r\n", with: "\n").components(separatedBy: "\n")
        var blocks: [MDBlock] = []
        var para: [String] = []
        var list: [(level: Int, marker: String, text: String)] = []
        var quote: [String] = []
        var table: [String] = []
        var i = 0

        func flushPara() {
            let t = stripHTML(para.joined(separator: " ")).trimmingCharacters(in: .whitespaces)
            if !t.isEmpty { blocks.append(.paragraph(t)) }
            para = []
        }
        func flushList() { if !list.isEmpty { blocks.append(.list(list)); list = [] } }
        func flushQuote() {
            let t = stripHTML(quote.joined(separator: " ")).trimmingCharacters(in: .whitespaces)
            if !t.isEmpty { blocks.append(.quote(t)) }
            quote = []
        }
        func flushTable() { if !table.isEmpty { blocks.append(.table(table.joined(separator: "\n"))); table = [] } }
        func flushAll() { flushPara(); flushList(); flushQuote(); flushTable() }

        while i < lines.count, blocks.count < maxBlocks {
            let raw = lines[i]
            let line = raw.trimmingCharacters(in: .whitespaces)

            if line.hasPrefix("```") || line.hasPrefix("~~~") {
                flushAll()
                let fence = String(line.prefix(3))
                var code: [String] = []
                i += 1
                while i < lines.count, !lines[i].trimmingCharacters(in: .whitespaces).hasPrefix(fence) {
                    code.append(lines[i]); i += 1
                }
                blocks.append(.code(code.joined(separator: "\n")))
                i += 1
                continue
            }
            if line.isEmpty { flushAll(); i += 1; continue }

            if line.hasPrefix("|") {
                flushPara(); flushList(); flushQuote()
                table.append(raw.trimmingCharacters(in: .whitespacesAndNewlines))
                i += 1; continue
            } else { flushTable() }

            if let m = line.range(of: "^#{1,6}\\s+", options: .regularExpression) {
                flushAll()
                let level = line[m].filter { $0 == "#" }.count
                let t = stripHTML(String(line[m.upperBound...])).trimmingCharacters(in: .whitespaces)
                if !t.isEmpty { blocks.append(.heading(level, t)) }
                i += 1; continue
            }
            if line.range(of: "^([-*_])(\\s*\\1){2,}$", options: .regularExpression) != nil {
                flushAll(); blocks.append(.rule); i += 1; continue
            }
            if line.hasPrefix(">") {
                flushPara(); flushList()
                quote.append(String(line.drop(while: { $0 == ">" || $0 == " " })))
                i += 1; continue
            } else { flushQuote() }

            if let m = raw.range(of: "^(\\s*)([-*+]|\\d+[.)])\\s+", options: .regularExpression) {
                flushPara()
                let prefix = String(raw[m])
                let indent = prefix.prefix(while: { $0 == " " || $0 == "\t" }).count
                var marker = prefix.trimmingCharacters(in: .whitespaces)
                if ["-", "*", "+"].contains(marker) { marker = "•" }
                let t = stripHTML(String(raw[m.upperBound...])).trimmingCharacters(in: .whitespaces)
                list.append((indent / 2, marker, t))
                i += 1; continue
            }
            if !list.isEmpty, raw.hasPrefix(" ") || raw.hasPrefix("\t") {
                let last = list.removeLast()
                list.append((last.level, last.marker, last.text + " " + stripHTML(line)))
                i += 1; continue
            }
            flushList()
            // Pure HTML lines vanish through stripHTML in flushPara.
            para.append(line)
            i += 1
        }
        flushAll()
        return blocks
    }
}

struct MarkdownView: View {
    let source: String
    @State private var blocks: [MDBlock] = []
    @State private var parsedFor = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            ForEach(Array(blocks.enumerated()), id: \.offset) { _, b in block(b) }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .textSelection(.enabled)
        .onAppear(perform: reparse)
        .onChange(of: source) { _, _ in reparse() }
    }

    private func reparse() {
        guard parsedFor != source else { return }
        parsedFor = source
        blocks = MarkdownParser.parse(source)
    }

    static func inline(_ s: String) -> AttributedString {
        let opts = AttributedString.MarkdownParsingOptions(interpretedSyntax: .inlineOnlyPreservingWhitespace)
        return (try? AttributedString(markdown: s, options: opts)) ?? AttributedString(s)
    }

    @ViewBuilder
    private func block(_ b: MDBlock) -> some View {
        switch b {
        case .heading(let level, let t):
            Text(Self.inline(t))
                .font(.system(size: level == 1 ? 20 : level == 2 ? 17 : 14.5, weight: level <= 2 ? .bold : .semibold))
                .foregroundStyle(Theme.text)
                .padding(.top, level <= 2 ? 8 : 3)
        case .paragraph(let t):
            Text(Self.inline(t)).font(.system(size: 13.5)).foregroundStyle(Theme.text.opacity(0.88))
                .lineSpacing(2).fixedSize(horizontal: false, vertical: true)
        case .list(let items):
            VStack(alignment: .leading, spacing: 3) {
                ForEach(Array(items.enumerated()), id: \.offset) { _, it in
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text(it.marker).foregroundStyle(Theme.text2).monospacedDigit()
                        Text(Self.inline(it.text)).foregroundStyle(Theme.text.opacity(0.88)).fixedSize(horizontal: false, vertical: true)
                    }
                    .font(.system(size: 13.5))
                    .padding(.leading, CGFloat(it.level) * 16)
                }
            }
        case .code(let c):
            ScrollView(.horizontal, showsIndicators: false) {
                Text(c.isEmpty ? " " : c).font(.system(size: 12, design: .monospaced)).foregroundStyle(Theme.text)
                    .padding(10)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.black.opacity(0.3), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).stroke(Theme.stroke))
        case .quote(let t):
            HStack(spacing: 8) {
                Rectangle().fill(Theme.accent.opacity(0.7)).frame(width: 3)
                Text(Self.inline(t)).font(.system(size: 13.5)).foregroundStyle(Theme.text2).fixedSize(horizontal: false, vertical: true)
            }
        case .rule:
            Rectangle().fill(Theme.stroke).frame(height: 1).padding(.vertical, 4)
        case .table(let t):
            ScrollView(.horizontal, showsIndicators: false) {
                Text(t).font(.system(size: 11.5, design: .monospaced)).foregroundStyle(Theme.text).padding(8)
            }
            .background(Color.black.opacity(0.25), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
        }
    }
}
