import SwiftUI

func jobKindTitle(_ kind: String) -> String {
    switch kind {
    case "download": return L("jobs.kind.download")
    case "abliterate": return L("jobs.kind.abliterate")
    case "finetune": return L("jobs.kind.finetune")
    case "merge": return L("jobs.kind.merge")
    case "quantize": return L("jobs.kind.quantize")
    case "prune": return L("jobs.kind.prune")
    case "distill": return L("jobs.kind.distill")
    case "persona": return L("jobs.kind.persona")
    case "export": return L("jobs.kind.export")
    default: return kind
    }
}

func jobStatusTitle(_ s: String) -> String {
    switch s {
    case "queued": return L("jobs.status.queued")
    case "running": return L("jobs.status.running")
    case "done": return L("jobs.status.done")
    case "failed": return L("jobs.status.failed")
    case "cancelled": return L("jobs.status.cancelled")
    default: return s
    }
}

func jobStatusColor(_ s: String) -> Color {
    switch s {
    case "running": return Theme.blue
    case "done": return Theme.green
    case "failed": return Theme.red
    case "cancelled": return Theme.text2
    default: return Theme.orange
    }
}

struct JobsView: View {
    @EnvironmentObject var app: AppModel

    private var selected: Job? { app.jobs.first { $0.id == app.selectedJobId } }

    var body: some View {
        VStack(spacing: 0) {
            PageHeader(icon: SidebarItem.jobs.icon, title: L("jobs.title"), subtitle: L("jobs.subtitle"))
            if app.jobs.isEmpty {
                VStack(spacing: 10) {
                    Image(systemName: SidebarItem.jobs.icon).font(.system(size: 40)).foregroundStyle(Theme.text3)
                    Text(L("jobs.empty")).font(.system(size: 13.5)).foregroundStyle(Theme.text2)
                }.frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                HStack(spacing: 0) {
                    ScrollView {
                        LazyVStack(spacing: 6) {
                            ForEach(app.jobs) { j in
                                JobRow(job: j, selected: j.id == app.selectedJobId)
                                    .onTapGesture { app.selectedJobId = j.id }
                            }
                        }
                        .padding(.horizontal, 12).padding(.bottom, 12)
                    }
                    .frame(width: 320)
                    Rectangle().fill(Theme.stroke).frame(width: 1)
                    Group {
                        if let j = selected { JobDetail(job: j) }
                        else { Text(L("jobs.select")).foregroundStyle(Theme.text2).frame(maxWidth: .infinity, maxHeight: .infinity) }
                    }
                    .frame(maxWidth: .infinity)
                }
            }
        }
        .background(Theme.bg)
        .onAppear { if app.selectedJobId == nil { app.selectedJobId = app.jobs.first?.id } }
    }
}

struct JobRow: View {
    let job: Job
    var selected = false
    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(jobKindTitle(job.kind)).font(.system(size: 14, weight: .semibold))
                Spacer()
                TFChip(text: jobStatusTitle(job.status), color: selected ? .white : jobStatusColor(job.status))
            }
            if job.isActive { TFProgressBar(value: job.progress, color: selected ? .white : Theme.accent) }
            if let s = job.stage, !s.isEmpty {
                Text(s).font(.system(size: 11.5)).foregroundStyle(selected ? Color.white.opacity(0.8) : Theme.text2).lineLimit(1)
            }
            if let c = job.createdAt {
                Text(String(c.prefix(19)).replacingOccurrences(of: "T", with: " "))
                    .font(.system(size: 10.5, design: .monospaced)).foregroundStyle(selected ? Color.white.opacity(0.65) : Theme.text3)
            }
        }
        .foregroundStyle(selected ? Color.white : Theme.text)
        .padding(.horizontal, 12).padding(.vertical, 10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(selected ? Theme.accent : Theme.card, in: RoundedRectangle(cornerRadius: Theme.radius, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: Theme.radius, style: .continuous).stroke(selected ? Color.clear : Theme.stroke))
        .contentShape(Rectangle())
    }
}

struct JobDetail: View {
    @EnvironmentObject var app: AppModel
    let job: Job

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                VStack(alignment: .leading, spacing: 3) {
                    Text(jobKindTitle(job.kind)).font(.system(size: 20, weight: .bold))
                    Text(job.id).font(.system(size: 11, design: .monospaced)).foregroundStyle(Theme.text2).textSelection(.enabled)
                }
                Spacer()
                TFChip(text: jobStatusTitle(job.status), color: jobStatusColor(job.status))
                if job.isActive {
                    Button { Task { await app.cancelJob(job.id) } } label: { Label(L("jobs.cancel"), systemImage: "xmark.circle") }
                        .buttonStyle(TFSecondaryButtonStyle())
                }
                if let p = job.outputPath {
                    Button { Finder.reveal(p) } label: { Label(L("jobs.reveal"), systemImage: "folder") }
                        .buttonStyle(TFPrimaryButtonStyle())
                }
            }
            TFCard {
                let v = job.status == "done" ? 1 : job.progress
                TFProgressBar(value: v)
                HStack {
                    Text(job.stage ?? "").font(.system(size: 12.5)).foregroundStyle(Theme.text2).lineLimit(1)
                    Spacer()
                    Text(String(format: "%.0f%%", v * 100)).font(.system(size: 12.5, weight: .semibold, design: .monospaced))
                }
            }
            if let e = job.error, !e.isEmpty {
                Label(e, systemImage: "exclamationmark.triangle.fill")
                    .font(.system(size: 12.5))
                    .foregroundStyle(Theme.red).textSelection(.enabled)
                    .padding(10).frame(maxWidth: .infinity, alignment: .leading)
                    .background(Theme.red.opacity(0.12), in: RoundedRectangle(cornerRadius: Theme.radius))
            }
            if let p = job.outputPath {
                HStack {
                    Image(systemName: "checkmark.seal.fill").foregroundStyle(Theme.green)
                    Text(p).font(.system(size: 11.5, design: .monospaced)).foregroundStyle(Theme.text2).textSelection(.enabled)
                }
            }
            TFSectionLabel(L("jobs.logs"))
            TFLogCard(lines: job.logs)
        }
        .padding(20)
    }
}
