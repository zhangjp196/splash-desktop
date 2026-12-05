import SwiftUI

private func progressText(_ english: String, _ chinese: String) -> String {
    let language = L10n.languageOverride ?? Locale.preferredLanguages.first ?? "en"
    return language.hasPrefix("zh") ? chinese : english
}

/// Progress comes from the loader's actual messages, not an estimated timer.
struct LoadingProgressPanel: View {
    let progress: ModelLoadingProgress?
    var embedded = false

    private var title: String {
        guard let progress else { return progressText("Starting model", "正在启动模型") }
        switch progress.phase {
        case .loading: return progressText("Loading model", "正在加载模型")
        case .preparing: return progressText("Preparing model", "正在准备模型")
        case .warmingUp: return progressText("Warming up model", "正在预热模型")
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label(title, systemImage: "arrow.triangle.2.circlepath")
                    .font(.system(size: 12, weight: .semibold))
                Spacer()
                if let current = progress?.currentStep, let total = progress?.totalSteps {
                    Text("\(current) / \(total)").monospacedDigit()
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(SplashPalette.muted)
                }
            }
            if let fraction = progress?.fractionCompleted {
                ProgressView(value: min(1, max(0, fraction)))
                    .progressViewStyle(.linear)
            } else {
                ProgressView().progressViewStyle(.linear)
            }
            if let step = progress?.stepName, !step.isEmpty {
                Text(step).font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(SplashPalette.muted).lineLimit(2)
            } else {
                Text(progressText("Progress is shown when the loader reports it", "等待加载器报告具体进度"))
                    .font(.system(size: 10)).foregroundStyle(SplashPalette.muted)
            }
        }
        .padding(16).frame(maxWidth: .infinity, alignment: .leading)
        .panelChrome(embedded: embedded, radius: 14)
    }
}

/// The input bar is determinate only when processed and total token counts are known.
/// The output limit is a ceiling, not a prediction of when generation will end.
struct RequestProgressPanel: View {
    let active: [RequestProgress]
    let recent: [RequestProgress]
    let activeCount: Int
    let activeLimit: Int
    var embedded = false
    @State private var showAllRecent = false

    private func statusTitle(_ status: String) -> String {
        switch status {
        case "queued": return progressText("Queued", "排队中")
        case "prefill": return progressText("Processing input", "正在处理输入")
        case "generating": return progressText("Generating", "正在生成")
        case "completed": return progressText("Completed", "已完成")
        case "cancelled": return progressText("Cancelled", "已取消")
        case "failed": return progressText("Failed", "失败")
        default: return status
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label(progressText("Request progress", "请求进度"), systemImage: "list.bullet.rectangle.portrait")
                    .font(.system(size: 13, weight: .semibold))
                Spacer()
                Text(progressText("Active", "进行中") + " \(activeCount)")
                    .font(.system(size: 11)).foregroundStyle(SplashPalette.muted)
            }
            if activeCount > active.count {
                Text(progressText("Showing", "当前显示") + " \(active.count) / \(activeCount)" +
                     (activeLimit > 0 ? " · " + progressText("display limit", "显示上限") + " \(activeLimit)" : ""))
                    .font(.system(size: 10)).foregroundStyle(SplashPalette.muted)
            }
            if active.isEmpty && recent.isEmpty {
                Text(progressText("No requests yet", "暂无请求"))
                    .font(.system(size: 11)).foregroundStyle(SplashPalette.muted)
            } else {
                ForEach(active) { request in
                    requestRow(request, active: true)
                }
                if !recent.isEmpty {
                    HStack {
                        Text(progressText("Recent requests", "最近请求"))
                            .font(.system(size: 10, weight: .semibold)).foregroundStyle(SplashPalette.muted)
                        Spacer()
                        if recent.count > 5 {
                            Button(showAllRecent ? progressText("Show less", "收起") : progressText("Show all", "显示全部")) {
                                showAllRecent.toggle()
                            }.buttonStyle(.borderless).font(.system(size: 10))
                        }
                    }
                    ForEach(Array(recent.prefix(showAllRecent ? recent.count : 5))) { request in
                        requestRow(request, active: false)
                    }
                }
            }
        }
        .padding(16).frame(maxWidth: .infinity, alignment: .leading)
        .panelChrome(embedded: embedded, radius: 14)
    }

    private func requestRow(_ request: RequestProgress, active: Bool) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Circle().fill(active ? SplashPalette.mint : SplashPalette.muted)
                    .frame(width: 6, height: 6)
                Text(statusTitle(request.status)).font(.system(size: 11, weight: .semibold))
                Text(String(request.id.prefix(8))).font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(SplashPalette.muted)
                Text(request.finishedAt ?? request.submittedAt, style: .time)
                    .font(.system(size: 10)).foregroundStyle(SplashPalette.muted)
                Spacer()
                Text(progressText("Output", "输出") + " \(request.outputTokens) / " +
                     progressText("limit", "上限") + " \(request.outputLimitTokens)")
                    .font(.system(size: 10)).monospacedDigit().foregroundStyle(SplashPalette.muted)
            }
            if active {
                if let processed = request.inputProcessedTokens, request.inputTokens > 0 {
                    HStack {
                        Text(progressText("Input", "输入"))
                        Spacer()
                        Text("\(processed) / \(request.inputTokens) tokens").monospacedDigit()
                    }.font(.system(size: 10)).foregroundStyle(SplashPalette.muted)
                    ProgressView(value: min(1, max(0, Double(processed) / Double(request.inputTokens))))
                        .progressViewStyle(.linear)
                } else if request.status == "queued" || request.status == "prefill" {
                    ProgressView().progressViewStyle(.linear)
                    Text(progressText("Input progress unavailable", "输入进度暂不可用"))
                        .font(.system(size: 10)).foregroundStyle(SplashPalette.muted)
                }
                if request.status == "generating" {
                    ProgressView().progressViewStyle(.linear)
                    Text(progressText("Generating; final length is unknown", "正在生成，最终长度未知"))
                        .font(.system(size: 10)).foregroundStyle(SplashPalette.muted)
                }
            }
        }
        .padding(.vertical, 5)
    }
}
