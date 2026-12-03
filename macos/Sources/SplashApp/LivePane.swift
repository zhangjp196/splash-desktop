import AppKit
import SwiftUI

/// A live view of the engine's `/status`: throughput, request counts, Metal
/// memory, caches and admission, refreshed once a second while it serves.
/// The board keeps a minute of each rate, so the shape of the load is visible
/// beside the number, and the lifecycle strip says what the engine is doing
/// right now rather than leaving it to a caption.
struct LivePane: View {
    @EnvironmentObject private var model: AppModel
    @State private var tab: LiveTab = .overview

    var body: some View {
        let live = model.live
        VStack(alignment: .leading, spacing: 14) {
            VStack(alignment: .leading, spacing: 14) {
                header(live)
                if live.updated { tabBar }
            }
            .frame(maxWidth: Theme.contentWidth, alignment: .leading)

            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    tabContent(live)
                        .id(tab)
                        .transition(.opacity)
                }
                .padding(.bottom, Theme.pagePadding)
                .frame(maxWidth: Theme.contentWidth, alignment: .leading)
                .frame(maxWidth: .infinity, alignment: .topLeading)
            }
        }
        .padding(.horizontal, Theme.pagePadding)
        .padding(.top, Theme.pagePadding)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(Color.clear)
        // No stage or tab animation on the pane itself: the stage changes
        // every second or two while the engine serves, and a spring on the
        // whole board would re-layout it for a badge colour. The tab switch
        // crossfades through the transition above alone.
    }

    /// The board's inner tabs: one glance at everything, then the requests
    /// and the memory and storage, each with the panels that belong to it
    /// rather than one long page.
    private enum LiveTab: String, CaseIterable, Identifiable {
        case overview, requests, memory

        var id: String { rawValue }
        var title: String { L10n.string("live.tab.\(rawValue)") }
        var systemImage: String {
            switch self {
            case .overview: return "rectangle.grid.2x2.fill"
            case .requests: return "tray.full.fill"
            case .memory: return "memorychip.fill"
            }
        }

        var tint: Color {
            switch self {
            case .overview: return SplashPalette.mint
            case .requests: return SplashPalette.violet
            case .memory: return SplashPalette.blue
            }
        }
    }

    private var tabBar: some View {
        HStack(spacing: 6) {
            ForEach(LiveTab.allCases) { item in
                LiveTabButton(
                    title: item.title,
                    systemImage: item.systemImage,
                    tint: item.tint,
                    selected: tab == item,
                    badge: item == .requests && model.live.pending > 0
                        ? model.live.pending : nil
                ) {
                    withAnimation(.easeOut(duration: 0.16)) { tab = item }
                }
            }
            Spacer(minLength: 0)
        }
        .padding(5)
        .glassPanel(radius: 14)
    }

    @ViewBuilder
    private func tabContent(_ live: LiveStatus) -> some View {
        switch tab {
        case .overview:
            dashboard(live)
        case .requests:
            VStack(alignment: .leading, spacing: 20) {
                if let count = live.requestActiveCount {
                    RequestProgressPanel(active: live.activeRequests, recent: live.recentRequests,
                                         activeCount: count, activeLimit: live.requestActiveLimit ?? 0)
                }
                MetricSection(
                    title: L10n.string("live.serving"),
                    systemImage: "power",
                    cards: serving(live),
                    tint: SplashPalette.blue
                )
                .equatable()
                MetricSection(
                    title: L10n.string("live.requests"),
                    systemImage: "tray.full.fill",
                    cards: requests(live),
                    tint: SplashPalette.violet
                )
                .equatable()
                MetricSection(
                    title: L10n.string("live.latency"),
                    systemImage: "timer",
                    cards: latency(live),
                    tint: SplashPalette.violet
                )
                .equatable()
            }
        case .memory:
            VStack(alignment: .leading, spacing: 20) {
                MemoryPanel(live: live, history: model.memoryHistory)
                    .equatable()
                    .frame(height: 212)
                MetricSection(
                    title: L10n.string("live.memory"),
                    systemImage: "memorychip.fill",
                    cards: memory(live),
                    tint: SplashPalette.mint
                )
                .equatable()
                MetricSection(
                    title: L10n.string("live.caches"),
                    systemImage: "externaldrive.fill",
                    cards: caches(live),
                    tint: SplashPalette.cyan
                )
                .equatable()
            }
        }
    }

    // These labels belong to this board; keep both supported interface languages
    // here so the view does not require changes to the shared resource tables.
    private func label(_ english: String, _ chinese: String) -> String {
        let language = L10n.languageOverride ?? Locale.preferredLanguages.first ?? "en"
        return language.hasPrefix("zh") ? chinese : english
    }

    private func dashboard(_ live: LiveStatus) -> some View {
        let available = live.updated && model.isRunning
        let limit = live.configuredMemoryLimitBytes ?? live.governorLimitBytes
        let temperature = live.temperatures.map(\.celsius).max()
        return VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 10) {
                Circle().fill(available && live.ready ? SplashPalette.mint : SplashPalette.amber)
                    .frame(width: 8, height: 8)
                Text(model.statusText).font(.system(size: 12, weight: .semibold))
                if available {
                    Text("·  \(model.stage.title)").foregroundStyle(SplashPalette.muted)
                    Spacer()
                    TimelineView(.periodic(from: .now, by: 1)) { timeline in
                        let pollDelayed = model.statusUpdatedAt.map { timeline.date.timeIntervalSince($0) > 3 } ?? true
                        let stale = live.statusStale || pollDelayed
                        let age = live.statusAgeMilliseconds.map { String(format: "%.1f s", $0 / 1000) }
                        Text(stale ? label("Data may be stale", "数据可能已过期") + (age.map { " · " + $0 } ?? "") : label("Live", "实时"))
                            .font(.system(size: 10, weight: .semibold))
                            .foregroundStyle(stale ? SplashPalette.amber : SplashPalette.mint)
                    }
                } else {
                    Spacer()
                    Text(label("Waiting for live data", "等待实时数据"))
                        .foregroundStyle(SplashPalette.muted)
                }
            }
            .font(.system(size: 11))
            .padding(14).glassPanel(radius: 14)

            if model.phase == .starting {
                LoadingProgressPanel(progress: model.loadingProgress)
            }
            if let count = live.requestActiveCount {
                RequestProgressPanel(active: live.activeRequests, recent: live.recentRequests,
                                     activeCount: count, activeLimit: live.requestActiveLimit ?? 0)
            }

            LazyVGrid(columns: [GridItem(.adaptive(minimum: 180), spacing: 12)], spacing: 12) {
                dashboardCard(L10n.string("live.model"), available ? (live.modelID ?? label("Unavailable", "不可用")) : label("Unavailable", "不可用"), "", "cube.fill", SplashPalette.violet)
                dashboardCard(label("Output speed", "输出速度"), available ? live.currentDecodeTokensPerSecond.map { String(format: "%.1f", $0) } : nil, label("tok/s · sample interval", "tok/s · 采样区间吞吐") + (available ? live.decodeTokensPerSecond.map { String(format: label(" · avg %.1f", " · 累计平均 %.1f"), $0) } ?? "" : ""), "bolt.fill", SplashPalette.mint)
                dashboardCard(label("Input speed", "输入速度"), available ? live.currentPrefillTokensPerSecond.map { String(format: "%.1f", $0) } : nil, label("tok/s · sample interval", "tok/s · 采样区间吞吐") + (available ? live.prefillTokensPerSecond.map { String(format: label(" · avg %.1f", " · 累计平均 %.1f"), $0) } ?? "" : ""), "arrow.down.to.line", SplashPalette.cyan)
                dashboardCard("GPU", nil, label("Utilization", "利用率"), "gpu", SplashPalette.blue)
                dashboardCard(L10n.string("live.physical_memory"), available ? live.physicalBytes.map { bytes($0) } : nil, available && limit != nil ? label("Engine / budget: ", "引擎 / 预算：") + bytes(limit) : label("Engine physical memory", "引擎物理内存"), "memorychip.fill", SplashPalette.blue)
                dashboardCard(label("Temperature", "温度"), available ? temperature.map { String(format: "%.0f °C", $0) } : nil, label("Hottest reported sensor", "最高传感器读数"), "thermometer.medium", SplashPalette.amber)
                dashboardCard(label("Power", "功耗"), nil, label("System power", "系统功耗"), "bolt.circle.fill", SplashPalette.amber)
                dashboardCard("CPU", available ? live.systemCPUPercent.map { String(format: "%.0f%%", $0) } : nil, label("System utilization", "系统整体利用率"), "cpu", SplashPalette.violet)
                dashboardCard(label("Disk cache", "磁盘缓存"), available ? live.diskUsedBytes.map { bytes($0) } : nil, available && live.diskCapacityBytes != nil ? label("Cache quota: ", "缓存配额：") + bytes(live.diskCapacityBytes) : label("Cache usage", "缓存用量"), "internaldrive.fill", SplashPalette.cyan)
            }

            HStack(alignment: .top, spacing: 12) {
                contextCard(live, available: available)
                activityCard(available: available)
            }
            if available {
                VStack(alignment: .leading, spacing: 10) {
                    Text(label("Output speed · recorded samples", "输出速度 · 已记录样本"))
                        .font(.headline)
                    Text(label("Throughput per sample interval, including idle time", "采样区间吞吐，包含空闲时间"))
                        .font(.system(size: 10)).foregroundStyle(SplashPalette.muted)
                    Sparkline(values: model.decodeHistory, tint: SplashPalette.mint)
                        .frame(height: 70)
                }
                .padding(16).frame(maxWidth: .infinity, alignment: .leading)
                .glassPanel(radius: 14)
                ClientsPanel(clients: model.connectedClients) { model.refreshConnectedClients() }
                    .equatable()
            }
        }
    }

    private func dashboardCard(_ title: String, _ value: String?, _ detail: String, _ icon: String, _ tint: Color) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Label(title, systemImage: icon)
                .font(.system(size: 11, weight: .semibold)).foregroundStyle(tint)
                .lineLimit(1)
            Text(value ?? label("Unavailable", "不可用"))
                .font(.system(size: value == nil ? 15 : 20, weight: .bold, design: .rounded))
                .monospacedDigit().lineLimit(1).truncationMode(.middle)
                .foregroundStyle(value == nil ? SplashPalette.muted : Color.primary)
            Text(detail.isEmpty ? " " : detail).font(.system(size: 10))
                .foregroundStyle(SplashPalette.muted).lineLimit(2)
        }
        .frame(maxWidth: .infinity, minHeight: 82, alignment: .topLeading)
        .padding(15).glassPanel(radius: 14, tint: tint)
    }

    private func contextCard(_ live: LiveStatus, available: Bool) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            Label(L10n.string("live.context"), systemImage: "text.alignleft")
                .font(.headline)
            HStack {
                Text(label("Maximum context", "最大上下文"))
                Spacer()
                Text(available ? tokens(live.contextTokens) : label("Unavailable", "不可用"))
                    .fontWeight(.semibold).monospacedDigit()
            }
            HStack {
                Text(label("Current usage", "当前使用量"))
                Spacer()
                Text(label("Unavailable", "不可用"))
            }
            .foregroundStyle(SplashPalette.muted)
        }
        .font(.system(size: 11))
        .frame(maxWidth: .infinity, minHeight: 105, alignment: .topLeading)
        .padding(16).glassPanel(radius: 14)
    }

    private func activityCard(available: Bool) -> some View {
        VStack(alignment: .leading, spacing: 9) {
            Text(L10n.string("overview.recent_activity")).font(.headline)
            Text(label("Counts observed between status polls", "状态轮询间观察到的请求数量"))
                .font(.system(size: 10)).foregroundStyle(SplashPalette.muted)
            if !available || model.recentEvents.isEmpty {
                Text(available ? L10n.string("overview.no_activity") : label("Unavailable", "不可用"))
                    .font(.system(size: 11)).foregroundStyle(SplashPalette.muted)
                    .padding(.vertical, 8)
            } else {
                ForEach(Array(model.recentEvents.suffix(4).reversed())) { event in
                    HStack(spacing: 7) {
                        Circle().fill(event.kind == .completed ? SplashPalette.mint : SplashPalette.amber)
                            .frame(width: 6, height: 6)
                        Text(L10n.string(event.kind == .completed ? "overview.request.completed" : event.kind == .failed ? "overview.request.failed" : "overview.request.cancelled"))
                        Text("×\(event.count)").monospacedDigit()
                        Spacer(minLength: 4)
                        Text(event.date, style: .time).foregroundStyle(SplashPalette.muted)
                    }.font(.system(size: 10))
                }
            }
        }
        .frame(maxWidth: .infinity, minHeight: 105, alignment: .topLeading)
        .padding(16).glassPanel(radius: 14)
    }

    private func heroes(_ live: LiveStatus) -> some View {
        HStack(spacing: 12) {
            HeroCard(
                title: L10n.string("live.decode"),
                value: rate(live.decodeTokensPerSecond),
                unit: L10n.string("live.caption.tokens_per_second"),
                systemImage: "bolt.fill",
                tint: SplashPalette.mint,
                note: peakNote(
                    "live.caption.peak_output",
                    live.peakDecodeTokensPerSecond
                ),
                history: model.decodeHistory
            )
            .equatable()
            HeroCard(
                title: L10n.string("live.prefill"),
                value: rate(live.prefillTokensPerSecond),
                unit: L10n.string("live.caption.tokens_per_second"),
                systemImage: "arrow.down.to.line",
                tint: SplashPalette.cyan,
                note: peakNote(
                    "live.caption.peak_input",
                    live.peakPrefillTokensPerSecond
                ),
                history: model.prefillHistory
            )
            .equatable()
            HeroCard(
                title: L10n.string("live.draft_acceptance"),
                value: percent(live.draftAcceptanceRate),
                unit: L10n.string("live.caption.draft_acceptance"),
                systemImage: "checkmark.seal.fill",
                tint: SplashPalette.violet,
                progress: live.draftAcceptanceRate,
                note: peakNote(
                    "live.caption.peak_acceptance",
                    live.peakDraftAcceptanceRate,
                    percent: true
                ),
                history: model.acceptanceHistory,
                chartMax: 100
            )
            .equatable()
        }
    }

    /// The title and the one live badge: what the engine is doing, and when the
    /// reading behind it was taken. The badge is its own view so the per-second
    /// timestamp costs one small re-render, not the board under it.
    private func header(_ live: LiveStatus) -> some View {
        PaneHeader(
            title: L10n.string("view.live")
        ) {
            if live.updated {
                LiveStageBadge(stage: model.stage, pollAt: { model.statusUpdatedAt })
            }
        }
    }

    private func serving(_ live: LiveStatus) -> [MetricCard] {
        let ready = live.ready
        let state = ready
            ? L10n.string("live.ready")
            : (model.phase == .starting ? L10n.string("live.starting") : L10n.string("live.not_ready"))
        let restarts = live.restarts > 0 ? L10n.format("live.restarts", live.restarts) : ""
        return [
            MetricCard(
                title: L10n.string("live.model"), value: live.modelID ?? "—",
                systemImage: "cube.fill", tint: SplashPalette.violet
            ),
            MetricCard(
                title: L10n.string("live.state"), value: state, caption: restarts,
                systemImage: "power", tint: ready ? SplashPalette.mint : SplashPalette.amber
            ),
            MetricCard(
                title: L10n.string("live.context"), value: tokens(live.contextTokens),
                caption: contextCaption,
                systemImage: "text.alignleft", tint: SplashPalette.blue
            ),
            MetricCard(
                title: L10n.string("live.speculation"),
                value: speculationLabel(live.speculationProvider),
                caption: speculationCaption(live),
                systemImage: "sparkles", tint: SplashPalette.violet
            ),
        ]
    }

    /// The context the engine serves, with the panel's own setting beside it:
    /// the card's figure is what the engine opened with, which is the smaller
    /// of that setting and what the model's memory allows.
    private var contextCaption: String {
        let configured = model.maxContext.trimmingCharacters(in: .whitespaces)
        guard !configured.isEmpty else { return "" }
        return L10n.format("live.caption.context_setting", configured)
    }

    /// The request counters as a few blocks rather than a dozen: what was asked
    /// and what came of it, what is queued, what is held back. Each of the two
    /// failure and waiting kinds is folded into the block it belongs to, with
    /// its own share as the caption, so the board stays readable while no count
    /// is lost.
    private func requests(_ live: LiveStatus) -> [MetricCard] {
        let outcomes = L10n.format(
            "live.caption.outcomes", live.completed, live.cancelled, live.failed
        )
        let failures = L10n.format(
            "live.caption.failure_kinds", live.capacityFailures, live.metalFailures
        )
        let waits = L10n.format(
            "live.caption.wait_kinds", live.waitingMemory, live.waitingConcurrency, live.suspended
        )
        return [
            MetricCard(title: L10n.string("live.submitted"), value: "\(live.submitted)",
                       caption: outcomes,
                       systemImage: "arrow.up.circle.fill", tint: SplashPalette.blue),
            MetricCard(title: L10n.string("live.failed"),
                       value: "\(live.failed)",
                       caption: failures,
                       systemImage: "xmark.octagon.fill", tint: SplashPalette.rose),
            MetricCard(title: L10n.string("live.pending"), value: "\(live.pending) / \(live.pendingLimit)",
                       caption: L10n.string("live.caption.queue"),
                       systemImage: "hourglass", tint: SplashPalette.violet,
                       progress: live.pendingLimit > 0
                           ? Double(live.pending) / Double(live.pendingLimit) : nil),
            MetricCard(title: L10n.string("live.waiting"), value: "\(live.waiting)",
                       caption: waits,
                       systemImage: "clock.fill", tint: SplashPalette.amber),
        ]
    }

    /// Memory in four blocks: what the engine holds against the budget it is
    /// held to, that budget, the Metal address space whose weight pages the
    /// host may reclaim, and the SSD cache. The budget names the panel's own
    /// `--max-memory` when it sets one, and says so, so a card never hides
    /// whether the limit shown is the configured one or the automatic plan's;
    /// the held card keeps the peak in its bar's note, which the figure and
    /// the budget alone cannot show.
    private func memory(_ live: LiveStatus) -> [MetricCard] {
        let limit = live.configuredMemoryLimitBytes ?? live.governorLimitBytes
        let held = share(live.physicalBytes, of: limit)
        let peak = live.peakPhysicalBytes ?? live.peakBytes
        let limitCaption = live.configuredMemoryLimitBytes != nil
            ? L10n.string("live.caption.limit_configured")
            : L10n.string("live.caption.limit_automatic")
        return [
            MetricCard(title: L10n.string("live.physical_memory"),
                       value: bytes(live.physicalBytes),
                       caption: L10n.string("live.physical_memory_caption"),
                       systemImage: "cpu", tint: SplashPalette.mint,
                       progress: held.value,
                       progressCaption: heldNote(held.caption, peak)),
            MetricCard(title: L10n.string("live.memory_limit"),
                       value: bytes(limit),
                       caption: limitCaption,
                       systemImage: "memorychip", tint: SplashPalette.blue),
            MetricCard(title: L10n.string("live.current_memory"), value: bytes(live.currentBytes),
                       caption: L10n.string("live.current_memory_caption"),
                       systemImage: "square.stack.3d.up.fill", tint: SplashPalette.violet),
            MetricCard(title: L10n.string("live.weights"),
                       value: weightsState(live),
                       caption: weightsCaption(live),
                       systemImage: live.weightsRestoring ? "arrow.down.circle.fill"
                           : (live.weightsReleased ? "moon.zzz.fill" : "lock.fill"),
                       tint: live.weightsRestoring ? SplashPalette.blue
                           : (live.weightsReleased ? SplashPalette.amber : SplashPalette.mint)),
            MetricCard(title: L10n.string("live.disk_cache"),
                       value: disk(live.diskUsedBytes, live.diskCapacityBytes),
                       caption: diskCacheCaption(live),
                       systemImage: "internaldrive.fill", tint: SplashPalette.cyan,
                       progress: share(live.diskUsedBytes, of: live.diskCapacityBytes).value),
        ]
    }

    /// The disk cache's own line: what the panel's switch does to it, since a
    /// tier that is off reports no capacity and the figures alone would read
    /// as a cache that is empty rather than one that is not used.
    private func diskCacheCaption(_ live: LiveStatus) -> String {
        if !model.global.diskCache { return L10n.string("live.caption.disk_cache_off") }
        let offload = idleOffloadCaption(live)
        return offload.isEmpty ? L10n.string("live.caption.disk_cache_on") : offload
    }

    private func caches(_ live: LiveStatus) -> [MetricCard] {
        return [
            MetricCard(title: L10n.string("live.hit_rate"), value: percent(live.cacheHitRate),
                       systemImage: "target", tint: SplashPalette.mint,
                       progress: live.cacheHitRate),
            MetricCard(title: L10n.string("live.kv_disk_hit"), value: percent(live.kvDiskHitRate),
                       caption: diskReuseCaption(live),
                       systemImage: "arrow.down.circle.fill", tint: SplashPalette.cyan,
                       progress: live.kvDiskHitRate),
            MetricCard(title: L10n.string("live.state_hit"), value: number(live.stateDiskHits),
                       systemImage: "arrow.triangle.2.circlepath", tint: SplashPalette.blue),
        ]
    }

    /// How the engine's answers feel, from the native latency histograms:
    /// time to first token and the gap between tokens, each with the tail the
    /// median hides.
    private func latency(_ live: LiveStatus) -> [MetricCard] {
        [
            MetricCard(
                title: L10n.string("live.ttft"),
                value: milliseconds(live.ttftP50Milliseconds),
                unit: "ms",
                caption: latencyCaption(p95: live.ttftP95Milliseconds, samples: live.ttftSamples),
                systemImage: "timer",
                tint: SplashPalette.violet
            ),
            MetricCard(
                title: L10n.string("live.itl"),
                value: milliseconds(live.itlP50Milliseconds),
                unit: "ms",
                caption: latencyCaption(p95: live.itlP95Milliseconds, samples: live.itlSamples),
                systemImage: "waveform.path.ecg",
                tint: SplashPalette.cyan
            ),
        ]
    }
}

/// One tab of the live board: its icon, its name, and the queue's count while
/// requests wait, with the hover and selection chrome the rest of the app uses.
private struct LiveTabButton: View {
    let title: String
    let systemImage: String
    let tint: Color
    let selected: Bool
    var badge: Int?
    let action: () -> Void

    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 7) {
                Image(systemName: systemImage)
                    .font(.system(size: 11, weight: .semibold))
                Text(title)
                    .font(.system(size: 11.5, weight: selected ? .semibold : .medium))
                if let badge {
                    Text("\(badge)")
                        .font(.system(size: 9, weight: .bold, design: .rounded))
                        .monospacedDigit()
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1.5)
                        .background(
                            selected ? Color.white.opacity(0.22) : tint.opacity(0.16),
                            in: Capsule()
                        )
                        .foregroundStyle(selected ? .white : tint)
                }
                if selected {
                    Circle()
                        .fill(tint)
                        .frame(width: 4, height: 4)
                }
            }
            .foregroundStyle(selected ? .white : SplashPalette.muted)
            .padding(.horizontal, 13)
            .padding(.vertical, 8)
            .background(
                // A flat tint fill rather than a gradient: the selected tab
                // changes a few times a minute, and a gradient fill would
                // blend an extra layer for a two-state button.
                selected
                    ? AnyShapeStyle(tint.opacity(0.85))
                    : AnyShapeStyle(hovering ? SplashPalette.surface.opacity(0.45) : Color.clear),
                in: Capsule()
            )
            .overlay(
                Capsule().strokeBorder(
                    selected ? tint.opacity(0.5) : SplashPalette.border.opacity(0.45),
                    lineWidth: 0.8
                )
            )
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .onHover { hovering = $0 }
        .accessibilityLabel(title)
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}
