import SwiftUI

/// The operations page keeps the essentials visible and offers detailed
/// monitoring on demand.
struct OverviewPane: View {
    @EnvironmentObject private var model: AppModel
    let selection: Binding<RootView.Section>
    @State private var showDetails = true

    private var live: LiveStatus { model.live }
    private var available: Bool { live.updated }

    private var modelName: String {
        model.runningConfig?.displayName
            ?? model.live.modelID.map(ServerSettings.reportedModelName)
            ?? model.activeConfig?.displayName
            ?? L10n.string("models.none")
    }
    private var endpoint: String { "http://127.0.0.1:\(model.global.port)/v1" }
    private var memoryLimit: UInt64? {
        live.configuredMemoryLimitBytes ?? live.governorLimitBytes
    }
    private var hottest: Double? {
        TemperatureGroup.hottest(live.temperatures)?.celsius
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                masthead
                engineCard
                if available {
                    DisclosureGroup(L10n.string("overview.details"), isExpanded: $showDetails) {
                        VStack(alignment: .leading, spacing: 18) {
                            statusCard
                            throughputCard
                            resourcesCard
                        }
                        .padding(.top, 12)
                    }
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(SplashPalette.ink)
                } else {
                    waitingState
                }
            }
            .padding(.horizontal, Theme.pagePadding)
            .padding(.vertical, 22)
            .frame(maxWidth: 1080, alignment: .leading)
            .frame(maxWidth: .infinity, alignment: .topLeading)
        }
        .background(Color.clear)
    }

    // MARK: - Masthead

    private var masthead: some View {
        HStack(alignment: .center, spacing: 16) {
            VStack(alignment: .leading, spacing: 4) {
                Text(L10n.string("overview.eyebrow").uppercased())
                    .font(.system(size: 9, weight: .bold))
                    .tracking(1.8)
                    .foregroundStyle(SplashPalette.mint)
                Text(L10n.string("view.overview"))
                    .font(.system(size: 32, weight: .bold, design: .rounded))
                    .tracking(-0.7)
                    .foregroundStyle(SplashPalette.ink)
                    .lineLimit(1)
                Text(L10n.string("overview.subtitle"))
                    .font(.system(size: 12))
                    .foregroundStyle(SplashPalette.muted)
                    .lineLimit(1)
                    .minimumScaleFactor(0.8)
            }

            Spacer(minLength: 10)

            if available {
                LiveStageBadge(stage: model.stage, pollAt: { model.statusUpdatedAt })
            }

            Button {
                model.isRunning ? model.stop() : model.start()
            } label: {
                HStack(spacing: 7) {
                    Image(systemName: model.isRunning ? "stop.fill" : "play.fill")
                        .font(.system(size: 10, weight: .bold))
                    Text(L10n.string(model.isRunning ? "overview.stop" : "overview.start"))
                        .font(.system(size: 12, weight: .semibold))
                }
                .foregroundStyle(.white)
                .padding(.horizontal, 14)
                .padding(.vertical, 9)
                .background(
                    model.isRunning
                        ? LinearGradient(colors: [SplashPalette.rose, Color(red: 0.86, green: 0.22, blue: 0.30)],
                                         startPoint: .topLeading, endPoint: .bottomTrailing)
                        : LinearGradient(colors: [SplashPalette.blue, SplashPalette.cyan],
                                         startPoint: .topLeading, endPoint: .bottomTrailing),
                    in: Capsule()
                )
                .overlay(Capsule().strokeBorder(.white.opacity(0.18), lineWidth: 0.8))
                .shadow(color: .black.opacity(0.16), radius: 7, y: 3)
            }
            .buttonStyle(.plain)
            .disabled(model.isBusy || (!model.isRunning && !model.canStart))
            .opacity(model.isBusy || (!model.isRunning && !model.canStart) ? 0.55 : 1)
        }
    }

    // MARK: - Engine identity

    private var engineCard: some View {
        VStack(spacing: 0) {
            engineHeader
                .padding(18)
            if available {
                boardDivider
                summaryRow
            }
        }
        .background {
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .fill(SplashPalette.surfaceRaised)
                .overlay(alignment: .leading) {
                    LinearGradient(
                        colors: [SplashPalette.mint.opacity(0.10), .clear],
                        startPoint: .leading,
                        endPoint: .trailing
                    )
                    .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
                }
        }
        .overlay {
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .strokeBorder(SplashPalette.border.opacity(0.8), lineWidth: 0.8)
        }
        .shadow(color: .black.opacity(0.06), radius: 10, y: 4)
    }

    private var engineHeader: some View {
        HStack(alignment: .center, spacing: 15) {
            ZStack {
                RoundedRectangle(cornerRadius: 13, style: .continuous)
                    .fill(
                        LinearGradient(
                            colors: [SplashPalette.mint.opacity(0.24), SplashPalette.cyan.opacity(0.10)],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        )
                    )
                RoundedRectangle(cornerRadius: 13, style: .continuous)
                    .strokeBorder(SplashPalette.mint.opacity(0.32), lineWidth: 0.8)
                Image(systemName: "cube.fill")
                    .font(.system(size: 20, weight: .semibold))
                    .foregroundStyle(SplashPalette.mint)
            }
            .frame(width: 48, height: 48)

            VStack(alignment: .leading, spacing: 5) {
                HStack(spacing: 7) {
                    StatusBeacon(
                        color: model.isRunning ? stageColor(model.stage) : SplashPalette.muted,
                        active: model.isRunning
                    )
                    Text(model.statusText)
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(SplashPalette.ink)
                        .lineLimit(1)
                    if model.isRunning {
                        Text(verbatim: "·")
                            .foregroundStyle(SplashPalette.faint)
                        Text(model.stage.title)
                            .font(.system(size: 10, weight: .semibold))
                            .foregroundStyle(stageColor(model.stage))
                    }
                    if model.isRunning && !available {
                        Pill(text: L10n.string("overview.waiting_data"), tint: SplashPalette.amber)
                    }
                    if available, live.restarts > 0 {
                        Pill(text: L10n.format("live.restarts", live.restarts), tint: SplashPalette.amber)
                    }
                }

                Text(modelName)
                    .font(.system(size: 20, weight: .bold, design: .rounded))
                    .tracking(-0.2)
                    .lineLimit(1)
                    .truncationMode(.middle)

                HStack(spacing: 9) {
                    Text(endpoint)
                        .font(.system(size: 10.5, design: .monospaced))
                        .foregroundStyle(SplashPalette.muted)
                    Button {
                        model.copyToClipboard(endpoint)
                    } label: {
                        Image(systemName: "doc.on.doc")
                            .font(.system(size: 9, weight: .semibold))
                            .foregroundStyle(SplashPalette.muted)
                    }
                    .buttonStyle(.plain)
                    .help(L10n.string("overview.copy_api"))
                    Text(verbatim: "·").foregroundStyle(SplashPalette.faint)
                    Label(tokens(live.contextTokens), systemImage: "text.alignleft")
                    Text(verbatim: "·").foregroundStyle(SplashPalette.faint)
                    Label(speculationLabel(live.hasDraft), systemImage: "sparkles")
                }
                .font(.system(size: 10))
                .foregroundStyle(SplashPalette.muted)
                .lineLimit(1)
            }

            Spacer(minLength: 10)

            HStack(spacing: 18) {
                TimelineView(.periodic(from: .now, by: 1)) { _ in
                    engineMeta(
                        L10n.string("overview.uptime"),
                        model.uptimeText ?? "—"
                    )
                }
                engineMeta(
                    L10n.string("overview.queue"),
                    available ? "\(live.pending) / \(live.pendingLimit)" : "—"
                )
                Button {
                    selection.wrappedValue = .models
                } label: {
                    Image(systemName: "chevron.right")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundStyle(SplashPalette.faint)
                        .frame(width: 24, height: 24)
                        .background(SplashPalette.surface.opacity(0.45), in: Circle())
                        .overlay(Circle().strokeBorder(SplashPalette.border.opacity(0.45), lineWidth: 0.7))
                }
                .buttonStyle(.plain)
                .help(L10n.string("overview.view_models"))
            }
        }
    }

    private func engineMeta(_ title: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
                .font(.system(size: 8.5, weight: .semibold))
                .foregroundStyle(SplashPalette.faint)
            Text(value)
                .font(.system(size: 11.5, weight: .semibold, design: .rounded))
                .monospacedDigit()
                .foregroundStyle(SplashPalette.ink)
                .lineLimit(1)
        }
    }

    // MARK: - Status matrix

    private var summaryRow: some View {
        let readings = [
            throughputGroup.readings[0],
            throughputGroup.readings[1],
            requestGroup.readings[0],
            resourceGroup.readings[0],
            thermalGroup.readings[0],
        ] + (live.failed > 0 ? [requestGroup.readings[2]] : [])
        return VStack(alignment: .leading, spacing: 0) {
            TimelineView(.periodic(from: .now, by: 1)) { timeline in
                if live.statusStale || (model.statusUpdatedAt.map { timeline.date.timeIntervalSince($0) > 3 } ?? false) {
                    Pill(text: L10n.string("overview.stale"), tint: SplashPalette.amber)
                        .padding(.horizontal, 14)
                        .padding(.top, 10)
                }
            }
            StatusGroupView(group: StatusGroupData(
                id: "summary",
                title: L10n.string("overview.status"),
                systemImage: "gauge.with.dots.needle.50percent",
                tint: SplashPalette.mint,
                readings: readings
            ))
        }
        .padding(.bottom, 6)
    }

    private var statusCard: some View {
        VStack(spacing: 0) {
            statusHeader
            boardDivider
            statusMatrix
            if model.phase == .starting || live.requestActiveCount != nil {
                boardDivider
                requestBody
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .glassPanel(radius: 18)
    }

    private var statusHeader: some View {
        HStack(spacing: 10) {
            SectionLabel(
                title: L10n.string("overview.status"),
                systemImage: "gauge.with.dots.needle.50percent",
                tint: SplashPalette.mint
            )
            Spacer(minLength: 6)
            TimelineView(.periodic(from: .now, by: 1)) { timeline in
                let stale = live.statusStale
                    || (model.statusUpdatedAt.map { timeline.date.timeIntervalSince($0) > 3 } ?? false)
                HStack(spacing: 8) {
                    Pill(
                        text: L10n.string(stale ? "overview.stale" : "overview.live"),
                        tint: stale ? SplashPalette.amber : SplashPalette.mint
                    )
                    Text(L10n.string("overview.refresh"))
                        .font(.system(size: 9))
                        .foregroundStyle(SplashPalette.faint)
                }
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
    }

    private var statusMatrix: some View {
        ForEach(statusGroups.indices, id: \.self) { index in
            if index > 0 { boardDivider }
            StatusGroupView(group: statusGroups[index])
        }
    }

    private var boardDivider: some View {
        Rectangle()
            .fill(SplashPalette.hairline.opacity(0.55))
            .frame(height: 0.6)
            .padding(.horizontal, 16)
    }

    private var statusGroups: [StatusGroupData] {
        [throughputGroup, requestGroup, resourceGroup, thermalGroup]
    }

    private var throughputGroup: StatusGroupData {
        StatusGroupData(
            id: "throughput",
            title: L10n.string("overview.group.throughput"),
            systemImage: "bolt.fill",
            tint: SplashPalette.mint,
            readings: [
                StatusReading(
                    id: "output",
                    label: L10n.string("overview.metric.output"),
                    value: rate(live.currentDecodeTokensPerSecond ?? live.decodeTokensPerSecond),
                    unit: "tok/s",
                    caption: averagePeak(live.decodeTokensPerSecond, live.peakDecodeTokensPerSecond),
                    systemImage: "bolt.fill",
                    tint: SplashPalette.mint
                ),
                StatusReading(
                    id: "input",
                    label: L10n.string("live.prefill"),
                    value: rate(live.currentPrefillTokensPerSecond ?? live.prefillTokensPerSecond),
                    unit: "tok/s",
                    caption: averagePeak(live.prefillTokensPerSecond, live.peakPrefillTokensPerSecond),
                    systemImage: "arrow.down.to.line",
                    tint: SplashPalette.cyan
                ),
                StatusReading(
                    id: "ttft",
                    label: L10n.string("live.ttft"),
                    value: milliseconds(live.ttftP50Milliseconds),
                    unit: "ms",
                    caption: latencyCaption(p95: live.ttftP95Milliseconds, samples: live.ttftSamples),
                    systemImage: "timer",
                    tint: SplashPalette.violet
                ),
                StatusReading(
                    id: "itl",
                    label: L10n.string("live.itl"),
                    value: milliseconds(live.itlP50Milliseconds),
                    unit: "ms",
                    caption: latencyCaption(p95: live.itlP95Milliseconds, samples: live.itlSamples),
                    systemImage: "waveform.path.ecg",
                    tint: SplashPalette.cyan
                ),
            ]
        )
    }

    private var requestGroup: StatusGroupData {
        let active = live.requestActiveCount ?? live.activeRequests.count
        let limit = live.requestActiveLimit ?? 0
        return StatusGroupData(
            id: "requests",
            title: L10n.string("overview.group.requests"),
            systemImage: "tray.full.fill",
            tint: SplashPalette.violet,
            readings: [
                StatusReading(
                    id: "active",
                    label: L10n.string("overview.metric.active"),
                    value: "\(active)",
                    unit: limit > 0 ? "/ \(limit)" : "",
                    caption: L10n.format("overview.caption.active", live.pending, live.waiting),
                    systemImage: "circle.dotted",
                    tint: SplashPalette.violet,
                    progress: limit > 0 ? Double(active) / Double(limit) : nil
                ),
                StatusReading(
                    id: "submitted",
                    label: L10n.string("live.submitted"),
                    value: number(live.submitted),
                    caption: L10n.format(
                        "live.caption.outcomes", live.completed, live.cancelled, live.failed
                    ),
                    systemImage: "arrow.up.circle.fill",
                    tint: SplashPalette.blue
                ),
                StatusReading(
                    id: "failed",
                    label: L10n.string("live.failed"),
                    value: number(live.failed),
                    caption: L10n.format(
                        "live.caption.failure_kinds", live.capacityFailures, live.metalFailures
                    ),
                    systemImage: "xmark.octagon.fill",
                    tint: SplashPalette.rose
                ),
                StatusReading(
                    id: "waiting",
                    label: L10n.string("live.waiting"),
                    value: number(live.waiting),
                    caption: L10n.format(
                        "live.caption.wait_kinds",
                        live.waitingMemory,
                        live.waitingConcurrency,
                        live.suspended
                    ),
                    systemImage: "clock.fill",
                    tint: SplashPalette.amber
                ),
            ]
        )
    }

    private var resourceGroup: StatusGroupData {
        let held = share(live.physicalBytes, of: memoryLimit)
        let cacheCaption = L10n.format(
            "overview.caption.cache",
            percent(live.kvDiskHitRate),
            number(live.stateDiskHits)
        )
        let diskCaption = live.diskCapacityBytes.map {
            L10n.format("overview.caption.disk_quota", bytes($0))
        } ?? ""
        return StatusGroupData(
            id: "resources",
            title: L10n.string("overview.group.resources"),
            systemImage: "memorychip.fill",
            tint: SplashPalette.blue,
            readings: [
                StatusReading(
                    id: "memory",
                    label: L10n.string("live.physical_memory"),
                    value: bytes(live.physicalBytes),
                    caption: budgetPeak(live.peakPhysicalBytes),
                    systemImage: "memorychip.fill",
                    tint: SplashPalette.mint,
                    progress: held.value
                ),
                StatusReading(
                    id: "cpu",
                    label: L10n.string("overview.metric.cpu"),
                    value: live.systemCPUPercent.map { String(format: "%.0f%%", $0) } ?? "—",
                    caption: L10n.string("overview.caption.system_cpu"),
                    systemImage: "cpu",
                    tint: SplashPalette.violet
                ),
                StatusReading(
                    id: "disk",
                    label: L10n.string("live.disk_cache"),
                    value: bytes(live.diskUsedBytes),
                    caption: diskCaption,
                    systemImage: "internaldrive.fill",
                    tint: SplashPalette.cyan,
                    progress: share(live.diskUsedBytes, of: live.diskCapacityBytes).value
                ),
                StatusReading(
                    id: "cache",
                    label: L10n.string("overview.metric.cache_hit"),
                    value: percent(live.cacheHitRate),
                    caption: cacheCaption,
                    systemImage: "target",
                    tint: SplashPalette.blue,
                    progress: live.cacheHitRate
                ),
            ]
        )
    }

    private var thermalGroup: StatusGroupData {
        let pressure = live.thermalState
        let pressureTitle = pressure?.title ?? "—"
        let temperatures = TemperatureGroup.allCases.compactMap { group in
            TemperatureGroup.peak(live.temperatures, in: group).map {
                "\(group.title) \(String(format: "%.0f", $0))"
            }
        }
        let temperatureCaption = temperatures.isEmpty
            ? L10n.string("thermal.unavailable")
            : temperatures.joined(separator: " · ")
        let fan = live.fanSpeeds.max()
        let fanCaption: String = {
            guard live.fansAvailable, fan != nil else {
                return L10n.string("thermal.no_fans")
            }
            if let low = live.fanSpeeds.min(), let high = live.fanSpeeds.max(), live.fanSpeeds.count > 1 {
                return L10n.format("thermal.fan.range", live.fanSpeeds.count, low, high)
            }
            return L10n.format("thermal.fan.count", live.fanSpeeds.count)
        }()
        let effective = live.dutyPercent.flatMap { duty in
            live.thermalScale.map { duty * $0 }
        }
        let dutyCaption: String = {
            guard let duty = live.dutyPercent else { return "" }
            let effectiveValue = effective ?? duty
            return L10n.format(
                "overview.caption.duty",
                String(format: "%.0f%%", effectiveValue),
                live.pacedWaits ?? 0
            )
        }()
        var series: [StatusGroupSeries] = []
        if !model.temperatureHistory.isEmpty {
            series.append(StatusGroupSeries(
                id: "temperature-trend",
                label: L10n.string("overview.trend.temperature"),
                values: model.temperatureHistory,
                range: 30...100,
                tint: SplashPalette.amber
            ))
        }
        if live.fansAvailable, let peak = model.fanHistory.max(), peak > 0 {
            series.append(StatusGroupSeries(
                id: "fan-trend",
                label: L10n.string("overview.trend.fans"),
                values: model.fanHistory,
                range: 0...max(6000, peak * 1.1),
                tint: SplashPalette.cyan
            ))
        }
        return StatusGroupData(
            id: "thermal",
            title: L10n.string("overview.group.thermal"),
            systemImage: "thermometer.medium",
            tint: SplashPalette.amber,
            readings: [
                StatusReading(
                    id: "temperature",
                    label: L10n.string("overview.metric.temperature"),
                    value: hottest.map { String(format: "%.0f", $0) } ?? "—",
                    unit: hottest == nil ? "" : "°C",
                    caption: temperatureCaption,
                    systemImage: "thermometer.medium",
                    tint: hottest.map(heatTint) ?? SplashPalette.muted
                ),
                StatusReading(
                    id: "fans",
                    label: L10n.string("thermal.fans"),
                    value: fan.map { "\($0)" } ?? "—",
                    unit: fan == nil ? "" : "RPM",
                    caption: fanCaption,
                    systemImage: "fan.fill",
                    tint: fan == nil ? SplashPalette.muted : SplashPalette.cyan,
                    progress: fanUtilization(live)
                ),
                StatusReading(
                    id: "pressure",
                    label: L10n.string("thermal.pressure"),
                    value: pressureTitle,
                    caption: L10n.string("thermal.pressure.caption"),
                    systemImage: "thermometer.variable",
                    tint: thermalPressureTint(pressure)
                ),
                StatusReading(
                    id: "duty",
                    label: L10n.string("thermal.duty"),
                    value: live.dutyPercent.map { String(format: "%.0f%%", $0) } ?? "—",
                    caption: dutyCaption,
                    systemImage: "metronome.fill",
                    tint: SplashPalette.amber,
                    progress: live.dutyPercent.map { $0 / 100 }
                ),
            ],
            series: series
        )
    }

    private func averagePeak(_ average: Double?, _ peak: Double?) -> String {
        guard average != nil || peak != nil else { return "" }
        return L10n.format("overview.caption.avg_peak", rate(average), rate(peak))
    }

    private func budgetPeak(_ peak: UInt64?) -> String {
        guard memoryLimit != nil || peak != nil else { return "" }
        return L10n.format(
            "overview.caption.budget_peak",
            bytes(memoryLimit),
            bytes(peak)
        )
    }

    // MARK: - Requests

    @ViewBuilder private var requestBody: some View {
        VStack(alignment: .leading, spacing: 12) {
            if model.phase == .starting {
                LoadingProgressPanel(progress: model.loadingProgress, embedded: true)
                    .padding(.horizontal, 12)
                    .padding(.top, 12)
            }
            if let count = live.requestActiveCount {
                RequestProgressPanel(
                    active: live.activeRequests,
                    recent: live.recentRequests,
                    activeCount: count,
                    activeLimit: live.requestActiveLimit ?? 0,
                    embedded: true
                )
                .padding(.horizontal, 12)
                .padding(.top, 12)
            }
        }
        .padding(.bottom, 12)
    }

    // MARK: - Throughput and activity

    private var throughputCard: some View {
        ViewThatFits(in: .horizontal) {
            HStack(alignment: .top, spacing: 0) {
                rateChart
                columnDivider
                activityBody
                    .frame(width: 280)
            }
            VStack(alignment: .leading, spacing: 0) {
                rateChart
                boardDivider
                activityBody
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .glassPanel(radius: 18, tint: SplashPalette.mint, raised: true)
    }

    private var rateChart: some View {
        RateChartPanel(decode: model.decodeHistory, prefill: model.prefillHistory, embedded: true)
            .equatable()
            .frame(minWidth: 360, minHeight: 218)
    }

    private var activityBody: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                SectionLabel(
                    title: L10n.string("overview.recent_activity"),
                    systemImage: "bolt.horizontal.circle.fill",
                    tint: SplashPalette.violet
                )
                Spacer(minLength: 4)
                Button(L10n.string("overview.view_log")) {
                    selection.wrappedValue = .log
                }
                .buttonStyle(.borderless)
                .font(.system(size: 10))
                .foregroundStyle(SplashPalette.blue)
            }

            if model.recentEvents.isEmpty {
                Text(L10n.string("overview.no_activity"))
                    .font(.system(size: 11))
                    .foregroundStyle(SplashPalette.muted)
                    .padding(.vertical, 8)
                Spacer(minLength: 0)
            } else {
                ForEach(Array(model.recentEvents.suffix(4).reversed())) { event in
                    HStack(spacing: 7) {
                        Circle()
                            .fill(event.kind == .completed ? SplashPalette.mint : SplashPalette.amber)
                            .frame(width: 6, height: 6)
                        Text(L10n.string(
                            event.kind == .completed
                                ? "overview.request.completed"
                                : event.kind == .failed
                                    ? "overview.request.failed"
                                    : "overview.request.cancelled"
                        ))
                        .font(.system(size: 10))
                        .lineLimit(1)
                        if event.count > 1 {
                            Text("×\(event.count)")
                                .font(.system(size: 9, design: .monospaced))
                                .foregroundStyle(SplashPalette.faint)
                        }
                        Spacer(minLength: 4)
                        Text(event.date, style: .time)
                            .font(.system(size: 9, design: .monospaced))
                            .foregroundStyle(SplashPalette.faint)
                    }
                }
                Spacer(minLength: 0)
            }
        }
        .padding(15)
        .frame(maxWidth: .infinity, minHeight: 218, alignment: .topLeading)
    }

    // MARK: - Memory and clients

    private var resourcesCard: some View {
        ViewThatFits(in: .horizontal) {
            HStack(alignment: .top, spacing: 0) {
                memoryPanel
                    .frame(minWidth: 370, minHeight: 210)
                columnDivider
                clientsPanel
                    .frame(width: 270)
            }
            VStack(alignment: .leading, spacing: 0) {
                memoryPanel
                boardDivider
                clientsPanel
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .glassPanel(radius: 18)
    }

    private var memoryPanel: some View {
        MemoryPanel(live: live, history: model.memoryHistory, embedded: true)
            .equatable()
    }

    private var clientsPanel: some View {
        ClientsPanel(clients: model.connectedClients, embedded: true) {
            model.refreshConnectedClients()
        }
        .equatable()
    }

    private var columnDivider: some View {
        Rectangle()
            .fill(SplashPalette.hairline.opacity(0.55))
            .frame(width: 0.6)
            .frame(maxHeight: .infinity)
    }

    // MARK: - Waiting

    private var waitingState: some View {
        VStack(spacing: 13) {
            ZStack {
                Circle()
                    .fill(SplashPalette.mint.opacity(0.10))
                    .frame(width: 70, height: 70)
                Image(systemName: model.phase == .starting ? "hourglass" : "bolt.horizontal.circle")
                    .font(.system(size: 25, weight: .light))
                    .foregroundStyle(SplashPalette.mint)
            }
            Text(L10n.string("overview.waiting.title"))
                .font(.system(size: 18, weight: .semibold, design: .rounded))
            Text(L10n.string("overview.waiting.description"))
                .font(.system(size: 11.5))
                .foregroundStyle(SplashPalette.muted)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 360)
            if model.phase == .starting {
                LoadingProgressPanel(progress: model.loadingProgress)
                    .frame(maxWidth: 420)
                    .padding(.top, 2)
            } else if model.canStart {
                Button {
                    model.start()
                } label: {
                    Label(L10n.string("overview.start"), systemImage: "play.fill")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(.white)
                        .padding(.horizontal, 17)
                        .padding(.vertical, 8)
                        .background(SplashPalette.accentFill, in: Capsule())
                }
                .buttonStyle(.plain)
                .padding(.top, 2)
            }
        }
        .frame(maxWidth: .infinity, minHeight: 300)
        .padding(24)
        .glassPanel(radius: 18, tint: SplashPalette.mint)
    }
}

// MARK: - Matrix pieces

private struct StatusGroupData: Identifiable {
    let id: String
    let title: String
    let systemImage: String
    let tint: Color
    let readings: [StatusReading]
    var series: [StatusGroupSeries] = []
}

/// One minute of a thermal reading, drawn under the group's cells. The range
/// is per series: a temperature axis and a fan-RPM axis do not share a scale.
private struct StatusGroupSeries: Identifiable {
    let id: String
    let label: String
    let values: [Double]
    let range: ClosedRange<Double>
    let tint: Color
}

private struct StatusReading: Identifiable {
    let id: String
    let label: String
    let value: String
    var unit = ""
    var caption = ""
    let systemImage: String
    let tint: Color
    var progress: Double?
}

private struct StatusGroupView: View {
    let group: StatusGroupData

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .top, spacing: 12) {
                VStack(spacing: 4) {
                    Image(systemName: group.systemImage)
                        .font(.system(size: 10.5, weight: .bold))
                        .foregroundStyle(group.tint)
                    Text(group.title)
                        .font(.system(size: 9, weight: .bold))
                        .tracking(0.6)
                        .foregroundStyle(SplashPalette.muted)
                        .lineLimit(1)
                }
                .frame(width: 52, alignment: .leading)
                .padding(.top, 10)

                HStack(alignment: .top, spacing: 7) {
                    ForEach(group.readings) { reading in
                        StatusCell(reading: reading)
                    }
                }
            }

            if !group.series.isEmpty {
                HStack(spacing: 12) {
                    ForEach(group.series) { series in
                        StatusSpark(series: series)
                    }
                }
                .padding(.leading, 64)
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 9)
    }
}

/// The one-minute thermal history under the cells: a label, the newest value
/// and the curve itself.
private struct StatusSpark: View {
    let series: StatusGroupSeries

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 5) {
                Text(series.label)
                    .font(.system(size: 8.5, weight: .semibold))
                    .foregroundStyle(SplashPalette.faint)
                Spacer(minLength: 3)
                Text(series.values.last.map { String(format: "%.0f", $0) } ?? "—")
                    .font(.system(size: 8.5, weight: .semibold, design: .rounded).monospacedDigit())
                    .foregroundStyle(series.tint)
            }
            StatusSparkline(values: series.values, range: series.range, tint: series.tint)
                .frame(height: 20)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

private struct StatusSparkline: View {
    let values: [Double]
    let range: ClosedRange<Double>
    let tint: Color

    var body: some View {
        GeometryReader { proxy in
            let points = points(in: proxy.size)
            Path { path in
                guard let first = points.first else { return }
                path.move(to: first)
                for point in points.dropFirst() {
                    path.addLine(to: point)
                }
            }
            .stroke(
                tint.opacity(0.85),
                style: StrokeStyle(lineWidth: 1.2, lineCap: .round, lineJoin: .round)
            )
        }
    }

    private func points(in size: CGSize) -> [CGPoint] {
        let span = max(0.001, range.upperBound - range.lowerBound)
        if values.count == 1, let only = values.first {
            let y = y(only, in: size, span: span)
            return [CGPoint(x: 0, y: y), CGPoint(x: size.width, y: y)]
        }
        let step = size.width / CGFloat(max(1, values.count - 1))
        return values.enumerated().map { index, value in
            CGPoint(x: CGFloat(index) * step, y: y(value, in: size, span: span))
        }
    }

    private func y(_ value: Double, in size: CGSize, span: Double) -> CGFloat {
        let fraction = min(1, max(0, (value - range.lowerBound) / span))
        return size.height * CGFloat(1 - fraction)
    }
}

private struct StatusCell: View {
    let reading: StatusReading

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 4) {
                Image(systemName: reading.systemImage)
                    .font(.system(size: 8.5, weight: .bold))
                    .foregroundStyle(reading.tint)
                Text(reading.label)
                    .font(.system(size: 9, weight: .semibold))
                    .tracking(0.2)
                    .foregroundStyle(SplashPalette.muted)
                    .lineLimit(1)
                    .minimumScaleFactor(0.75)
                Spacer(minLength: 0)
            }

            HStack(alignment: .firstTextBaseline, spacing: 3) {
                Text(reading.value)
                    .font(.system(size: 17, weight: .bold, design: .rounded))
                    .monospacedDigit()
                    .foregroundStyle(SplashPalette.ink)
                    .lineLimit(1)
                    .minimumScaleFactor(0.6)
                if !reading.unit.isEmpty {
                    Text(reading.unit)
                        .font(.system(size: 8.5, weight: .medium))
                        .foregroundStyle(SplashPalette.faint)
                        .lineLimit(1)
                }
                Spacer(minLength: 0)
            }

            if let progress = reading.progress {
                Meter(fraction: progress, tint: reading.tint)
                    .frame(height: 3)
            }

            Text(reading.caption.isEmpty ? " " : reading.caption)
                .font(.system(size: 8.5))
                .foregroundStyle(SplashPalette.faint)
                .lineLimit(1)
                .minimumScaleFactor(0.7)
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 7)
        .frame(maxWidth: .infinity, minHeight: 72, alignment: .topLeading)
        .background(
            SplashPalette.surface.opacity(0.28),
            in: RoundedRectangle(cornerRadius: 9, style: .continuous)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 9, style: .continuous)
                .strokeBorder(SplashPalette.border.opacity(0.28), lineWidth: 0.6)
        )
    }
}
