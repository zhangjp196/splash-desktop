import SwiftUI

/// The sidebar: the brand and what it serves, the panes, and the server's
/// state and controls pinned beneath them.
struct Sidebar: View {
    @EnvironmentObject private var model: AppModel
    @Binding var selection: RootView.Section
    @Binding var showPalette: Bool

    var body: some View {
        VStack(spacing: 0) {
            brand
                .padding(.horizontal, 14)
                .padding(.top, 14)
                .padding(.bottom, 8)

            ScrollView {
                VStack(alignment: .leading, spacing: 2) {
                    groupLabel("navigation.workspace")
                    row(.overview)
                    row(.chat)
                    row(.models)
                    groupLabel("navigation.system")
                    row(.log)
                    row(.settings)
                    row(.about)
                }
                .padding(.horizontal, 10)
                .padding(.top, 4)
            }
            .scrollIndicators(.hidden)

            ServerControls()
        }
        .background(SplashPalette.sidebar)
        .foregroundStyle(SplashPalette.sidebarText)
        .overlay(alignment: .trailing) {
            Rectangle()
                .fill(Color.white.opacity(0.08))
                .frame(width: 1)
        }
    }
    private var brand: some View {
        HStack(spacing: 10) {
            BrandMark(size: 34)
            VStack(alignment: .leading, spacing: 1) {
                Text(verbatim: "Splash")
                    .font(.system(size: 17, weight: .bold, design: .rounded))
                    .tracking(-0.3)
                Text(verbatim: model.runningConfig?.displayName
                     ?? model.activeConfig?.displayName
                     ?? model.live.modelID.map(ServerSettings.reportedModelName)
                     ?? L10n.string("models.none"))
                    .font(.system(size: 9.5, weight: .medium))
                    .foregroundStyle(SplashPalette.sidebarMuted)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
            Spacer(minLength: 0)
            Button {
                showPalette = true
            } label: {
                Image(systemName: "command")
                    .font(.system(size: 10.5, weight: .semibold))
                    .foregroundStyle(SplashPalette.muted)
                    .frame(width: 25, height: 23)
                    .background(SplashPalette.surface.opacity(0.5), in: RoundedRectangle(cornerRadius: 7, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 7, style: .continuous)
                            .strokeBorder(SplashPalette.border.opacity(0.5), lineWidth: 0.7)
                    )
            }
            .buttonStyle(.plain)
        }
    }

    @State private var hovered: RootView.Section?

    /// The light a row carries on its left: what its pane's subject is doing.
    /// Running breathes, a stopped engine holds a steady red, and a pane with
    /// no live state behind it carries no light at all.
    private struct RowStatus {
        var color: Color
        /// Whether the light breathes, which it does only while work moves.
        var pulsing: Bool

        static let running = RowStatus(color: SplashPalette.green, pulsing: false)
        static let working = RowStatus(color: SplashPalette.amber, pulsing: true)
        static let streaming = RowStatus(color: SplashPalette.green, pulsing: true)
        /// Stopped holds still: a light that pulses reads as work in flight.
        static let stopped = RowStatus(color: SplashPalette.rose, pulsing: false)
        static let failed = RowStatus(color: SplashPalette.rose, pulsing: true)
    }

    private func status(for section: RootView.Section) -> RowStatus? {
        switch section {
        case .overview:
            switch model.phase {
            case .ready: return model.stage == .idle ? .running : .streaming
            case .starting, .stopping: return .working
            case .failed: return .failed
            case .idle: return .stopped
            }
        case .chat:
            // The conversation is only as live as the requests behind it.
            guard model.phase == .ready else {
                return model.phase == .starting ? .working : .stopped
            }
            return model.stage == .idle ? .running : .streaming
        case .models:
            guard model.phase == .ready else {
                return model.phase == .starting ? .working : .stopped
            }
            return .running
        case .log:
            switch model.phase {
            case .ready: return .running
            case .starting, .stopping: return .working
            case .failed: return .failed
            case .idle: return .stopped
            }
        case .settings, .about:
            return nil
        }
    }

    private func row(_ section: RootView.Section) -> some View {
        let active = selection == section
        let light = status(for: section)
        return Button {
            selection = section
        } label: {
            HStack(spacing: 9) {
                // The status column sits at the rail's own edge, so every row's
                // light lines up under the one above it and the column reads as
                // one strip of state rather than as part of each label.
                Group {
                    if let light {
                        StatusBeacon(color: light.color, active: true, pulsing: light.pulsing)
                    } else {
                        Color.clear
                    }
                }
                .frame(width: 14, height: 14)
                .scaleEffect(0.82)

                Image(systemName: section.systemImage)
                    .font(.system(size: 11.5, weight: .semibold))
                    .frame(width: 18)
                    .foregroundStyle(active ? SplashPalette.sidebarMint : SplashPalette.sidebarMuted)
                Text(section.title)
                    .font(.system(size: 12.5, weight: active ? .semibold : .regular))
                    .foregroundStyle(active ? SplashPalette.sidebarMint : SplashPalette.sidebarMuted)
                Spacer(minLength: 0)
            }
            .padding(.leading, 6)
            .padding(.trailing, 10)
            .padding(.vertical, 7)
            .background {
                if active {
                    RoundedRectangle(cornerRadius: 9, style: .continuous)
                        .fill(SplashPalette.sidebarSurface)
                } else if hovered == section {
                    RoundedRectangle(cornerRadius: 9, style: .continuous)
                        .fill(Color.white.opacity(0.045))
                }
            }
            .overlay(alignment: .leading) {
                if active {
                    Capsule()
                        .fill(SplashPalette.sidebarMint)
                        .frame(width: 2.5, height: 14)
                        .offset(x: 2)
                }
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .keyboardShortcut(section.shortcut, modifiers: .command)
        .onHover { inside in
            if inside { hovered = section }
            else if hovered == section { hovered = nil }
        }
        .animation(.easeOut(duration: 0.14), value: active)
        .animation(.easeOut(duration: 0.14), value: hovered)
    }

    private func groupLabel(_ key: String) -> some View {
        Text(L10n.string(key).uppercased())
            .font(.system(size: 9, weight: .bold))
            .tracking(1.4)
            .foregroundStyle(SplashPalette.sidebarMuted.opacity(0.78))
            .padding(.horizontal, 10)
            .padding(.top, 14)
            .padding(.bottom, 4)
    }
}

/// The running state and the primary actions, pinned under the sidebar.
private struct ServerControls: View {
    @EnvironmentObject private var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                // The card's own light: a running server breathes its stage
                // colour, a held or stopped one burns a steady red so the state
                // is read at rest rather than pulsing as if still working.
                StatusBeacon(
                    color: indicator,
                    active: true,
                    pulsing: model.phase == .starting || model.phase == .stopping
                        || (model.phase == .ready && model.stage != .idle)
                )
                VStack(alignment: .leading, spacing: 1) {
                    Text(model.statusText)
                        .font(.system(size: 10.5, weight: .semibold))
                        .lineLimit(1)
                        .truncationMode(.tail)
                    HStack(spacing: 5) {
                        // The uptime ticks on a clock of its own: the model
                        // no longer publishes every second (an idle engine
                        // must not wake the whole interface), so this line
                        // re-reads the running time on a one-second
                        // TimelineView instead.
                        TimelineView(.periodic(from: .now, by: 1)) { _ in
                            if let uptime = model.uptimeText {
                                Text(L10n.format("sidebar.uptime", uptime))
                            } else {
                                Text(model.phase == .idle ? L10n.string("sidebar.offline") : L10n.string("sidebar.working"))
                            }
                        }
                        if let tokens = model.contextTokens, model.phase == .ready {
                            Text(verbatim: "·")
                            Text(L10n.format("sidebar.context", tokens.formatted()))
                        }
                    }
                    .font(.system(size: 9, design: .monospaced))
                    .foregroundStyle(SplashPalette.sidebarMuted)
                    .lineLimit(1)
                }
                Spacer(minLength: 4)
            }

            Text(modelName)
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(SplashPalette.sidebarText)
                .lineLimit(1)
                .truncationMode(.middle)

            if model.phase == .ready && model.live.updated {
                HStack(spacing: 0) {
                    rateCell(
                        L10n.string("sidebar.input_speed"),
                        model.live.displayedPrefillTokensPerSecond,
                        SplashPalette.cyan
                    )
                    Rectangle().fill(Color.white.opacity(0.12)).frame(width: 1, height: 26)
                    rateCell(
                        L10n.string("sidebar.output_speed"),
                        model.live.displayedDecodeTokensPerSecond,
                        SplashPalette.blue
                    )
                }
                .padding(.vertical, 5)
                .background(Color.white.opacity(0.045), in: RoundedRectangle(cornerRadius: 9, style: .continuous))

                Text(L10n.format("sidebar.activity", activeCount, model.live.pending, memoryText))
                    .font(.system(size: 9, design: .monospaced))
                    .foregroundStyle(SplashPalette.sidebarMuted)
                    .lineLimit(1)
                    .minimumScaleFactor(0.85)
            }

            if model.isRunning {
                Button(role: .destructive) {
                    model.stop()
                } label: {
                    powerLabel(
                        L10n.string("stop"),
                        systemImage: "stop.fill",
                        colors: [SplashPalette.rose, Color(red: 0.9, green: 0.25, blue: 0.32)]
                    )
                }
                .buttonStyle(.plain)
                .disabled(model.phase == .stopping)

                HStack(spacing: 6) {
                    smallButton("safari.fill", title: L10n.string("open.in.browser")) {
                        model.openInBrowser()
                    }
                    .disabled(model.phase != .ready)
                    smallButton("doc.on.doc.fill", title: L10n.string("menu.copy_api")) {
                        model.copyToClipboard(model.apiBaseURL)
                    }
                }
            } else {
                Button {
                    model.start()
                } label: {
                    powerLabel(
                        L10n.string("start"),
                        systemImage: "play.fill",
                        colors: [SplashPalette.blue, SplashPalette.cyan]
                    )
                }
                .buttonStyle(.plain)
                .disabled(!model.canStart)
                .keyboardShortcut(.return, modifiers: .command)
            }
        }
        .padding(12)
        .background {
            // The rail keeps its deep navy in both appearances, so this card
            // cannot use the adaptive glass panel: its white text would sit on
            // a white card in light mode.
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .fill(Color.white.opacity(0.06))
                .overlay {
                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                        .fill(indicator.opacity(0.055))
                }
        }
        .overlay {
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .strokeBorder(Color.white.opacity(0.11), lineWidth: 0.8)
        }
        .shadow(color: .black.opacity(0.18), radius: 10, y: 4)
        .padding(.horizontal, 12)
        .padding(.bottom, 12)
        .animation(.easeOut(duration: 0.2), value: model.phase)
    }

    private var modelName: String {
        model.runningConfig?.displayName
            ?? model.activeConfig?.displayName
            ?? model.live.modelID.map(ServerSettings.reportedModelName)
            ?? L10n.string("models.none")
    }

    private var activeCount: Int {
        model.live.requestActiveCount ?? model.live.activeRequests.count
    }

    private var memoryText: String {
        let limit = model.live.configuredMemoryLimitBytes ?? model.live.governorLimitBytes
        return "\(bytes(model.live.physicalBytes)) / \(bytes(limit))"
    }

    private func bytes(_ value: UInt64?) -> String {
        guard let value else { return "—" }
        return ByteCountFormatter.string(fromByteCount: Int64(value), countStyle: .memory)
    }

    private func rateCell(_ title: String, _ value: Double?, _ tint: Color) -> some View {
        VStack(spacing: 1) {
            Text(title)
                .font(.system(size: 8.5, weight: .semibold))
                .tracking(0.1)
                .foregroundStyle(SplashPalette.sidebarMuted)
                .lineLimit(1)
                .minimumScaleFactor(0.75)
            Text(value.map { String(format: "%.1f", $0) } ?? "—")
                .font(.system(size: 13, weight: .bold, design: .rounded))
                .monospacedDigit()
                .foregroundStyle(tint)
                .lineLimit(1)
        }
        .frame(maxWidth: .infinity)
    }

    private func powerLabel(_ title: String, systemImage: String, colors: [Color]) -> some View {
        HStack(spacing: 7) {
            Image(systemName: systemImage)
                .font(.system(size: 10, weight: .bold))
            Text(title)
                .font(.system(size: 12, weight: .semibold))
            Spacer(minLength: 4)
            Image(systemName: "arrow.right")
                .font(.system(size: 9, weight: .bold))
                .opacity(0.65)
        }
        .foregroundStyle(.white)
        .padding(.horizontal, 12)
        .padding(.vertical, 9)
        .frame(maxWidth: .infinity)
        .background(
            LinearGradient(colors: colors, startPoint: .topLeading, endPoint: .bottomTrailing),
            in: RoundedRectangle(cornerRadius: 10, style: .continuous)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .strokeBorder(.white.opacity(0.2), lineWidth: 0.8)
        )
        .contentShape(Rectangle())
    }

    private func smallButton(_ systemImage: String, title: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Label(title, systemImage: systemImage)
                .labelStyle(.iconOnly)
                .font(.system(size: 10.5, weight: .semibold))
                .foregroundStyle(SplashPalette.sidebarMuted)
                .frame(maxWidth: .infinity)
                .frame(height: 25)
                .background(Color.white.opacity(0.05), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .strokeBorder(Color.white.opacity(0.10), lineWidth: 0.7)
                )
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    /// The card's light: green served, amber while a launch or a stop is in
    /// flight, and red both for a failure and for a server that is simply
    /// stopped — off is a state worth seeing, not an absence of one.
    private var indicator: Color {
        switch model.phase {
        case .ready: return SplashPalette.green
        case .starting, .stopping: return SplashPalette.amber
        case .failed: return SplashPalette.rose
        case .idle: return SplashPalette.rose
        }
    }
}
