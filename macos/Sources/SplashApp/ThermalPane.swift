import SwiftUI

/// The three thermal choices. Both smart modes adapt their prefill duty from
/// live fan, temperature and macOS pressure readings; system default leaves
/// pacing to macOS.
enum ThermalRung: String, CaseIterable, Identifiable {
    case smartOne, smartTwo, auto

    var id: String { rawValue }
    var isSmart: Bool { self != .auto }

    var title: String {
        switch self {
        case .smartOne: return L10n.string("thermal.smart.one")
        case .smartTwo: return L10n.string("thermal.smart.two")
        case .auto: return L10n.string("thermal.auto")
        }
    }

    var subtitle: String {
        switch self {
        case .smartOne: return L10n.string("thermal.smart.one.caption")
        case .smartTwo: return L10n.string("thermal.smart.two.caption")
        case .auto: return L10n.string("thermal.auto.caption")
        }
    }

    var systemImage: String {
        switch self {
        case .smartOne: return "leaf.fill"
        case .smartTwo: return "speedometer"
        case .auto: return "gearshape.2.fill"
        }
    }

    var tint: Color {
        switch self {
        case .smartOne: return SplashPalette.mint
        case .smartTwo: return SplashPalette.amber
        case .auto: return SplashPalette.cyan
        }
    }

    var fanShare: Double {
        switch self {
        case .smartOne: return 0.45
        case .smartTwo: return 0.70
        case .auto: return 1
        }
    }

    var ceiling: Double {
        switch self {
        case .smartOne: return 72
        case .smartTwo: return 92
        case .auto: return 100
        }
    }

    var floor: Double { 15 }
    var duty: Double? { self == .auto ? 100 : nil }
}

/// Settings › Thermal: the one preference that trades prompt speed for quiet.
/// It belongs here rather than on a page of its own because it is a property
/// of the Mac, not of the model being served. A change reaches a running engine
/// at once through `/v1/thermal`, so nothing needs a restart.
struct ThermalSettingsSection: View {
    @EnvironmentObject private var model: AppModel

    private var running: Bool { model.live.updated }
    private var marked: ThermalRung {
        guard running else { return model.thermalRung }
        return model.thermalRung.isSmart ? model.thermalRung : (model.engineRung ?? model.thermalRung)
    }
    private var hottest: Double? {
        TemperatureGroup.hottest(model.live.temperatures)?.celsius
    }
    private var fan: Int? { model.live.fanSpeeds.max() }

    var body: some View {
        EditorCard(
            title: L10n.string("thermal.ladder.title"),
            systemImage: "fan.fill",
            tint: SplashPalette.amber
        ) {
            Text(L10n.string("thermal.settings.description"))
                .font(.system(size: 11))
                .foregroundStyle(SplashPalette.muted)
                .fixedSize(horizontal: false, vertical: true)
                .padding(.top, 2)
                .padding(.bottom, 10)

            ThermalRungPicker(selected: marked) { model.setThermalRung($0) }

            rowDivider
            statusStrip

            if model.thermalRung.isSmart {
                HStack(spacing: 7) {
                    Image(systemName: pressureIcon(model.live.thermalState))
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(thermalPressureTint(model.live.thermalState))
                    Text(smartReason)
                        .font(.system(size: 10.5))
                        .foregroundStyle(SplashPalette.muted)
                        .lineLimit(1)
                    Spacer(minLength: 4)
                    Text(L10n.format("thermal.smart.target", Int(model.smartDuty().rounded())))
                        .font(.system(size: 10.5, weight: .semibold, design: .rounded).monospacedDigit())
                        .foregroundStyle(SplashPalette.blue)
                }
                .padding(.top, 8)
            }

            rowDivider

            HStack(spacing: 7) {
                Image(systemName: running ? "bolt.fill" : "moon.zzz.fill")
                    .font(.system(size: 10))
                    .foregroundStyle(running ? SplashPalette.mint : SplashPalette.muted)
                Text(L10n.string(running ? "thermal.applies" : "thermal.next_start"))
                    .font(.system(size: 10.5))
                    .foregroundStyle(SplashPalette.muted)
                Spacer(minLength: 4)
                Text(L10n.string("thermal.settings.readings_hint"))
                    .font(.system(size: 9.5))
                    .foregroundStyle(SplashPalette.faint)
                    .lineLimit(1)
            }
            .padding(.top, 8)

            if let error = model.thermalError {
                Label(error, systemImage: "exclamationmark.triangle.fill")
                    .font(.system(size: 10.5))
                    .foregroundStyle(SplashPalette.rose)
                    .padding(.top, 8)
            }
        }
    }

    private var statusStrip: some View {
        HStack(spacing: 0) {
            stat(
                L10n.string("thermal.settings.engine_duty"),
                model.engineDutyPercent.map { String(format: "%.0f%%", $0) } ?? "—",
                tint: SplashPalette.amber
            )
            statDivider
            stat(
                L10n.string("thermal.settings.thermal_state"),
                model.live.thermalState?.title ?? "—",
                tint: thermalPressureTint(model.live.thermalState)
            )
            statDivider
            stat(
                L10n.string("thermal.settings.hottest"),
                hottest.map { String(format: "%.0f °C", $0) } ?? "—",
                tint: hottest.map(heatTint) ?? SplashPalette.muted
            )
            statDivider
            stat(
                L10n.string("thermal.settings.fans"),
                fan.map { "\($0) RPM" } ?? "—",
                tint: fan == nil ? SplashPalette.muted : SplashPalette.cyan
            )
        }
        .padding(.vertical, 8)
        .padding(.horizontal, 6)
        .background(
            SplashPalette.surface.opacity(0.28),
            in: RoundedRectangle(cornerRadius: 10, style: .continuous)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .strokeBorder(SplashPalette.border.opacity(0.30), lineWidth: 0.6)
        )
        .padding(.top, 10)
    }

    private func stat(_ title: String, _ value: String, tint: Color) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
                .font(.system(size: 8.5, weight: .semibold))
                .foregroundStyle(SplashPalette.faint)
                .lineLimit(1)
            Text(value)
                .font(.system(size: 12, weight: .semibold, design: .rounded).monospacedDigit())
                .foregroundStyle(tint)
                .lineLimit(1)
                .minimumScaleFactor(0.75)
        }
        .padding(.horizontal, 8)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var statDivider: some View {
        Rectangle()
            .fill(SplashPalette.hairline.opacity(0.55))
            .frame(width: 0.6, height: 26)
    }

    private var rowDivider: some View {
        Rectangle()
            .fill(SplashPalette.hairline.opacity(0.55))
            .frame(height: 0.6)
    }

    private var smartReason: String {
        let live = model.live
        if live.thermalState == .critical { return L10n.string("thermal.reason.critical") }
        if live.thermalState == .serious { return L10n.string("thermal.reason.pressure") }
        if let hottest, hottest >= 75 { return L10n.string("thermal.reason.temperature") }
        if let share = fanUtilization(live), share >= model.thermalRung.fanShare {
            return L10n.string("thermal.reason.fans")
        }
        if live.thermalState == .fair { return L10n.string("thermal.reason.pressure") }
        if live.temperatures.isEmpty && (!live.fansAvailable || live.fanSpeeds.isEmpty) {
            return L10n.string("thermal.reason.unknown")
        }
        return L10n.string("thermal.reason.cool")
    }

    private func pressureIcon(_ pressure: ThermalPressure?) -> String {
        switch pressure {
        case .nominal: return "checkmark.circle.fill"
        case .fair: return "thermometer.medium"
        case .serious: return "thermometer.high"
        case .critical: return "exclamationmark.triangle.fill"
        case nil: return "waveform.path"
        }
    }
}

/// The ladder as three cards rather than a menu: the difference between quiet
/// and performance is worth a sentence, and the marked card is the state the
/// engine actually holds.
private struct ThermalRungPicker: View {
    let selected: ThermalRung
    let action: (ThermalRung) -> Void

    var body: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 8) {
                ForEach(ThermalRung.allCases) { rung in
                    ThermalRungCard(rung: rung, selected: selected == rung) {
                        action(rung)
                    }
                    .frame(minWidth: 148)
                }
            }
            VStack(spacing: 8) {
                ForEach(ThermalRung.allCases) { rung in
                    ThermalRungCard(rung: rung, selected: selected == rung) {
                        action(rung)
                    }
                }
            }
        }
    }
}

private struct ThermalRungCard: View {
    let rung: ThermalRung
    let selected: Bool
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(alignment: .top, spacing: 9) {
                Image(systemName: rung.systemImage)
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(selected ? rung.tint : SplashPalette.muted)
                    .frame(width: 25, height: 25)
                    .background(
                        (selected ? rung.tint : SplashPalette.muted).opacity(0.12),
                        in: RoundedRectangle(cornerRadius: 7, style: .continuous)
                    )
                VStack(alignment: .leading, spacing: 2) {
                    Text(rung.title)
                        .font(.system(size: 12, weight: selected ? .semibold : .regular))
                        .foregroundStyle(SplashPalette.ink)
                        .lineLimit(1)
                    Text(rung.subtitle)
                        .font(.system(size: 9.5))
                        .foregroundStyle(SplashPalette.muted)
                        .lineLimit(1)
                        .minimumScaleFactor(0.8)
                }
                Spacer(minLength: 2)
                if selected {
                    Image(systemName: "checkmark.circle.fill")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(rung.tint)
                }
            }
            .padding(10)
            .frame(maxWidth: .infinity, minHeight: 54, alignment: .topLeading)
            .background(
                selected
                    ? rung.tint.opacity(0.12)
                    : SplashPalette.surface.opacity(0.30),
                in: RoundedRectangle(cornerRadius: 10, style: .continuous)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .strokeBorder(
                        selected ? rung.tint.opacity(0.55) : SplashPalette.border.opacity(0.35),
                        lineWidth: selected ? 1 : 0.7
                    )
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }
}

func thermalPressureTint(_ pressure: ThermalPressure?) -> Color {
    switch pressure {
    case .nominal: return .green
    case .fair: return .yellow
    case .serious: return .orange
    case .critical: return .red
    case nil: return .gray
    }
}

/// Green while the Mac is cool, then orange, then red as it approaches the
/// ceiling the runtime takes readings to.
func heatTint(_ celsius: Double) -> Color {
    celsius < 70 ? .green : (celsius < 90 ? .orange : .red)
}
