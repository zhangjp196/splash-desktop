import Foundation

/// The smart rungs' prefill duty as a function of the Mac's heat. The curve is
/// gentle while the Mac is warm and steep once it is hot: 58–72 °C gives up
/// the first 40% of the backoff, 72–86 °C the rest, and at 86 °C the rung's
/// floor is reached. Fan utilization, the hottest sensor and macOS's thermal
/// pressure each produce a backoff and the largest wins, so a sensor reading
/// cool cannot hide fans already at their limit.
enum ThermalCurve {
    /// The temperature the curve starts lowering the duty at, the temperature
    /// it has given up 40% of its backoff at, and the one that reaches the
    /// floor.
    static let onsetCelsius = 58.0
    static let halfCelsius = 72.0
    static let limitCelsius = 86.0
    /// How many points above the engine's duty a warmer target must be before
    /// the smart mode raises it; a colder target applies at once.
    static let hysteresis = 3.0
    /// The duty the smart mode falls back to when the Mac reports no sensors:
    /// silence is not proof that the Mac is cool, but the pressure can speak.
    static let unknownDuty = 55.0

    /// The share of its backoff the temperature alone asks for, from 0 at the
    /// onset to 1 at the limit.
    static func heatBackoff(_ celsius: Double) -> Double {
        if celsius <= onsetCelsius { return 0 }
        if celsius >= limitCelsius { return 1 }
        if celsius <= halfCelsius {
            return 0.40 * (celsius - onsetCelsius) / (halfCelsius - onsetCelsius)
        }
        return 0.40 + 0.60 * (celsius - halfCelsius) / (limitCelsius - halfCelsius)
    }

    /// The share of its backoff one fan's utilization asks for, 0 while the
    /// fans stay below the rung's share of their usable range.
    static func fanBackoff(_ utilization: Double, rung: ThermalRung) -> Double {
        min(1, max(0, (utilization - rung.fanShare) / max(0.01, 1 - rung.fanShare)))
    }

    /// The duty a reading asks for. With no fan and no temperature reading the
    /// pressure decides, at the same conservative values the panel shows.
    static func duty(
        rung: ThermalRung,
        fanUtilization: Double?,
        hottest: Double?,
        pressure: ThermalPressure?
    ) -> Double {
        guard fanUtilization != nil || hottest != nil else {
            return fallback(rung: rung, pressure: pressure)
        }
        var backoff = hottest.map(heatBackoff) ?? 0
        if let fanUtilization {
            backoff = max(backoff, fanBackoff(fanUtilization, rung: rung))
        }
        if let pressure {
            backoff = max(backoff, pressure.severity)
        }
        return duty(rung: rung, backoff: backoff)
    }

    /// The curve without the fans' contribution, for the settings page's
    /// drawing: the duty the temperature alone asks for.
    static func temperatureCurve(rung: ThermalRung, celsius: Double) -> Double {
        duty(rung: rung, backoff: heatBackoff(celsius))
    }

    static func duty(rung: ThermalRung, backoff: Double) -> Double {
        let value = rung.ceiling - (rung.ceiling - rung.floor) * min(1, max(0, backoff))
        return min(rung.ceiling, max(10, value))
    }

    static func fallback(rung: ThermalRung, pressure: ThermalPressure?) -> Double {
        switch pressure {
        case .critical:
            return rung.floor
        case .serious:
            return rung.ceiling - (rung.ceiling - rung.floor) * 0.75
        case .fair:
            return min(rung.ceiling, 45)
        case .nominal, .none:
            return min(rung.ceiling, unknownDuty)
        }
    }

    /// What to push now, or nil to leave the engine alone. A colder target
    /// applies at once; a warmer one waits for a clear step above what the
    /// engine holds, so a sensor sitting on a threshold cannot move the engine
    /// every second.
    static func pushTarget(_ target: Double, from current: Double?) -> Double? {
        guard let current else { return target }
        if target < current - 0.5 { return target }
        if target - current < hysteresis { return nil }
        return target
    }
}
