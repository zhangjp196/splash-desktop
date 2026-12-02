import Foundation

/// The value types the live board is drawn from: what `/status` decoded into,
/// the stage inferred between polls, the request outcomes the board remembers,
/// and the temperature readings the fans answer to. They live apart from the
/// app model because the panels take them as plain inputs — the equatable
/// cards compare these values, not the model that holds them.

/// What the live panel shows, taken from `/status` on a one-second loop.
struct LiveStatus: Equatable {
    var updated = false
    var ready = false
    var thermalState: ThermalPressure?
    var modelID: String?
    var contextTokens: Int?
    var decodeTokensPerSecond: Double?
    var prefillTokensPerSecond: Double?
    var draftAcceptanceRate: Double?
    /// The installed speculation plan the engine runs: provider, proposal
    /// rows, and why a requested one fell back to none.
    var speculationProvider: String?
    var speculationRows: Int?
    var speculationFallback: String?
    /// The engine's request latency histograms, in milliseconds. `samples` is
    /// the window the percentiles cover; zero means the engine has not
    /// completed a request since it started.
    var ttftP50Milliseconds: Double?
    var ttftP95Milliseconds: Double?
    var ttftSamples = 0
    var itlP50Milliseconds: Double?
    var itlP95Milliseconds: Double?
    var itlSamples = 0
    /// The fastest the engine has been seen to run since it started: the peak
    /// behind each rate above, kept by the panel because /status reports the
    /// engine's lifetime average, not its best batch.
    var peakDecodeTokensPerSecond: Double?
    var peakPrefillTokensPerSecond: Double?
    var peakDraftAcceptanceRate: Double?
    var submitted = 0
    var completed = 0
    var failed = 0
    var cancelled = 0
    var pending = 0
    var pendingLimit = 0
    /// The Metal bytes the memory governor charges the engine for: the larger
    /// of its own tracked buffers and what the device has allocated. This is
    /// the figure the budget and readiness are measured against.
    var currentBytes: UInt64?
    var peakBytes: UInt64?
    /// Host memory the engine actually occupies (`phys_footprint`). It counts
    /// resident pages only, so file-backed weight pages can keep it far below
    /// the charged bytes above; it must never be divided by the budget.
    var physicalBytes: UInt64?
    var peakPhysicalBytes: UInt64?
    /// The budget the memory governor holds the engine to, and the ceiling the
    /// panel named for it (`--max-memory`): nil while the budget is automatic.
    var governorLimitBytes: UInt64?
    var configuredMemoryLimitBytes: UInt64?
    /// The weights' idle release: whether their memory is released now,
    /// whether a request is taking it back, and the timer that does it
    /// (nil for `--idle-release off`).
    var weightsKnown = false
    var weightsReleased = false
    var weightsRestoring = false
    var weightsRestores = 0
    var idleReleaseSeconds: Double?
    var cacheHitRate: Double?
    var kvDiskHitTokens: Int?
    /// The share of the tokens requests reused that came back from the disk
    /// tier: `kv_disk_hit_rate`, the token-level reading `hit_rate` cannot
    /// give, since it counts requests.
    var kvDiskHitRate: Double?
    /// What requests resumed from, the denominator of the rate above.
    var reusedTokens: Int?
    /// States a lookup found on the disk tier (`state.disk_hits`).
    var stateDiskHits: Int?
    var waiting = 0
    var waitingMemory = 0
    var waitingConcurrency = 0
    var suspended = 0
    var diskUsedBytes: UInt64?
    var diskCapacityBytes: UInt64?
    var idleOffloadPasses = 0
    var idleOffloadBytes: UInt64?
    var restarts = 0
    var capacityFailures = 0
    var metalFailures = 0
    /// The engine's fans as `/status` reports them, read-only: what the Mac is
    /// doing about the heat, which is what the thermal rungs trade against.
    var fansAvailable = false
    var fanSpeeds: [Int] = []
    var fanMinimums: [Int] = []
    var fanMaximums: [Int] = []
    /// The sensors the engine read, as it reported them, hottest first.
    var temperatures: [TemperatureReading] = []
    /// The prefill pacer: the duty the engine holds, the backoff the Mac's
    /// thermal state applies to it, and what the pacing has cost in waits.
    var dutyPercent: Double?
    var thermalScale: Double?
    var pacedWaits: Int?
    var pacedWaitMilliseconds: Double?
}

extension LiveStatus {
    /// The budget the engine is actually held to: the governor's own limit,
    /// which readiness and every allocation are tested against. The panel's
    /// configured ceiling is the fallback for a status that predates the
    /// governor, and tells the board which kind of budget this is.
    var budgetLimitBytes: UInt64? {
        if let governor = governorLimitBytes, governor > 0 { return governor }
        return configuredMemoryLimitBytes
    }

    /// The bytes the budget is charged for. The governor charges Metal
    /// allocations, not the host footprint, so `/status`'s `physical_bytes`
    /// (resident pages only, with clean weight pages left out) is used just
    /// when the engine reports no allocation at all.
    var chargedBytes: UInt64? {
        if let charged = currentBytes, charged > 0 { return charged }
        return physicalBytes
    }

    /// The share of the budget in use, or nil while either side is unknown.
    /// Every surface that shows "of budget" reads this one value, so the ring,
    /// the history behind it, the menu bar and the overview cannot disagree.
    /// It is not clamped: an engine that overran its budget reads over 100%,
    /// and the gauge clips only the arc, never the number.
    var budgetFraction: Double? {
        guard let charged = chargedBytes, let limit = budgetLimitBytes, limit > 0
        else { return nil }
        return Double(charged) / Double(limit)
    }
}

/// What the engine appears to be doing right now, inferred from the counters
/// between two `/status` polls: a submitted request lights prefill, a completed
/// batch lights decode, a pending queue lights the queue, and a quiet engine
/// settles to idle. The polling interval is one second, so the view holds a
/// stage for a moment after its edge instead of flickering.
enum RequestStage: String, CaseIterable, Identifiable {
    case idle, queued, prefilling, decoding

    var id: String { rawValue }

    var title: String { L10n.string("stage." + rawValue) }

    var systemImage: String {
        switch self {
        case .idle: return "pause.fill"
        case .queued: return "hourglass"
        case .prefilling: return "arrow.down.to.line"
        case .decoding: return "bolt.fill"
        }
    }
}

/// One request outcome the live board remembers for a few minutes, so the
/// dashboard has a short history of what happened rather than only totals.
struct RequestEvent: Identifiable, Equatable {
    enum Kind: String {
        case completed, failed, cancelled
    }

    let id = UUID()
    let date: Date
    let kind: Kind
    let count: Int
    let tokensPerSecond: Double?
}

/// The thermal pressure macOS reports for the running engine.
enum ThermalPressure: String, Equatable {
    case nominal, fair, serious, critical

    var title: String { L10n.string("thermal.pressure." + rawValue) }

    var severity: Double {
        switch self {
        case .nominal: return 0
        case .fair: return 0.25
        case .serious: return 0.60
        case .critical: return 1
        }
    }

}

/// The highest reported fan's share of its own usable RPM range.
func fanUtilization(_ live: LiveStatus) -> Double? {
    guard live.fansAvailable, !live.fanSpeeds.isEmpty else { return nil }
    let shares = live.fanSpeeds.enumerated().compactMap { index, rpm -> Double? in
        guard index < live.fanMaximums.count else { return nil }
        let minimum = index < live.fanMinimums.count ? live.fanMinimums[index] : 0
        let maximum = live.fanMaximums[index]
        guard maximum > minimum else { return nil }
        return min(1, max(0, Double(rpm - minimum) / Double(maximum - minimum)))
    }
    if let share = shares.max() { return share }
    guard let maximum = live.fanMaximums.max(), maximum > 0,
          let speed = live.fanSpeeds.max() else { return nil }
    return min(1, max(0, Double(speed) / Double(maximum)))
}

/// One temperature sensor's reading: the engine reads them from the SMC, so
/// they are what the fans themselves answer to.
struct TemperatureReading: Equatable, Identifiable {
    var sensor: String
    var celsius: Double
    var id: String { sensor }
}

/// The four temperatures the panel shows, each aggregated from the SMC keys
/// that belong to one part of the Mac: the CPU clusters (`Tp`, `Te`), the GPU
/// (`Tg`), the IO fabric (`Tf`), and the storage (`Ts`). A Mac that reports
/// none of a group's keys leaves that row without a reading.
enum TemperatureGroup: String, CaseIterable, Identifiable {
    case cpu, gpu, io, disk

    var id: String { rawValue }

    var title: String { L10n.string("thermal.sensor." + rawValue) }

    func contains(_ sensor: String) -> Bool {
        switch self {
        case .cpu: return sensor.hasPrefix("Tp") || sensor.hasPrefix("Te")
        case .gpu: return sensor.hasPrefix("Tg")
        case .io: return sensor.hasPrefix("Tf")
        case .disk: return sensor.hasPrefix("Ts")
        }
    }

    /// The hottest sensor of this group, or nil when the Mac reports none.
    static func peak(_ readings: [TemperatureReading], in group: TemperatureGroup) -> Double? {
        readings.lazy
            .filter { group.contains($0.sensor) }
            .map(\.celsius)
            .max()
    }

    /// The group whose hottest sensor is the hottest of the sample.
    static func hottest(
        _ readings: [TemperatureReading]
    ) -> (group: TemperatureGroup, celsius: Double)? {
        allCases
            .compactMap { group in peak(readings, in: group).map { (group, $0) } }
            .max { $0.celsius < $1.celsius }
    }
}
