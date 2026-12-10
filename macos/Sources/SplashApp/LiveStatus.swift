import Foundation

/// The value types the live board is drawn from: what `/status` decoded into,
/// the stage inferred between polls, the request outcomes the board remembers,
/// and the temperature readings the fans answer to. They live apart from the
/// app model because the panels take them as plain inputs — the equatable
/// cards compare these values, not the model that holds them.

/// Startup messages describe the current operation, not completed work. Weight
/// loading has no byte count; warmup announces each step before executing it.
struct ModelLoadingProgress: Equatable {
    enum Phase: Equatable { case loading, preparing, warmingUp }

    var phase: Phase
    var currentStep: Int?
    var totalSteps: Int?
    var stepName: String?

    /// The known completed steps, excluding the step currently running.
    var fractionCompleted: Double? {
        guard let currentStep, let totalSteps, totalSteps > 0 else { return nil }
        return Double(currentStep - 1) / Double(totalSteps)
    }

    static func parseWarmupLine(_ line: String) -> ModelLoadingProgress? {
        let prefix = "Warming up · "
        // Native log lines normally carry an HH:mm:ss timestamp prefix.
        guard let start = line.range(of: prefix) else { return nil }
        let parts = line[start.upperBound...].components(separatedBy: " steps · ")
        guard parts.count == 2 else { return nil }
        let counts = parts[0].components(separatedBy: " of ")
        guard counts.count == 2, let current = Int(counts[0]),
              let total = Int(counts[1]), total > 0, current > 0, current <= total
        else { return nil }
        let name = parts[1].trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty else { return nil }
        return ModelLoadingProgress(phase: .warmingUp, currentStep: current,
                                    totalSteps: total, stepName: name)
    }
}

/// An individual request reported by newer engines. Missing timestamps and
/// processed input remain unknown rather than being guessed by the dashboard.
struct RequestProgress: Identifiable, Equatable {
    let id: String
    let status: String
    let inputTokens: Int
    let inputProcessedTokens: Int?
    let outputTokens: Int
    let outputLimitTokens: Int
    let submittedAt: Date
    let startedAt: Date?
    let finishedAt: Date?

    init?(json: [String: Any]) {
        guard let id = json["id"] as? String, let status = json["status"] as? String,
              let inputTokens = json["input_tokens"] as? Int,
              let outputTokens = json["output_tokens"] as? Int,
              let outputLimitTokens = json["output_limit_tokens"] as? Int,
              let submittedAt = (json["submitted_at"] as? NSNumber)?.doubleValue,
              submittedAt.isFinite else { return nil }
        self.id = id
        self.status = status
        self.inputTokens = inputTokens
        self.inputProcessedTokens = json["input_processed_tokens"] as? Int
        self.outputTokens = outputTokens
        self.outputLimitTokens = outputLimitTokens
        self.submittedAt = Date(timeIntervalSince1970: submittedAt)
        func date(_ value: Any?) -> Date? {
            guard let seconds = (value as? NSNumber)?.doubleValue, seconds.isFinite else { return nil }
            return Date(timeIntervalSince1970: seconds)
        }
        self.startedAt = date(json["started_at"])
        self.finishedAt = date(json["finished_at"])
    }
}

/// What the live panel shows, taken from `/status` on a one-second loop.
struct LiveStatus: Equatable {
    var updated = false
    var ready = false
    /// Whether the server returned a cached engine snapshot after a failed probe.
    var statusStale = false
    var statusAgeMilliseconds: Double?
    var thermalState: ThermalPressure?
    var modelID: String?
    var contextTokens: Int?
    /// Lifetime averages reported by the engine.
    var decodeTokensPerSecond: Double?
    var prefillTokensPerSecond: Double?
    /// Aggregate tokens per wall-clock second between fresh status samples.
    var currentDecodeTokensPerSecond: Double?
    var currentPrefillTokensPerSecond: Double?
    var draftAcceptanceRate: Double?
    /// Whether the engine holds a draft beside the target, which is all the
    /// status says about speculation: the plan names no provider.
    var hasDraft = false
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
    var activeRequests: [RequestProgress] = []
    var recentRequests: [RequestProgress] = []
    /// Nil means an older backend did not provide this information.
    var requestActiveCount: Int?
    var requestActiveLimit: Int?
    var requestRecentLimit: Int?
    var submitted = 0
    var completed = 0
    var failed = 0
    var cancelled = 0
    var pending = 0
    var pendingLimit = 0
    var currentBytes: UInt64?
    var peakBytes: UInt64?
    /// Host memory the engine actually occupies; the allocated bytes above
    /// are address space whose weight pages the host reclaims when idle.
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
    /// Whole-system CPU utilization during the last host sampling interval.
    var systemCPUPercent: Double?

    /// Takes the `fans` object of /status: the fans, the usable range each
    /// one answers on, and the temperature sensors behind them.
    mutating func apply(fans object: [String: Any]) {
        fansAvailable = object["available"] as? Bool ?? false
        fanSpeeds = fanRPM(object["speeds_rpm"])
        fanMinimums = fanRPM(object["minimum_rpm"])
        fanMaximums = fanRPM(object["maximum_rpm"])
        temperatures = (object["temperatures"] as? [[String: Any]] ?? [])
            .compactMap { entry in
                guard let sensor = entry["sensor"] as? String,
                      let celsius = (entry["celsius"] as? NSNumber)?.doubleValue
                else { return nil }
                return TemperatureReading(sensor: sensor, celsius: celsius)
            }
            .sorted { $0.celsius > $1.celsius }
    }

    /// This second's input rate: the change the last poll actually saw. It is
    /// zero on an idle engine, and zero again once the weights are released or
    /// being taken back — a model that serves nothing is not running at its
    /// lifetime average, which is what an idle engine used to leave on screen.
    /// The lifetime figure stays in `prefillTokensPerSecond`, for the caption
    /// that names it as such.
    var displayedPrefillTokensPerSecond: Double? {
        guard updated else { return nil }
        if weightsReleased || weightsRestoring { return 0 }
        return currentPrefillTokensPerSecond ?? 0
    }

    /// This second's output rate, by the same rule as the input rate above.
    var displayedDecodeTokensPerSecond: Double? {
        guard updated else { return nil }
        if weightsReleased || weightsRestoring { return 0 }
        return currentDecodeTokensPerSecond ?? 0
    }
}

/// One of /status's fan arrays: the engine passes the SMC's own reading on, a
/// float such as `2958.92041`, so an array cast to `[Int]` fails wholesale and
/// a two-fan Mac loses every speed with it. Each entry is rounded on its own,
/// and one that is not a number drops only itself.
func fanRPM(_ value: Any?) -> [Int] {
    guard let entries = value as? [Any] else { return [] }
    return entries.compactMap { entry in
        guard let rpm = (entry as? NSNumber)?.doubleValue, rpm.isFinite, rpm >= 0
        else { return nil }
        // A fan that reported nonsense is dropped rather than clamped into a
        // plausible-looking speed the SMC never measured.
        guard rpm < 100_000 else { return nil }
        return Int(rpm.rounded())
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
