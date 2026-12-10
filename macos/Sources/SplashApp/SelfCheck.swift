import AppKit
import Foundation
import SwiftUI

/// The headless probes that ship inside the release binary, beside the app
/// they exercise: a render of the settings editor and the operations page to PNG,
/// a round trip through the settings store, and an attach-then-stop of a
/// server the app finds already running. Each one is a command-line flag the
/// windowed app never sees, and each one exits the process when it is done.
enum SelfCheck {

    /// `--render-ui`: renders the configuration editor and the operations page to
    /// PNG for a UI check without opening a window. The app's other probes
    /// are headless too.
    static func renderUI() {
        MainActor.assumeIsolated {
            let renderDirectory = ProcessInfo.processInfo.environment["SPLASH_RENDER_DIR"] ?? "/tmp"
            let renderDark = ProcessInfo.processInfo.environment["SPLASH_RENDER_DARK"] == "1"
            @MainActor func write<V: View>(_ view: V, width: CGFloat, height: CGFloat, _ name: String) {
                _ = NSApplication.shared
                let hosting = NSHostingView(
                    rootView: view.frame(width: width, height: height)
                        .preferredColorScheme(renderDark ? .dark : .light)
                )
                hosting.frame = NSRect(x: 0, y: 0, width: width, height: height)
                hosting.appearance = NSAppearance(named: renderDark ? .darkAqua : .aqua)
                hosting.layoutSubtreeIfNeeded()
                guard let bitmap = hosting.bitmapImageRepForCachingDisplay(in: hosting.bounds) else {
                    print("render \(name): FAIL")
                    return
                }
                hosting.cacheDisplay(in: hosting.bounds, to: bitmap)
                guard let png = bitmap.representation(using: .png, properties: [:]) else {
                    print("render \(name): FAIL")
                    return
                }
                try? png.write(to: URL(fileURLWithPath: renderDirectory).appendingPathComponent("\(name).png"))
                print("render \(name): \(png.count) bytes")
            }

            var sample = ServerSettings()
            sample.modelID = "mlx-community/Qwen3.8-27B-4bit"
            sample.maxMemory = "28G"
            sample.maxContext = "204800"
            sample.expertMemory = "16G"
            sample.pleMemory = "2G"
            sample.sparseKvMemory = "1200M"
            sample.apiKey = "sk-local"
            sample.servedNames = "gpt-4o, qwen"
            sample.diskCache = true
            sample.cacheDir = "~/Library/Caches/Splash/prefix-cache"
            sample.maxCacheDisk = "16G"
            sample.maxCacheDiskWrites = "32G"
            sample.requestTimeout = "30m"
            sample.thinkingTokenBudget = "4096"
            sample.decodeShare = "0.5"
            // Render the serving page with a non-default KV format chosen, so
            // the picker's selected state stays in the check.
            sample.kvFormat = "nvfp4"
            for section in SettingsSection.allCases {
                write(
                    SettingsEditor(settings: .constant(sample), baseline: sample, section: section),
                    width: 840,
                    height: 620,
                    "settings-\(section.rawValue)"
                )
            }

            let model = AppModel.shared
            model.global = GlobalSettings(sample)
            for section in GlobalSection.allCases {
                write(
                    ZStack {
                        SplashPalette.canvas.ignoresSafeArea()
                        GlobalSettingsPane(section: section).environmentObject(model)
                    },
                    width: 1200,
                    height: 900,
                    "global-\(section.rawValue)"
                )
            }
            model.phase = .ready
            var shown = LiveStatus(
                updated: true, ready: true, thermalState: .nominal,
                modelID: "mlx-community/Qwen3.8-27B-4bit",
                contextTokens: 204800, decodeTokensPerSecond: 42.6,
                prefillTokensPerSecond: 318.4, currentDecodeTokensPerSecond: 39.2,
                currentPrefillTokensPerSecond: 302.1,                 draftAcceptanceRate: 0.72, hasDraft: true,
                ttftP50Milliseconds: 210, ttftP95Milliseconds: 480, ttftSamples: 121,
                itlP50Milliseconds: 28, itlP95Milliseconds: 41, itlSamples: 4096,
                submitted: 128, completed: 121, failed: 2, cancelled: 5,
                pending: 3, pendingLimit: 24, currentBytes: 18_300_000_000,
                peakBytes: 21_200_000_000, physicalBytes: 17_100_000_000,
                peakPhysicalBytes: 19_400_000_000,
                governorLimitBytes: 24_000_000_000, configuredMemoryLimitBytes: 28_000_000_000,
                cacheHitRate: 0.68, kvDiskHitTokens: 96_000, kvDiskHitRate: 0.42,
                reusedTokens: 128_000, stateDiskHits: 37, waiting: 2,
                waitingMemory: 1, waitingConcurrency: 1, diskUsedBytes: 4_200_000_000,
                diskCapacityBytes: 16_000_000_000,
                capacityFailures: 1, metalFailures: 0,
                dutyPercent: 60, thermalScale: 0.75, pacedWaits: 3,
                pacedWaitMilliseconds: 1234.5, systemCPUPercent: 38
            )
            // The fans go in through the shape /status really has, floats and
            // all: the SMC reports 2958.92041, not 2959, and an array cast to
            // [Int] would leave this Mac's fans blank in the render exactly as
            // it does in the app.
            shown.apply(fans: [
                "available": true,
                "speeds_rpm": [2958.92041, 3217.819824],
                "minimum_rpm": [1350.0, 1458.0],
                "maximum_rpm": [5349.0, 5777.0],
                "temperatures": [
                    ["sensor": "Tp01", "celsius": 88.29],
                    ["sensor": "Tg01", "celsius": 74.06],
                    ["sensor": "Tf01", "celsius": 61.5],
                    ["sensor": "Ts01", "celsius": 45.25],
                ],
            ])
            model.live = shown
            if let request = RequestProgress(json: [
                "id": "example1234567890", "status": "prefill", "input_tokens": 1200,
                "input_processed_tokens": 650, "output_tokens": 0, "output_limit_tokens": 1024,
                "submitted_at": Date().timeIntervalSince1970
            ]) {
                model.live.activeRequests = [request]
                model.live.requestActiveCount = 1
                model.live.requestActiveLimit = 128
            }
            write(LoadingProgressPanel(progress: ModelLoadingProgress(
                phase: .warmingUp, currentStep: 5, totalSteps: 14, stepName: "prefill_33"
            )), width: 640, height: 110, "loading-progress")
            model.statusUpdatedAt = Date()
            model.decodeHistory = (0..<60).map { 30 + sin(Double($0) / 5) * 12 }
            model.prefillHistory = (0..<60).map { 280 + cos(Double($0) / 7) * 80 }
            model.acceptanceHistory = (0..<60).map { 68 + sin(Double($0) / 9) * 8 }
            model.temperatureHistory = (0..<60).map { 61 + sin(Double($0) / 6) * 9 }
            model.fanHistory = (0..<60).map { 2300 + cos(Double($0) / 5) * 900 }
            // Render the thermal page against live readings and a smart rung,
            // so the strategy curve and its marker are part of the check.
            model.thermalRung = .smartOne
            write(
                ZStack {
                    SplashPalette.canvas.ignoresSafeArea()
                    GlobalSettingsPane(section: .thermal).environmentObject(model)
                },
                width: 1200,
                height: 900,
                "global-thermal"
            )
            write(OverviewPane(selection: .constant(.overview)).environmentObject(model),
                  width: 1200, height: 1500, "overview")
            write(OverviewPane(selection: .constant(.overview)).environmentObject(model),
                  width: 620, height: 1700, "overview-narrow")
            // The models pane over a served model and a few configurations, so
            // the running card and the list are part of the check.
            write(ModelsPane().environmentObject(model), width: 1200, height: 900, "models")

            // A local target's name as the app receives it: /v1/models already
            // listed it without the `local/` owner, so the pane shows what the
            // listing says.
            var localLive = shown
            localLive.modelID = "Qwen3.8-27B-GGUF"
            localLive.decodeTokensPerSecond = 41.2
            localLive.currentDecodeTokensPerSecond = 38.7
            localLive.prefillTokensPerSecond = 290.5
            localLive.currentPrefillTokensPerSecond = 281.3
            localLive.physicalBytes = 15_900_000_000
            localLive.governorLimitBytes = 26_000_000_000
            model.live = localLive
            model.global.port = 8123
            write(ModelsPane().environmentObject(model), width: 1200, height: 900, "models-local")
            model.live = shown
            model.global.port = 8000
            UserDefaults.standard.set("overview", forKey: "sidebar.selection")
            UserDefaults.standard.set(renderDark ? "dark" : "light", forKey: "appearance")
            write(RootView().environmentObject(model), width: 1200, height: 760, "window")

            // The stopped window: the rail's lights must hold a steady red with
            // no stage behind them, which a running render cannot show.
            model.phase = .idle
            model.live = LiveStatus()
            model.statusUpdatedAt = nil
            write(RootView().environmentObject(model), width: 1200, height: 760, "window-stopped")

            // The log pane over a transcript shaped like a chatty model load,
            // plus an open line: this checks the lazy rows and the tail probe
            // render headlessly.
            model.logLines = (0..<40).map { index in
                "[loader] shard \(index): 512 tensors mapped (1.4 GB)"
            }
            model.logPendingLine = "[loader] warming prefix cache…"
            model.logCharacterCount = 2_048
            write(LogPane().environmentObject(model), width: 1200, height: 900, "log")
            exit(0)
        }
    }

    /// `--selfcheck-live`: the reading the live board draws, exercised without
    /// a window against the shapes /status really reports. Two things are
    /// checked here that a render cannot show: the fans' float RPM decodes
    /// instead of vanishing, and an idle or released engine reads zero rather
    /// than its lifetime average.
    static func live() {
        var passed = true
        func expect(_ ok: Bool, _ what: String) {
            if !ok { print("  FAIL: \(what)"); passed = false }
        }

        // This Mac's own reading: the SMC hands the engine floats.
        expect(fanRPM([2958.92041, 3217.819824]) == [2959, 3218],
               "float RPM rounds instead of dropping the array")
        expect(fanRPM([1342, 3197]) == [1342, 3197],
               "integer RPM still decodes")
        expect(fanRPM([0.4, 0.6]) == [0, 1], "rounds to nearest")
        expect(fanRPM(nil).isEmpty && fanRPM([-1, "x", 2000]).isEmpty == false,
               "junk entries drop themselves, not the array")
        expect(fanRPM([-5, 2000]) == [2000], "a negative reading is dropped")
        expect(fanRPM(Double.nan as Any?).isEmpty, "a non-finite reading is dropped")
        expect(fanRPM([1e9]) == [], "an implausible reading is dropped")

        // An idle engine: no delta this second, so the panel shows zero even
        // though the lifetime average is 42 tokens/s.
        var idle = LiveStatus()
        idle.updated = true
        idle.decodeTokensPerSecond = 42.6
        idle.prefillTokensPerSecond = 318.4
        expect(idle.displayedDecodeTokensPerSecond == 0, "idle output reads zero")
        expect(idle.displayedPrefillTokensPerSecond == 0, "idle input reads zero")

        // A request in flight: the delta is what is shown.
        idle.currentDecodeTokensPerSecond = 39.2
        idle.currentPrefillTokensPerSecond = 302.1
        expect(idle.displayedDecodeTokensPerSecond == 39.2, "live output reads the delta")
        expect(idle.displayedPrefillTokensPerSecond == 302.1, "live input reads the delta")

        // Released weights: nothing is being served, whatever a stale delta says.
        idle.weightsKnown = true
        idle.weightsReleased = true
        expect(idle.displayedDecodeTokensPerSecond == 0, "released output reads zero")
        expect(idle.displayedPrefillTokensPerSecond == 0, "released input reads zero")

        // Before any status arrives there is no reading at all, so the row
        // shows a dash rather than a made-up zero.
        expect(LiveStatus().displayedDecodeTokensPerSecond == nil,
               "no status yet reads as unknown")

        // A full /status fans object decodes end to end.
        var full = LiveStatus()
        full.apply(fans: [
            "available": true,
            "speeds_rpm": [2958.92041, 3217.819824],
            "minimum_rpm": [1350.0, 1458.0],
            "maximum_rpm": [5349.0, 5777.0],
            "temperatures": [
                ["sensor": "Tp01", "celsius": 71.49],
                ["sensor": "Ts0P", "celsius": 27.62],
            ],
        ])
        expect(full.fansAvailable, "fans report available")
        expect(full.fanSpeeds == [2959, 3218], "the fans' speeds arrive")
        expect(full.fanMaximums == [5349, 5777], "the fans' ceilings arrive")
        expect(full.temperatures.map(\.sensor) == ["Tp01", "Ts0P"],
               "sensors are kept hottest first")
        expect(fanUtilization(full).map { $0 > 0.3 && $0 < 0.6 } == true,
               "the share is measured inside the usable range")

        print(passed ? "live selfcheck: PASS" : "live selfcheck: FAIL")
        exit(passed ? 0 : 1)
    }

    /// `--selfcheck-settings`: exercises the settings persistence without a
    /// window: what is saved must come back unchanged, a second save must
    /// replace rather than accumulate, a value the launcher would reject must
    /// fall back to its first-launch default, and a model built after an edit
    /// must open on it. The database is a temporary file named through
    /// SPLASH_SETTINGS_DB, so the user's own settings are untouched.
    static func settings() {
        let path = NSTemporaryDirectory() + "splash-settings-selfcheck.db"
        func discard() {
            for suffix in ["", "-wal", "-shm"] {
                try? FileManager.default.removeItem(atPath: path + suffix)
            }
        }
        discard()
        setenv("SPLASH_SETTINGS_DB", path, 1)
        let store = SettingsStore()

        // A fresh store answers with the values the app opens with: the idle
        // unload is on for ten minutes.
        var passed = store.load() == ServerSettings.default
            && ServerSettings.default.unloadIdleWeights

        // Every setting must survive a round trip, and a second save replaces the
        // first instead of leaving it behind.
        var edited = ServerSettings.default
        edited.modelMode = .local
        edited.modelID = "selfcheck/model"
        edited.modelDirectory = "/tmp/selfcheck"
        edited.draftDirectory = "/tmp/selfcheck-draft"
        edited.draftMode = "folder"
        edited.mmproj = "/tmp/selfcheck-mmproj.gguf"
        edited.port = 9123
        edited.lanAccess = true
        edited.allowedHosts = "mymac.local, tunnel.example"
        edited.allowedOrigins = "tauri://localhost, https://example.com"
        edited.languageOnly = true
        edited.kvFormat = "bf16"
        edited.stateFormat = "bf16"
        edited.neuralEngine = false
        edited.recalibrateANE = true
        edited.maxConcurrentRequests = 3
        edited.samplingDefaults = "temperature=0.7,top_p=0.9"
        edited.maxMemory = "28G"
        edited.maxContext = "100K"
        edited.expertMemory = "16G"
        edited.pleMemory = "2G"
        edited.sparseKvMemory = "1200M"
        edited.verifyRows = "all"
        edited.residencySeconds = "45"
        edited.loopGuard = true
        edited.compactAt = "auto"
        edited.compactKeep = "8000"
        edited.cacheDir = "/tmp/splash-cache"
        edited.diskCache = false
        edited.maxCacheDisk = "64G"
        edited.maxCacheDiskWrites = "200G"
        edited.maxRequestSize = "128M"
        edited.requestTimeout = "30m"
        edited.maxImagePixels = "1048576"
        edited.decodeShare = "0.75"
        edited.allowIdleSleep = true
        edited.thinkingTokenBudget = "4096"
        edited.thinkingEndText = "That is the answer."
        edited.announceServedName = true
        edited.apiKey = "selfcheck-key"
        edited.servedNames = "one, two"
        edited.reasoningEffort = "high"
        edited.maxConcurrency = 24
        passed = store.save(edited) && store.load() == edited
        // The model selection is stored again: the rows name the mode, the target
        // and the local folders, so the next launch opens on the same target.
        passed = passed
            && edited.rows.contains { $0.key == "modelMode" && $0.value == AppModel.ModelMode.local.rawValue }
            && edited.rows.contains { $0.key == "modelDirectory" && $0.value == "/tmp/selfcheck" }
            && edited.rows.contains { $0.key == "mmproj" && $0.value == "/tmp/selfcheck-mmproj.gguf" }

        // A local target still names a model the launcher takes: the
        // configuration's repository ID when it holds one, else the folder in
        // the form the parser requires.
        passed = passed
            && ServerSettings.localModelID(named: "owner/repo", directory: "/tmp/x") == "owner/repo"
            && ServerSettings.localModelID(named: "", directory: "/tmp/Qwen 3.8") == "local/Qwen-3.8"
            && ServerSettings.localModelID(named: "not a repo", directory: "/tmp/a--b")
                == "local/a-b"
            && ServerSettings.localModelID(named: "", directory: "/") == "local/model"

        // The name the API reports, which is what a client fetches: the
        // configuration's name, else the target's file or folder name, and
        // never the local/ owner --model needs.
        passed = passed
            && ServerSettings.servedModelName(named: "Selfcheck", directory: "/tmp/selfcheck")
                == "Selfcheck"
            && ServerSettings.servedModelName(named: "", directory: "/tmp/Qwen 3.8")
                == "Qwen-3.8"
            && ServerSettings.servedModelName(named: "My Model", directory: "/tmp/x")
                == "My-Model"
            && ServerSettings.servedModelName(named: "", directory: "") == nil
            && ServerSettings.servedModelName(named: "", directory: "/") == nil
        // The panel's own reading of a reported ID, for the fallback label it
        // shows when no configuration names the served model. The listing
        // itself is cleaned server-side (/v1/models), where a client copies the
        // name from; this is only how the window reads one.
        passed = passed
            && ServerSettings.reportedModelName("local/Qwen-3.8") == "Qwen-3.8"
            && ServerSettings.reportedModelName("owner/repo") == "owner/repo"
            // A local target's own --model value is what the fallback reads.
            && ServerSettings.localModelID(named: "", directory: "/tmp/Qwen 3.8")
                == "local/Qwen-3.8"
            && ServerSettings.reportedModelName(
                ServerSettings.localModelID(named: "", directory: "/tmp/Qwen 3.8")
            ) == "Qwen-3.8"

        // A local target needs the DFlash2 draft beside it: the launcher
        // prepares local files without asking the Hub, so a start without one
        // is refused before the engine runs. An upstream target names a
        // repository the launcher fetches with its draft.
        var draftless = ServerSettings.default
        draftless.modelMode = .local
        draftless.modelDirectory = "/tmp/selfcheck"
        draftless.draftMode = "none"
        draftless.draftDirectory = ""
        var drafted = draftless
        drafted.draftMode = "folder"
        drafted.draftDirectory = "/tmp/selfcheck-draft"
        var draftIsTarget = drafted
        draftIsTarget.draftDirectory = "/tmp/selfcheck"
        var upstreamTarget = draftless
        upstreamTarget.modelMode = .upstream
        upstreamTarget.modelID = "owner/repo"
        passed = passed
            && draftless.localDraftMissing
            && !drafted.localDraftMissing
            && draftIsTarget.localDraftMissing
            && !upstreamTarget.localDraftMissing
            && ModelConfig(settings: draftless).missingDraft
            && !ModelConfig(settings: drafted).missingDraft

        var replaced = edited
        replaced.port = 8000
        replaced.apiKey = ""
        passed = store.save(replaced) && store.load() == replaced

        // Values the launcher refuses must not survive into the next launch.
        var broken = replaced
        broken.kvFormat = "fp8"
        broken.reasoningEffort = "extreme"
        broken.port = 70_000
        broken.maxConcurrency = 0
        broken.maxConcurrentRequests = 5
        broken.expertMemory = "banana"
        broken.pleMemory = "-2G"
        broken.sparseKvMemory = "0"
        broken.verifyRows = "every"
        _ = store.save(broken)
        let repaired = store.load()
        passed = passed
            && repaired.kvFormat == ServerSettings.First.kvFormat
            && repaired.reasoningEffort == ""
            && repaired.port == ServerSettings.First.port
            && repaired.maxConcurrency == ServerSettings.First.maxConcurrency
            && repaired.maxConcurrentRequests == ServerSettings.First.maxConcurrentRequests
            && repaired.expertMemory == ServerSettings.default.expertMemory
            && repaired.pleMemory == ServerSettings.default.pleMemory
            && repaired.sparseKvMemory == ServerSettings.default.sparseKvMemory
            && repaired.verifyRows == ServerSettings.default.verifyRows

        // A configuration stored before a setting existed still decodes: a missing
        // key keeps its first-launch value instead of dropping the user's saved
        // settings. A target an earlier build stored decodes with it.
        let legacy = Data(#"{"modelMode":"upstream","modelID":"legacy/model","maxContext":"64K"}"#.utf8)
        let decoded = try? JSONDecoder().decode(ServerSettings.self, from: legacy)
        passed = passed
            && decoded?.modelID == "legacy/model"
            && decoded?.modelMode == .upstream
            && decoded?.maxContext == "64K"
            && decoded?.maxConcurrency == ServerSettings.First.maxConcurrency
            && decoded?.maxConcurrentRequests == ServerSettings.First.maxConcurrentRequests
            && decoded?.recalibrateANE == ServerSettings.First.recalibrateANE
            && decoded?.samplingDefaults == ServerSettings.First.samplingDefaults
            && decoded?.diskCache == ServerSettings.First.diskCache
        // The context picker offers its presets after `auto`, and keeps a
        // length no preset names — an older configuration's `64K` above — as
        // an entry of its own, so the menu shows the setting rather than
        // silently reading as the first preset.
        passed = passed
            && ContextLengthPicker.offered("").count == ContextLengthPicker.presets.count - 1
            // `204800` spells the `200K` preset: no second entry of one length.
            && ContextLengthPicker.offered("204800").count == ContextLengthPicker.presets.count - 1
            // `100K` names no preset, so the menu keeps it as its own entry.
            && ContextLengthPicker.offered("100K").count == ContextLengthPicker.presets.count
            && ContextLengthPicker.offered("100K").last == "100K"
            && ContextLengthPicker.label("200K") == "200K"
            && ContextLengthPicker.tokens("1M") == 1000000
            && ContextLengthPicker.tokens("128K") == 131072
        // The thinking budget and the request timeout pick their presets the
        // same way: a value a preset spells reads as it, and one none names
        // is kept as its own entry.
        passed = passed
            && ThinkingBudgetPicker.offered("").count == ThinkingBudgetPicker.presets.count - 1
            && ThinkingBudgetPicker.offered("4096").count == ThinkingBudgetPicker.presets.count - 1
            && ThinkingBudgetPicker.offered("12000").last == "12000"
            && ThinkingBudgetPicker.label("4096") == "4K"
            && ThinkingBudgetPicker.label("12000") == "12000"
            && RequestTimeoutPicker.offered("").count == RequestTimeoutPicker.presets.count - 1
            && RequestTimeoutPicker.offered("30m").count == RequestTimeoutPicker.presets.count - 1
            && RequestTimeoutPicker.offered("45m").last == "45m"
        // The decode share's slider round-trips the shares it covers, and
        // reads a field it cannot parse as the default rather than zero.
        passed = passed
            && DecodeShareSlider.value("0.5") == 0.5
            && DecodeShareSlider.value("half") == nil
            && DecodeShareSlider.label(0.5) == "0.5"
            && DecodeShareSlider.label(1) == "1"
            && DecodeShareSlider.label(1.04) == "1"
            && decoded?.maxCacheDiskWrites == ServerSettings.First.maxCacheDiskWrites
            && decoded?.lanAccess == ServerSettings.default.lanAccess
            && decoded?.allowedHosts == ServerSettings.default.allowedHosts
        // A configuration that turned the SSD cache off through its quota keeps
        // that meaning after the switch arrives.
        let quotaOff = Data(#"{"maxMemory":"20G","maxCacheDisk":"0"}"#.utf8)
        let quotaDecoded = try? JSONDecoder().decode(ServerSettings.self, from: quotaOff)
        passed = passed && quotaDecoded?.diskCache == false

        // A row set an earlier build wrote carries the switch's old default, which
        // nobody chose: it reads as the new default, off. The rows this build writes
        // carry their version, so a choice made from then on is kept.
        var legacyRows = ServerSettings.default.rows.filter { $0.key != "settingsVersion" }
        legacyRows.removeAll { $0.key == "diskCache" }
        legacyRows.append((key: "diskCache", value: "1"))
        let migrated = ServerSettings(rows: Dictionary(uniqueKeysWithValues: legacyRows))
        passed = passed
            && migrated.diskCache == false
            && migrated.settingsVersion == ServerSettings.currentVersion

        // A target file saved into the draft field is never a draft. Both
        // persisted row sets and decoded configurations clear it, while a real
        // local draft folder remains untouched.
        var selfTarget = ServerSettings.default
        selfTarget.modelMode = .local
        selfTarget.modelDirectory = "/tmp/model-00001-of-00002.gguf"
        selfTarget.draftDirectory = selfTarget.modelDirectory
        selfTarget.draftMode = "folder"
        let selfTargetRows = Dictionary(uniqueKeysWithValues: selfTarget.rows)
        let repairedTarget = ServerSettings(rows: selfTargetRows)
        let encodedTarget = try? JSONEncoder().encode(selfTarget)
        let decodedTarget = encodedTarget.flatMap { try? JSONDecoder().decode(ServerSettings.self, from: $0) }
        passed = passed
            && repairedTarget.draftDirectory.isEmpty
            && repairedTarget.draftMode == "none"
            && decodedTarget?.draftDirectory.isEmpty == true
            && decodedTarget?.draftMode == "none"
            && store.save(selfTarget)
            && store.load().draftDirectory.isEmpty
        selfTarget.draftDirectory = "/tmp/real-draft"
        ServerSettings.sanitized(&selfTarget)
        passed = passed && selfTarget.draftDirectory == "/tmp/real-draft"

        // The old ten-second residency was the app's default, not a choice: it
        // moves to this build's ten minutes, with the idle unload on. A value this
        // build wrote is the user's own and is kept.
        var legacyResidency = ServerSettings.default
        legacyResidency.settingsVersion = "3"
        legacyResidency.residencySeconds = ServerSettings.legacyResidencySeconds
        passed = passed
            && ServerSettings.migrateLegacyResidency(&legacyResidency, storedVersion: "3")
            && legacyResidency.residencySeconds == ServerSettings.First.residencySeconds
            && legacyResidency.unloadIdleWeights == ServerSettings.First.unloadIdleWeights
            && legacyResidency.settingsVersion == ServerSettings.currentVersion
        var chosenResidency = ServerSettings.default
        chosenResidency.settingsVersion = ServerSettings.currentVersion
        chosenResidency.residencySeconds = ServerSettings.legacyResidencySeconds
        passed = passed
            && !ServerSettings.migrateLegacyResidency(
                &chosenResidency, storedVersion: ServerSettings.currentVersion)
            && chosenResidency.residencySeconds == ServerSettings.legacyResidencySeconds

        // The download source is the app's own setting, and the selfcheck's suite
        // keeps it out of the user's real preferences.
        var source = SourceSettings()
        source.baseDirectory = "/tmp/hub-cache"
        source.hubEndpoint = "https://mirror.example/v1"
        source.save()
        passed = passed
            && SourceSettings.load() == source
            && source.environment == ["HF_HUB_CACHE": "/tmp/hub-cache",
                                      "HF_ENDPOINT": "https://mirror.example/v1"]

        // An unnamed configuration still names itself after the model it serves,
        // which is what the editor opens on and what its cleared field falls back
        // to; one with no model at all reads as untitled.
        var unnamed = ModelConfig(settings: ServerSettings.default)
        unnamed.settings.modelMode = .local
        unnamed.settings.modelDirectory = "/tmp/models/Qwen3.8-27B-GSQ-RCO-GGUF"
        var untitled = ModelConfig(settings: ServerSettings.default)
        untitled.settings.modelDirectory = ""
        passed = passed
            && unnamed.derivedName == "Qwen3.8-27B-GSQ-RCO-GGUF"
            && unnamed.displayName == "Qwen3.8-27B-GSQ-RCO-GGUF"
            && untitled.derivedName == nil
            && untitled.displayName == L10n.string("config.untitled")

        // The configuration library the models pane lists: a saved configuration
        // and the active one come back the next launch, so the pane opens on what
        // it showed. The library follows SPLASH_SETTINGS_DB into a suite of its
        // own, so this never touches the user's real configurations.
        let library = LibraryStore()
        var named = ModelConfig(settings: edited)
        named.name = "Selfcheck"
        let spare = ModelConfig(settings: ServerSettings.default)
        library.saveConfigs([named, spare])
        library.saveActive(spare.id)
        let loadedConfigs = library.loadConfigs()
        passed = passed
            && loadedConfigs.map(\.id) == [named.id, spare.id]
            && loadedConfigs.first?.displayName == "Selfcheck"
            && library.loadActive() == spare.id
        // A saved configuration from before the switch still opens on this
        // build's idle defaults instead of reloading the weights after 10 s.
        var legacyConfig = ServerSettings.default
        legacyConfig.settingsVersion = "3"
        legacyConfig.residencySeconds = ServerSettings.legacyResidencySeconds
        library.saveConfigs([ModelConfig(settings: legacyConfig)])
        let migratedConfig = library.loadConfigs().first?.settings
        passed = passed
            && migratedConfig?.residencySeconds == ServerSettings.First.residencySeconds
            && migratedConfig?.unloadIdleWeights == ServerSettings.First.unloadIdleWeights
        library.saveConfigs([])
        library.saveActive(nil)

        // The model: what one launch saves is what the next one opens on, and the
        // defaults button returns it to the state the app first opened with. The
        // per-field debounce the form drives is a view path and is left to the UI.
        MainActor.assumeIsolated {
            _ = store.save(edited)
            let reloaded = AppModel()
            passed = passed
                && reloaded.settings == edited
                && reloaded.settingsFingerprint == edited.fingerprint
            // What the form holds is what the command carries: the merge's
            // streamed stores and the verify policy included.
            let launch = reloaded.launchArguments(launcherPath: "/tmp/launcher.py")
            // Options the server and the launcher no longer take: a command that
            // carried one would be refused before it started, so none may appear
            // on any launch this app builds.
            let unsupported = [
                "--speculation", "--require-draft",
                "--cache-eviction", "--cache-eviction-protect",
                "--cache-idle-evict", "--cache-idle-spill",
                "--prefill-slice-ms", "--residency-keepalive",
            ]
            func carries(_ arguments: [String], _ flag: String, _ value: String) -> Bool {
                guard let index = arguments.firstIndex(of: flag) else { return false }
                return arguments.indices.contains(index + 1) && arguments[index + 1] == value
            }
            func carries(_ flag: String, _ value: String) -> Bool {
                carries(launch, flag, value)
            }
            func servedNames(_ arguments: [String]) -> [String] {
                zip(arguments, arguments.dropFirst())
                    .filter { $0.0 == "--served-model-name" }
                    .map(\.1)
            }
            passed = passed
                // The launcher requires --model in the owner/repo form even
                // with --model-dir, where it only names the served model.
                && carries("--model", "selfcheck/model")
                && carries("--model-dir", "/tmp/selfcheck")
                // The target's name is served, so a client fetches it rather
                // than the local/ ID --model carries (this launch has no
                // configuration to name it).
                && servedNames(launch).contains("selfcheck")
                && launch.contains("--announce-served-name")
                && carries("--draft-model", "/tmp/selfcheck-draft")
                && carries("--expert-memory", "16G")
                && carries("--ple-memory", "2G")
                && carries("--sparse-kv-memory", "1200M")
                && carries("--verify-rows", "all")
                && carries("--max-context", "100K")
                // Text only loads no tower, so this configuration names no
                // projector even though the form still holds one; turning vision
                // back on puts the same path back on the command.
                && !launch.contains("--mmproj")
                && launch.contains("--language-only")
                // The switch is off in this configuration, so the command turns
                // the disk tier off instead of passing the quota or write budget;
                // nothing here asks for a cache that survives the server.
                && carries("--max-cache-disk", "0")
                && !launch.contains("--persistent-cache")
                // A thinking loop is guarded, and a long conversation keeps
                // its newest turns with a note.
                && launch.contains("--loop-guard")
                && carries("--compact-at", "auto")
                && carries("--compact-keep", "8000")
                && unsupported.allSatisfy { !launch.contains($0) }
            // Turning the idle unload off keeps the weights resident.
            reloaded.global.unloadIdleWeights = false
            let resident = reloaded.launchArguments(launcherPath: "/tmp/launcher.py")
            passed = passed && carries(resident, "--idle-release", "off")
            reloaded.global.unloadIdleWeights = true
            reloaded.languageOnly = false
            let vision = reloaded.launchArguments(launcherPath: "/tmp/launcher.py")
            passed = passed
                && vision.contains("--mmproj")
                && vision.contains("/tmp/selfcheck-mmproj.gguf")
                && !vision.contains("--language-only")
            // An MLX target is prepared at launch and has no projector row of
            // its own, whatever the form still holds.
            reloaded.localKind = "mlx"
            reloaded.draftMode = "folder"
            reloaded.draftDirectory = "/tmp/selfcheck-draft"
            let mlx = reloaded.launchArguments(launcherPath: "/tmp/launcher.py")
            passed = passed
                && carries(mlx, "--model-dir", "/tmp/selfcheck")
                && carries(mlx, "--draft-model", "/tmp/selfcheck-draft")
                && !mlx.contains("--mmproj")
            reloaded.localKind = "gguf"
            // A Hub draft is named by its repository ID instead of a directory,
            // on either kind of target.
            reloaded.draftMode = "hub"
            reloaded.draftID = "org/dfash2-draft"
            // A folder outranks the stored ID, so the ID's own step clears it.
            reloaded.draftDirectory = ""
            let hubDraft = reloaded.launchArguments(launcherPath: "/tmp/launcher.py")
            passed = passed && carries(hubDraft, "--draft-model", "org/dfash2-draft")
            reloaded.draftMode = "folder"
            reloaded.draftDirectory = "/tmp/selfcheck-draft"
            // A corrupt self-target draft never reaches the launcher.
            reloaded.draftDirectory = reloaded.modelDirectory
            let selfTargetLaunch = reloaded.launchArguments(launcherPath: "/tmp/launcher.py")
            passed = passed && !selfTargetLaunch.contains("--draft-model")
            reloaded.draftDirectory = "/tmp/selfcheck-draft"
            // An upstream target is the model ID the panel holds, and its draft is
            // the installer's choice.
            reloaded.modelMode = .upstream
            reloaded.modelID = "mlx-community/selfcheck-model"
            let upstream = reloaded.launchArguments(launcherPath: "/tmp/launcher.py")
            passed = passed
                && carries(upstream, "--model", "mlx-community/selfcheck-model")
                && !upstream.contains("--model-dir")
            // Every KV format the panel offers reaches the launcher, and the
            // server's own default stays off the command.
            for format in ServerSettings.kvFormats {
                reloaded.kvFormat = format
                let arguments = reloaded.launchArguments(launcherPath: "/tmp/launcher.py")
                passed = passed
                    && (format == "int8"
                        ? !arguments.contains("--kv-format")
                        : carries(arguments, "--kv-format", format))
            }
            // Turning the SSD cache on is what keeps a coding conversation's prefix
            // across a restart: the command asks for the persistent cache and
            // passes the quota and the day's write budget beside it.
            reloaded.global.diskCache = true
            let cached = reloaded.launchArguments(launcherPath: "/tmp/launcher.py")
            passed = passed
                && cached.contains("--persistent-cache")
                && carries(cached, "--max-cache-disk", edited.maxCacheDisk)
                && carries(cached, "--max-cache-disk-writes", edited.maxCacheDiskWrites)
            // The app-wide share and a configuration's model share stay separate:
            // applying a configuration must keep the Settings page's endpoint
            // rather than bringing the copy the configuration was saved with back.
            reloaded.global.port = 9311
            var shared = reloaded.newConfig()
            shared.settings.modelDirectory = "/tmp/selfcheck-shared"
            shared.settings.port = 1111
            shared.settings.kvFormat = "nvfp4"
            shared.settings.maxConcurrency = 12
            reloaded.save(shared)
            passed = passed
                && reloaded.global.port == 9311
                && reloaded.settings.port == 9311
                && reloaded.kvFormat == "nvfp4"
                && reloaded.maxConcurrency == 12
            // A named configuration serves its name, so renaming it changes the
            // name a client fetches; --model keeps the local/ ID either way.
            shared.name = "My Model"
            reloaded.save(shared)
            let namedLaunch = reloaded.launchArguments(launcherPath: "/tmp/launcher.py")
            passed = passed
                && servedNames(namedLaunch).contains("My-Model")
                && namedLaunch.contains("--model-dir")
            let afterApply = AppModel()
            passed = passed
                && afterApply.global.port == 9311
                && afterApply.settings.modelDirectory == "/tmp/selfcheck-shared"
                && afterApply.kvFormat == "nvfp4"
                && afterApply.maxConcurrency == 12
            library.saveConfigs([])
            library.saveActive(nil)
            reloaded.restoreDefaultSettings()
            let restored = AppModel()
            let defaultLaunch = restored.launchArguments(launcherPath: "/tmp/launcher.py")
            passed = passed
                && restored.settings == ServerSettings.default
                && store.load() == ServerSettings.default
                // The SSD cache is off on a first launch: the command turns the
                // disk tier off and keeps every cached prefix in memory, and the
                // panel's memory and context defaults are on the command so the
                // limit it shows is the one the engine runs with.
                && carries(defaultLaunch, "--max-cache-disk", "0")
                && !defaultLaunch.contains("--persistent-cache")
                && carries(defaultLaunch, "--max-memory", ServerSettings.First.maxMemory)
                && carries(defaultLaunch, "--max-context", ServerSettings.First.maxContext)
                && !defaultLaunch.contains("--loop-guard")
                && !defaultLaunch.contains("--compact-at")
                && unsupported.allSatisfy { !defaultLaunch.contains($0) }
        }

        discard()
        print(passed ? "settings selfcheck: PASS" : "settings selfcheck: FAIL")
        exit(passed ? 0 : 1)
    }

    /// `--selfcheck-attach`: exercises `detectRunningServer`, then `stop`:
    /// with a reachable /status and a serve-<port>.lock the app must present
    /// the leftover server as running and stop it (SIGINT), idling when
    /// /status goes silent.
    static func attach() {
        var attached = false
        var stopped = false
        let semaphore = DispatchSemaphore(value: 0)
        MainActor.assumeIsolated {
            let app = AppModel.shared
            Task { @MainActor in
                try? await Task.sleep(nanoseconds: 700_000_000)
                attached = app.phase == .ready && app.isRunning && app.foreignPID != nil
                if attached {
                    app.stop()
                    let deadline = Date().addingTimeInterval(20)
                    while app.phase == .stopping && Date() < deadline {
                        try? await Task.sleep(nanoseconds: 200_000_000)
                    }
                    stopped = app.phase == .idle && !app.isRunning
                }
                semaphore.signal()
            }
        }
        // The task and its awaits run on the main actor, so pump the main run
        // loop instead of blocking the thread.
        while semaphore.wait(timeout: .now()) == .timedOut {
            RunLoop.current.run(mode: .default, before: Date().addingTimeInterval(0.05))
        }
        print(
            attached && stopped
                ? "attach selfcheck: PASS"
                : "attach selfcheck: FAIL (attached=\(attached) stopped=\(stopped))"
        )
        exit((attached && stopped) ? 0 : 1)
}
}
