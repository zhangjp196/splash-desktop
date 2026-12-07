import Foundation

/// The control panel's settings as one value: the model-owned share a
/// configuration edits, the app-wide share the Settings page edits, and what
/// a launch reads. SQLite keeps the whole value between launches. `default` is
/// the state the app is in when it is first opened, which is the state the
/// defaults button restores.
struct ServerSettings: Codable, Equatable {
    /// The first-launch values, named so the store, the form and the headless
    /// selfcheck all read them instead of repeating the literals.
    enum First {
        static let modelID = "mlx-community/Qwen3.8-27B-4bit"
        static let localKind = "gguf"
        static let draftMode = "none"
        static let port = 8000
        static let kvFormat = "int8"
        // The recurrent state: fp32 is the server's default; bf16 halves it.
        static let stateFormat = "fp32"
        // Ten minutes keeps a chat responsive between pauses; the switch
        // beside it can keep the weights resident instead.
        static let residencySeconds = "600"
        // --loop-guard: a thinking block that repeats a short token cycle
        // closes at its thinking end, so a reasoning loop does not run to the
        // output limit. Off passes nothing, the engine's own default.
        static let loopGuard = false
        static let unloadIdleWeights = true
        // The SSD cache: off by default; the user turns it on in the panel.
        // When on, within a 16 GiB quota and a 32 GiB a day write budget.
        static let diskCache = false
        static let maxCacheDisk = "16G"
        static let maxCacheDiskWrites = "32G"
        // The engine's memory and context defaults, shown in the panel.
        static let maxMemory = "28G"
        static let maxContext = "204800"
        // The admission limit: requests running and waiting at once. The
        // server's own default, so the panel and the engine open on the same
        // number.
        static let maxConcurrency = 8
        static let maxConcurrentRequests = 4
        static let recalibrateANE = false
        static let samplingDefaults = ""
    }

    /// The reasoning levels the server accepts; the empty string is the model
    /// default and is not one of them.
    static let reasoningEfforts = ["none", "minimal", "low", "medium", "high", "xhigh", "max"]
    static let kvFormats = ["int8", "int4", "k8v4", "bf16"]
    /// What a local target is picked as: a GGUF file (its shards beside it)
    /// with an optional vision projector, or an MLX model directory.
    static let localKinds = ["gguf", "mlx"]
    /// Where the DFlash2 draft comes from: nothing, a local draft directory,
    /// or a Hugging Face repository ID.
    static let draftModes = ["none", "folder", "hub"]
    /// A target file is never a draft. Older configurations could store the
    /// same GGUF path in both fields; reading or saving one clears that draft
    /// instead of passing a model file to the launcher as --draft-model.
    static func sanitized(_ settings: inout ServerSettings) {
        let target = settings.modelDirectory.trimmingCharacters(in: .whitespaces)
        let draft = settings.draftDirectory.trimmingCharacters(in: .whitespaces)
        guard settings.modelMode == .local, !target.isEmpty, target == draft else { return }
        settings.draftDirectory = ""
        settings.draftMode = "none"
    }

    static let stateFormats = ["fp32", "bf16"]
    static let verifyRowsOptions = ["auto", "all"]

    /// Whether a local target names no DFlash2 draft. The launcher prepares a
    /// local model's files without asking the Hub, so a local target needs its
    /// draft beside it: a folder, or a repository ID it downloads once. Without
    /// one a start stops before the engine runs.
    var localDraftMissing: Bool {
        guard modelMode == .local else { return false }
        let folder = draftDirectory.trimmingCharacters(in: .whitespaces)
        let target = modelDirectory.trimmingCharacters(in: .whitespaces)
        if !folder.isEmpty, folder != target { return false }
        guard draftMode == "hub" else { return true }
        return draftID.trimmingCharacters(in: .whitespaces).isEmpty
    }

    /// Whether `value` is a repository ID the launcher takes for `--model`:
    /// `owner/repo`, each part alphanumeric or `_` at its ends and free of
    /// `--`, `..` and a `.git` end, as `server/serve_options.py` checks it.
    static func isRepositoryID(_ value: String) -> Bool {
        guard !value.contains("--"), !value.contains(".."),
              !value.hasSuffix(".git") else { return false }
        let parts = value.split(separator: "/", omittingEmptySubsequences: false)
        guard parts.count == 2 else { return false }
        return isRepositoryPart(String(parts[0])) && isRepositoryPart(String(parts[1]))
    }

    private static func isRepositoryPart(_ part: String) -> Bool {
        guard !part.isEmpty, part.count <= 96,
              let first = part.first, let last = part.last else { return false }
        func edge(_ character: Character) -> Bool {
            character.isASCII && (character.isLetter || character.isNumber || character == "_")
        }
        func middle(_ character: Character) -> Bool {
            character.isASCII
                && (character.isLetter || character.isNumber
                    || character == "_" || character == "." || character == "-")
        }
        return edge(first) && edge(last) && part.allSatisfy(middle)
    }

    /// The ID a local target passes as `--model`. The launcher requires the
    /// `owner/repo` form even beside `--model-dir`, where it names no files;
    /// this is that form, not the name the API reports (see `servedModelName`).
    /// A configuration that names a repository ID keeps it; one that names none
    /// reports `local/<folder>`, and a folder name nothing can be spelled from
    /// reports `local/model`.
    static func localModelID(named id: String, directory: String) -> String {
        let named = id.trimmingCharacters(in: .whitespaces)
        if isRepositoryID(named) { return named }
        var name = ""
        for character in (directory as NSString).lastPathComponent {
            let kept = character.isASCII
                && (character.isLetter || character.isNumber
                    || character == "." || character == "-" || character == "_")
            name.append(kept ? character : "-")
        }
        while name.contains("--") {
            name = name.replacingOccurrences(of: "--", with: "-")
        }
        name = String(name.prefix(96))
            .trimmingCharacters(in: CharacterSet(charactersIn: ".-"))
        let candidate = name.isEmpty ? "local/model" : "local/" + name
        return isRepositoryID(candidate) ? candidate : "local/model"
    }

    /// The name the API reports for a local target: the configuration's name,
    /// or the target's file or folder name when it has none. Neither carries
    /// the `local/` owner `--model` needs, so a client that fetches the served
    /// name gets the name the user gave the configuration. The result is
    /// spelled as `--served-model-name` takes it (no whitespace or URL
    /// delimiters), or nil when the target names nothing to report.
    static func servedModelName(named name: String, directory: String) -> String? {
        let configuration = name.trimmingCharacters(in: .whitespacesAndNewlines)
        let model = configuration.isEmpty
            ? (directory as NSString).lastPathComponent
            : configuration
        var spelled = ""
        for character in model {
            if character.isWhitespace || "\\%?#".contains(character) {
                spelled.append("-")
            } else {
                spelled.append(character)
            }
        }
        // A served name is one non-empty name, or names separated by slashes;
        // trim what a client could not address.
        let parts = spelled.split(separator: "/", omittingEmptySubsequences: true)
            .filter { $0 != "." && $0 != ".." }
        guard !parts.isEmpty else { return nil }
        return parts.joined(separator: "/")
    }

    /// A model ID as the API reports it, without the `local/` owner a local
    /// target's `--model` needs: what the panel shows for a server it did not
    /// start, which announces no name of its own.
    static func reportedModelName(_ id: String) -> String {
        let trimmed = id.trimmingCharacters(in: .whitespaces)
        let owner = "local/"
        guard trimmed.hasPrefix(owner), trimmed.count > owner.count else { return trimmed }
        return String(trimmed.dropFirst(owner.count))
    }

    /// Local models are the panel's own: an online model is fetched by the
    /// downloader first, and then chosen as a local target. The upstream case
    /// stays readable so a configuration the older online mode saved keeps its
    /// repository ID and still starts.
    var modelMode = AppModel.ModelMode.local
    var modelID = First.modelID
    var modelDirectory = ""
    /// Which local target the panel asks for (`localKinds`): `gguf` picks a
    /// file, the first of several, whose shards and projector lie beside it;
    /// `mlx` picks a model directory.
    var localKind = First.localKind
    var draftDirectory = ""
    /// Where the DFlash2 draft comes from (`draftModes`), and the repository
    /// ID it names when the mode is `hub`.
    var draftMode = First.draftMode
    var draftID = ""
    /// A local GGUF target's vision projector (`--mmproj`): a GGUF file
    /// wherever it lies, or empty for the one beside the target.
    var mmproj = ""
    var port = First.port
    /// Listen on every IPv4 interface (`--host 0.0.0.0`) so other devices on
    /// the network can reach the server. Off keeps it on loopback.
    var lanAccess = false
    /// Extra HTTP Host names to accept (`--allowed-host`), comma-separated:
    /// the Mac's `.local` name, a DNS name, or a tunnel or proxy hostname.
    var allowedHosts = ""
    /// Extra browser origins whose pages may call the API
    /// (`--allowed-origin`), comma-separated; `*` allows any.
    var allowedOrigins = ""
    var languageOnly = false
    var kvFormat = First.kvFormat
    /// How a hybrid model keeps its recurrent state (`--state-format`): fp32,
    /// or bf16 for half the memory and twice as many cached states.
    var stateFormat = First.stateFormat
    var neuralEngine = true
    var recalibrateANE = First.recalibrateANE
    var maxConcurrentRequests = First.maxConcurrentRequests
    var samplingDefaults = First.samplingDefaults
    var maxMemory = First.maxMemory
    var maxContext = First.maxContext
    /// Memory of the stores the engine streams from the SSD: a MoE target's
    /// routed experts (`--expert-memory`), Qwen3.8-Flash-Next's PLE table
    /// (`--ple-memory`), and the KV blocks read back for requests whose KV
    /// lives on the SSD (`--sparse-kv-memory`). Empty is the server's
    /// automatic plan, `off` loads the store whole, and a size such as `16G`
    /// caps it.
    var expertMemory = ""
    var pleMemory = ""
    var sparseKvMemory = ""
    /// Whether a draft's decode cycles verify every row (`all`) or let the
    /// verify budget choose (`auto`): `all` repeats its output, `auto` is
    /// faster but its sampled tokens vary between runs.
    var verifyRows = "auto"
    /// Whether idle weights are released after `residencySeconds`. Off passes
    /// `--idle-release off`, so the weights stay resident until the engine
    /// stops or `POST /v1/memory/release` asks for them.
    var unloadIdleWeights = First.unloadIdleWeights
    /// Seconds without a request before the engine releases the weights
    /// (`--idle-release`), when `unloadIdleWeights` is on.
    var residencySeconds = First.residencySeconds
    /// Whether a thinking block that repeats a short token cycle closes early
    /// (`--loop-guard`): 256 thinking tokens repeating a cycle of at most 8,
    /// after 64 of run-in, then the template's thinking end.
    var loopGuard = First.loopGuard
    /// How a chat request whose prompt would leave no room for the reply
    /// compacts its older turns into a note (`--compact-at`): empty for off,
    /// `auto`, or a fraction of the window such as `0.75`.
    var compactAt = ""
    /// The tokens of the newest turns a compaction keeps word for word
    /// (`--compact-keep`); empty for a quarter of the window.
    var compactKeep = ""
    /// Where the persistent SSD cache keeps its files (`--cache-dir`);
    /// empty is the server's own location.
    var cacheDir = ""
    /// Whether the engine may use the SSD for cached KV pages and states at
    /// all. Off keeps every cached prefix in memory and passes
    /// `--max-cache-disk 0`, which turns the disk tier off. On, the tier is
    /// persistent: a restart keeps the conversation prefixes.
    var diskCache = First.diskCache
    /// The SSD cache's quota. The default is a size; empty follows the
    /// volume's free space up to 64 GiB, and `0` turns the cache off.
    var maxCacheDisk = First.maxCacheDisk
    /// The most the SSD cache writes a day: the default paces the drive, and
    /// empty is no limit.
    var maxCacheDiskWrites = First.maxCacheDiskWrites
    var maxRequestSize = ""
    /// How long a queued or in-flight request may run (`--request-timeout`):
    /// a duration such as `30m`, empty for no limit.
    var requestTimeout = ""
    /// The largest resized image (`--max-image-pixels`), 65,536 to 4,194,304.
    var maxImagePixels = ""
    /// Decode time owed per unit of prefill time (`--decode-share`), empty
    /// for the server's 0.5.
    var decodeShare = ""
    /// Let the Mac sleep while requests run (`--allow-idle-sleep`).
    var allowIdleSleep = false
    /// Thinking tokens a request that sets no budget thinks
    /// (`--thinking-token-budget`), empty for no cap.
    var thinkingTokenBudget = ""
    /// Text that closes thinking where its budget runs out
    /// (`--thinking-end-text`), empty for the model's own.
    var thinkingEndText = ""
    /// Report the first served name in API responses and /v1/models
    /// (`--announce-served-name`); needs a served name.
    var announceServedName = false
    var apiKey = ""
    var servedNames = ""
    var reasoningEffort = ""
    /// Requests admitted at once, running or waiting.
    var maxConcurrency = First.maxConcurrency
    /// The row set this value was stored by, so a value an earlier build wrote
    /// can be told from one this build wrote. See `currentVersion`.
    var settingsVersion = ServerSettings.currentVersion

    /// The first-launch state, before anything is edited or stored.
    init() {}

    /// What the panel shows before anything is edited or stored.
    static let `default` = ServerSettings()

    // The stored JSON is decoded field by field: a value a later build added,
    // or one a hand edit corrupted, keeps its first-launch default instead of
    // failing the whole decode and dropping the user's configurations.
    private enum CodingKeys: String, CodingKey {
        case modelMode, modelID, modelDirectory, localKind
        case draftMode, draftDirectory, draftID, mmproj, port
        case lanAccess, allowedHosts, allowedOrigins
        case languageOnly, kvFormat, stateFormat, neuralEngine, maxMemory, maxContext
        case unloadIdleWeights, residencySeconds, loopGuard
        case cacheDir, compactAt, compactKeep
        case maxRequestSize, requestTimeout, maxImagePixels, decodeShare
        case allowIdleSleep, thinkingTokenBudget, thinkingEndText, announceServedName
        case apiKey, servedNames
        case reasoningEffort, maxConcurrency, maxConcurrentRequests, recalibrateANE, samplingDefaults
        case diskCache, maxCacheDisk, maxCacheDiskWrites
        case expertMemory, pleMemory, sparseKvMemory, verifyRows
        case settingsVersion
    }

    /// The row set this build writes, so a stored one can be told from those
    /// an earlier build wrote. `3` is the row set that carries the model
    /// selection again, after `2` dropped it: `2` turned the SSD cache off by
    /// default, and a row set without a version carries the switch's old
    /// default (`on`), which was not a choice the user made, so it reads as the
    /// new default — off. A row set that carries a version keeps the switch.
    /// `4` carries the idle-unload switch and moves the old ten-second
    /// residency to the new ten-minute default. `5` drops the eight options
    /// the engine no longer takes (speculation, the eviction preset, the idle
    /// spill and eviction, the prefill slice, the residency keep-alive); a row
    /// set that carries them keeps nothing this build reads.
    static let currentVersion = "5"

    /// The residency the app used to write by default. A value of exactly this
    /// from an older row set was the old default rather than a choice, and it
    /// made every pause of ten seconds reload the whole model; migration moves
    /// it to the new default. A value this build writes is kept as it is.
    static let legacyResidencySeconds = "10"

    /// Moves a stored old-default residency to this build's default and
    /// records the new row set. Returns whether anything changed.
    /// `storedVersion` is the row set the value came from, nil for one written
    /// before row sets carried a version.
    @discardableResult
    static func migrateLegacyResidency(_ settings: inout ServerSettings,
                                       storedVersion: String?) -> Bool {
        guard settings.residencySeconds == legacyResidencySeconds,
              storedVersion != currentVersion else { return false }
        settings.unloadIdleWeights = First.unloadIdleWeights
        settings.residencySeconds = First.residencySeconds
        settings.settingsVersion = currentVersion
        return true
    }

    init(from decoder: Decoder) throws {
        self.init()
        let container = try decoder.container(keyedBy: CodingKeys.self)
        func value<T: Decodable>(_ type: T.Type, _ key: CodingKeys) -> T? {
            try? container.decodeIfPresent(T.self, forKey: key)
        }
        modelMode = value(AppModel.ModelMode.self, .modelMode) ?? modelMode
        modelID = value(String.self, .modelID) ?? modelID
        modelDirectory = value(String.self, .modelDirectory) ?? modelDirectory
        localKind = value(String.self, .localKind) ?? localKind
        draftDirectory = value(String.self, .draftDirectory) ?? draftDirectory
        draftMode = value(String.self, .draftMode) ?? draftMode
        draftID = value(String.self, .draftID) ?? draftID
        mmproj = value(String.self, .mmproj) ?? mmproj
        port = value(Int.self, .port) ?? port
        lanAccess = value(Bool.self, .lanAccess) ?? lanAccess
        allowedHosts = value(String.self, .allowedHosts) ?? allowedHosts
        allowedOrigins = value(String.self, .allowedOrigins) ?? allowedOrigins
        languageOnly = value(Bool.self, .languageOnly) ?? languageOnly
        kvFormat = value(String.self, .kvFormat) ?? kvFormat
        stateFormat = value(String.self, .stateFormat) ?? stateFormat
        neuralEngine = value(Bool.self, .neuralEngine) ?? neuralEngine
        recalibrateANE = value(Bool.self, .recalibrateANE) ?? recalibrateANE
        maxConcurrentRequests = value(Int.self, .maxConcurrentRequests) ?? maxConcurrentRequests
        samplingDefaults = value(String.self, .samplingDefaults) ?? samplingDefaults
        maxMemory = value(String.self, .maxMemory) ?? maxMemory
        maxContext = value(String.self, .maxContext) ?? maxContext
        expertMemory = value(String.self, .expertMemory) ?? expertMemory
        pleMemory = value(String.self, .pleMemory) ?? pleMemory
        sparseKvMemory = value(String.self, .sparseKvMemory) ?? sparseKvMemory
        verifyRows = value(String.self, .verifyRows) ?? verifyRows
        unloadIdleWeights = value(Bool.self, .unloadIdleWeights) ?? unloadIdleWeights
        residencySeconds = value(String.self, .residencySeconds) ?? residencySeconds
        loopGuard = value(Bool.self, .loopGuard) ?? loopGuard
        cacheDir = value(String.self, .cacheDir) ?? cacheDir
        if let stored = value(String.self, .compactAt), Self.compactSetting(stored) != nil {
            compactAt = stored
        }
        if let stored = value(String.self, .compactKeep),
           Self.number(stored, in: 1...10_000_000) != nil {
            compactKeep = stored
        }
        // A configuration stored before the switch existed follows its quota:
        // a quota of `0` already meant "no disk cache", and one that named a
        // size meant the cache was on. One that named neither gets the
        // first-launch value, which is off.
        let storedDiskCache = value(Bool.self, .diskCache)
        let storedQuota = value(String.self, .maxCacheDisk)
        maxCacheDisk = storedQuota ?? maxCacheDisk
        diskCache = storedDiskCache
            ?? (storedQuota.map { $0.trimmingCharacters(in: .whitespaces) != "0" }
                ?? First.diskCache)
        maxCacheDiskWrites = value(String.self, .maxCacheDiskWrites) ?? maxCacheDiskWrites
        maxRequestSize = value(String.self, .maxRequestSize) ?? maxRequestSize
        requestTimeout = value(String.self, .requestTimeout) ?? requestTimeout
        maxImagePixels = value(String.self, .maxImagePixels) ?? maxImagePixels
        decodeShare = value(String.self, .decodeShare) ?? decodeShare
        allowIdleSleep = value(Bool.self, .allowIdleSleep) ?? allowIdleSleep
        thinkingTokenBudget = value(String.self, .thinkingTokenBudget) ?? thinkingTokenBudget
        thinkingEndText = value(String.self, .thinkingEndText) ?? thinkingEndText
        announceServedName = value(Bool.self, .announceServedName) ?? announceServedName
        apiKey = value(String.self, .apiKey) ?? apiKey
        servedNames = value(String.self, .servedNames) ?? servedNames
        reasoningEffort = value(String.self, .reasoningEffort) ?? reasoningEffort
        maxConcurrency = value(Int.self, .maxConcurrency) ?? maxConcurrency
        settingsVersion = value(String.self, .settingsVersion) ?? settingsVersion
        Self.sanitized(&self)
    }

    /// A digest that changes exactly when the settings do, so the autosave
    /// writes once per edit instead of once per keystroke.
    var fingerprint: String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        guard let data = try? encoder.encode(self) else { return "" }
        return data.base64EncodedString()
    }

    /// Row sets this build can read a choice from: the one it writes, and the
    /// ones before it, which already turned the SSD cache off by default.
    static let knownVersions: Set<String> = ["2", "3", "4", currentVersion]

    /// The settings as the store's key/value rows, in a fixed order.
    var rows: [(key: String, value: String)] {
        [
            ("settingsVersion", Self.currentVersion),
            ("modelMode", modelMode.rawValue),
            ("modelID", modelID),
            ("modelDirectory", modelDirectory),
            ("localKind", localKind),
            ("draftDirectory", draftDirectory),
            ("draftMode", draftMode),
            ("draftID", draftID),
            ("mmproj", mmproj),
            ("port", String(port)),
            ("lanAccess", lanAccess ? "1" : "0"),
            ("allowedHosts", allowedHosts),
            ("allowedOrigins", allowedOrigins),
            ("languageOnly", languageOnly ? "1" : "0"),
            ("kvFormat", kvFormat),
            ("stateFormat", stateFormat),
            ("neuralEngine", neuralEngine ? "1" : "0"),
            ("recalibrateANE", recalibrateANE ? "1" : "0"),
            ("maxConcurrentRequests", String(maxConcurrentRequests)),
            ("samplingDefaults", samplingDefaults),
            ("maxMemory", maxMemory),
            ("maxContext", maxContext),
            ("expertMemory", expertMemory),
            ("pleMemory", pleMemory),
            ("sparseKvMemory", sparseKvMemory),
            ("verifyRows", verifyRows),
            ("unloadIdleWeights", unloadIdleWeights ? "1" : "0"),
            ("residencySeconds", residencySeconds),
            ("loopGuard", loopGuard ? "1" : "0"),
            ("cacheDir", cacheDir),
            ("compactAt", compactAt),
            ("compactKeep", compactKeep),
            ("diskCache", diskCache ? "1" : "0"),
            ("maxCacheDisk", maxCacheDisk),
            ("maxCacheDiskWrites", maxCacheDiskWrites),
            ("maxRequestSize", maxRequestSize),
            ("requestTimeout", requestTimeout),
            ("maxImagePixels", maxImagePixels),
            ("decodeShare", decodeShare),
            ("allowIdleSleep", allowIdleSleep ? "1" : "0"),
            ("thinkingTokenBudget", thinkingTokenBudget),
            ("thinkingEndText", thinkingEndText),
            ("announceServedName", announceServedName ? "1" : "0"),
            ("apiKey", apiKey),
            ("servedNames", servedNames),
            ("reasoningEffort", reasoningEffort),
            ("maxConcurrency", String(maxConcurrency)),
        ]
    }

    /// Rebuilds the settings from stored rows. A key that is absent keeps its
    /// first-launch value, and one that is unparsable or out of the range the
    /// launcher accepts does too, so a hand-edited database cannot make the
    /// next launch start a server that refuses to run.
    init(rows: [String: String]) {
        self.init()
        if let value = rows["settingsVersion"] { settingsVersion = value }
        if let raw = rows["modelMode"], let mode = AppModel.ModelMode(rawValue: raw) {
            modelMode = mode
        }
        if let value = rows["modelID"] { modelID = value }
        if let value = rows["modelDirectory"] { modelDirectory = value }
        if let value = rows["localKind"], Self.localKinds.contains(value) { localKind = value }
        if let value = rows["draftDirectory"] { draftDirectory = value }
        if let value = rows["draftMode"], Self.draftModes.contains(value) { draftMode = value }
        if let value = rows["draftID"] { draftID = value }
        if let value = rows["mmproj"] { mmproj = value }
        if let value = Self.number(rows["port"], in: 0...65_535) { port = value }
        if let value = rows["lanAccess"] { lanAccess = value == "1" }
        if let value = rows["allowedHosts"] { allowedHosts = value }
        if let value = rows["allowedOrigins"] { allowedOrigins = value }
        if let value = rows["languageOnly"] { languageOnly = value == "1" }
        if let value = rows["kvFormat"], Self.kvFormats.contains(value) { kvFormat = value }
        if let value = rows["stateFormat"], Self.stateFormats.contains(value) {
            stateFormat = value
        }
        if let value = rows["neuralEngine"] { neuralEngine = value == "1" }
        if let value = rows["recalibrateANE"] { recalibrateANE = value == "1" }
        if let value = Self.number(rows["maxConcurrentRequests"], in: 1...4) {
            maxConcurrentRequests = value
        }
        if let value = rows["samplingDefaults"] { samplingDefaults = value }
        if let value = rows["maxMemory"] { maxMemory = value }
        if let value = rows["maxContext"] { maxContext = value }
        if let value = Self.streamedSetting(rows["expertMemory"]) { expertMemory = value }
        if let value = Self.streamedSetting(rows["pleMemory"]) { pleMemory = value }
        if let value = Self.streamedSetting(rows["sparseKvMemory"]) { sparseKvMemory = value }
        if let value = rows["verifyRows"], Self.verifyRowsOptions.contains(value) {
            verifyRows = value
        }
        if let value = rows["unloadIdleWeights"] { unloadIdleWeights = value == "1" }
        if let value = rows["residencySeconds"],
           Self.number(value, in: 1...86_400) != nil {
            residencySeconds = value
        }
        if let value = rows["loopGuard"] { loopGuard = value == "1" }
        if let value = rows["maxCacheDisk"] { maxCacheDisk = value }
        // The switch's own row is a choice only once a build that knew it wrote
        // the rows with a version. A row set from before that carries the old
        // default (on) for every install, which is not a choice anyone made, so
        // it reads as the new default instead of turning the cache back on; the
        // next save writes the version, and from then on the row is the user's.
        if let version = rows["settingsVersion"], Self.knownVersions.contains(version),
           let value = rows["diskCache"] {
            diskCache = value == "1"
        }
        if let value = rows["cacheDir"] { cacheDir = value }
        if let value = rows["compactAt"], Self.compactSetting(value) != nil {
            compactAt = value
        }
        if let value = Self.number(rows["compactKeep"], in: 1...10_000_000) {
            compactKeep = String(value)
        }
        if let value = rows["maxCacheDiskWrites"] { maxCacheDiskWrites = value }
        if let value = rows["maxRequestSize"] { maxRequestSize = value }
        if let value = rows["requestTimeout"], Self.duration(value) != nil {
            requestTimeout = value
        }
        if let value = Self.number(rows["maxImagePixels"], in: 65_536...4_194_304) {
            maxImagePixels = String(value)
        }
        if let value = rows["decodeShare"], Self.decimal(value) != nil {
            decodeShare = value
        }
        if let value = rows["allowIdleSleep"] { allowIdleSleep = value == "1" }
        if let value = Self.number(rows["thinkingTokenBudget"], in: 0...1_000_000) {
            thinkingTokenBudget = String(value)
        }
        if let value = rows["thinkingEndText"] { thinkingEndText = value }
        if let value = rows["announceServedName"] { announceServedName = value == "1" }
        if let value = rows["apiKey"] { apiKey = value }
        if let value = rows["servedNames"] { servedNames = value }
        if let value = rows["reasoningEffort"],
           value.isEmpty || Self.reasoningEfforts.contains(value) {
            reasoningEffort = value
        }
        // The launcher refuses a queue size of zero or less, so one that
        // cannot run falls back to the first-launch limit.
        if let value = Self.number(rows["maxConcurrency"], in: 1...4096) {
            maxConcurrency = value
        }
        Self.sanitized(&self)
    }

    /// A streamed store's setting: empty (the server's automatic plan),
    /// `auto`, `off`, or a positive size such as `16G`, `1200M` or `0.75G`.
    /// Anything else falls back to the first-launch value, so a hand-edited
    /// database cannot make the next launch start a server that refuses to.
    private static func streamedSetting(_ raw: String?) -> String? {
        guard let raw else { return nil }
        let value = raw.trimmingCharacters(in: .whitespaces)
        if value.isEmpty || value.caseInsensitiveCompare("auto") == .orderedSame
            || value.caseInsensitiveCompare("off") == .orderedSame {
            return value.isEmpty ? "" : value.lowercased()
        }
        var number = Substring(value)
        if let last = value.last, "KMGT".contains(last) {
            number = value.dropLast()
        }
        guard let amount = Double(number), amount > 0 else { return nil }
        return value
    }

    /// A duration as the server takes one: seconds, or a number with an s, m
    /// or h suffix; `off` for no limit.
    static func duration(_ raw: String?) -> String? {
        guard let raw else { return nil }
        let value = raw.trimmingCharacters(in: .whitespaces).lowercased()
        if value.isEmpty || value == "off" { return value }
        let digits = value.last.map { "smh".contains($0) } == true ? value.dropLast() : value[...]
        guard !digits.isEmpty, digits.allSatisfy(\.isNumber) else { return nil }
        return value
    }

    /// `--compact-at`'s value: off (empty), `auto`, or a fraction of the
    /// window between 0 and 1.
    static func compactSetting(_ raw: String?) -> String? {
        guard let raw else { return nil }
        let value = raw.trimmingCharacters(in: .whitespaces).lowercased()
        if value.isEmpty || value == "auto" { return value }
        guard let fraction = Double(value), fraction > 0, fraction < 1 else { return nil }
        return value
    }

    /// A nonnegative decimal, such as the decode share.
    static func decimal(_ raw: String?) -> String? {
        guard let raw else { return nil }
        let value = raw.trimmingCharacters(in: .whitespaces)
        guard let number = Double(value), number.isFinite, number >= 0 else { return nil }
        return value
    }

    private static func number(_ raw: String?, in range: ClosedRange<Int>) -> Int? {
        guard let raw, let value = Int(raw), range.contains(value) else { return nil }
        return value
    }
}
