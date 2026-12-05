import Foundation

/// The settings every configuration shares: the endpoint the server listens
/// on, the API's key and request limits, and what the cache does while the
/// server is idle. They live on the Settings page rather than in a model
/// configuration, because they describe the app's server, not the model it
/// happens to serve. How the engine runs — precision, admission and thinking
/// — belongs to the configuration instead.
///
/// `ServerSettings` still carries the whole command line, so the store, the
/// launch arguments and the selfcheck keep one value to pass around. This
/// value is the share that belongs to the app, and `applying(to:)` is how it
/// reaches that value at a start.
struct GlobalSettings: Codable, Equatable {
    static let `default` = GlobalSettings()

    var port = ServerSettings.First.port
    /// Listen on every IPv4 interface (`--host 0.0.0.0`) so other devices on
    /// the network can reach the server. Off keeps it on loopback.
    var lanAccess = false
    /// Extra HTTP Host names to accept (`--allowed-host`), comma-separated.
    var allowedHosts = ""
    /// Extra browser origins whose pages may call the API
    /// (`--allowed-origin`), comma-separated; `*` allows any.
    var allowedOrigins = ""

    /// Whether idle weights are released after `residencySeconds`.
    var unloadIdleWeights = ServerSettings.First.unloadIdleWeights
    var residencySeconds = ServerSettings.First.residencySeconds
    var cacheDir = ""
    /// Whether the engine may use the SSD for cached KV pages and states.
    var diskCache = ServerSettings.First.diskCache
    var maxCacheDisk = ServerSettings.First.maxCacheDisk
    var maxCacheDiskWrites = ServerSettings.First.maxCacheDiskWrites

    /// Whether a thinking block that repeats a short token cycle closes early
    /// (`--loop-guard`): 256 thinking tokens repeating a cycle of at most 8,
    /// after 64 of run-in, then the template's thinking end.
    var loopGuard = ServerSettings.First.loopGuard
    /// How a chat request whose prompt would leave no room for the reply
    /// compacts its older turns into a note (`--compact-at`): empty for off,
    /// `auto` for one that compacts when the prompt and the reply would pass
    /// the window minus 1,024 tokens, or a fraction such as `0.75` for a share
    /// of the window the prompt must reach.
    var compactAt = ""
    /// The tokens of the newest turns a compaction keeps word for word
    /// (`--compact-keep`); empty for a quarter of the window, at most 20,000.
    var compactKeep = ""

    /// The API's access and request policy.
    var apiKey = ""
    var servedNames = ""
    var announceServedName = false
    var maxRequestSize = ""
    /// How long a queued or in-flight request may run (`--request-timeout`):
    /// a duration such as `30m`, empty for no limit.
    var requestTimeout = ""
    /// The largest resized image (`--max-image-pixels`), 65,536 to 4,194,304.
    var maxImagePixels = ""
    /// Let the Mac sleep while requests run (`--allow-idle-sleep`).
    var allowIdleSleep = false

    init() {}

    /// The app-owned share of a complete configuration, as the store and the
    /// model library keep it.
    init(_ settings: ServerSettings) {
        port = settings.port
        lanAccess = settings.lanAccess
        allowedHosts = settings.allowedHosts
        allowedOrigins = settings.allowedOrigins
        unloadIdleWeights = settings.unloadIdleWeights
        residencySeconds = settings.residencySeconds
        cacheDir = settings.cacheDir
        loopGuard = settings.loopGuard
        compactAt = settings.compactAt
        compactKeep = settings.compactKeep
        diskCache = settings.diskCache
        maxCacheDisk = settings.maxCacheDisk
        maxCacheDiskWrites = settings.maxCacheDiskWrites
        apiKey = settings.apiKey
        servedNames = settings.servedNames
        announceServedName = settings.announceServedName
        maxRequestSize = settings.maxRequestSize
        requestTimeout = settings.requestTimeout
        maxImagePixels = settings.maxImagePixels
        allowIdleSleep = settings.allowIdleSleep
    }

    /// Copy this share onto a complete configuration, leaving the model's own
    /// fields as they are.
    func applying(to settings: inout ServerSettings) {
        settings.port = port
        settings.lanAccess = lanAccess
        settings.allowedHosts = allowedHosts
        settings.allowedOrigins = allowedOrigins
        settings.unloadIdleWeights = unloadIdleWeights
        settings.residencySeconds = residencySeconds
        settings.cacheDir = cacheDir
        settings.loopGuard = loopGuard
        settings.compactAt = compactAt
        settings.compactKeep = compactKeep
        settings.diskCache = diskCache
        settings.maxCacheDisk = maxCacheDisk
        settings.maxCacheDiskWrites = maxCacheDiskWrites
        settings.apiKey = apiKey
        settings.servedNames = servedNames
        settings.announceServedName = announceServedName
        settings.maxRequestSize = maxRequestSize
        settings.requestTimeout = requestTimeout
        settings.maxImagePixels = maxImagePixels
        settings.allowIdleSleep = allowIdleSleep
    }
}
