import Foundation

enum ModelWeightCache {
    static var directory: URL {
        if let configured = ProcessInfo.processInfo.environment["SPLASH_WEIGHT_CACHE"],
           !configured.isEmpty {
            let expanded = (configured as NSString).expandingTildeInPath
            return URL(fileURLWithPath: expanded, isDirectory: true)
        }
        let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Caches", isDirectory: true)
        return caches
            .appendingPathComponent("Splash", isDirectory: true)
            .appendingPathComponent("weight-images", isDirectory: true)
    }

    static func clear() throws {
        guard FileManager.default.fileExists(atPath: directory.path) else { return }
        let versions = try FileManager.default.contentsOfDirectory(
            at: directory,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        )
        for version in versions where version.lastPathComponent.hasPrefix("image-v") {
            try FileManager.default.removeItem(at: version)
        }
    }
}
