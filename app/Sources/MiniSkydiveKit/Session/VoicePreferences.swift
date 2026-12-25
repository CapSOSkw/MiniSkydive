import Foundation

public struct VoicePreferences: Equatable, Sendable {
    public static let names = ["alloy", "ash", "ballad", "coral", "echo", "sage", "shimmer", "verse", "marin", "cedar"]
    public static let speedRange = 0.7...1.5
    public static let maxStyleBytes = 8192
    public var name: String
    public var speed: Double
    public var style: String

    public init(name: String = "coral", speed: Double = 1, style: String = "") {
        self.name = name
        self.speed = speed
        self.style = style
    }

    public var valid: Bool {
        Self.names.contains(name) && Self.speedRange.contains(speed) && style.utf8.count <= Self.maxStyleBytes
    }

    public static func audio(defaults: UserDefaults = .standard) -> Self {
        let name = defaults.string(forKey: "ms.voice.name") ?? "coral"
        let speed = defaults.double(forKey: "ms.voice.speed")
        return Self(name: names.contains(name) ? name : "coral", speed: speedRange.contains(speed) ? speed : 1)
    }

    public static func load(defaultStyle: String, directory: URL = BrainLauncher.supportDirectoryURL,
                            defaults: UserDefaults = .standard) throws -> Self {
        var value = audio(defaults: defaults)
        value.style = defaultStyle
        let file = directory.appendingPathComponent("voice-style.txt")
        if FileManager.default.fileExists(atPath: file.path) {
            let info = try file.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey])
            guard info.isSymbolicLink != true, info.isRegularFile == true, (info.fileSize ?? 0) <= maxStyleBytes else {
                throw CocoaError(.fileReadCorruptFile)
            }
            let text = try String(contentsOf: file, encoding: .utf8)
                .trimmingCharacters(in: CharacterSet.whitespacesAndNewlines.union(CharacterSet(charactersIn: "\u{FEFF}")))
            if !text.isEmpty { value.style = text }
        }
        return value
    }

    public func save(directory: URL = BrainLauncher.supportDirectoryURL, defaults: UserDefaults = .standard,
                     writeStyle: Bool = true) throws {
        guard valid else { throw CocoaError(.fileWriteInvalidFileName) }
        if writeStyle {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true,
                                                    attributes: [.posixPermissions: 0o700])
            let file = directory.appendingPathComponent("voice-style.txt")
            try Data(style.utf8).write(to: file, options: .atomic)
            try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: file.path)
        }
        defaults.set(name, forKey: "ms.voice.name")
        defaults.set(speed, forKey: "ms.voice.speed")
    }
}

public struct VoiceSettingsResult: Sendable {
    public let id: String
    public let status: String
    public let message: String?
    public let pcm: Data?
}
