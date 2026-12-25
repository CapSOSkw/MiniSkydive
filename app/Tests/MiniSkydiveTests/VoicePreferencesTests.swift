import Foundation
import Testing
@testable import MiniSkydiveKit

@Test("Voice preferences keep an existing prompt when only the voice or speed changes")
func savedVoicePreferences() throws {
    let id = "MiniSkydiveVoiceTests-" + UUID().uuidString
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(id)
    let defaults = try #require(UserDefaults(suiteName: id))
    defer {
        defaults.removePersistentDomain(forName: id)
        try? FileManager.default.removeItem(at: directory)
    }
    func read() throws -> VoicePreferences {
        try VoicePreferences.load(defaultStyle: "默认", directory: directory, defaults: defaults)
    }
    let initial = try read()
    #expect(initial == VoicePreferences(name: "coral", speed: 1.0, style: "默认"))
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    let original = Data("贾维斯风格。\n".utf8)
    let file = directory.appendingPathComponent("voice-style.txt")
    try original.write(to: file)
    var value = try read()
    #expect(value.style == "贾维斯风格。")
    value.name = "cedar"
    value.speed = 1.15
    try value.save(directory: directory, defaults: defaults, writeStyle: false)
    #expect(try read() == value)
    #expect(try Data(contentsOf: file) == original)
    value.style = "温和，简洁。"
    try value.save(directory: directory, defaults: defaults)
    #expect(try read() == value)
    defaults.set("invalid", forKey: "ms.voice.name")
    defaults.set(9, forKey: "ms.voice.speed")
    #expect(try read() == VoicePreferences(style: value.style))
}

@Test("Sound UI range and UTF-8 byte limits")
func voiceValidation() {
    #expect(VoicePreferences.names.count == 10)
    #expect(VoicePreferences(speed: 0.70).valid)
    #expect(VoicePreferences(speed: 1.50).valid)
    #expect(!VoicePreferences(speed: 0.6).valid)
    #expect(!VoicePreferences(name: "invalid").valid)
    #expect(VoicePreferences(style: String(repeating: "a", count: 8192)).valid)
    #expect(!VoicePreferences(style: String(repeating: "你", count: 2731)).valid)
}
