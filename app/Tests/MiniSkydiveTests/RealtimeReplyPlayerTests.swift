import AVFoundation
import Foundation
import Testing
@testable import MiniSkydiveKit

@Test("Reply audio decodes Azure PCM16LE, including the signed limits")
func replyAudioDecoding() throws {
    let pcm = Data([0, 128, 0, 192, 0, 0, 0, 64, 255, 127])
    let buffer = try #require(RealtimeReplyPlayer.buffer(from: pcm))
    #expect(buffer.format.sampleRate == 24_000)
    #expect(buffer.format.channelCount == 1)
    #expect(buffer.frameLength == 5)
    let values = try #require(buffer.floatChannelData?[0])
    #expect(Array(UnsafeBufferPointer(start: values, count: 5)) == [-1, -0.5, 0, 0.5, 32767.0 / 32768.0])
    #expect(RealtimeReplyPlayer.buffer(from: Data()) == nil)
    #expect(RealtimeReplyPlayer.buffer(from: Data([1])) == nil)
}
