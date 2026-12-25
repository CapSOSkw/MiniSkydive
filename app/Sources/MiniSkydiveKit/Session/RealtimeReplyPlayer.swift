import AVFoundation
import Foundation

/// Azure Realtime sends mono, signed little-endian PCM16 at 24 kHz.
/// The mixer resamples to the current Mac output device's sample rate.
final class RealtimeReplyPlayer {
    private let queue = DispatchQueue(label: "MiniSkydive.reply-audio", qos: .userInitiated)
    private let engine = AVAudioEngine()
    private let node = AVAudioPlayerNode()
    private var connected = false
    private var sequence: UInt64 = 0
    private var reportedFailure = false

    static func buffer(from pcm: Data) -> AVAudioPCMBuffer? {
        guard !pcm.isEmpty, pcm.count.isMultiple(of: 2), pcm.count <= 2_400_000,
              let format = AVAudioFormat(standardFormatWithSampleRate: 24_000, channels: 1),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(pcm.count / 2)),
              let samples = buffer.floatChannelData?[0] else { return nil }
        buffer.frameLength = buffer.frameCapacity
        pcm.withUnsafeBytes { bytes in
            for i in 0..<Int(buffer.frameLength) {
                let sample = bytes.loadUnaligned(fromByteOffset: 2 * i, as: Int16.self)
                samples[i] = Float(Int16(littleEndian: sample)) / 32768
            }
        }
        return buffer
    }

    func enqueue(_ pcm: Data, onComplete: (() -> Void)? = nil, onFailure: @escaping (String) -> Void) {
        queue.async { [weak self] in
            guard let self, let buffer = Self.buffer(from: pcm) else { return }
            if !self.connected {
                self.engine.attach(self.node)
                self.engine.connect(self.node, to: self.engine.mainMixerNode, format: buffer.format)
                self.connected = true
            }
            do {
                if !self.engine.isRunning {
                    guard self.engine.outputNode.outputFormat(forBus: 0).channelCount > 0 else {
                        throw CocoaError(.featureUnsupported)
                    }
                    try self.engine.start()
                }
                self.sequence &+= 1
                let current = self.sequence
                self.node.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { [weak self] _ in
                    self?.queue.async { [weak self] in
                        guard let self, self.sequence == current else { return }
                        self.node.stop()
                        self.engine.pause()
                        onComplete?()
                    }
                }
                if !self.node.isPlaying { self.node.play() }
                self.reportedFailure = false
            } catch {
                if onComplete != nil || !self.reportedFailure {
                    self.reportedFailure = true
                    onFailure("无法播放回复，请检查 Mac 声音输出设备。文字回复仍会显示。")
                }
            }
        }
    }

    func stop() {
        queue.async { [weak self] in
            guard let self, self.connected else { return }
            self.sequence &+= 1
            self.node.stop()
            if self.engine.isRunning { self.engine.pause() }
        }
    }
}
