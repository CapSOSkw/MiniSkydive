import Foundation

/// The provider sends cumulative snapshots, followed by one complete reply.
/// Keep a single identity and display destination until the reply finishes.
public struct ReplyPresentation {
    private var current: LiveBubble?
    private var dismissed = false

    public init() {}

    public mutating func update(_ text: String, final: Bool, captions: Bool) -> LiveBubble? {
        defer { if final { reset() } }
        guard !dismissed, !text.isEmpty else { return nil }
        if !final && current?.text == text { return nil }
        let snapshot = LiveBubble(
            id: current?.id ?? UUID(), text: text, isFinal: final,
            usesScreenCaption: current?.usesScreenCaption ?? (captions && text.count <= 180)
        )
        current = snapshot
        return snapshot
    }

    public mutating func dismiss() {
        dismissed = current != nil
    }

    public mutating func reset() {
        current = nil
        dismissed = false
    }
}
