import Testing
@testable import MiniSkydiveKit

private func requireBubble(_ value: LiveBubble?) throws -> LiveBubble {
    try #require(value)
}

@Test("One reply retains its identity and caption destination through the final snapshot")
func cumulativeReplies() throws {
    var state = ReplyPresentation()
    let first = try requireBubble(state.update("你", final: false, captions: true))
    #expect(!first.isFinal)
    #expect(state.update("你", final: false, captions: true) == nil)
    let reply = String(repeating: "你好，世界！", count: 52)
    for n in 2...reply.count {
        let update = try requireBubble(state.update(String(reply.prefix(n)), final: false, captions: false))
        #expect(update.id == first.id)
        #expect(update.usesScreenCaption)
    }
    let last = try requireBubble(state.update(reply, final: true, captions: false))
    #expect(last.isFinal && last.id == first.id && last.text == reply && last.usesScreenCaption)
    let subsequent = try requireBubble(state.update("新问题", final: true, captions: false))
    #expect(subsequent.id != first.id && !subsequent.usesScreenCaption)
}

@Test("Closing a partial bubble hides later chunks, interruption frees the next reply")
func partialDismissal() throws {
    var state = ReplyPresentation()
    let first = try requireBubble(state.update("一", final: false, captions: false))
    state.dismiss()
    #expect(state.update("一二", final: false, captions: false) == nil)
    #expect(state.update("一二三", final: true, captions: false) == nil)
    let second = try requireBubble(state.update("四", final: false, captions: false))
    #expect(first.id != second.id)
    state.reset()
    let third = try requireBubble(state.update("五", final: false, captions: false))
    let correction = try requireBubble(state.update("伍", final: true, captions: false))
    #expect(second.id != third.id && third.id == correction.id)
    #expect(correction.text == "伍" && correction.isFinal)
}
