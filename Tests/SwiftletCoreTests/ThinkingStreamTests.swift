import Testing
@testable import SwiftletCore

@Suite struct ThinkingStreamTests {
    // Every two cuts, including inside the tag, the separator, and a
    // decomposed grapheme. Check both assembled text and stream ordering.
    @Test(arguments: [true, false])
    func allBoundaries(bare: Bool) {
        let thought = "α</th</thinX</<tool_call>test</tool_call>e\u{301}"
        let answer = "\n\n  ☕</think>!"
        let scalars = Array((thought + "</think>" + (bare ? "" : "\n\n") + answer).unicodeScalars)
        for i in 0...scalars.count {
            for j in i...scalars.count {
                var split = ThinkingStream(enabled: true, bareTag: bare)
                var r = "", a = ""
                for chunk in [scalars[..<i], scalars[i..<j], scalars[j...]] {
                    let part = split.consume(String(String.UnicodeScalarView(chunk)))
                    #expect(a.isEmpty || part.reasoning.isEmpty)
                    r += part.reasoning
                    a += part.content
                }
                let rest = split.finish()
                #expect(r + rest.reasoning == thought)
                #expect(a + rest.content == answer)
            }
        }
    }

    @Test func incompleteTagIsReasoning() {
        var split = ThinkingStream(enabled: true, bareTag: false)
        let part = split.consume("draft</thi")
        #expect(part.reasoning == "draft")
        #expect(part.content.isEmpty)
        let rest = split.finish()
        #expect(rest.reasoning == "</thi")
        #expect(rest.content.isEmpty)
        #expect(split.finish().reasoning.isEmpty)
    }

    @Test func disabledAndEmptyBlocks() {
        var off = ThinkingStream(enabled: false, bareTag: false)
        #expect(off.consume("literal</think>").content == "literal</think>")
        var on = ThinkingStream(enabled: true, bareTag: false)
        #expect(on.consume("</think>\n").content.isEmpty)
        #expect(on.consume("  indent").content == "\n  indent")
    }
}
