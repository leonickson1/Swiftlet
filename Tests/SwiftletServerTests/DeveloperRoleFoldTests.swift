import Foundation
import Testing
@testable import SwiftletServer

/// OpenAI SDKs send system prompts as the `developer` role. The role string
/// used to pass raw into the checkpoint's chat template, which either drops
/// the message (a template that only renders roles it names) or renders a
/// role the model never saw. For templates that do not name `developer`, the
/// server folds it to `system`; templates that do name it get it untouched.
@Suite struct DeveloperRoleFoldTests {
    private func decode(_ json: String) throws -> ChatRequest {
        try JSONDecoder().decode(ChatRequest.self, from: Data(json.utf8))
    }

    private func config(template: Any?) -> Data {
        var cfg: [String: Any] = ["tokenizer_class": "Qwen2Tokenizer"]
        if let template { cfg["chat_template"] = template }
        return (try? JSONSerialization.data(withJSONObject: cfg)) ?? Data()
    }

    // MARK: template probe

    @Test func templateNamingDeveloperIsDetected() {
        let template = "{% for m in messages %}{% if m.role == 'developer' %}...{% endif %}{% endfor %}"
        #expect(templateNamesDeveloperRole(tokenizerConfig: config(template: template)))
    }

    @Test func templateWithoutDeveloperIsDetected() {
        let template = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>{% endfor %}"
        #expect(!templateNamesDeveloperRole(tokenizerConfig: config(template: template)))
    }

    /// The list-of-named-templates form some checkpoints ship: a mention in
    /// any member counts.
    @Test func listFormTemplatesAreSearched() {
        let list: [[String: Any]] = [
            ["name": "default", "template": "{{ messages }}"],
            ["name": "tool_use", "template": "{% if m.role == 'developer' %}{% endif %}"],
        ]
        #expect(templateNamesDeveloperRole(tokenizerConfig: config(template: list)))
        let plain: [[String: Any]] = [["name": "default", "template": "{{ messages }}"]]
        #expect(!templateNamesDeveloperRole(tokenizerConfig: config(template: plain)))
    }

    /// No template, no config, or unreadable bytes: fold (the safe direction —
    /// the message's content survives as system instructions).
    @Test func absentOrUnreadableTemplateMeansFold() {
        #expect(!templateNamesDeveloperRole(tokenizerConfig: config(template: nil)))
        #expect(!templateNamesDeveloperRole(tokenizerConfig: Data()))
        #expect(!templateNamesDeveloperRole(tokenizerConfig: Data("not json".utf8)))
    }

    // MARK: the fold

    @Test func developerFoldsToSystemWhenTemplateDoesNotNameIt() throws {
        let request = try decode(
            #"{"messages":[{"role":"developer","content":"be terse"},{"role":"user","content":"hi"}]}"#
        )
        let folded = chatMessages(request, foldDeveloperRole: true)
        #expect(folded.map { $0["role"] } == ["system", "user"])
        #expect(folded[0]["content"] == "be terse", "the instructions survive the fold")
    }

    @Test func developerPassesThroughWhenTemplateNamesIt() throws {
        let request = try decode(
            #"{"messages":[{"role":"developer","content":"be terse"},{"role":"user","content":"hi"}]}"#
        )
        let kept = chatMessages(request, foldDeveloperRole: false)
        #expect(kept.map { $0["role"] } == ["developer", "user"])
    }

    @Test func otherRolesAreUntouchedEitherWay() throws {
        let request = try decode(
            #"{"messages":[{"role":"system","content":"s"},{"role":"user","content":"u"},{"role":"assistant","content":"a"}]}"#
        )
        for fold in [true, false] {
            let out = chatMessages(request, foldDeveloperRole: fold)
            #expect(out.map { $0["role"] } == ["system", "user", "assistant"])
            #expect(out.map { $0["content"] } == ["s", "u", "a"])
        }
    }
}
