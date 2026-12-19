import unittest
from types import SimpleNamespace

from alfred.agent import answer_capability_question
from alfred.conversation import ConversationMemory
from alfred.router import analyze_request
from alfred.tooling import ToolRegistry


class Decider:
    def __init__(self, answer):
        self.answer = answer

    def choose(self, subject, question, criteria, **kwargs):
        assert self.answer in criteria
        return self.answer


class SequencedDecider:
    def __init__(self, answers):
        self.answers = iter(answers)

    def choose(self, subject, question, criteria, **kwargs):
        answer = next(self.answers)
        assert answer in criteria
        return answer


class CapabilityReportingTests(unittest.TestCase):
    def test_ability_question_routes_to_catalog_without_starting_codex(self):
        question = "Could you change your own code if I asked?"
        context = SimpleNamespace(
            decider=Decider("capabilities"),
            recent_history=[{"role": "user", "content": question}],
        )
        decision = analyze_request(context, question, ToolRegistry())
        self.assertEqual(decision.intent, "capabilities")
        self.assertIsNone(decision.tool_name)

    def test_execution_request_remains_a_codex_action(self):
        question = "Ask Codex to change your code now"
        context = SimpleNamespace(
            decider=Decider("codex_request"),
            recent_history=[{"role": "user", "content": question}],
        )
        decision = analyze_request(context, question, ToolRegistry())
        self.assertEqual(decision.intent, "codex_request")
        self.assertEqual(decision.tool_name, "codex")

    def test_search_ability_question_stays_a_capability_question(self):
        question = "Can you look things up online?"
        context = SimpleNamespace(
            decider=SequencedDecider(["web_search", "ability"]),
            recent_history=[{"role": "user", "content": question}],
        )
        decision = analyze_request(context, question, ToolRegistry())
        self.assertEqual(decision.intent, "capabilities")
        self.assertIsNone(decision.tool_name)

    def test_chat_fallback_can_recover_capability_question(self):
        question = "What can you do with my files?"
        context = SimpleNamespace(
            decider=SequencedDecider(["chat", "ask", "capabilities"]),
            recent_history=[{"role": "user", "content": question}],
        )
        decision = analyze_request(context, question, ToolRegistry())
        self.assertEqual(decision.intent, "capabilities")
        self.assertIsNone(decision.tool_name)

    def test_capability_answer_receives_current_catalog_and_confirmation_policy(self):
        question = "Can you add functionality to your own code?"
        memory = ConversationMemory(12, str.strip)
        memory.append("user", question)
        captured = []

        def chat(messages):
            captured.append(messages)
            return {"message": {"content": "Yes, through Codex after your confirmation."}}

        registry = ToolRegistry(SimpleNamespace(name="codex"), SimpleNamespace(name="image"))
        answer = answer_capability_question(
            question, "en", memory, SimpleNamespace(system_prompt="You are Alfred."),
            chat, registry, str.strip,
        )
        self.assertEqual(answer, "Yes, through Codex after your confirmation.")
        system = captured[0][0]["content"]
        self.assertIn("run_codex", system)
        self.assertIn("Alfred's own project code", system)
        self.assertIn('"confirmation":"always"', system)
        self.assertIn('"image"', system)


if __name__ == "__main__":
    unittest.main()
