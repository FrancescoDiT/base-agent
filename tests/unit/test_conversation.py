"""Unit tests of the Conversation: the bounded, append-only chat history."""

import dataclasses
import unittest

from base_agent.agent import ChatMessage, Conversation, QuestionRejectedError
from base_agent.agent.conversation import SYSTEM_PROMPT


class ConversationTests(unittest.TestCase):
    def test_a_new_conversation_holds_only_the_system_prompt(self) -> None:
        conversation = Conversation()
        self.assertEqual(conversation.messages, (ChatMessage("system", SYSTEM_PROMPT),))
        self.assertEqual(len(conversation), 1)

    def test_the_system_prompt_is_configurable(self) -> None:
        self.assertEqual(Conversation("Be brief.").messages[0], ChatMessage("system", "Be brief."))

    def test_conversations_do_not_share_history(self) -> None:
        first, second = Conversation(), Conversation()
        first.record_turn("q", "a")
        self.assertEqual(len(first), 3)
        self.assertEqual(len(second), 1)

    def test_a_turn_records_the_question_and_the_answer(self) -> None:
        conversation = Conversation()
        conversation.record_turn("q", "a")
        self.assertEqual(conversation.messages[1:], (ChatMessage("user", "q"), ChatMessage("assistant", "a")))

    def test_the_prompt_adds_the_question_without_recording_it(self) -> None:
        conversation = Conversation()
        prompt = conversation.prompt_for("q")
        self.assertEqual(prompt[-1], ChatMessage("user", "q"))
        self.assertEqual(len(conversation), 1)

    def test_beyond_max_turns_the_oldest_whole_turn_is_dropped(self) -> None:
        conversation = Conversation(max_turns=2)
        for n in range(3):
            conversation.record_turn(f"q{n}", f"a{n}")
        self.assertEqual(
            [m.content for m in conversation.messages], [SYSTEM_PROMPT, "q1", "a1", "q2", "a2"]
        )  # the system prompt is always kept

    def test_messages_cannot_be_altered_from_outside(self) -> None:
        conversation = Conversation()
        conversation.record_turn("q", "a")
        messages = conversation.messages
        self.assertIsInstance(messages, tuple)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            messages[1].content = "changed"  # ty: ignore[invalid-assignment]
        self.assertEqual(conversation.messages[1].content, "q")

    def test_limits_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            Conversation(max_turns=0)
        with self.assertRaises(ValueError):
            Conversation(max_question_chars=0)


class QuestionCheckTests(unittest.TestCase):
    def test_a_question_up_to_the_limit_is_accepted(self) -> None:
        Conversation(max_question_chars=5).check_question("12345")

    def test_an_overlong_question_is_rejected(self) -> None:
        with self.assertRaisesRegex(QuestionRejectedError, "6 characters long, the limit is 5"):
            Conversation(max_question_chars=5).check_question("123456")

    def test_an_empty_or_blank_question_is_rejected(self) -> None:
        for question in ("", "  ", "\n\t"):
            with self.subTest(question=question), self.assertRaisesRegex(QuestionRejectedError, "empty"):
                Conversation().check_question(question)


if __name__ == "__main__":
    unittest.main()
