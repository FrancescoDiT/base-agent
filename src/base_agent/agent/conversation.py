"""The agent's chat history, independent of any model provider."""

from collections import deque
from dataclasses import dataclass
from itertools import chain
from typing import Final, Literal

SYSTEM_PROMPT: Final = "You are a helpful assistant."
MAX_TURNS: Final = 50
MAX_QUESTION_CHARS: Final = 8_000


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Literal["system", "user", "assistant"]
    content: str


class QuestionRejectedError(ValueError):
    """A question the conversation does not accept (empty or too long)."""


class Conversation:
    """The system prompt followed by whole user/assistant turns, owned by the state machine.

    Between trims it is append-only, so the prefix sent to the model is identical turn after turn
    and the provider's prompt cache (the KV cache) can reuse it. Beyond `max_turns` turns the
    oldest turn is dropped (whole turns only, the system prompt is always kept): without a bound
    the cost of every call grows with the session, and once the history exceeds the model's
    context window every later turn would fail.
    A question is recorded only together with its answer, so a failed turn leaves no trace."""

    def __init__(
        self,
        system_prompt: str = SYSTEM_PROMPT,
        *,
        max_turns: int = MAX_TURNS,
        max_question_chars: int = MAX_QUESTION_CHARS,
    ) -> None:
        if max_turns < 1 or max_question_chars < 1:
            raise ValueError("max_turns and max_question_chars must be positive")
        self._system = ChatMessage("system", system_prompt)
        self._turns: deque[tuple[ChatMessage, ChatMessage]] = deque(maxlen=max_turns)
        self._max_question_chars = max_question_chars

    @property
    def messages(self) -> tuple[ChatMessage, ...]:
        return (self._system, *chain.from_iterable(self._turns))

    def __len__(self) -> int:
        return 1 + 2 * len(self._turns)

    def check_question(self, question: str) -> None:
        if not question.strip():
            raise QuestionRejectedError("the question is empty")
        if len(question) > self._max_question_chars:
            raise QuestionRejectedError(
                f"the question is {len(question)} characters long, the limit is {self._max_question_chars}"
            )

    def prompt_for(self, question: str) -> tuple[ChatMessage, ...]:
        """What to send to the model for a new question: the history plus the question, which is
        not recorded yet."""
        return (*self.messages, ChatMessage("user", question))

    def record_turn(self, question: str, answer: str) -> None:
        self._turns.append((ChatMessage("user", question), ChatMessage("assistant", answer)))
