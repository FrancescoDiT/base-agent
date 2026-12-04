import time
from dataclasses import dataclass, field

from openai.types.chat import ChatCompletionMessageParam


@dataclass(frozen=True, slots=True)
class BusMessage:
    # Inherited by Events and Commands
    timestamp: float = field(default_factory=time.monotonic, kw_only=True)
    priority: int = field(default=10, kw_only=True)  # 0 = [PRIO], 10 = standard


@dataclass(frozen=True, slots=True)
class Event(BusMessage):
    pass


@dataclass(frozen=True, slots=True)
class Command(BusMessage):
    pass


@dataclass(frozen=True, slots=True)
class AskAgentCommand(Command):
    query: str


# request_id correlates every message of one turn (QuerySubmitted -> CallModelCommand ->
# AnswerGenerated / ErrorMessage), so the StateMachine can discard late or foreign replies.
@dataclass(frozen=True, slots=True)
class CallModelCommand(Command):
    query: str
    request_id: str
    # Snapshot taken by the state that owns the turn (history + the new user message): the
    # worker only reads it.
    messages: tuple[ChatCompletionMessageParam, ...]


@dataclass(frozen=True, slots=True)
class QuerySubmitted(Event):
    query: str
    request_id: str


@dataclass(frozen=True, slots=True)
class AnswerGenerated(Event):
    answer: str
    request_id: str


# Published by every state from on_enter: it is what makes the agent trajectory readable.
@dataclass(frozen=True, slots=True)
class StateTransition(Event):
    from_state: str | None  # None on the very first entry
    to_state: str


# One per model call (a reasoning step of the model adapter). Only the logger listens to it.
# The usage fields are None when the provider does not report them; cached_tokens is the part
# of the prompt that OpenAI served from its prompt cache (the KV cache).
@dataclass(frozen=True, slots=True)
class Trajectory(Event):
    request_id: str
    step: int
    model: str
    sent_messages: int
    latency_s: float
    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    completion_tokens: int | None = None
    cost_usd: float | None = None


# The only way errors travel on the bus. It is neither an Event (something that happened in
# the domain) nor a Command (an order), hence a direct BusMessage. Default priority 0, so an
# error overtakes the traffic still queued.
@dataclass(frozen=True, slots=True)
class ErrorMessage(BusMessage):
    source: str  # component that failed (handler qualname, state name, ...)
    error: Exception
    trigger: type[BusMessage] | None = None  # type of the message being handled when it failed
    request_id: str | None = None  # set only when the failure belongs to a specific turn
    priority: int = field(default=0, kw_only=True)
