"""The messages of the chat agent. A new agent adds its own messages here, subclassing the kinds
in base_agent.bus: AgentCommand for requests to the agent, TurnCommand for orders a state gives to
a worker, TurnEvent for results of a turn, Event for anything else that happened."""

from dataclasses import dataclass

from base_agent.agent.conversation import ChatMessage
from base_agent.bus.bus_message import AgentCommand, Event, TurnCommand, TurnEvent


@dataclass(frozen=True, slots=True)
class AskAgentCommand(AgentCommand):
    query: str


@dataclass(frozen=True, slots=True)
class QuerySubmitted(TurnEvent):
    query: str


@dataclass(frozen=True, slots=True)
class CallModelCommand(TurnCommand):
    query: str
    # immutable snapshot taken by the state that owns the turn: history + the new question
    messages: tuple[ChatMessage, ...]


@dataclass(frozen=True, slots=True)
class AnswerGenerated(TurnEvent):
    answer: str


# Published by the state machine on every state entry: it makes the trajectory readable.
@dataclass(frozen=True, slots=True)
class StateTransition(Event):
    from_state: str | None  # None on the very first entry
    to_state: str


# One per model call. The usage fields are None when the provider does not report them;
# cached_tokens is the part of the prompt served from the provider's prompt cache (KV cache).
@dataclass(frozen=True, slots=True)
class Trajectory(TurnEvent):
    step: int
    model: str
    sent_messages: int
    latency_s: float
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    completion_tokens: int | None = None
    cost_usd: float | None = None
