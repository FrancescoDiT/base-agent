from functools import singledispatchmethod
from typing import TYPE_CHECKING
from uuid import uuid4

from openai.types.chat import ChatCompletionAssistantMessageParam, ChatCompletionUserMessageParam

from base_agent.agent.state.machine_state import MachineState
from base_agent.bus.bus_message import (
    AnswerGenerated,
    AskAgentCommand,
    BusMessage,
    CallModelCommand,
    ErrorMessage,
    QuerySubmitted,
)

if TYPE_CHECKING:
    from base_agent.agent.agent import StateMachine


class AgentBusyError(RuntimeError):
    """A query was submitted while the agent was already working on another one."""


class ReasoningState(MachineState):
    name = "REASONING"

    def __init__(self, context: "StateMachine", query: str) -> None:
        super().__init__(context)
        self.query = query
        self._question: ChatCompletionUserMessageParam = {"role": "user", "content": query}
        # Correlates QuerySubmitted -> CallModelCommand -> AnswerGenerated / ErrorMessage.
        # Without it, a late reply of an aborted turn would close the current one.
        self.request_id = str(uuid4())

    async def on_enter(self, previous: str | None) -> None:
        await super().on_enter(previous)  # StateTransition first
        # Notify observers that the query was accepted, then invoke the worker
        await self.context.publish(QuerySubmitted(query=self.query, request_id=self.request_id))
        # A snapshot: the shared list does not grow yet. The question is recorded only once
        # the turn succeeds, so a failed turn leaves no dangling user message in the history.
        await self.context.publish(
            CallModelCommand(
                query=self.query,
                request_id=self.request_id,
                messages=(*self.conversation["messages"], self._question),
            )
        )

    @singledispatchmethod
    async def handle_event(self, msg: BusMessage) -> None:
        pass

    @handle_event.register
    async def _(self, msg: AskAgentCommand) -> None:
        # request_id is left unset on purpose: the rejected query is not this turn, so the
        # error must not abort it
        await self.context.publish(
            ErrorMessage(
                source=self.name,
                error=AgentBusyError(f"busy with {self.request_id}, rejected query {msg.query!r}"),
                trigger=type(msg),
            )
        )

    @handle_event.register
    async def _(self, msg: AnswerGenerated) -> None:
        if msg.request_id != self.request_id:
            return  # reply of another turn: not ours
        answer: ChatCompletionAssistantMessageParam = {"role": "assistant", "content": msg.answer}
        self.conversation["messages"].extend([self._question, answer])
        from base_agent.agent.state.idle_state import IdleState

        await self.context.transition_to(IdleState(self.context))

    @handle_event.register
    async def _(self, msg: ErrorMessage) -> None:
        # Only an error tied to this very turn ends it. Anything else (a failing logger, a
        # rejected query...) must not kill a healthy turn.
        if msg.request_id != self.request_id:
            return
        from base_agent.agent.state.idle_state import IdleState

        await self.context.transition_to(IdleState(self.context))
