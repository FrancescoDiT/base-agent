from typing import TYPE_CHECKING
from uuid import uuid4

from base_agent.agent.messages import AnswerGenerated, CallModelCommand, QuerySubmitted
from base_agent.agent.state.machine_state import MachineState
from base_agent.bus.bus_message import ErrorMessage
from base_agent.bus.handlers import on

if TYPE_CHECKING:
    from base_agent.agent.state_machine import StateMachine


class ReasoningState(MachineState):
    """One turn: asks the model and waits for the answer, or for a failure of the turn.

    It has no handler for AskAgentCommand, so a query that arrives meanwhile is rejected by the
    machine. Replies of other turns never reach it (see MachineState.request_id)."""

    name = "REASONING"

    def __init__(self, machine: StateMachine, *, query: str) -> None:
        super().__init__(machine)
        self._query = query
        # correlates QuerySubmitted -> CallModelCommand -> AnswerGenerated / ErrorMessage
        self._request_id = str(uuid4())

    @property
    def query(self) -> str:
        return self._query

    @property
    def request_id(self) -> str:
        return self._request_id

    async def on_enter(self) -> None:
        await self.machine.publish(QuerySubmitted(query=self._query, request_id=self._request_id))
        await self.machine.publish(
            CallModelCommand(
                query=self._query,
                request_id=self._request_id,
                messages=self.conversation.prompt_for(self._query),
            )
        )

    @on(AnswerGenerated)
    async def _answered(self, msg: AnswerGenerated) -> MachineState:
        # the question is recorded only now, together with its answer
        self.conversation.record_turn(self._query, msg.answer)
        return self.machine.initial_state()

    @on(ErrorMessage)
    async def _failed(self, msg: ErrorMessage) -> MachineState:
        return self.machine.initial_state()
