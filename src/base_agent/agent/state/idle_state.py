from functools import singledispatchmethod

from base_agent.agent.state.machine_state import MachineState
from base_agent.bus.bus_message import AskAgentCommand, BusMessage


class IdleState(MachineState):
    name = "IDLE"
    # on_enter is inherited: it only publishes the StateTransition

    @singledispatchmethod
    async def handle_event(self, msg: BusMessage) -> None:
        # Anything not registered below is irrelevant while idle (a stale answer, an error
        # of an aborted turn...). No print: the logger already shows it on the trajectory.
        pass

    @handle_event.register
    async def _(self, msg: AskAgentCommand) -> None:
        # the import is local to break the Idle <-> Reasoning cycle
        from base_agent.agent.state.reasoning_state import ReasoningState

        await self.context.transition_to(ReasoningState(self.context, query=msg.query))
