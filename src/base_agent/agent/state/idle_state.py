from base_agent.agent.messages import AskAgentCommand
from base_agent.agent.state.machine_state import MachineState
from base_agent.agent.state.reasoning_state import ReasoningState
from base_agent.bus.handlers import on


class IdleState(MachineState):
    """Waiting for a query: the only state that accepts AskAgentCommand."""

    name = "IDLE"

    @on(AskAgentCommand)
    async def _ask(self, msg: AskAgentCommand) -> MachineState:
        # Raising rejects the query: the bus reports it as an ErrorMessage, and the agent stays IDLE.
        self.conversation.check_question(msg.query)
        return ReasoningState(self.machine, query=msg.query)
