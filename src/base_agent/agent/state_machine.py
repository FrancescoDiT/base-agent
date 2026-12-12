import asyncio
from collections.abc import Callable

from base_agent.agent.conversation import Conversation
from base_agent.agent.messages import StateTransition
from base_agent.agent.state.machine_state import MachineState
from base_agent.bus.bus_message import AgentCommand, BusMessage, ErrorMessage, Event, TurnEvent
from base_agent.bus.event_bus import EventBus

type StateFactory = Callable[[StateMachine], MachineState]


class CommandNotAllowedError(RuntimeError):
    """An AgentCommand arrived in a state that does not accept it."""


class TurnTimeoutError(TimeoutError):
    """A turn did not finish within the turn timeout."""


class StateMachine:
    """The agent: it owns the conversation and the current state, and gates every request.

    It executes every AgentCommand and observes every Event and ErrorMessage; the current state
    decides what to do with each (see MachineState). Messages are handled one at a time under a
    lock (Run-to-Completion): the bus dispatches each message in its own task, so without the lock
    two handlers could interleave in the middle of a transition.

    Any failure inside a state that owns a turn ends the turn: the machine reports it as an
    ErrorMessage of that turn and falls back to a fresh initial state, so it is never stuck. A turn
    that outlives `turn_timeout` seconds is ended the same way."""

    def __init__(
        self,
        bus: EventBus,
        conversation: Conversation,
        *,
        initial: StateFactory,
        turn_timeout: float | None = None,
    ) -> None:
        if turn_timeout is not None and turn_timeout <= 0:
            raise ValueError("turn_timeout must be positive")
        self._bus = bus
        self._conversation = conversation
        self._initial = initial
        self._turn_timeout = turn_timeout
        self._deadline: asyncio.TimerHandle | None = None
        self._lock = asyncio.Lock()
        self._started = False
        self._state = initial(self)
        for topic in (AgentCommand, Event, ErrorMessage):
            bus.subscribe(topic, self._on_bus_message)

    @property
    def state_name(self) -> str:
        return self._state.name

    @property
    def conversation(self) -> Conversation:
        return self._conversation

    def initial_state(self) -> MachineState:
        """A fresh instance of the resting state, the target of a finished or failed turn."""
        return self._initial(self)

    async def start(self) -> None:
        """Enter the initial state. Safe to call more than once."""
        async with self._lock:
            await self._ensure_started()

    async def publish(self, msg: BusMessage) -> None:
        """How states talk to the bus."""
        await self._bus.publish(msg)

    # Lock held by the caller. A message can reach the machine before start() ran: without this,
    # start() would later "enter" a state it is no longer in.
    async def _ensure_started(self) -> None:
        if not self._started:
            self._started = True
            await self._enter(self._state, previous=None)

    async def _on_bus_message(self, msg: BusMessage) -> None:
        async with self._lock:
            await self._ensure_started()
            state = self._state
            if isinstance(msg, TurnEvent | ErrorMessage) and msg.request_id != state.request_id:
                return  # it belongs to another turn (late, or foreign): never to this state
            handler = state.handler_for(msg)
            if handler is None:
                if isinstance(msg, AgentCommand):
                    await self.publish(
                        ErrorMessage(
                            source=f"StateMachine {state.name}",
                            error=CommandNotAllowedError(f"{type(msg).__name__} is not allowed in state {state.name}"),
                            trigger=type(msg),
                        )
                    )
                return
            try:
                next_state = await handler(msg)
            except Exception as exc:
                if state.request_id is None:
                    raise  # no turn to end: the bus reports the failure
                await self._fall_back(f"StateMachine {state.name}", exc, type(msg), state.request_id, run_exit=True)
                return
            if next_state is not None:
                await self._transition(next_state)

    # Lock held by the caller.
    async def _transition(self, new_state: MachineState) -> None:
        previous = self._state
        try:
            self._disarm()
            await previous.on_exit()
        except Exception as exc:  # noqa: BLE001 - reported by _fall_back, the machine recovers
            await self._fall_back(
                f"StateMachine {previous.name} -> {new_state.name}", exc, None, previous.request_id, run_exit=False
            )
            return
        self._state = new_state
        try:
            await self._enter(new_state, previous=previous.name)
        except Exception as exc:  # noqa: BLE001 - reported by _fall_back, the machine recovers
            # never stay half-transitioned (e.g. in REASONING with no CallModelCommand published)
            await self._fall_back(
                f"StateMachine {previous.name} -> {new_state.name}", exc, None, new_state.request_id, run_exit=True
            )

    async def _enter(self, state: MachineState, *, previous: str | None) -> None:
        await self.publish(StateTransition(from_state=previous, to_state=state.name))
        self._arm(state)
        await state.on_enter()

    # Report the failure as an ErrorMessage of the turn, leave the failed state, enter a fresh
    # initial state. publish_nowait: recovery must not suspend.
    async def _fall_back(
        self,
        source: str,
        exc: Exception,
        trigger: type[BusMessage] | None,
        request_id: str | None,
        *,
        run_exit: bool,
    ) -> None:
        self._bus.publish_nowait(ErrorMessage(source=source, error=exc, trigger=trigger, request_id=request_id))
        failed = self._state
        self._disarm()
        if run_exit:
            try:
                await failed.on_exit()
            except Exception as exit_exc:  # noqa: BLE001 - reported, recovery goes on
                self._bus.publish_nowait(ErrorMessage(source=f"StateMachine {failed.name} on_exit", error=exit_exc))
        self._state = self.initial_state()
        await self._enter(self._state, previous=failed.name)

    def _arm(self, state: MachineState) -> None:
        request_id = state.request_id
        if self._turn_timeout is not None and request_id is not None:
            loop = asyncio.get_running_loop()
            self._deadline = loop.call_later(self._turn_timeout, self._expire, state.name, request_id)

    def _disarm(self) -> None:
        if self._deadline is not None:
            self._deadline.cancel()
            self._deadline = None

    def _expire(self, state_name: str, request_id: str) -> None:
        self._deadline = None
        self._bus.publish_nowait(
            ErrorMessage(
                source=f"StateMachine {state_name}",
                error=TurnTimeoutError(f"the turn did not finish within {self._turn_timeout}s"),
                request_id=request_id,
            )
        )
