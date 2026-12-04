import asyncio

from base_agent.agent.conversation import Conversation
from base_agent.agent.state import IdleState, MachineState
from base_agent.bus.bus_message import (
    AnswerGenerated,
    AskAgentCommand,
    BusMessage,
    ErrorMessage,
)
from base_agent.bus.event_bus import EventBus


class StateMachine:
    def __init__(self, bus: EventBus, conversation: Conversation) -> None:
        self._bus = bus
        # stored before the first state is built: MachineState reads it in its constructor
        self._conversation = conversation
        # Every access to _state goes through this lock (Run-to-Completion): the bus
        # dispatches each message in its own task, so handlers do run concurrently.
        self._lock = asyncio.Lock()
        self._started = False
        self._state: MachineState = IdleState(self)
        self._bus.subscribe(AskAgentCommand, self._on_bus_message)
        self._bus.subscribe(AnswerGenerated, self._on_bus_message)
        # needed to leave REASONING when a worker fails: otherwise the turn would hang
        self._bus.subscribe(ErrorMessage, self._on_bus_message)

    @property
    def state_name(self) -> str:
        return self._state.name

    @property
    def conversation(self) -> Conversation:
        return self._conversation

    # starts the state machine execution from the IdleState; safe to call more than once
    async def start(self) -> None:
        async with self._lock:
            await self._ensure_started()

    # publishment shortcut
    async def publish(self, msg: BusMessage) -> None:
        await self._bus.publish(msg)

    # Must be called with the lock held, i.e. from handle_event or start (the lock is not
    # re-entrant, so taking it here would deadlock those callers). locked() cannot tell
    # *who* holds it, but it catches the realistic mistake: calling this from outside.
    async def transition_to(self, new_state: MachineState) -> None:
        if not self._lock.locked():
            raise RuntimeError("transition_to must be called while holding the state machine lock")
        previous = self._state
        try:
            await previous.on_exit()
            self._state = new_state
            await new_state.on_enter(previous.name)
        except Exception as exc:
            # never stay half-transitioned (e.g. in REASONING without the CallModelCommand
            # ever published, i.e. a turn that can no longer finish)
            await self._fall_back_to_idle(
                source=f"StateMachine {previous.name} -> {new_state.name}",
                exc=exc,
                trigger=None,
                request_id=new_state.request_id,
            )

    # Report the failure as an ErrorMessage of the turn, then go back to IDLE.
    # Lock held by the caller. publish_nowait: it cannot suspend or fail while recovering.
    async def _fall_back_to_idle(
        self,
        *,
        source: str,
        exc: Exception,
        trigger: type[BusMessage] | None,
        request_id: str | None,
    ) -> None:
        self._bus.publish_nowait(ErrorMessage(source=source, error=exc, trigger=trigger, request_id=request_id))
        failed = self._state
        self._state = IdleState(self)
        await self._state.on_enter(failed.name)

    # Lock held by the caller. Needed because a message can reach the machine before start()
    # ran: without this, start() would later "enter" a state it is no longer in (and, if that
    # state is REASONING, publish its query twice).
    async def _ensure_started(self) -> None:
        if not self._started:
            self._started = True
            await self._state.on_enter(None)

    async def _on_bus_message(self, msg: BusMessage) -> None:
        # Ensure Run-to-Completion semantics for each processed message
        async with self._lock:
            await self._ensure_started()
            state = self._state
            try:
                await state.handle_event(msg)
            except Exception as exc:
                # The bus would report this too, but without the turn's request_id (msg may
                # be an Event), so the turn would hang. Only a state that owns a turn needs
                # the fall back; for the others the bus report is enough.
                if state.request_id is None:
                    raise
                await self._fall_back_to_idle(
                    source=f"StateMachine {state.name}",
                    exc=exc,
                    trigger=type(msg),
                    request_id=state.request_id,
                )
