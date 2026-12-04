import time
from functools import singledispatchmethod
from itertools import count

from base_agent.bus.bus_message import (
    AnswerGenerated,
    AskAgentCommand,
    BusMessage,
    CallModelCommand,
    Command,
    ErrorMessage,
    Event,
    QuerySubmitted,
    StateTransition,
    Trajectory,
)
from base_agent.bus.event_bus import EventBus
from base_agent.workers.worker import Worker


def _clip(text: str, limit: int = 80) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _opt(value: object) -> str:
    return "-" if value is None else str(value)


def _row(kind: str, name: str, detail: str = "") -> str:
    return f"{kind:<8} {name:<16} {detail}".rstrip()


# Trajectory printer: a single subscription to BusMessage receives every message (the bus
# walks the MRO), and singledispatchmethod then picks the most specific renderer by type.
# Adding a message type = adding one @_render.register; a type without its own renderer
# falls back to the closest registered ancestor (Event / Command / BusMessage).
class LoggerWorker(Worker[BusMessage]):
    def __init__(self, bus: EventBus) -> None:
        super().__init__(bus)
        self._t0 = time.monotonic()
        self._lines = count(1)
        self._bus.subscribe(BusMessage, self._handle)

    async def _handle(self, msg: BusMessage) -> None:
        elapsed = msg.timestamp - self._t0
        print(f"{next(self._lines):>3} +{elapsed:7.3f}s  {self._render(msg)}")

    # --- renderers: most generic first, most specific last -------------------------------

    @singledispatchmethod
    def _render(self, msg: BusMessage) -> str:
        return _row("MSG", type(msg).__name__, f"prio={msg.priority}")

    @_render.register
    def _(self, msg: Event) -> str:
        return _row("EVENT", type(msg).__name__)

    @_render.register
    def _(self, msg: Command) -> str:
        return _row("COMMAND", type(msg).__name__)

    @_render.register
    def _(self, msg: AskAgentCommand) -> str:
        return _row("COMMAND", "AskAgent", f"query={_clip(msg.query)!r}")

    @_render.register
    def _(self, msg: CallModelCommand) -> str:
        return _row("COMMAND", "CallModel", f"#{msg.request_id} query={_clip(msg.query)!r}")

    @_render.register
    def _(self, msg: QuerySubmitted) -> str:
        return _row("EVENT", "QuerySubmitted", f"#{msg.request_id} query={_clip(msg.query)!r}")

    @_render.register
    def _(self, msg: AnswerGenerated) -> str:
        # the answer is the chat output the user reads: printed in full, never clipped
        return _row("EVENT", "AnswerGenerated", f"#{msg.request_id} answer={msg.answer}")

    @_render.register
    def _(self, msg: Trajectory) -> str:
        return _row(
            "STEP",
            "Trajectory",
            f"#{msg.request_id} step={msg.step} model={msg.model} messages={msg.sent_messages} "
            f"tokens={_opt(msg.prompt_tokens)}(cached {_opt(msg.cached_tokens)})->{_opt(msg.completion_tokens)} "
            f"cost={_opt(msg.cost_usd)} {msg.latency_s:.3f}s",
        )

    @_render.register
    def _(self, msg: StateTransition) -> str:
        return _row("STATE", f"{msg.from_state or '(start)'} -> {msg.to_state}")

    @_render.register
    def _(self, msg: ErrorMessage) -> str:
        trigger = msg.trigger.__name__ if msg.trigger else "-"
        turn = f" #{msg.request_id}" if msg.request_id else ""
        return _row(
            "ERROR",
            msg.source,
            f"{turn.strip()} on {trigger}: {type(msg.error).__name__}: {_clip(str(msg.error))}".strip(),
        )
