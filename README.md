# base-agent

A template for event-driven agents: a central pub-sub bus, a state machine that gates what the
agent may do in each state, and two kinds of workers (active and reactive). The bundled agent is a
terminal chat backed by an OpenAI-compatible Chat Completions API.

## Architecture

```
            AgentCommand / Event                         TurnCommand
 ActiveWorker ───────────────►  EventBus  ◄──── StateMachine (current state decides) ────►
 (keyboard)                    (priority      ▲                                        │
                                queue,        │ TurnEvent / ErrorMessage               ▼
                                MRO routing)  └──────────────────────────── ReactiveWorker
                                                                            (model, logger)
```

**Messages** (`base_agent.bus`) are frozen, slotted dataclasses. Every message is one of these
kinds, and the kind decides who may publish it and who executes it:

| Kind | Meaning | Published by | Executed by |
|---|---|---|---|
| `AgentCommand` | a request to the agent (e.g. a typed query) | active workers | the state machine only |
| `TurnCommand` | an order a state gives for one turn (`request_id`) | states | exactly one reactive worker |
| `TurnEvent` | a result of one turn (`request_id`) | reactive workers | delivered only to the state that owns the turn |
| `Event` | anything else that happened | anyone | observers |
| `ErrorMessage` | a failure, HIGH priority | the bus, the machine, the runtime | observers; ends the turn when it carries its `request_id` |

**EventBus** (`bus/event_bus.py`): messages leave a priority queue (FIFO within a priority) and are
dispatched to every handler subscribed to their class or to a base class. A handler subscribed to
a `Command` subclass is its *executor*, anything else is an *observer*. A handler that raises
never crashes the bus: the failure becomes an `ErrorMessage`, and only an executor's failure of a
`TurnCommand` ends that turn. A `Command` nobody executes is reported as `UnroutedCommandError`.

**StateMachine** (`agent/state_machine.py`) is the agent. It executes every `AgentCommand` and
observes every `Event` and `ErrorMessage`, one message at a time (run-to-completion). Each state
declares what it reacts to with `@on(MessageType)` and returns the next state (or `None` to stay):

- an `AgentCommand` the current state has no handler for is **rejected** (`CommandNotAllowedError`);
- a state that owns a turn exposes `request_id` and receives only that turn's `TurnEvent`s and
  `ErrorMessage`s, so a late answer of an old turn can never close the current one;
- any failure inside a turn state, a failing `on_enter`/`on_exit`, or a turn that outlives
  `turn_timeout` ends the turn and puts the machine back in a fresh initial state: it never gets
  stuck.

**Workers** (`workers/`) never hold the bus. They receive an `Outbox` that can publish only the
kinds their contract allows:

- `ActiveWorker` acts on its own initiative: the runtime calls `run(out)` once, and `out` can
  publish `AgentCommand`s and `Event`s (e.g. `KeyboardInputWorker`).
- `ReactiveWorker` acts only when a message summons it: each `@on(...)` reaction gets
  `(msg, out)`, where `out` publishes `Event`s and is closed as soon as the reaction returns
  (e.g. `ModelWorker`, `LoggerWorker`). A reactive worker cannot react to `AgentCommand`s.

**AgentRuntime** (`runtime.py`) wires the workers to the bus, starts the bus and the machine, runs
the active workers (if one fails, the failure is reported and the others are cancelled) and, when
they are done, lets the work in flight finish within a shutdown timeout.

## Creating an agent

`app.py` is the composition root, the only place where components are built and wired. A new
agent usually needs:

1. **Messages** in `agent/messages.py`, subclassing the kinds above:

   ```python
   @dataclass(frozen=True, slots=True)
   class SearchCommand(TurnCommand):
       terms: str

   @dataclass(frozen=True, slots=True)
   class SearchDone(TurnEvent):
       hits: tuple[str, ...]
   ```

2. **States** in `agent/state/`, one class per state. Handlers return the next state:

   ```python
   class SearchingState(MachineState):
       name = "SEARCHING"

       def __init__(self, machine: StateMachine, *, terms: str) -> None:
           super().__init__(machine)
           self._request_id = str(uuid4())
           self._terms = terms

       @property
       def request_id(self) -> str:  # this state owns a turn
           return self._request_id

       async def on_enter(self) -> None:
           await self.machine.publish(SearchCommand(terms=self._terms, request_id=self._request_id))

       @on(SearchDone)
       async def _done(self, msg: SearchDone) -> MachineState:
           return self.machine.initial_state()

       @on(ErrorMessage)
       async def _failed(self, msg: ErrorMessage) -> MachineState:
           return self.machine.initial_state()
   ```

3. **Reactive workers** for the work the states order:

   ```python
   class SearchWorker(ReactiveWorker):
       @on(SearchCommand)
       async def _search(self, msg: SearchCommand, out: Outbox) -> None:
           hits = await do_search(msg.terms)  # just raise on failure: the bus reports it
           await out.publish(SearchDone(hits=hits, request_id=msg.request_id))
   ```

4. **Active workers** for the inputs the agent listens to (keyboard, socket, timer...):

   ```python
   class Ticker(ActiveWorker):
       async def run(self, out: Outbox) -> None:
           while True:
               await asyncio.sleep(60)
               await out.publish(TickCommand())  # an AgentCommand: the current state decides
   ```

5. **Wiring** in `app.py`:

   ```python
   bus = EventBus()
   machine = StateMachine(bus, conversation, initial=IdleState, turn_timeout=90)
   runtime = AgentRuntime(bus, machine, reactive=[SearchWorker(), LoggerWorker()], active=[Ticker()])
   await runtime.run()
   ```

The contracts are checked when a class is defined: a reactive worker that reacts to an
`AgentCommand`, a worker that declares it publishes orders, or a state with two handlers for one
message type raise `TypeError` at import time.

## Running

```bash
uv sync
OPENAI_API_KEY=... uv run base-agent        # or: .venv/bin/python -m base_agent
```

Type a question and press Enter; Ctrl-D quits after the turn in flight, Ctrl-C quits at once.
Exit codes: `0` ok, `1` an active worker failed, `2` configuration error, `130` interrupted.

| Variable | Default | |
|---|---|---|
| `OPENAI_API_KEY` | required | read by the OpenAI client, never stored |
| `OPENAI_BASE_URL` | OpenAI | must be `https://` (plain `http://` only for localhost) |
| `BASE_AGENT_MODEL` | `gpt-4o-mini` | |
| `BASE_AGENT_MAX_COMPLETION_TOKENS` | `300` | |
| `BASE_AGENT_CALL_TIMEOUT_S` | `60` | one model call, SDK retries included |
| `BASE_AGENT_MAX_RETRIES` | `2` | SDK retries of a failed request |
| `BASE_AGENT_TURN_TIMEOUT_S` | `90` | a whole turn; must exceed the call timeout |
| `BASE_AGENT_MAX_HISTORY_TURNS` | `50` | older turns are dropped, the system prompt is kept |
| `BASE_AGENT_MAX_QUESTION_CHARS` | `8000` | longer questions are rejected |
| `BASE_AGENT_SYSTEM_PROMPT` | `You are a helpful assistant.` | |

## Tests and checks

```bash
.venv/bin/python -m unittest discover -s tests -t .
uvx ruff check src tests && uvx ruff format --check src tests
uvx ty check --python .venv/bin/python src tests
```

`tests/unit` covers each component in isolation (bus, state machine, workers, runtime, settings);
`tests/integration` runs the whole agent in process and as a child process. Neither uses the
network: `tests/fake_openai.py` is a local server that speaks the Chat Completions wire format,
and the child processes never inherit the real `OPENAI_*` variables.
