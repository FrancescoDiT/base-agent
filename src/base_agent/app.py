"""Composition root of the chat agent: the only place where the bus, the state machine and the
workers are built and wired together. A new agent made from this template starts here."""

import asyncio
import logging
import sys
from collections.abc import Callable

from openai import AsyncOpenAI

from base_agent.agent.conversation import Conversation
from base_agent.agent.state import IdleState
from base_agent.agent.state_machine import StateMachine
from base_agent.bus.event_bus import EventBus
from base_agent.runtime import AgentRuntime
from base_agent.settings import ConfigError, Settings
from base_agent.workers.act.input.keyboard_input_worker import KeyboardInputWorker
from base_agent.workers.react.llm.model_adapter import ModelWorker
from base_agent.workers.react.log.logger_worker import LoggerWorker

EXIT_OK = 0
EXIT_WORKER_FAILED = 1
EXIT_CONFIG_ERROR = 2
EXIT_INTERRUPTED = 130  # 128 + SIGINT, the shell convention


def build_agent(settings: Settings, client: AsyncOpenAI, *, read_line: Callable[[str], str] = input) -> AgentRuntime:
    bus = EventBus()
    conversation = Conversation(
        settings.system_prompt,
        max_turns=settings.max_history_turns,
        max_question_chars=settings.max_question_chars,
    )
    machine = StateMachine(bus, conversation, initial=IdleState, turn_timeout=settings.turn_timeout_s)
    return AgentRuntime(
        bus,
        machine,
        reactive=[
            ModelWorker(
                client,
                model=settings.model,
                max_completion_tokens=settings.max_completion_tokens,
                call_timeout=settings.call_timeout_s,
            ),
            LoggerWorker(),  # prints the whole trajectory: states, commands, events and errors
        ],
        active=[KeyboardInputWorker(read_line=read_line)],
        shutdown_timeout=settings.shutdown_timeout_s,
    )


async def run(settings: Settings, *, read_line: Callable[[str], str] = input) -> int:
    # OPENAI_API_KEY and OPENAI_BASE_URL come from the environment (checked by Settings.from_env)
    async with AsyncOpenAI(timeout=settings.call_timeout_s, max_retries=settings.max_retries) as client:
        runtime = build_agent(settings, client, read_line=read_line)
        ok = await runtime.run()
        print(f"[MAIN] Final agent state: {runtime.machine.state_name}", flush=True)
    return EXIT_OK if ok else EXIT_WORKER_FAILED


def cli() -> None:
    """Console entry point: base-agent, or python -m base_agent."""
    logging.basicConfig(level=logging.WARNING, format="[%(name)s] %(levelname)s: %(message)s")
    try:
        settings = Settings.from_env()
    except ConfigError as exc:
        print(f"base-agent: configuration error: {exc}", file=sys.stderr)
        raise SystemExit(EXIT_CONFIG_ERROR) from None
    try:
        code = asyncio.run(run(settings))
    except KeyboardInterrupt:
        code = EXIT_INTERRUPTED
    raise SystemExit(code)
