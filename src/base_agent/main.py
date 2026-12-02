import asyncio

from base_agent.agent import StateMachine
from base_agent.event_bus import (
    AnswerGenerated,
    AskAgentCommand,
    BusMessage,
    EventBus,
    QuerySubmitted,
)
from base_agent.model_adapter import ModelWorker


async def console_logger(msg: BusMessage) -> None:
    if isinstance(msg, QuerySubmitted):
        print(f"[STDOUT] Search started for: {msg.query}")
    elif isinstance(msg, AnswerGenerated):
        print(f"[STDOUT] Answer ready: {msg.answer}")


async def main() -> None:
    bus = EventBus()
    machine = StateMachine(bus)
    ModelWorker(bus)

    bus.subscribe(QuerySubmitted, console_logger)
    bus.subscribe(AnswerGenerated, console_logger)

    bus_task = asyncio.create_task(bus.run())
    try:
        await machine.start()
        await bus.publish(AskAgentCommand(query="Chi ha vinto i mondiali 2006?"))
        await asyncio.wait_for(bus.join(), timeout=30.0)
        print(f"[MAIN] Final agent state: {machine.state_name}")
    finally:
        bus_task.cancel()
        await asyncio.gather(bus_task, return_exceptions=True)

def cli() -> None:
    asyncio.run(main())

if __name__ == "__main__":
    cli()
