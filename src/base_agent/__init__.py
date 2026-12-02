import asyncio


def main() -> None:
    from base_agent.main import main as _async_main

    asyncio.run(_async_main())
