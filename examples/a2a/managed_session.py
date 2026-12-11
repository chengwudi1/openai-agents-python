"""Keep a per-request SQLite session open until the run finishes."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from a2a.server.agent_execution import RequestContext

from agents import Agent, RunConfig, Runner, RunResult, SQLiteSession
from agents.extensions.a2a import A2AExecutor, managed
from agents.testing import ScriptedModel, assistant_message
from agents.tracing import set_trace_provider
from agents.tracing.provider import DefaultTraceProvider
from examples.a2a.streaming import show_updates


@asynccontextmanager
async def open_session(request: RequestContext) -> AsyncIterator[SQLiteSession]:
    assert request.context_id
    session = SQLiteSession(request.context_id)
    try:
        print("Opened session")
        yield session
        print("Saved items", len(await session.get_items()))
    finally:
        session.close()
        print("Closed session")


async def main() -> None:
    agent = Agent(name="Inventory", model=ScriptedModel([[assistant_message("Seven available.")]]))

    async def run(input: str, session: SQLiteSession) -> RunResult:
        return await Runner.run(
            agent, input, session=session, run_config=RunConfig(tracing_disabled=True)
        )

    executor = A2AExecutor.from_runner(run, prepare=managed(open_session))
    await show_updates(executor, "Check blue mugs")


if __name__ == "__main__":
    set_trace_provider(DefaultTraceProvider())
    asyncio.run(main())
