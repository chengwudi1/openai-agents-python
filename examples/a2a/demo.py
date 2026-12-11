"""Pause for local approval, replace the A2A executor, then resume a reservation."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from a2a.helpers.proto_helpers import get_artifact_text, new_text_message
from a2a.server.agent_execution import RequestContext
from a2a.server.context import ServerCallContext
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    Role,
    SendMessageRequest,
    Task,
    TaskState,
)

from agents import Agent, RunConfig, RunState
from agents.decorators import tool
from agents.extensions.a2a import A2AExecutor
from agents.testing import ScriptedModel, function_call
from agents.tracing import set_trace_provider
from agents.tracing.provider import DefaultTraceProvider

RPC_URL = "https://inventory.example/rpc"
CARD = AgentCard(
    name="Inventory",
    description="Check stock and request a reservation.",
    version="1.0",
    capabilities=AgentCapabilities(streaming=True),
    default_input_modes=["text/plain", "application/json"],
    default_output_modes=["text/plain", "application/json"],
    supported_interfaces=[
        AgentInterface(url=RPC_URL, protocol_binding="JSONRPC", protocol_version="1.0")
    ],
    skills=[
        AgentSkill(id="stock", name="Stock", description="Check or reserve stock.", tags=["shop"])
    ],
)


@tool(needs_approval=True)
async def reserve(quantity: int) -> str:
    """Simulate a reservation after local approval."""
    return f"Reserved {quantity} blue mugs."


class LocalApprovals:
    """Single-user demo. Only local application code can record a decision."""

    def __init__(self, agent: Agent[Any]):
        self.agent = agent
        self.pending: dict[str, str] = {}
        self.decisions: dict[str, bool] = {}

    async def save(self, request: RequestContext, state: RunState[Any, Any]) -> None:
        assert request.task_id
        self.pending[request.task_id] = state.to_string()

    def decide(self, task_id: str, *, approve: bool) -> None:
        if task_id not in self.pending:
            raise ValueError("Unknown approval")
        self.decisions[task_id] = approve

    async def resume(self, request: RequestContext) -> RunState[Any, Any] | None:
        task_id = request.task_id
        if not task_id or task_id not in self.decisions:
            return None
        # Consume this demo's single pending decision before the first await.
        approved = self.decisions.pop(task_id)
        snapshot = self.pending.pop(task_id)
        state = await RunState.from_string(self.agent, snapshot, context_override={})
        (item,) = state.get_interruptions()
        if approved:
            state.approve(item)
        else:
            state.reject(item)
        return state


@asynccontextmanager
async def local_handler(
    executor: A2AExecutor, store: InMemoryTaskStore
) -> AsyncIterator[DefaultRequestHandler]:
    """Use the official request handler in memory for a single trusted user."""
    handler = DefaultRequestHandler(agent_executor=executor, task_store=store, agent_card=CARD)
    try:
        yield handler
    finally:
        await handler.aclose()


def request(text: str, *, task_id: str | None = None) -> SendMessageRequest:
    return SendMessageRequest(message=new_text_message(text, role=Role.ROLE_USER, task_id=task_id))


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reject", action="store_true", help="Reject the reservation locally.")
    args = parser.parse_args()
    model = ScriptedModel([[function_call("reserve", {"quantity": 2}, call_id="order-1")]])
    agent = Agent(
        name="Inventory", model=model, tools=[reserve], tool_use_behavior="stop_on_first_tool"
    )
    approvals = LocalApprovals(agent)
    store = InMemoryTaskStore()
    config = RunConfig(tracing_disabled=True)

    first = A2AExecutor(agent, approvals=approvals, run_config=config)
    async with local_handler(first, store) as handler:
        order = await handler.on_message_send(
            request("Reserve two blue mugs."), ServerCallContext()
        )
        assert isinstance(order, Task) and order.status.state == TaskState.TASK_STATE_INPUT_REQUIRED
        print("Waiting for approval")

    # A new executor can use the same public task store and private checkpoint store.
    second = A2AExecutor(agent, approvals=approvals, run_config=config)
    async with local_handler(second, store) as handler:
        pending = await handler.on_message_send(
            request("Approved", task_id=order.id), ServerCallContext()
        )
        assert (
            isinstance(pending, Task)
            and pending.status.state == TaskState.TASK_STATE_INPUT_REQUIRED
        )
        print("New worker still needs a local decision")

        approvals.decide(order.id, approve=not args.reject)
        done = await handler.on_message_send(
            request("Check decision", task_id=order.id), ServerCallContext()
        )
        assert isinstance(done, Task) and done.status.state == TaskState.TASK_STATE_COMPLETED
        print(get_artifact_text(done.artifacts[0]))


if __name__ == "__main__":
    set_trace_provider(DefaultTraceProvider())
    asyncio.run(main())
