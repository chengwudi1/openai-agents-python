"""Expose an Agent through the official A2A request handler."""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager, AsyncExitStack
from dataclasses import dataclass
from typing import Any, Generic, Protocol, TypeAlias, TypeVar, cast, overload

from a2a.helpers import (
    get_data_parts,
    new_data_artifact,
    new_task_from_user_message,
    new_text_artifact,
    new_text_message,
)
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import Artifact, Message, Role, Task, TaskArtifactUpdateEvent, TaskState
from a2a.utils.errors import InternalError, InvalidParamsError, UnsupportedOperationError
from pydantic import ConfigDict, TypeAdapter

from ...agent import Agent
from ...items import TResponseInputItem
from ...result import RunResult
from ...run import DEFAULT_MAX_TURNS, RunConfig, Runner
from ...run_state import RunState
from ...tool import _wait_for_tool_cleanup
from ...util._asyncio_tasks import _wait_for_owner
from ...util._types import MaybeAwaitable
from ._publication import A2APublisher, Publication


class A2AApprovalHandler(Protocol):
    """Application authority for paused runs. Store state privately, never in a public Task."""

    async def save(self, request: RequestContext, state: RunState[Any, Any]) -> None:
        """Bind the paused run to its authenticated owner, task and context before returning."""
        pass

    async def resume(self, request: RequestContext) -> RunState[Any, Any] | None:
        """Atomically claim and return the authorized state with decisions applied, or None to wait.

        Validate ownership, task liveness and the current approval generation in trusted storage.
        Never use an incoming message as a checkpoint or as proof of authorization.
        """
        pass


def _input(message: Message) -> str:
    values: list[str] = []
    for part in message.parts:
        if part.HasField("text"):
            values.append(part.text)
        elif part.HasField("data"):
            values.append(
                json.dumps(get_data_parts([part])[0], ensure_ascii=False, allow_nan=False)
            )
        else:
            raise ValueError("Expected text or JSON")
    return "\n".join(values)


_OUTPUT = TypeAdapter(Any, config=ConfigDict(ser_json_inf_nan="constants"))


_Input: TypeAlias = str | list[TResponseInputItem]
_State: TypeAlias = RunState[Any, Any]
_OutputMapper: TypeAlias = Callable[[RunResult, RequestContext], MaybeAwaitable[list[Artifact]]]
_T = TypeVar("_T")
_I = TypeVar("_I", bound=_Input)
_F = TypeVar("_F", bound=Callable[..., Awaitable[RunResult]])
_F_co = TypeVar("_F_co", bound=Callable[..., Awaitable[RunResult]], covariant=True)


@dataclass(frozen=True)
class _Managed(Generic[_T]):
    factory: Callable[[RequestContext], AbstractAsyncContextManager[_T]]


def managed(prepare: Callable[[RequestContext], AbstractAsyncContextManager[_T]]) -> _Managed[_T]:
    """Keep the resource open through output mapping or approval persistence."""
    return _Managed(prepare)


@dataclass(frozen=True)
class _WithPublisher(Generic[_F_co]):
    run: _F_co


def with_publisher(run: _F) -> _WithPublisher[_F]:
    """Pass an async publisher as the last positional argument to a custom runner.

    Await it with a public progress string or a complete Artifact. It expires when the run
    ends. Keep it out of persisted state and supply a fresh publisher on resumption.
    """
    return _WithPublisher(run)


_Prepare: TypeAlias = Callable[[RequestContext], MaybeAwaitable[_T]] | _Managed[_T]
_Map: TypeAlias = Callable[[Message], MaybeAwaitable[_I]]
_R = TypeVar("_R")
_Run: TypeAlias = (
    Callable[[_R], Awaitable[RunResult]]
    | _WithPublisher[Callable[[_R, A2APublisher], Awaitable[RunResult]]]
)
_PreparedRun: TypeAlias = (
    Callable[[_R, _T], Awaitable[RunResult]]
    | _WithPublisher[Callable[[_R, _T, A2APublisher], Awaitable[RunResult]]]
)


async def _resolve(value: MaybeAwaitable[_T]) -> _T:
    if inspect.isawaitable(value):
        return await cast(Awaitable[_T], value)
    return value


def _default_output_modes(request: RequestContext) -> set[str]:
    supported = {"text/plain", "application/json"}
    requested = request.configuration.accepted_output_modes if request.configuration else ()
    if not requested:
        return supported
    return supported.intersection(mode.partition(";")[0].strip().lower() for mode in requested)


def _output(result: RunResult, request: RequestContext) -> list[Artifact]:
    modes = _default_output_modes(request)
    value = result.final_output
    if isinstance(value, str) and "text/plain" in modes:
        return [new_text_artifact("Result", value, media_type="text/plain")]
    encoded = json.dumps(
        _OUTPUT.dump_python(value, mode="json"), ensure_ascii=False, allow_nan=False
    )
    if "application/json" in modes:
        # Protobuf numbers are doubles. Never silently round a large identifier.
        json_value = json.loads(encoded)
        artifact = new_data_artifact("Result", json_value, media_type="application/json")
        if get_data_parts(artifact.parts)[0] != json_value:
            raise ValueError("Output cannot be represented losslessly as an A2A data part")
        return [artifact]
    if "text/plain" in modes:
        return [new_text_artifact("Result", encoded, media_type="text/plain")]
    raise ValueError("No supported output mode")


# A2AExecutor intentionally does not support Runner.run_streamed() or stream_mapper.
# A live RunResultStreaming would require the executor to own the producer and drain
# its events on cancellation before releasing managed resources. Keep Runner.run()
# as the execution boundary and use with_publisher() for A2A progress and artifacts.
class A2AExecutor(AgentExecutor):
    """Expose an Agent as an A2A task using the official DefaultRequestHandler.

    The default runner uses Runner.run(). Use with_publisher() on a custom runner
    to send progress and complete artifacts while it runs. The application owns
    authorization and storage.
    """

    def __init__(
        self,
        agent: Agent[Any],
        *,
        run_config: RunConfig | dict[str, Any] | None = None,
        max_turns: int | None = DEFAULT_MAX_TURNS,
        input_mapper: _Map[_Input] | None = None,
        output_mapper: _OutputMapper | None = None,
        approvals: A2AApprovalHandler | None = None,
    ) -> None:
        def run(input: _Input | _State) -> Awaitable[RunResult]:
            return Runner.run(agent, input, run_config=run_config, max_turns=max_turns)

        self._configure(run, None, input_mapper, output_mapper, approvals)

    @classmethod
    @overload
    def from_runner(
        cls,
        run: _Run[str],
        *,
        prepare: None = None,
        input_mapper: None = None,
        output_mapper: _OutputMapper | None = None,
        approvals: None = None,
    ) -> A2AExecutor:
        pass

    @classmethod
    @overload
    def from_runner(
        cls,
        run: _Run[_I],
        *,
        prepare: None = None,
        input_mapper: _Map[_I],
        output_mapper: _OutputMapper | None = None,
        approvals: None = None,
    ) -> A2AExecutor:
        pass

    @classmethod
    @overload
    def from_runner(
        cls,
        run: _Run[str | _State],
        *,
        prepare: None = None,
        input_mapper: None = None,
        output_mapper: _OutputMapper | None = None,
        approvals: A2AApprovalHandler | None,
    ) -> A2AExecutor:
        pass

    @classmethod
    @overload
    def from_runner(
        cls,
        run: _Run[_I | _State],
        *,
        prepare: None = None,
        input_mapper: _Map[_I],
        output_mapper: _OutputMapper | None = None,
        approvals: A2AApprovalHandler | None,
    ) -> A2AExecutor:
        pass

    @classmethod
    @overload
    def from_runner(
        cls,
        run: _PreparedRun[str, _T],
        *,
        prepare: _Prepare[_T],
        input_mapper: None = None,
        output_mapper: _OutputMapper | None = None,
        approvals: None = None,
    ) -> A2AExecutor:
        pass

    @classmethod
    @overload
    def from_runner(
        cls,
        run: _PreparedRun[_I, _T],
        *,
        prepare: _Prepare[_T],
        input_mapper: _Map[_I],
        output_mapper: _OutputMapper | None = None,
        approvals: None = None,
    ) -> A2AExecutor:
        pass

    @classmethod
    @overload
    def from_runner(
        cls,
        run: _PreparedRun[str | _State, _T],
        *,
        prepare: _Prepare[_T],
        input_mapper: None = None,
        output_mapper: _OutputMapper | None = None,
        approvals: A2AApprovalHandler | None,
    ) -> A2AExecutor:
        pass

    @classmethod
    @overload
    def from_runner(
        cls,
        run: _PreparedRun[_I | _State, _T],
        *,
        prepare: _Prepare[_T],
        input_mapper: _Map[_I],
        output_mapper: _OutputMapper | None = None,
        approvals: A2AApprovalHandler | None,
    ) -> A2AExecutor:
        pass

    @classmethod
    def from_runner(
        cls,
        run: Callable[..., Awaitable[RunResult]] | _WithPublisher[Any],
        *,
        prepare: _Prepare[Any] | None = None,
        input_mapper: _Map[_Input] | None = None,
        output_mapper: _OutputMapper | None = None,
        approvals: A2AApprovalHandler | None = None,
    ) -> A2AExecutor:
        """Call run(input[, prepared][, publish]) once per new or authorized resumed run.

        Input defaults to text. A custom mapper may also produce input items. With approvals
        enabled, accept a RunState instead on resume. Return an awaitable resolving to a RunResult.
        Only managed() resources are entered.
        """
        executor = cls.__new__(cls)
        executor._configure(run, prepare, input_mapper, output_mapper, approvals)
        return executor

    def _configure(
        self,
        run: Callable[..., Awaitable[RunResult]] | _WithPublisher[Any],
        prepare: _Prepare[Any] | None,
        input_mapper: _Map[_Input] | None,
        output_mapper: _OutputMapper | None,
        approvals: A2AApprovalHandler | None,
    ) -> None:
        self._run = run
        self._prepare = prepare
        self._input_mapper = input_mapper if input_mapper is not None else _input
        self._output_mapper = output_mapper if output_mapper is not None else _output
        self._approvals = approvals
        self._active: dict[str, Publication] = {}

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Start a task or resume a privately authorized checkpoint."""
        message = context.message
        current = context.current_task
        if message is None:
            raise InvalidParamsError(message="Expected a user message with an ID and parts")

        # The handler can persist its staged message even when dispatch raises.
        # Replace invalid content before rejecting any unsupported continuation.
        invalid = message.role != Role.ROLE_USER or not message.parts or not message.message_id
        if invalid:
            message.CopyFrom(
                new_text_message(
                    "[Invalid message omitted]",
                    role=Role.ROLE_USER,
                    task_id=message.task_id,
                    context_id=message.context_id,
                )
            )
            if current is None:
                raise InvalidParamsError(message="Expected a user message with an ID and parts")

        if current is not None and (
            current.status.state != TaskState.TASK_STATE_INPUT_REQUIRED or self._approvals is None
        ):
            raise UnsupportedOperationError(message="This task is not waiting for approval")
        if message.task_id in self._active:
            raise UnsupportedOperationError(message="This task is already running")

        updater = TaskUpdater(event_queue, message.task_id, message.context_id)
        publication = Publication(updater, current)
        closing = False
        stopping = False

        def stop() -> None:
            nonlocal stopping
            stopping = True
            if not closing:
                owner.cancel()

        async def work() -> None:
            nonlocal closing
            run_input: _Input | _State | None = None
            if invalid:
                await publication.invalid_request(
                    "Send a user message with an ID and parts.", paused=True
                )
                return
            if current is None:
                task, run_input = await self._map_input(message)
                await event_queue.enqueue_event(task)
            try:
                if self._output_mapper is _output and not _default_output_modes(context):
                    await publication.invalid_request(
                        "Request text/plain or application/json.", paused=current is not None
                    )
                    return
                async with AsyncExitStack() as resources:
                    try:
                        events = await self._run_prepared(
                            context, publication, run_input, resources
                        )
                    finally:
                        # Enter and exit in this same task, including task-affine cancel scopes.
                        closing = True
                if not stopping:
                    await publication.finish(events)
            except (Exception, asyncio.CancelledError):
                # A callback can lose a child task while the request itself is still live.
                if not stopping:
                    await publication.fail()

        self._active[updater.task_id] = publication
        try:
            owner = asyncio.create_task(work())
            await _wait_for_owner(owner, stop)
        finally:
            self._active.pop(updater.task_id, None)

    async def _run_prepared(
        self,
        context: RequestContext,
        publication: Publication,
        run_input: _Input | _State | None,
        resources: AsyncExitStack,
    ) -> list[TaskArtifactUpdateEvent] | None:
        args: list[Any] = []
        try:
            if isinstance(self._prepare, _Managed):
                args.append(await resources.enter_async_context(self._prepare.factory(context)))
                await resources.enter_async_context(_wait_for_tool_cleanup())
            elif self._prepare is not None:
                args.append(await _resolve(self._prepare(context)))
        except (Exception, asyncio.CancelledError):
            if context.current_task is None:
                raise
            # No decision has been claimed. Leave the paused task retryable.
            return None

        # CancelTask can settle the publication while a callback is suspended.
        publication.check_active()
        if context.current_task is not None:
            assert self._approvals is not None
            run_input = await self._approvals.resume(context)
            publication.check_active()
        if run_input is None:
            return None
        await publication.updater.start_work()
        publication.check_active()
        return await self._invoke(context, publication, run_input, args)

    async def _map_input(self, message: Message) -> tuple[Task, _Input]:
        internal_error = False
        try:
            task = new_task_from_user_message(message)
            value: _Input = await _resolve(self._input_mapper(message))
            if (isinstance(value, str) and value.strip()) or (isinstance(value, list) and value):
                return task, value
        except (Exception, asyncio.CancelledError) as error:
            internal_error = not isinstance(error, ValueError)
        # Keep the mapper exception out of the public error's context.
        if internal_error:
            raise InternalError(message="Input mapping failed")
        raise InvalidParamsError(message="Unsupported or empty input")

    async def _invoke(
        self,
        context: RequestContext,
        publication: Publication,
        run_input: _Input | _State,
        args: list[Any],
    ) -> list[TaskArtifactUpdateEvent] | None:
        try:
            run = self._run
            if isinstance(run, _WithPublisher):
                args.append(publication.publish)
                run = run.run
            result: RunResult = await run(run_input, *args)
        finally:
            await publication.close()

        if result.interruptions:
            if self._approvals is None:
                raise ValueError("An interrupted run requires an approval handler")
            await self._approvals.save(context, result.to_state())
            return None
        artifacts = await _resolve(self._output_mapper(result, context))
        return publication.final_events(artifacts)

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Notify subscribers while the active producer's event queue is open."""
        if context.task_id is None:
            return
        active = self._active.get(context.task_id)
        if active is None:
            # The handler settles cancellation directly in the store. Sending an event
            # before dispatch would persist a staged but unvalidated follow-up.
            return
        await active.cancel(event_queue)
