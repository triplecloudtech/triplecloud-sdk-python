"""The TripleCloud SDK adapter for LangChain agents (`langchain.agents.create_agent`), with the
session ticket kept in the LangGraph checkpointer's state.

Add `TripleCloudMiddleware` to the agent's middleware. An invocation of the agent is one run,
one trace. Each model call of the run, through `wrap_model_call`, is served its system prompt,
temperature, max tokens and tools by the config, and goes to the model `tc.endpoints` chooses,
after taking from the bucket of `tc.rate_limits` and passing the run guards; its usage is priced
and settled. A tool call, through `wrap_tool_call`, is decided by its mode. The session ticket
each call leaves is written to the state key `triplecloud_ticket`, which the checkpointer keeps
with the thread, so the next invocation of the thread, on any replica sharing the checkpointer,
starts from it.

Targets langchain 1.5.3 and langgraph 1.3.0.
"""

from __future__ import annotations

import json
import threading
import uuid
from contextlib import contextmanager
from typing import TYPE_CHECKING, Annotated, Any, NotRequired

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ExtendedModelResponse,
    ModelRequest,
    ModelResponse,
)
from langchain.agents.middleware.types import PrivateStateAttr
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.types import Command

from triplecloud.sdk.agents import (
    DEFAULT_PRIORITY,
    AdapterOptions,
    AgentParameters,
    AgentRun,
    ModelCall,
    RunSession,
    ToolRefusedError,
    UnregisteredModelError,
    estimate_tokens,
)
from triplecloud.sdk.guards import Usage

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping

    from langchain.agents.middleware import ToolCallRequest
    from langchain_core.language_models import BaseChatModel
    from langgraph.runtime import Runtime as GraphRuntime
    from opentelemetry.trace import TracerProvider

    from triplecloud.sdk.runtime import Runtime

__all__ = ["TICKET_STATE_KEY", "TripleCloudMiddleware", "TripleCloudState"]

TICKET_STATE_KEY = "triplecloud_ticket"
"""The state key of the session ticket."""
_RUN_STATE_KEY = "triplecloud_run"


class TripleCloudState(AgentState[Any]):
    """The agent state the middleware adds to."""

    triplecloud_ticket: NotRequired[str]
    """The session ticket the thread's last model call left."""
    triplecloud_run: NotRequired[Annotated[str, PrivateStateAttr]]
    """The invocation's run, by an id of the middleware's."""


def _status_of(error: BaseException) -> int | None:
    """The HTTP status of a failed model call: the integer `status_code` the provider SDKs'
    HTTP errors carry, `None` for any other failure.
    """
    status = getattr(error, "status_code", None)
    return status if isinstance(status, int) else None


def _tool_name(tool: object) -> str | None:
    """The name of a tool as the model request holds it: a tool object's `name`, or the `name`
    of a provider tool given as a dict.
    """
    if isinstance(tool, dict):
        name = tool.get("name")
        return name if isinstance(name, str) else None
    name = getattr(tool, "name", None)
    return name if isinstance(name, str) else None


def _usage_of(message: AIMessage, model: str) -> Usage | None:
    """The usage of `message`, priced as the model its metadata names, else `model`."""
    reported = message.usage_metadata
    if reported is None:
        return None
    input_tokens = reported.get("input_tokens", 0)
    cached = min(reported.get("input_token_details", {}).get("cache_read", 0), input_tokens)
    provider_model = message.response_metadata.get("model_name")
    return Usage(
        provider_model if isinstance(provider_model, str) else model,
        input_tokens - cached,
        reported.get("output_tokens", 0),
        cached_input_tokens=cached,
    )


class TripleCloudMiddleware(AgentMiddleware[TripleCloudState, Any, Any]):
    """The middleware of one agent, the config named `config`. Thread-safe; one instance serves
    every invocation of the agent.
    """

    state_schema = TripleCloudState

    def __init__(  # noqa: PLR0913 - the adapter's options, all keyword-only past three
        self,
        runtime: Runtime,
        config: str,
        parameters: AgentParameters,
        *,
        model_name: str,
        models: Mapping[str, BaseChatModel] | None = None,
        priority: str = DEFAULT_PRIORITY,
        read_only_tools: Iterable[str] = (),
        recorded_outputs: Callable[[str, str], str | None] | None = None,
        session_of: Callable[[GraphRuntime[Any]], RunSession] | None = None,
        tracer_provider: TracerProvider | None = None,
    ) -> None:
        """The middleware of the agent whose config is `config`, applying `parameters` to its
        model calls.

        `model_name` names the agent's own model, the logical model of a call the `model`
        parameter does not name. `models` are the other models a call may go to, by the
        endpoint ids of `tc.endpoints` and the logical models `model` names. The calls take
        from the buckets of `priority`. `read_only_tools` run in `read_only` mode, and
        `recorded_outputs` answers the calls of tools in `stub` mode. `session_of` tells who an
        invocation serves; by default its session is the thread, and its ticket the one in the
        state.
        """
        super().__init__()
        self._options = AdapterOptions(
            runtime=runtime,
            config=config,
            parameters=parameters,
            priority=priority,
            read_only_tools=frozenset(read_only_tools),
            recorded_outputs=recorded_outputs,
            tracer_provider=tracer_provider,
        )
        self._model_name = model_name
        self._models = dict(models or {})
        self._session_of = session_of
        self._lock = threading.Lock()
        self._run_by_id: dict[str, AgentRun] = {}

    def before_agent(
        self, state: TripleCloudState, runtime: GraphRuntime[Any]
    ) -> dict[str, Any] | None:
        """Give the invocation its run id; its run opens at its first model call."""
        del state, runtime
        return {_RUN_STATE_KEY: uuid.uuid4().hex}

    async def abefore_agent(
        self, state: TripleCloudState, runtime: GraphRuntime[Any]
    ) -> dict[str, Any] | None:
        """Give the invocation its run id; its run opens at its first model call."""
        return self.before_agent(state, runtime)

    def after_agent(
        self, state: TripleCloudState, runtime: GraphRuntime[Any]
    ) -> dict[str, Any] | None:
        """End the invocation's run."""
        del runtime
        self._end_run(state.get(_RUN_STATE_KEY))
        return None

    async def aafter_agent(
        self, state: TripleCloudState, runtime: GraphRuntime[Any]
    ) -> dict[str, Any] | None:
        """End the invocation's run."""
        return self.after_agent(state, runtime)

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any] | AIMessage | ExtendedModelResponse[Any]:
        """Serve the model call what the config gives it and send it to its model."""
        with self._model_call(request) as (run, call, served):
            try:
                response = handler(served)
            except Exception as error:
                call.fail(_status_of(error))
                raise
            return self._take_response(run, call, request, response)

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any] | AIMessage | ExtendedModelResponse[Any]:
        """Serve the model call what the config gives it and send it to its model."""
        with self._model_call(request) as (run, call, served):
            try:
                response = await handler(served)
            except Exception as error:
                call.fail(_status_of(error))
                raise
            return self._take_response(run, call, request, response)

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        """Run the tool call, answer it with its recorded output, or refuse it, by its mode."""
        answer = self._decide_tool(request)
        return answer if answer is not None else handler(request)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """Run the tool call, answer it with its recorded output, or refuse it, by its mode."""
        answer = self._decide_tool(request)
        return answer if answer is not None else await handler(request)

    @contextmanager
    def _model_call(
        self, request: ModelRequest[Any]
    ) -> Iterator[tuple[AgentRun, ModelCall, ModelRequest[Any]]]:
        """The run of `request`, its model call, and the request it is served. A call that
        raises ends the run: an invocation that goes on after it, as a retry around this
        middleware does, opens another run, another trace.
        """
        stored_run_id = request.state.get(_RUN_STATE_KEY)
        run_id = stored_run_id if isinstance(stored_run_id, str) else None
        run = self._open_run(run_id, request)
        try:
            with run.model_call() as call:
                yield run, call, self._serve(call, request)
        except BaseException:
            self._end_run(run_id)
            if run_id is None:
                run.end()
            raise
        if run_id is None:
            run.end()

    def _open_run(self, run_id: str | None, request: ModelRequest[Any]) -> AgentRun:
        """The run `run_id` names, opened now if it is not open. Without an id, the run of this
        call alone.
        """
        with self._lock:
            run = self._run_by_id.get(run_id) if run_id is not None else None
        if run is not None:
            return run
        session = (
            self._session_of(request.runtime)
            if self._session_of is not None
            else RunSession(session_id=self._thread_of(request.runtime))
        )
        if session.ticket is None:
            ticket = request.state.get(TICKET_STATE_KEY)
            session = RunSession(
                session_id=session.session_id,
                end_user_id=session.end_user_id,
                end_user_org_id=session.end_user_org_id,
                ticket=ticket if isinstance(ticket, str) else None,
            )
        run = AgentRun(self._options, session)
        if run_id is not None:
            with self._lock:
                self._run_by_id[run_id] = run
        return run

    @staticmethod
    def _thread_of(runtime: GraphRuntime[Any] | None) -> str | None:
        execution_info = runtime.execution_info if runtime is not None else None
        return execution_info.thread_id if execution_info is not None else None

    def _end_run(self, run_id: object) -> None:
        if not isinstance(run_id, str):
            return
        with self._lock:
            run = self._run_by_id.pop(run_id, None)
        if run is not None:
            run.end()

    def _serve(self, call: ModelCall, request: ModelRequest[Any]) -> ModelRequest[Any]:
        """`request` as the call is served: its system prompt, settings, tools and model."""
        model_settings = dict(request.model_settings)
        if (temperature := call.temperature) is not None:
            model_settings["temperature"] = temperature
        if (max_tokens := call.max_tokens) is not None:
            model_settings["max_tokens"] = max_tokens
        tools = request.tools
        if (allowed := call.tools) is not None:
            tools = [tool for tool in tools if _tool_name(tool) in allowed]
        system_prompt = call.system_prompt
        request_bytes = len(system_prompt.encode()) + sum(
            len(message.text.encode()) for message in request.messages
        )
        chosen = call.choose_model(
            self._model_name,
            estimated_tokens=estimate_tokens(request_bytes, model_settings.get("max_tokens")),
        )
        model = request.model
        if chosen != self._model_name:
            registered = self._models.get(chosen)
            if registered is None:
                raise UnregisteredModelError(chosen)
            model = registered
        return request.override(
            model=model,
            system_message=SystemMessage(system_prompt),
            model_settings=model_settings,
            tools=tools,
        )

    def _take_response(
        self,
        run: AgentRun,
        call: ModelCall,
        request: ModelRequest[Any],
        response: ModelResponse[Any],
    ) -> ModelResponse[Any] | ExtendedModelResponse[Any]:
        """End the call with `response`, and write the session ticket into the state when the
        call changed it.
        """
        answer = next(
            (message for message in reversed(response.result) if isinstance(message, AIMessage)),
            None,
        )
        model = call.chosen_model or self._model_name
        call.succeed(_usage_of(answer, model) if answer is not None else None)
        ticket = run.ticket
        if ticket is None or ticket == request.state.get(TICKET_STATE_KEY):
            return response
        return ExtendedModelResponse(
            model_response=response, command=Command(update={TICKET_STATE_KEY: ticket})
        )

    def _decide_tool(self, request: ToolCallRequest) -> ToolMessage | None:
        """The answer to the tool call when its mode does not run it; `None` to run it."""
        state = request.state
        run_id = state.get(_RUN_STATE_KEY) if isinstance(state, dict) else None
        with self._lock:
            run = self._run_by_id.get(run_id) if isinstance(run_id, str) else None
        if run is None:
            return None
        tool_call = request.tool_call
        try:
            recorded = run.decide_tool(tool_call["name"], json.dumps(tool_call["args"]))
        except ToolRefusedError as refused:
            return ToolMessage(
                content=str(refused),
                tool_call_id=tool_call["id"],
                name=tool_call["name"],
                status="error",
            )
        if recorded is None:
            return None
        return ToolMessage(content=recorded, tool_call_id=tool_call["id"], name=tool_call["name"])
