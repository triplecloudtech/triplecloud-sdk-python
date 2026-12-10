"""The TripleCloud SDK adapter for Pydantic AI agents, with the session ticket kept in the
message history's metadata.

Add `TripleCloudCapability` to the agent's capabilities. A run of the agent is one trace. Each
model request of the run, through `wrap_model_request`, is served its system prompt,
temperature, max tokens and tools by the config, and goes to the model `tc.endpoints` chooses,
after taking from the bucket of `tc.rate_limits` and passing the run guards; its usage is priced
and settled. A tool call, through `wrap_tool_execute`, is decided by its mode. The session ticket
each request leaves is written to the metadata of its response under `TICKET_METADATA_KEY`, so a
later run given the message history, on any replica, starts from it.

Targets pydantic-ai 2.80.0.
"""

from __future__ import annotations

import dataclasses
from dataclasses import KW_ONLY, dataclass, field
from typing import TYPE_CHECKING, Any, cast

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import InstructionPart, ModelMessagesTypeAdapter, ModelResponse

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
    from collections.abc import Callable, Mapping, Sequence

    from opentelemetry.trace import TracerProvider
    from pydantic_ai import RunContext
    from pydantic_ai.capabilities.abstract import (
        ValidatedToolArgs,
        WrapModelRequestHandler,
        WrapRunHandler,
        WrapToolExecuteHandler,
    )
    from pydantic_ai.messages import ModelMessage, ToolCallPart
    from pydantic_ai.models import Model, ModelRequestContext
    from pydantic_ai.run import AgentRunResult
    from pydantic_ai.settings import ModelSettings
    from pydantic_ai.tools import ToolDefinition

    from triplecloud.sdk.runtime import Runtime

__all__ = ["TICKET_METADATA_KEY", "TripleCloudCapability", "ticket_in"]

TICKET_METADATA_KEY = "triplecloud.ticket"
"""The key of the session ticket in a model response's metadata."""


def ticket_in(messages: Sequence[ModelMessage]) -> str | None:
    """The session ticket the last response of `messages` that carries one left."""
    for message in reversed(messages):
        if isinstance(message, ModelResponse) and message.metadata:
            ticket = message.metadata.get(TICKET_METADATA_KEY)
            if isinstance(ticket, str):
                return ticket
    return None


def _usage_of(response: ModelResponse, model: str) -> Usage:
    """The usage of `response`, priced as the model it names, else `model`."""
    reported = response.usage
    cached = min(reported.cache_read_tokens, reported.input_tokens)
    return Usage(
        response.model_name or model,
        reported.input_tokens - cached,
        reported.output_tokens,
        cached_input_tokens=cached,
    )


@dataclass
class TripleCloudCapability(AbstractCapability[Any]):
    """The capability of one agent, the config named `config`, applying `parameters` to its
    model requests. Each run gets an instance of its own.

    `models` are the models a request may go to besides the run's, by the endpoint ids of
    `tc.endpoints` and the logical models the `model` parameter names; the run's model is the
    logical model of a request the parameter does not name, by its `model_name`. The requests
    take from the buckets of `priority`. `read_only_tools` run in `read_only` mode, and
    `recorded_outputs` answers the calls of tools in `stub` mode; a refused call is answered with
    the refusal. `session_of` tells who a run serves; by default its session is the run's
    conversation, and its ticket the one in the message history.
    """

    runtime: Runtime
    config: str
    parameters: AgentParameters
    _: KW_ONLY
    models: Mapping[str, Model] = field(default_factory=dict)
    priority: str = DEFAULT_PRIORITY
    read_only_tools: frozenset[str] = frozenset()
    recorded_outputs: Callable[[str, str], str | None] | None = None
    session_of: Callable[[RunContext[Any]], RunSession] | None = None
    tracer_provider: TracerProvider | None = None
    _run: AgentRun | None = field(default=None, init=False, repr=False)

    async def for_run(self, ctx: RunContext[Any]) -> AbstractCapability[Any]:
        """A fresh instance for the run, which holds the run's trace."""
        del ctx
        return dataclasses.replace(self)

    async def wrap_run(
        self, ctx: RunContext[Any], *, handler: WrapRunHandler
    ) -> AgentRunResult[Any]:
        """Open the run's trace for its session, and end it with the run."""
        session = (
            self.session_of(ctx)
            if self.session_of is not None
            else RunSession(session_id=ctx.conversation_id)
        )
        if session.ticket is None:
            session = dataclasses.replace(session, ticket=ticket_in(ctx.messages))
        options = AdapterOptions(
            runtime=self.runtime,
            config=self.config,
            parameters=self.parameters,
            priority=self.priority,
            read_only_tools=self.read_only_tools,
            recorded_outputs=self.recorded_outputs,
            tracer_provider=self.tracer_provider,
        )
        self._run = AgentRun(options, session)
        try:
            return await handler()
        finally:
            self._run.end()
            self._run = None

    async def wrap_model_request(
        self,
        ctx: RunContext[Any],
        *,
        request_context: ModelRequestContext,
        handler: WrapModelRequestHandler,
    ) -> ModelResponse:
        """Serve the request what the config gives it, send it to its model, and write the
        session ticket into the response's metadata.
        """
        del ctx
        run = self._run
        if run is None:
            return await handler(request_context)
        with run.model_call() as call:
            served = self._serve(call, request_context)
            try:
                response = await handler(served)
            except ModelHTTPError as error:
                call.fail(error.status_code)
                raise
            except Exception:
                call.fail()
                raise
            call.succeed(_usage_of(response, call.chosen_model or served.model.model_name))
        ticket = run.ticket
        if ticket is not None:
            response.metadata = {**(response.metadata or {}), TICKET_METADATA_KEY: ticket}
        return response

    async def wrap_tool_execute(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> Any:  # noqa: ANN401 - the tool's own result, as Pydantic AI's hook types it
        """Run the tool call, answer it with its recorded output, or refuse it, by its mode."""
        del ctx, tool_def
        run = self._run
        if run is None:
            return await handler(args)
        try:
            recorded = run.decide_tool(call.tool_name, call.args_as_json_str())
        except ToolRefusedError as refused:
            return str(refused)
        return recorded if recorded is not None else await handler(args)

    def _serve(self, call: ModelCall, request_context: ModelRequestContext) -> ModelRequestContext:
        """`request_context` as the call is served: its instructions, settings, tools and
        model.
        """
        settings: dict[str, Any] = dict(request_context.model_settings or {})
        if (temperature := call.temperature) is not None:
            settings["temperature"] = temperature
        if (max_tokens := call.max_tokens) is not None:
            settings["max_tokens"] = max_tokens
        parameters = request_context.model_request_parameters
        function_tools = parameters.function_tools
        if (allowed := call.tools) is not None:
            function_tools = [tool for tool in function_tools if tool.name in allowed]
        system_prompt = call.system_prompt
        request_bytes = len(system_prompt.encode()) + len(
            ModelMessagesTypeAdapter.dump_json(request_context.messages)
        )
        run_model = request_context.model
        chosen = call.choose_model(
            run_model.model_name,
            estimated_tokens=estimate_tokens(request_bytes, settings.get("max_tokens")),
        )
        served = dataclasses.replace(
            request_context,
            model_settings=cast("ModelSettings", settings),
            model_request_parameters=dataclasses.replace(
                parameters,
                instruction_parts=[InstructionPart(system_prompt)],
                function_tools=function_tools,
            ),
        )
        if chosen == run_model.model_name:
            return served
        model = self.models.get(chosen)
        if model is None:
            raise UnregisteredModelError(chosen)
        # A swapped model invalidates the selection token the run's model was resolved from.
        return dataclasses.replace(served, model=model, model_id=None)
