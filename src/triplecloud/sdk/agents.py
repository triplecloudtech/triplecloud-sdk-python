"""What every agent framework adapter shares: the parameters it applies to each model call, who
a run serves, and one run of an agent against the runtime with its model calls and tool calls.

A run is one trace. Each model call of the run begins a call of the trace's scope in a `chat`
span, current while the call reads its parameters, chooses its model and reports its usage; the
span is a child of the caller's current span, or of an `invoke_agent` span the run opens when
there is none. A tool call is decided by its mode.
"""

from __future__ import annotations

import secrets
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from opentelemetry import context as otel_context
from opentelemetry import trace

from triplecloud.sdk.parameters import Parameter, ParameterSet, ToolDecision
from triplecloud.sdk.pool import EndpointAnswered, EndpointFailed, QuotaReport
from triplecloud.sdk.trace import TraceId, TraceIdentity

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from opentelemetry.context import Context
    from opentelemetry.trace import TracerProvider

    from triplecloud.sdk.guards import Usage
    from triplecloud.sdk.limits import CapacityGrant
    from triplecloud.sdk.runtime import Runtime
    from triplecloud.sdk.trace import CallDecision, TraceScope

DEFAULT_PRIORITY = "default"
"""The priority class of the calls of an adapter that names none."""
BYTES_PER_ESTIMATED_TOKEN = 4
"""Bytes of a request per token, for the estimate a call takes from its bucket before the
provider counts it."""


@dataclass(frozen=True)
class AgentParameters:
    """The parameters an adapter applies to each model call of the agent. Declare them in the
    agent's `ParameterSet` with `declare_into`, so the control plane knows them.

    The system prompt replaces the agent's own; each other parameter leaves the agent's own
    setting in place while it serves its default, `None`.
    """

    system_prompt: Parameter[str]
    """`system_prompt`: the system prompt of every call of the run. A session-unit study keeps
    one session on one prompt."""
    temperature: Parameter[float | None]
    """`temperature`, call-scoped."""
    max_tokens: Parameter[int | None]
    """`max_tokens`: the most output tokens of one call, call-scoped."""
    tools: Parameter[list[str] | None]
    """`tools`: the names of the tools a call offers the model, out of the agent's tools."""
    model: Parameter[str | None]
    """`model`: the logical model of a call, the name of a model the adapter was given unless
    `tc.endpoints` gives it a pool. Call-scoped."""

    @classmethod
    def with_system_prompt(cls, system_prompt: str) -> AgentParameters:
        """The parameters, with `system_prompt` the prompt the agent's code gives as the
        default.
        """
        return cls(
            system_prompt=Parameter("system_prompt", str, system_prompt, is_prompt=True),
            temperature=Parameter("temperature", float | None, None, is_call_scoped=True),
            max_tokens=Parameter("max_tokens", int | None, None, is_call_scoped=True),
            tools=Parameter("tools", list[str] | None, None),
            model=Parameter("model", str | None, None, is_call_scoped=True),
        )

    def declare_into(self, parameter_set: ParameterSet) -> None:
        """Declare every parameter in `parameter_set`.

        Raises:
            DeclarationError: `parameter_set` already declares one of their names.

        """
        (
            parameter_set.declare(self.system_prompt)
            .declare(self.temperature)
            .declare(self.max_tokens)
            .declare(self.tools)
            .declare(self.model)
        )


@dataclass(frozen=True)
class RunSession:
    """Who a run serves: the session it belongs to and its end user, as the caller knows them,
    and the session ticket stored after the session's last run. The ids are used exactly as
    given.
    """

    session_id: str | None = None
    end_user_id: str | None = None
    end_user_org_id: str | None = None
    ticket: str | None = None


@dataclass(frozen=True)
class AdapterOptions:
    """How an adapter runs the agent whose config is `config`."""

    runtime: Runtime
    config: str
    parameters: AgentParameters
    priority: str = DEFAULT_PRIORITY
    """The priority class of `tc.rate_limits` the agent's calls take from."""
    read_only_tools: frozenset[str] = frozenset()
    """The tools that run in `read_only` mode; the agent's other tools are refused in it."""
    recorded_outputs: Callable[[str, str], str | None] | None = None
    """The output recorded for a call of a tool in `stub` mode, from the tool's name and its
    arguments' JSON text; `None` when there is none, and the call is refused. M7 replays feed
    them."""
    tracer_provider: TracerProvider | None = None
    """The provider of the adapter's spans; the global one when `None`."""


class ToolRefusedError(Exception):
    """A tool call its mode refuses. The adapter answers the model with this error."""


class UnregisteredModelError(LookupError):
    """A model call whose chosen model, an endpoint or a logical model, is not one the adapter
    was given. The run stops.
    """

    def __init__(self, model: str) -> None:
        """The refusal of a call that chose `model`."""
        super().__init__(f"model {model!r} is not one the adapter was given")
        self.model = model
        """The model chosen."""


def estimate_tokens(request_bytes: int, max_output_tokens: int | None) -> int:
    """The tokens a request is expected to use: its `request_bytes` at
    `BYTES_PER_ESTIMATED_TOKEN`, and the output it allows. Settled from the usage reported.
    """
    return request_bytes // BYTES_PER_ESTIMATED_TOKEN + (max_output_tokens or 0)


def _draw_trace_id() -> TraceId:
    """A trace id at random, never the all-zero id OpenTelemetry reads as invalid."""
    drawn = bytearray(secrets.token_bytes(16))
    drawn[15] |= 1
    return TraceId.from_bytes(bytes(drawn))


class AgentRun:
    """One run of an agent: its trace scope, and the context its model call spans are children
    of. End it with `end` when the run ends.
    """

    def __init__(
        self, options: AdapterOptions, session: RunSession, *, parent: Context | None = None
    ) -> None:
        """Open the run's trace for `session` under `parent`, the current context when `None`.

        The run's trace is the one of `parent`'s span; without one, the run opens an
        `invoke_agent` span of its own, which `end` ends. The session ticket is `session`'s, or
        the one `parent`'s Baggage carries.
        """
        self._options = options
        self._tracer = trace.get_tracer(__name__, tracer_provider=options.tracer_provider)
        parent_context = parent if parent is not None else otel_context.get_current()
        parent_span = trace.get_current_span(parent_context)
        if parent_span.get_span_context().is_valid:
            self._owned_span: trace.Span | None = None
            self._context = parent_context
        else:
            self._owned_span = self._tracer.start_span(
                f"invoke_agent {options.config}", context=parent_context
            )
            self._context = trace.set_span_in_context(self._owned_span, parent_context)
        span_context = trace.get_current_span(self._context).get_span_context()
        # Without a tracer provider the run's span has no trace id: the scope gets one at random.
        trace_id = (
            TraceId.from_otel(span_context.trace_id) if span_context.is_valid else _draw_trace_id()
        )
        identity = TraceIdentity(
            trace_id,
            session_id=session.session_id,
            end_user_id=session.end_user_id,
            end_user_org_id=session.end_user_org_id,
            ticket=session.ticket,
        ).with_ticket_from_baggage(parent_context)
        self._scope: TraceScope = options.runtime.join_trace(identity)
        self._last_call: CallDecision | None = None

    @property
    def options(self) -> AdapterOptions:
        """How the adapter runs the agent."""
        return self._options

    @property
    def ticket(self) -> str | None:
        """The session ticket after the run's last call, for the adapter to store; `None` until
        the session holds one.
        """
        return self._scope.ticket

    @contextmanager
    def model_call(self) -> Iterator[ModelCall]:
        """Begin a model call of the run in a `chat` span, current until the block ends, which
        ends the call. An exception out of the block, the framework's call failing among them,
        fails the call with no status and ends its span with an error.

        Raises:
            CallRefusedError: the call may not begin; the run stops.

        """
        with self._tracer.start_as_current_span(
            "chat", context=self._context, kind=trace.SpanKind.CLIENT
        ):
            decision = self._scope.begin_call(self._options.config)
            decision.stamp_span()
            self._last_call = decision
            call = ModelCall(self._options, decision)
            try:
                yield call
            except BaseException:
                call.fail()
                raise

    def decide_tool(self, tool: str, arguments: str) -> str | None:
        """What to do with a call of `tool` with `arguments`, their JSON text, by the tool's
        mode for the run's last model call: `None` to run it, or the output recorded for it to
        answer with instead. A tool called before any model call runs.

        Raises:
            ToolRefusedError: the mode refuses the call.

        """
        decision = self._last_call
        if decision is None:
            return None
        options = self._options
        verdict = decision.decide_tool(tool, is_read_only=tool in options.read_only_tools)
        if verdict is ToolDecision.RUN:
            return None
        if verdict is ToolDecision.REFUSE:
            message = f"tool {tool} is not read-only, and the agent's tools are read-only now"
            raise ToolRefusedError(message)
        recorded = options.recorded_outputs(tool, arguments) if options.recorded_outputs else None
        if recorded is None:
            message = f"tool {tool} is stubbed and has no recorded output"
            raise ToolRefusedError(message)
        return recorded

    def end(self) -> None:
        """End the run: the `invoke_agent` span it opened, if any."""
        if self._owned_span is not None:
            self._owned_span.end()
            self._owned_span = None


@dataclass
class ModelCall:
    """One model call of a run, its span current: what it is served, the model it goes to, and
    how it ended.
    """

    _options: AdapterOptions
    _decision: CallDecision
    _endpoint: str | None = field(default=None, init=False)
    _grant: CapacityGrant | None = field(default=None, init=False)
    _chosen_model: str | None = field(default=None, init=False)
    _has_ended: bool = field(default=False, init=False)

    @property
    def decision(self) -> CallDecision:
        """The runtime's decision for the call."""
        return self._decision

    @property
    def system_prompt(self) -> str:
        """The system prompt the call is served."""
        return self._decision.read(self._options.parameters.system_prompt).value

    @property
    def temperature(self) -> float | None:
        """The temperature the call is served; `None` keeps the agent's."""
        return self._decision.read(self._options.parameters.temperature).value

    @property
    def max_tokens(self) -> int | None:
        """The most output tokens the call is served; `None` keeps the agent's."""
        return self._decision.read(self._options.parameters.max_tokens).value

    @property
    def tools(self) -> list[str] | None:
        """The names of the tools the call offers the model; `None` offers all of them."""
        return self._decision.read(self._options.parameters.tools).value

    def choose_model(self, default_model: str, *, estimated_tokens: int) -> str:
        """The name of the model the call goes to, after taking `estimated_tokens` from the
        bucket of its logical model: the `model` parameter, else `default_model`. The name is the
        endpoint `tc.endpoints` chooses for the logical model, or the logical model itself when
        it has no pool.

        Raises:
            PoolError: the logical model's pool has no endpoint the call may use.
            RateLimitedError: the bucket has no room for the call.

        """
        logical_model = self._decision.read(self._options.parameters.model).value or default_model
        endpoint = self._decision.choose_endpoint(logical_model)
        self._grant = self._decision.take_capacity(
            logical_model, self._options.priority, estimated_tokens
        )
        self._endpoint = endpoint
        self._chosen_model = endpoint if endpoint is not None else logical_model
        return self._chosen_model

    @property
    def chosen_model(self) -> str | None:
        """The name `choose_model` returned; `None` before it is called."""
        return self._chosen_model

    def succeed(self, usage: Usage | None, quota: QuotaReport | None = None) -> None:
        """End the call with an answer: price and settle the `usage` it reported, and report its
        endpoint answered with `quota`, the provider's rate-limit headers, when it has one.
        Without `usage` the call settles as estimated and costs nothing.
        """
        if self._has_ended:
            return
        self._has_ended = True
        decision = self._decision
        if usage is not None:
            decision.record_usage(usage)
        if self._grant is not None:
            used_tokens = usage.total_tokens if usage is not None else self._grant.estimated_tokens
            decision.settle_capacity(self._grant, used_tokens)
        if self._endpoint is not None:
            decision.report_endpoint(self._endpoint, EndpointAnswered(quota or QuotaReport()))

    def fail(self, status: int | None = None) -> None:
        """End the call without an answer: give back what it took from its bucket, and report
        its endpoint failed with the HTTP `status` it answered, `None` for no answer.
        """
        if self._has_ended:
            return
        self._has_ended = True
        if self._grant is not None:
            self._decision.settle_capacity(self._grant, 0)
        if self._endpoint is not None:
            self._decision.report_endpoint(self._endpoint, EndpointFailed(status))
