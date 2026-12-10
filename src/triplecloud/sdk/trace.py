"""Trace scopes: one snapshot per trace, the call sequence, the session ticket and its travel in
W3C Baggage.

A trace pins the bundle held when its scope opens; every LLM call of the trace is evaluated
against it, so a new bundle reaches new traces only. A critical kill is the one exception: a
trace in flight takes the bundle held after the kill at its next call, and is killed from then
on.

Unit ids are canonical here, as M2 hashes them as given: the trace id is the OpenTelemetry trace
id as `TraceId` writes it, and the call sequence counts the trace's calls from 0 in the order
they begin. `test-vectors/runtime/units.json` pins both.
"""

from __future__ import annotations

import dataclasses
import enum
import re
import secrets
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from opentelemetry import baggage
from opentelemetry import context as otel_context

from triplecloud.evaluator import (
    AssignmentReason,
    EvaluatedConfig,
    NotInBundle,
    RequestContext,
    StudyUnit,
    TicketInput,
)
from triplecloud.sdk.guards import Guard
from triplecloud.sdk.limits import CapacityGrant, RateLimitedError
from triplecloud.sdk.parameters import (
    DefaultReason,
    DefaultSource,
    OverrideSource,
    ToolDecision,
)
from triplecloud.sdk.pool import EndpointAnswered
from triplecloud.sdk.telemetry import (
    DEFAULTED_PARAMETER_EVENT,
    EXPOSURE_EVENT,
    PROVIDER_NAME,
    add_span_event,
    attributes,
    exposure_context_id,
    set_span_attributes,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from opentelemetry.context import Context
    from opentelemetry.util.types import AttributeValue

    from triplecloud.evaluator import StudyDecision
    from triplecloud.sdk.delivery import HeldBundle
    from triplecloud.sdk.guards import Usage
    from triplecloud.sdk.parameters import Guards, Parameter, ParameterValue, ServedConfig, T
    from triplecloud.sdk.pool import EndpointOutcome
    from triplecloud.sdk.runtime import ReplicaState

TICKET_BAGGAGE_KEY = "tc.v"
"""The W3C Baggage key the session ticket travels under."""
MAX_BAGGAGE_TICKET_BYTES = 4096
"""The longest ticket written to Baggage, in bytes: half of the 8,192 bytes W3C Baggage allows in
all, so the customer's own entries keep room."""

# The room W3C Baggage allows: list members, and bytes of their keys and values together.
_MAX_BAGGAGE_ENTRIES = 64
_MAX_BAGGAGE_BYTES = 8192
_TRACE_ID_BYTES = 16
_TRACE_ID_HEX = re.compile(r"[0-9a-fA-F]{32}")
_MAX_CALL_SEQUENCE = 2**32 - 1
# A span attribute holds signed 64-bit integers; a serial past them is written at the largest.
_MAX_SERIAL_ATTRIBUTE = 2**63 - 1
_DRAW_BITS = 64


class TraceIdError(Exception):
    """Why a trace id was refused."""


class MalformedTraceIdError(TraceIdError):
    """The text is not 32 hexadecimal characters, or the bytes are not 16."""


class InvalidTraceIdError(TraceIdError):
    """Every byte is zero: OpenTelemetry's invalid trace id."""


@dataclass(frozen=True)
class TraceId:
    """The id of a trace: the 16 bytes of an OpenTelemetry trace id, never all zero. As a unit id
    it is written, by `str`, as 32 lowercase hexadecimal characters.
    """

    value: bytes

    def __post_init__(self) -> None:
        """Raises `MalformedTraceIdError` unless 16 bytes, `InvalidTraceIdError` for all zero."""
        if len(self.value) != _TRACE_ID_BYTES:
            raise MalformedTraceIdError
        if not any(self.value):
            raise InvalidTraceIdError

    @classmethod
    def from_bytes(cls, value: bytes) -> TraceId:
        """The trace id of `value`.

        Raises:
            TraceIdError: not 16 bytes, or all zero.

        """
        return cls(bytes(value))

    @classmethod
    def from_otel(cls, trace_id: int) -> TraceId:
        """The trace id of an OpenTelemetry trace id, as `SpanContext.trace_id` holds it.

        Raises:
            TraceIdError: the invalid trace id, or a number past 128 bits.

        """
        if not 0 <= trace_id < 1 << (8 * _TRACE_ID_BYTES):
            raise MalformedTraceIdError
        return cls(trace_id.to_bytes(_TRACE_ID_BYTES, "big"))

    @classmethod
    def from_hex(cls, text: str) -> TraceId:
        """The trace id written as hexadecimal text, in either case.

        Raises:
            TraceIdError: the text is not 32 hexadecimal characters, or names the all-zero id.

        """
        if _TRACE_ID_HEX.fullmatch(text) is None:
            raise MalformedTraceIdError
        return cls(bytes.fromhex(text))

    def __str__(self) -> str:
        """The canonical unit id: 32 lowercase hexadecimal characters."""
        return self.value.hex()


@dataclass(frozen=True)
class TraceIdentity:
    """What opens a trace scope: the trace, and what the caller knows of the session and end
    user. The ids are used exactly as given.
    """

    trace_id: TraceId
    session_id: str | None = None
    """The session the trace belongs to."""
    end_user_id: str | None = None
    """The end user the trace serves."""
    end_user_org_id: str | None = None
    """The organization of the end user."""
    ticket: str | None = None
    """The session ticket the caller stored after the session's last call."""

    def with_ticket_from_baggage(self, context: Context | None = None) -> TraceIdentity:
        """The identity with the session ticket `context` (the current context by default)
        carries in Baggage under `TICKET_BAGGAGE_KEY`, unless the caller already set one: a
        sub-agent continues the arms of the agent that called it.
        """
        if self.ticket is not None:
            return self
        ticket = baggage.get_baggage(TICKET_BAGGAGE_KEY, context)
        if ticket is None:
            return self
        return dataclasses.replace(self, ticket=str(ticket))


class TicketPropagation(enum.Enum):
    """Where a ticket written to Baggage went."""

    PROPAGATED = "propagated"
    """The ticket is in the context's Baggage."""
    NO_TICKET = "no_ticket"
    """The session holds no ticket; the context is as it was."""
    TOO_LARGE = "too_large"
    """The ticket is longer than `MAX_BAGGAGE_TICKET_BYTES`, or the context's Baggage has no room
    left for it; the context is as it was, and a sub-agent starts the session afresh."""


class CallRefusedError(Exception):
    """Why a call was refused before it began."""


class SequenceExhaustedError(CallRefusedError):
    """The trace began every call sequence number there is."""


class GuardTrippedError(CallRefusedError):
    """A run guard of `tc.guards` tripped: the trace took its steps or spent its cost, or the
    agent spent its hourly cost.
    """

    def __init__(self, guard: Guard) -> None:
        """The refusal by `guard`."""
        super().__init__(f"the {guard.value} run guard tripped")
        self.guard = guard
        """The guard that tripped."""


class RetryDeniedError(Exception):
    """Why a retry was refused."""


class RetryBudgetSpentError(RetryDeniedError):
    """The replica's retry budget is spent: return the error at once."""


class RetryGuardTrippedError(RetryDeniedError):
    """The call took the retries `max_retries_per_call` allows."""

    def __init__(self, guard: Guard) -> None:
        """The refusal by `guard`."""
        super().__init__(f"the {guard.value} run guard tripped")
        self.guard = guard
        """The guard that tripped."""


def _version_id_of(served: ServedConfig | None) -> str | None:
    if served is None or isinstance(served, NotInBundle):
        return None
    return served.version_id


def _serial_attribute(held: HeldBundle) -> int:
    return min(held.serial, _MAX_SERIAL_ATTRIBUTE)


def _utf8_length(text: str) -> int:
    return len(text.encode("utf-8", "surrogatepass"))


def _has_baggage_room(context: Context | None, ticket: str) -> bool:
    """Whether the context's Baggage takes the ticket within the room W3C Baggage allows."""
    entries = baggage.get_all(context)
    content_bytes = sum(
        _utf8_length(key) + _utf8_length(str(value)) for key, value in entries.items()
    )
    entry_bytes = _utf8_length(TICKET_BAGGAGE_KEY) + _utf8_length(ticket)
    previous = entries.get(TICKET_BAGGAGE_KEY)
    if previous is not None:
        previous_bytes = _utf8_length(TICKET_BAGGAGE_KEY) + _utf8_length(str(previous))
        return content_bytes - previous_bytes + entry_bytes <= _MAX_BAGGAGE_BYTES
    return len(entries) < _MAX_BAGGAGE_ENTRIES and content_bytes + entry_bytes <= _MAX_BAGGAGE_BYTES


@dataclass
class _ScopeState:
    """What a trace scope holds between its calls."""

    held: HeldBundle | None
    """The bundle the trace is evaluated against; `None` in safe mode."""
    seen_critical_kill: int | None
    """The runtime's last critical kill as the trace last saw it."""
    ticket: str | None
    is_killed: bool = False
    next_call_sequence: int = 0
    exposed: set[tuple[str, str, int | None]] = dataclasses.field(default_factory=set)
    """The (config, study, call) the trace has recorded an exposure for. The call sequence is
    set only for a request-unit study, whose every call is a unit of its own."""
    cost_usd: float = 0.0
    """What the trace's calls cost so far, in US dollars, from the usage they reported."""


class TraceScope:
    """The scope of one trace in this process. Get one from `Runtime.join_trace`; it ends when
    the last holder drops it. Thread-safe.
    """

    def __init__(self, replica: ReplicaState, identity: TraceIdentity) -> None:
        """Use `Runtime.join_trace`."""
        self._replica = replica
        self._identity = identity
        delivery = replica.delivery
        # The kill marker first: a bundle loaded after it is at least as new as the kill's, so a
        # kill landing between the two loads is not mistaken for one the trace has not seen.
        seen_critical_kill = delivery.last_critical_kill
        self._lock = threading.Lock()
        self._state = _ScopeState(delivery.held, seen_critical_kill, identity.ticket)

    def __repr__(self) -> str:
        return f"TraceScope(trace_id={self._identity.trace_id})"

    @property
    def trace_id(self) -> TraceId:
        """The trace."""
        return self._identity.trace_id

    @property
    def ticket(self) -> str | None:
        """The session ticket for the caller to store after the call: the one the trace started
        from until a call issues another. `None` until the session holds one.
        """
        with self._lock:
            return self._state.ticket

    @property
    def is_killed(self) -> bool:
        """Whether a critical kill reached the trace while it was in flight."""
        with self._lock:
            return self._state.is_killed

    @property
    def serial(self) -> int | None:
        """The serial of the bundle the trace is evaluated against; `None` in safe mode."""
        with self._lock:
            held = self._state.held
        return held.serial if held is not None else None

    def begin_call(self, config: str) -> CallDecision:
        """Begin an LLM call of the trace: take its call sequence number and evaluate `config`,
        the config of the agent making the call, against the trace's bundle. A ticket the call
        issues replaces the scope's.

        Calls of one trace begin one at a time, so their numbers follow the order they begin in
        and each reads the ticket the previous one left. A refused call takes no number and
        leaves the ticket as it was.

        Raises:
            CallRefusedError: the call may not begin. A tripped guard is stamped on the current
                span as `tc.guard.tripped`.

        """
        guards = self._replica.sdk_parameters.guards
        with self._lock:
            state = self._state
            call_sequence = state.next_call_sequence
            if call_sequence >= _MAX_CALL_SEQUENCE:
                raise SequenceExhaustedError
            self._take_critical_kill(state)
            served: ServedConfig | None = None
            is_ticket_rejected = False
            issued_ticket: str | None = None
            if state.held is not None:
                decision = state.held.snapshot.evaluate(
                    [config],
                    self._request_context(call_sequence),
                    TicketInput(self._replica.ticket_key, state.ticket),
                )
                served = decision.configs[0].outcome if decision.configs else None
                is_ticket_rejected = decision.is_ticket_rejected
                issued_ticket = decision.ticket
            call = CallDecision(
                self,
                config,
                call_sequence,
                state.held,
                served,
                is_killed=state.is_killed,
                is_ticket_rejected=is_ticket_rejected,
            )
            guard_value = guards.read(served)
            tripped = self._find_tripped_guard(state, call, guard_value.value)
            if tripped is None:
                state.next_call_sequence = call_sequence + 1
                if issued_ticket is not None:
                    state.ticket = issued_ticket
        if tripped is not None:
            set_span_attributes({attributes.GUARD_TRIPPED: tripped.value})
            raise GuardTrippedError(tripped)
        # The exposure of a study that sets the guards, once the call is sure to begin and
        # outside the lock `expose` takes. A defaulted guard is not recorded as defaulted: every
        # call reads it, so the event would only repeat what the call's own reads record.
        call.expose_studies_of(guards.name)
        return call

    def _find_tripped_guard(
        self, state: _ScopeState, call: CallDecision, guards: Guards
    ) -> Guard | None:
        """The first guard of `guards` that refuses `call`: the trace's steps and cost, then the
        agent's hourly cost.
        """
        if guards.max_steps is not None and call.call_sequence >= guards.max_steps:
            return Guard.STEPS
        if guards.max_run_cost_usd is not None and state.cost_usd >= guards.max_run_cost_usd:
            return Guard.RUN_COST
        if guards.max_hourly_cost_usd is not None:
            replica = self._replica
            with replica.hourly_cost_lock:
                hourly_cost = replica.hourly_cost.total(call.config, time.monotonic_ns())
            if hourly_cost >= guards.max_hourly_cost_usd:
                return Guard.HOURLY_COST
        return None

    def context_with_ticket(
        self, context: Context | None = None
    ) -> tuple[Context, TicketPropagation]:
        """`context` (the current context by default) with the session ticket in its Baggage
        under `TICKET_BAGGAGE_KEY`, for the calls the trace makes to sub-agents. A ticket that
        does not fit is recorded on the current span as `tc.ticket.propagated = false`.
        """
        ticket = self.ticket
        if ticket is None:
            return _context_of(context), TicketPropagation.NO_TICKET
        if _utf8_length(ticket) > MAX_BAGGAGE_TICKET_BYTES or not _has_baggage_room(
            context, ticket
        ):
            set_span_attributes({attributes.TICKET_PROPAGATED: False})
            return _context_of(context), TicketPropagation.TOO_LARGE
        return baggage.set_baggage(
            TICKET_BAGGAGE_KEY, ticket, context
        ), TicketPropagation.PROPAGATED

    def _add_cost(self, cost_usd: float) -> None:
        with self._lock:
            self._state.cost_usd += cost_usd

    def _take_critical_kill(self, state: _ScopeState) -> None:
        """After a critical kill the trace has not seen, hold the bundle held now and mark the
        trace killed.
        """
        delivery = self._replica.delivery
        critical_kill = delivery.last_critical_kill
        if critical_kill != state.seen_critical_kill:
            state.seen_critical_kill = critical_kill
            state.held = delivery.held
            state.is_killed = True

    def expose(self, call: CallDecision, study: StudyDecision) -> None:
        """Record the exposure of `study` of `call`'s config unless the trace already has, or,
        for a request-unit study, unless this call already has. The hashed unit is left out when
        the call does not know the unit's id: a ticket can keep a unit the call was not given.
        """
        held = call.bundle
        if study.arm is None or study.unit is None or held is None:
            return
        call_sequence = call.call_sequence if study.unit is StudyUnit.LLM_REQUEST else None
        with self._lock:
            key = (call.config, study.study_name, call_sequence)
            if key in self._state.exposed:
                return
            self._state.exposed.add(key)
        event: dict[str, AttributeValue] = {
            attributes.FEATURE_FLAG_KEY: f"{call.config}/{study.study_name}",
            attributes.FEATURE_FLAG_VARIANT: study.arm.name,
            attributes.FEATURE_FLAG_PROVIDER: PROVIDER_NAME,
            attributes.UNIT: study.unit.value,
            attributes.BUNDLE_SERIAL: _serial_attribute(held),
            attributes.STUDY_REASON: study.reason.value,
        }
        version_id = _version_id_of(call.served)
        if version_id is not None:
            event[attributes.FEATURE_FLAG_VERSION] = version_id
        unit_id = self._request_context(call.call_sequence).unit_id(study.unit)
        if unit_id is not None:
            event[attributes.FEATURE_FLAG_CONTEXT_ID] = exposure_context_id(
                held.snapshot.workspace_id, study.unit.value, unit_id
            )
        add_span_event(EXPOSURE_EVENT, event)

    def _request_context(self, call_sequence: int) -> RequestContext:
        identity = self._identity
        return RequestContext(
            end_user_id=identity.end_user_id,
            end_user_org_id=identity.end_user_org_id,
            session_id=identity.session_id,
            trace_id=str(identity.trace_id),
            call_sequence=call_sequence,
        )


def _context_of(context: Context | None) -> Context:
    return context if context is not None else otel_context.get_current()


class CallDecision:
    """What one LLM call of a trace is served from the config of the agent making it.
    Thread-safe; the retries it counts are the call's own.
    """

    def __init__(  # noqa: PLR0913 - what `TraceScope.begin_call` decided, field by field
        self,
        scope: TraceScope,
        config: str,
        call_sequence: int,
        held: HeldBundle | None,
        served: ServedConfig | None,
        *,
        is_killed: bool,
        is_ticket_rejected: bool,
    ) -> None:
        """Use `TraceScope.begin_call`."""
        self._scope = scope
        self._config = config
        self._call_sequence = call_sequence
        self._held = held
        self._served = served
        self._is_killed = is_killed
        self._is_ticket_rejected = is_ticket_rejected
        self._retries_lock = threading.Lock()
        self._retries = 0

    @property
    def config(self) -> str:
        """The config the call was evaluated for."""
        return self._config

    @property
    def call_sequence(self) -> int:
        """The call's place in its trace, from 0."""
        return self._call_sequence

    @property
    def bundle(self) -> HeldBundle | None:
        """The bundle the call was evaluated against; `None` in safe mode."""
        return self._held

    @property
    def served(self) -> ServedConfig | None:
        """What the call is served for its config; `None` in safe mode."""
        return self._served

    @property
    def is_killed(self) -> bool:
        """Whether the call's trace was reached by a critical kill."""
        return self._is_killed

    @property
    def is_ticket_rejected(self) -> bool:
        """Whether the session ticket the call was given was ignored: it was signed with another
        key, or belongs to another workspace, environment or session.
        """
        return self._is_ticket_rejected

    @property
    def is_safe_mode(self) -> bool:
        """Whether the call is served code defaults because no bundle was ever held."""
        return self._held is None

    def read(self, parameter: Parameter[T]) -> ParameterValue[T]:
        """The value of `parameter` for this call; in safe mode the default with
        `DefaultReason.NO_DECISION`.

        Reading a parameter that any arm of a study overrides, from a call in an arm of it,
        records the exposure of the call's arm on the current span: once per trace, or once per
        call for a request-unit study. A default served because the bundle does not
        hold the config, its document is refused, or the override does not read into the
        declared type is recorded on the current span as a `tc.parameter.defaulted` event with
        the reason.
        """
        value = parameter.read(self._served)
        self.record_read(parameter.name, value.source)
        return value

    def record_read(self, parameter: str, source: OverrideSource | DefaultSource) -> None:
        """Record what reading `parameter` served, as `read` describes."""
        self.expose_studies_of(parameter)
        if isinstance(source, DefaultSource) and source.reason in (
            DefaultReason.NOT_IN_BUNDLE,
            DefaultReason.INVALID_DOCUMENT,
            DefaultReason.OVERRIDE_MISMATCH,
        ):
            add_span_event(
                DEFAULTED_PARAMETER_EVENT,
                {
                    attributes.CONFIG_NAME: self._config,
                    attributes.PARAMETER_NAME: parameter,
                    attributes.PARAMETER_REASON: source.reason.value,
                },
            )

    def expose_studies_of(self, parameter: str) -> None:
        """Record the exposure of every study the call is in an arm of that `parameter` belongs
        to, whatever its own arm serves: a baseline arm that overrides nothing is exposed as its
        study's other arms are, so the study's arms can be compared.
        """
        if not isinstance(self._served, EvaluatedConfig):
            return
        for study in self._served.studies:
            is_in_arm = study.reason in (AssignmentReason.ASSIGNED, AssignmentReason.FROM_TICKET)
            if is_in_arm and study.is_study_parameter(parameter):
                self._scope.expose(self, study)

    def stamp_span(self) -> None:
        """Stamp the current span, the span of this LLM call, with what the call was served:
        `tc.config.name`, `tc.config.version`, `tc.bundle.serial`, `tc.rollout.stage`,
        `tc.limit.step`, `tc.killed`, `tc.bundle.expired`, `tc.safe_mode`, and
        `tc.ticket.rejected` when the ticket was ignored. Attributes without a value, such as the
        version in safe mode, are left out.
        """
        stamps: dict[str, AttributeValue] = {
            attributes.CONFIG_NAME: self._config,
            attributes.LIMIT_STEP: self._call_sequence + 1,
            attributes.KILLED: self._is_killed,
            attributes.SAFE_MODE: self.is_safe_mode,
        }
        version_id = _version_id_of(self._served)
        if version_id is not None:
            stamps[attributes.CONFIG_VERSION] = version_id
        held = self._held
        if held is not None:
            delivery = self._scope._replica.delivery  # noqa: SLF001
            stamps[attributes.BUNDLE_SERIAL] = _serial_attribute(held)
            stamps[attributes.ROLLOUT_STAGE] = held.snapshot.environment
            stamps[attributes.BUNDLE_EXPIRED] = held.bundle.expires_at <= delivery.options.now()
        if self._is_ticket_rejected:
            stamps[attributes.TICKET_REJECTED] = True
        set_span_attributes(stamps)

    def choose_endpoint(self, model: str, tried: Sequence[str] = ()) -> str | None:
        """The endpoint to send the call for logical model `model` to, from the pool
        `tc.endpoints` gives it, stamped on the current span as `tc.endpoint.id`. `tried` names
        the endpoints this call already failed on: a retry goes elsewhere while the pool has
        elsewhere.

        `None` when `tc.endpoints` has no pool for `model`: the adapter sends the call to the
        client it would use without the SDK.

        Raises:
            PoolError: the pool has no endpoint the call may use.

        """
        replica = self._replica
        pools = self.read(replica.sdk_parameters.endpoints).value
        endpoints = pools.get(model)
        if endpoints is None:
            return None
        regions = self.read(replica.sdk_parameters.region).value
        with replica.endpoint_health_lock:
            chosen = replica.endpoint_health.choose(
                model,
                endpoints,
                regions=regions,
                tried=tried,
                now_ns=time.monotonic_ns(),
                draws=(secrets.randbits(_DRAW_BITS), secrets.randbits(_DRAW_BITS)),
            )
        set_span_attributes({attributes.ENDPOINT_ID: chosen.id})
        return chosen.id

    def report_endpoint(self, endpoint_id: str, outcome: EndpointOutcome) -> None:
        """Report how the call to `endpoint_id` ended. An answer carries the quota the provider's
        rate-limit headers state and counts as a success for the retry budget; a 5xx, a 429 or
        no answer ejects the endpoint for a while.
        """
        replica = self._replica
        now_ns = time.monotonic_ns()
        with replica.endpoint_health_lock:
            replica.endpoint_health.report(endpoint_id, outcome, now_ns)
        if isinstance(outcome, EndpointAnswered):
            with replica.retry_window_lock:
                replica.retry_window.record_success(now_ns)

    def try_retry(self) -> None:
        """Take a retry of this call: one of the retries `tc.guards` allows a call, then one from
        the replica's retry budget, `tc.retry_budget`.

        Raises:
            RetryDeniedError: the guard trips, stamped `tc.guard.tripped`, or the budget is
                spent, stamped `tc.retry.denied = true`; the adapter returns the error at once.

        """
        replica = self._replica
        max_retries = self.read(replica.sdk_parameters.guards).value.max_retries_per_call
        with self._retries_lock:
            is_within_guard = max_retries is None or self._retries < max_retries
            if is_within_guard:
                self._retries += 1
        if not is_within_guard:
            guard = Guard.RETRIES_PER_CALL
            set_span_attributes({attributes.GUARD_TRIPPED: guard.value})
            raise RetryGuardTrippedError(guard)
        budget = self.read(replica.sdk_parameters.retry_budget).value
        with replica.retry_window_lock:
            is_allowed = replica.retry_window.try_retry(budget, time.monotonic_ns())
        if not is_allowed:
            # A retry the budget denied is not one the call took.
            with self._retries_lock:
                self._retries -= 1
            set_span_attributes({attributes.RETRY_DENIED: True})
            raise RetryBudgetSpentError

    def take_capacity(self, model: str, priority: str, estimated_tokens: int) -> CapacityGrant:
        """Take `estimated_tokens` and one request from the token bucket of logical model
        `model` and priority class `priority`, sized by `tc.rate_limits`. A class without limits
        takes nothing.

        Raises:
            RateLimitedError: the bucket has no room: nothing is taken, and the adapter decides
                whether to wait `RateLimitedError.retry_after_seconds` or return the error.

        """
        replica = self._replica
        rate_limits = self.read(replica.sdk_parameters.rate_limits).value
        limit = rate_limits.get(model, {}).get(priority)
        with replica.rate_buckets_lock:
            refusal = replica.rate_buckets.take(
                model, priority, limit, estimated_tokens, time.monotonic_ns()
            )
        if refusal is not None:
            limit_kind, retry_after_ns = refusal
            raise RateLimitedError(model, priority, limit_kind, retry_after_ns)
        return CapacityGrant(model, priority, estimated_tokens)

    def settle_capacity(self, grant: CapacityGrant, used_tokens: int) -> None:
        """Settle `grant` with the tokens the call used, `Usage.total_tokens`: what it did not
        use goes back to the bucket, what it used past its estimate is taken from it.
        """
        replica = self._replica
        with replica.rate_buckets_lock:
            replica.rate_buckets.settle(grant, used_tokens, time.monotonic_ns())

    def record_usage(self, usage: Usage) -> float | None:
        """Record the usage the provider reported for the call: price it from `tc.prices`, stamp
        the current span with `tc.cost.usd`, and count the cost against the trace's and the
        agent's guards. A model without a price costs nothing and is stamped
        `tc.price.unknown = true`.

        Returns the cost, `None` when the price is unknown.
        """
        replica = self._replica
        prices = self.read(replica.sdk_parameters.prices).value
        price = prices.get(usage.provider_model)
        if price is None:
            set_span_attributes({attributes.PRICE_UNKNOWN: True})
            return None
        cost_usd = usage.cost_usd(price)
        set_span_attributes({attributes.COST_USD: cost_usd})
        self._scope._add_cost(cost_usd)  # noqa: SLF001
        with replica.hourly_cost_lock:
            replica.hourly_cost.add(self._config, cost_usd, time.monotonic_ns())
        return cost_usd

    def decide_tool(self, tool: str, *, is_read_only: bool) -> ToolDecision:
        """What the adapter does with a call of tool `tool`, by its mode in `tc.tool_modes`; a
        tool the parameter does not name is live. `is_read_only` is whether the customer marked
        the tool read-only.
        """
        mode = self.read(self._replica.sdk_parameters.tool_modes).value.get(tool)
        return ToolDecision.RUN if mode is None else mode.decide(is_read_only=is_read_only)

    @property
    def _replica(self) -> ReplicaState:
        return self._scope._replica  # noqa: SLF001
