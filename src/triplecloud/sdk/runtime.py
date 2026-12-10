"""The runtime of one replica: the delivery of its environment's bundles, the session ticket key,
and the trace scopes open in the process.
"""

from __future__ import annotations

import secrets
import threading
import time
import weakref
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from triplecloud.evaluator import TICKET_KEY_MIN_LENGTH_BYTES, TicketKey
from triplecloud.sdk.guards import HourlyCost
from triplecloud.sdk.limits import RateBuckets
from triplecloud.sdk.parameters import SdkParameters
from triplecloud.sdk.pool import EndpointHealth, RetryWindow
from triplecloud.sdk.telemetry import EvaluationResult, emit_evaluation
from triplecloud.sdk.trace import TraceId, TraceIdentity, TraceScope

if TYPE_CHECKING:
    from opentelemetry.logs import Logger

    from triplecloud.sdk.delivery import BundleDelivery


@dataclass(frozen=True)
class RuntimeOptions:
    """How a runtime runs, past the delivery it is given."""

    ticket_key: bytes | None = field(default=None, repr=False)
    """Sign and verify session tickets with this key; `None` draws one at random when the runtime
    starts. Every replica that serves one session MUST share it: a replica with another key
    rejects the session's ticket and evaluates the session afresh. The control plane never sees
    the key."""
    evaluation_logger: Logger | None = None
    """Emit evaluation results through this logger of the customer's OpenTelemetry logger
    provider. Without one, `Runtime.record_evaluation` records nothing."""

    def __post_init__(self) -> None:
        """Raises `TicketKeyError` for a key shorter than `TICKET_KEY_MIN_LENGTH_BYTES`."""
        if self.ticket_key is not None:
            TicketKey(self.ticket_key)


class ReplicaState:
    """What every trace scope of a runtime shares: the delivery, the ticket key, the SDK's own
    parameters, and the replica's health, retry, rate and cost bookkeeping, each under its lock.
    """

    def __init__(self, delivery: BundleDelivery, options: RuntimeOptions) -> None:
        """The state of a runtime starting now."""
        started_at_ns = time.monotonic_ns()
        key = options.ticket_key
        self.delivery = delivery
        self.ticket_key = TicketKey(
            key if key is not None else secrets.token_bytes(TICKET_KEY_MIN_LENGTH_BYTES)
        )
        self.evaluation_logger = options.evaluation_logger
        self.sdk_parameters = SdkParameters()
        self.endpoint_health_lock = threading.Lock()
        self.endpoint_health = EndpointHealth()
        self.retry_window_lock = threading.Lock()
        self.retry_window = RetryWindow(started_at_ns)
        self.rate_buckets_lock = threading.Lock()
        self.rate_buckets = RateBuckets()
        self.hourly_cost_lock = threading.Lock()
        self.hourly_cost = HourlyCost(started_at_ns)


class Runtime:
    """The SDK runtime of one replica. Thread-safe; every trace scope shares the held bundle."""

    def __init__(self, delivery: BundleDelivery, options: RuntimeOptions | None = None) -> None:
        """A runtime serving the bundles `delivery` holds."""
        self._replica = ReplicaState(delivery, options if options is not None else RuntimeOptions())
        self._scopes_lock = threading.Lock()
        # Weak, so a scope ends when the last caller drops it.
        self._scope_by_trace: weakref.WeakValueDictionary[TraceId, TraceScope] = (
            weakref.WeakValueDictionary()
        )

    @property
    def delivery(self) -> BundleDelivery:
        """The delivery the runtime serves from."""
        return self._replica.delivery

    def record_evaluation(self, evaluation: EvaluationResult) -> None:
        """Emit `evaluation` as a `gen_ai.evaluation.result` log record tied to the current span.
        A no-op without `RuntimeOptions.evaluation_logger`. The SDK only emits; M6 reads.
        """
        logger = self._replica.evaluation_logger
        if logger is not None:
            emit_evaluation(logger, evaluation)

    def join_trace(self, identity: TraceIdentity) -> TraceScope:
        """The scope of the trace `identity` names: the one open in this process, or a new one
        that pins the bundle held now. A scope ends when its last holder drops it.

        Only the scope's opener sets its session, end user, org and ticket: a caller that joins
        an open scope continues the session the scope already has, whatever its `identity` says.
        """
        with self._scopes_lock:
            scope = self._scope_by_trace.get(identity.trace_id)
            if scope is None:
                scope = TraceScope(self._replica, identity)
                self._scope_by_trace[identity.trace_id] = scope
            return scope

    @property
    def open_trace_count(self) -> int:
        """How many trace scopes are open in the process."""
        with self._scopes_lock:
            return len(self._scope_by_trace)
