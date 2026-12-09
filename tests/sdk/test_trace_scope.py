"""Trace scopes against a stub delivery service: one snapshot per trace, the critical kill that
breaks it, the call sequence, safe mode, and sessions that keep their arms across turns, replicas
and sub-agents through the session ticket.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from opentelemetry import baggage
from opentelemetry.context import Context

from tests.sdk.support import (
    ENVIRONMENT,
    SDK_KEY,
    WAIT_SECONDS,
    WORKSPACE_ID,
    StubDelivery,
    TestSigner,
    full,
    key_list_body,
    kill_event,
    payload,
    read_now,
)
from triplecloud.agent_config.v1 import delivery_pb2
from triplecloud.sdk import (
    DefaultReason,
    DefaultSource,
    OverrideSource,
    Parameter,
    Runtime,
    RuntimeOptions,
    TicketPropagation,
    TraceId,
    TraceIdentity,
    TraceScope,
)
from triplecloud.sdk.delivery import BundleDelivery, DeliveryOptions, KillApplied
from triplecloud.sdk.trace import MAX_BAGGAGE_TICKET_BYTES, TICKET_BAGGAGE_KEY

if TYPE_CHECKING:
    from collections.abc import Iterator

CONFIG = "support-agent"
TICKET_KEY = bytes([7]) * 32
OTHER_TICKET_KEY = bytes([8]) * 32
SIGNER = TestSigner("k1", 1)
TEMPERATURE = Parameter("temperature", float, 0.0, is_call_scoped=True)
TONE = Parameter("tone", str, "default")


def document_with_temperature(temperature: str) -> str:
    return f'{{"parameters": {{"temperature": {temperature}}}, "studies": []}}'


def document_with_tone_arm(short_end: int) -> str:
    """A session study on `tone`: arm `short` owns slots `[0, short_end)`. With the stub's
    workspace and salt `tone-v1`, `session-1` lands in slot 5677 and `session-4` in slot 1936.
    """
    return (
        '{"parameters": {"tone": "long"}, "studies": [{'
        '"name": "tone", "unit": "session", "layer": "writer", "salt": "tone-v1",'
        '"fallback": {"exclude": true},'
        f'"arms": [{{"name": "short", "slots": [0, {short_end}], '
        '"parameters": {"tone": "short"}}]}]}'
    )


def trace(seed: int) -> TraceId:
    return TraceId.from_bytes(bytes([seed]) * 16)


class Replica:
    """A stub service whose first poll brings a bundle, and a runtime started against it."""

    def __init__(self, serial: int, document: str, ticket_key: bytes) -> None:
        self.service = StubDelivery(key_list_body(SIGNER))
        self.service.script([full(SIGNER.sign(payload(serial, document)), f"e{serial}")])
        delivery = self.service.start_delivery(kill_stream_reconnect_delay_seconds=0.02)
        self.runtime = Runtime(delivery, RuntimeOptions(ticket_key=ticket_key))

    def poll_in(self, serial: int, document: str) -> None:
        """Make the runtime's next poll bring bundle `serial` of `document`."""
        self.service.script([full(SIGNER.sign(payload(serial, document)), f"e{serial}")])
        self.runtime.delivery.poll()
        held = self.runtime.delivery.held
        assert held is not None
        assert held.serial == serial


@pytest.fixture
def replicas() -> Iterator[list[Replica]]:
    started: list[Replica] = []
    yield started
    for replica in started:
        replica.service.stop()


def start_replica(
    replicas: list[Replica], serial: int, document: str, ticket_key: bytes = TICKET_KEY
) -> Replica:
    replica = Replica(serial, document, ticket_key)
    replicas.append(replica)
    return replica


def temperature_of(scope: TraceScope) -> float:
    """The temperature the scope's next call is served, which must come from the bundle."""
    read = scope.begin_call(CONFIG).read(TEMPERATURE)
    assert read.source == OverrideSource()
    return read.value


def test_a_new_bundle_reaches_new_traces_only(replicas: list[Replica]) -> None:
    replica = start_replica(replicas, 5, document_with_temperature("0.5"))
    in_flight = replica.runtime.join_trace(TraceIdentity(trace(1)))
    assert temperature_of(in_flight) == 0.5

    replica.poll_in(6, document_with_temperature("0.9"))

    assert temperature_of(in_flight) == 0.5
    assert in_flight.serial == 5
    assert not in_flight.is_killed
    fresh = replica.runtime.join_trace(TraceIdentity(trace(2)))
    assert temperature_of(fresh) == 0.9
    assert fresh.serial == 6


def test_a_best_effort_kill_reaches_new_traces_and_a_critical_one_every_trace_in_flight(
    replicas: list[Replica],
) -> None:
    replica = start_replica(replicas, 5, document_with_temperature("0.5"))
    delivery = replica.runtime.delivery
    stream = delivery.spawn_kill_stream()
    try:
        connection = replica.service.next_kill_connection()
        in_flight = replica.runtime.join_trace(TraceIdentity(trace(1)))
        assert temperature_of(in_flight) == 0.5

        connection.send(
            kill_event(
                6,
                delivery_pb2.KILL_SEVERITY_BEST_EFFORT,
                SIGNER.sign(payload(6, document_with_temperature("0.6"))),
            )
        )
        assert delivery.wait_for_status(
            lambda status: status.last_kill == KillApplied(6, has_swapped=True), WAIT_SECONDS
        )
        assert temperature_of(in_flight) == 0.5
        assert not in_flight.is_killed
        after_best_effort = replica.runtime.join_trace(TraceIdentity(trace(2)))
        assert temperature_of(after_best_effort) == 0.6

        connection.send(
            kill_event(
                7,
                delivery_pb2.KILL_SEVERITY_CRITICAL,
                SIGNER.sign(payload(7, document_with_temperature("0.0"))),
            )
        )
        assert delivery.wait_for_status(
            lambda status: status.last_kill == KillApplied(7, has_swapped=True), WAIT_SECONDS
        )
    finally:
        stream.stop(WAIT_SECONDS)

    # Both traces in flight take the kill's bundle at their next call, and stay killed.
    for scope in (in_flight, after_best_effort):
        call = scope.begin_call(CONFIG)
        assert call.read(TEMPERATURE).value == 0.0
        assert call.is_killed
        assert call.bundle is not None
        assert call.bundle.serial == 7
        assert scope.begin_call(CONFIG).is_killed
    # A trace opened after the kill has seen it: it is not killed.
    after_critical = replica.runtime.join_trace(TraceIdentity(trace(3)))
    assert not after_critical.begin_call(CONFIG).is_killed


def test_calls_of_a_trace_are_numbered_from_zero_across_everyone_who_joins_it(
    replicas: list[Replica],
) -> None:
    runtime = start_replica(replicas, 5, document_with_temperature("0.5")).runtime
    agent = runtime.join_trace(TraceIdentity(trace(1)))
    tool = runtime.join_trace(TraceIdentity(trace(1), session_id="ignored"))
    other = runtime.join_trace(TraceIdentity(trace(2)))
    assert agent is tool
    assert runtime.open_trace_count == 2

    sequences = [scope.begin_call(CONFIG).call_sequence for scope in (agent, tool, agent, other)]

    assert sequences == [0, 1, 2, 0]
    del agent, tool
    # The last holder dropped the scope: the trace ends, and a join opens it afresh.
    assert runtime.open_trace_count == 1
    reopened = runtime.join_trace(TraceIdentity(trace(1)))
    assert reopened.begin_call(CONFIG).call_sequence == 0


def test_a_runtime_that_never_held_a_bundle_serves_code_defaults() -> None:
    delivery = BundleDelivery.start(
        DeliveryOptions("http://127.0.0.1:9", SDK_KEY, WORKSPACE_ID, ENVIRONMENT, clock=read_now)
    )
    runtime = Runtime(delivery)
    scope = runtime.join_trace(TraceIdentity(trace(1), session_id="session-1"))

    call = scope.begin_call(CONFIG)

    assert call.is_safe_mode
    assert call.call_sequence == 0
    read = call.read(TEMPERATURE)
    assert read.value == 0.0
    assert read.source == DefaultSource(DefaultReason.NO_DECISION)
    assert scope.ticket is None
    assert scope.serial is None


def turn(
    runtime: Runtime, trace_seed: int, session_id: str, ticket: str | None
) -> tuple[str, str | None]:
    """One turn of `session_id`: a new trace starting from `ticket`; the tone it is served and
    the ticket it leaves.
    """
    scope = runtime.join_trace(
        TraceIdentity(trace(trace_seed), session_id=session_id, ticket=ticket)
    )
    tone = scope.begin_call(CONFIG).read(TONE).value
    return tone, scope.ticket


def test_two_replicas_with_one_ticket_key_keep_a_session_on_its_arm_through_a_ramp(
    replicas: list[Replica],
) -> None:
    first = start_replica(replicas, 5, document_with_tone_arm(5000))
    second = start_replica(replicas, 5, document_with_tone_arm(5000))

    # At 50%, session-1 (slot 5677) is in no arm and session-4 (slot 1936) is in `short`.
    tone_1, ticket_1 = turn(first.runtime, 1, "session-1", None)
    tone_4, ticket_4 = turn(first.runtime, 2, "session-4", None)
    assert (tone_1, tone_4) == ("long", "short")
    assert ticket_1 is not None
    assert ticket_4 is not None

    # The ramp to 100% reaches both replicas.
    first.poll_in(6, document_with_tone_arm(10_000))
    second.poll_in(6, document_with_tone_arm(10_000))

    # Turns alternate between the replicas, each starting from the ticket the last one left.
    tone, ticket_1 = turn(second.runtime, 3, "session-1", ticket_1)
    assert tone == "long"
    tone, ticket_1 = turn(first.runtime, 4, "session-1", ticket_1)
    assert tone == "long"
    tone, _ = turn(second.runtime, 5, "session-4", ticket_4)
    assert tone == "short"
    # Without the ticket, the ramped bundle puts session-1 in `short`: the ticket did the work.
    tone, _ = turn(second.runtime, 6, "session-1", None)
    assert tone == "short"

    # A sub-agent on another replica, in a trace of its own, reads the ticket from Baggage.
    parent = first.runtime.join_trace(
        TraceIdentity(trace(7), session_id="session-1", ticket=ticket_1)
    )
    outgoing, propagation = parent.context_with_ticket(Context())
    assert propagation is TicketPropagation.PROPAGATED
    sub_agent = second.runtime.join_trace(
        TraceIdentity(trace(8), session_id="session-1").with_ticket_from_baggage(outgoing)
    )
    call = sub_agent.begin_call(CONFIG)
    assert call.read(TONE).value == "long"
    assert not call.is_ticket_rejected


def test_a_ticket_signed_with_another_key_is_rejected_and_the_session_evaluated_afresh(
    replicas: list[Replica],
) -> None:
    first = start_replica(replicas, 5, document_with_tone_arm(5000))
    other = start_replica(replicas, 5, document_with_tone_arm(10_000), OTHER_TICKET_KEY)
    _, ticket = turn(first.runtime, 1, "session-1", None)
    assert ticket is not None

    scope = other.runtime.join_trace(TraceIdentity(trace(2), session_id="session-1", ticket=ticket))
    call = scope.begin_call(CONFIG)

    assert call.is_ticket_rejected
    assert call.read(TONE).value == "short"
    assert scope.ticket != ticket


def test_a_ticket_travels_in_baggage_beside_the_callers_entries_unless_it_does_not_fit(
    replicas: list[Replica],
) -> None:
    runtime = start_replica(replicas, 5, document_with_tone_arm(5000)).runtime
    incoming = baggage.set_baggage("tenant", "acme", Context())
    without_ticket = runtime.join_trace(TraceIdentity(trace(1)))

    context, propagation = without_ticket.context_with_ticket(incoming)

    assert propagation is TicketPropagation.NO_TICKET
    assert baggage.get_baggage(TICKET_BAGGAGE_KEY, context) is None

    _, ticket = turn(runtime, 2, "session-1", None)
    assert ticket is not None
    with_ticket = runtime.join_trace(TraceIdentity(trace(3), ticket=ticket))
    context, propagation = with_ticket.context_with_ticket(incoming)
    assert propagation is TicketPropagation.PROPAGATED
    assert baggage.get_baggage(TICKET_BAGGAGE_KEY, context) == ticket
    assert baggage.get_baggage("tenant", context) == "acme"

    # An explicit ticket wins over the one in Baggage.
    identity = TraceIdentity(trace(4), ticket="explicit").with_ticket_from_baggage(context)
    assert identity.ticket == "explicit"

    # The bound: a ticket one byte past it, and one at it.
    for length, expected in (
        (MAX_BAGGAGE_TICKET_BYTES + 1, TicketPropagation.TOO_LARGE),
        (MAX_BAGGAGE_TICKET_BYTES, TicketPropagation.PROPAGATED),
    ):
        scope = runtime.join_trace(TraceIdentity(trace(5), ticket="t" * length))
        assert scope.context_with_ticket(incoming)[1] is expected, length
        del scope

    # Baggage already near W3C's total limit has no room for the ticket.
    crowded = Context()
    for index in range(8):
        crowded = baggage.set_baggage(f"entry{index}", "x" * 1000, crowded)
    context, propagation = with_ticket.context_with_ticket(crowded)
    assert propagation is TicketPropagation.TOO_LARGE
    assert baggage.get_baggage(TICKET_BAGGAGE_KEY, context) is None
    assert len(baggage.get_all(context)) == 8

    # Baggage at W3C's entry limit has no room for one more, but a ticket replaces its own.
    full_of_entries = Context()
    for index in range(64):
        full_of_entries = baggage.set_baggage(f"entry{index}", "x", full_of_entries)
    assert with_ticket.context_with_ticket(full_of_entries)[1] is TicketPropagation.TOO_LARGE
    one_short = baggage.remove_baggage("entry0", full_of_entries)
    context, propagation = with_ticket.context_with_ticket(one_short)
    assert propagation is TicketPropagation.PROPAGATED
    context, propagation = with_ticket.context_with_ticket(context)
    assert propagation is TicketPropagation.PROPAGATED
    assert len(baggage.get_all(context)) == 64
