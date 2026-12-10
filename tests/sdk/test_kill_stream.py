"""The kill stream against a stub delivery service: which kills are applied, ignored or refused,
the frames that make the replica poll, and the connection's cursor, idle timeout and retries.
"""

from __future__ import annotations

import queue
import time
from typing import TYPE_CHECKING

import pytest

from tests.sdk.support import (
    NOW,
    WAIT_SECONDS,
    StubDelivery,
    TestSigner,
    full,
    key_list_body,
    kill_event,
    payload,
)
from triplecloud.agent_config.v1 import delivery_pb2
from triplecloud.sdk import UnknownKeyError
from triplecloud.sdk.delivery import (
    BundleDelivery,
    BundleOlderThanKillRefusal,
    BundleOrigin,
    DeliveryStatus,
    KillApplied,
    KillIgnored,
    KillRefused,
    KillResync,
    KillSeverity,
    KillStep,
    KillUnreadable,
    VerificationRefusal,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

DOCUMENT = '{"parameters":{"temperature":0.2}}'
IDLE_TIMEOUT_SECONDS = 0.4
RECONNECT_DELAY_SECONDS = 0.02
SIGNER = TestSigner("k1", 1)
CRITICAL = delivery_pb2.KILL_SEVERITY_CRITICAL
BEST_EFFORT = delivery_pb2.KILL_SEVERITY_BEST_EFFORT
UNSPECIFIED = delivery_pb2.KILL_SEVERITY_UNSPECIFIED


@pytest.fixture
def service() -> Iterator[StubDelivery]:
    stub = StubDelivery(key_list_body(SIGNER))
    yield stub
    stub.stop()


def start(service: StubDelivery, serial: int = 5, **changes: object) -> BundleDelivery:
    """A replica of `service`, whose first poll brings bundle `serial`."""
    service.script([full(SIGNER.sign(payload(serial, DOCUMENT)), f"e{serial}")])
    return service.start_delivery(
        kill_stream_idle_timeout_seconds=IDLE_TIMEOUT_SECONDS,
        kill_stream_reconnect_delay_seconds=RECONNECT_DELAY_SECONDS,
        **changes,
    )


def wait_for(delivery: BundleDelivery, predicate: Callable[[DeliveryStatus], bool]) -> None:
    assert delivery.wait_for_status(predicate, WAIT_SECONDS) is not None


def last_kill_is(delivery: BundleDelivery, step: KillStep) -> None:
    wait_for(delivery, lambda status: status.last_kill == step)


def polls_reach(service: StubDelivery, count: int) -> None:
    deadline = time.monotonic() + WAIT_SECONDS
    while len(service.poll_requests) < count:
        assert time.monotonic() < deadline, f"the service received {count} polls"
        time.sleep(0.01)


def test_a_kill_above_the_cursor_swaps_the_bundle_and_is_recorded(
    service: StubDelivery, tmp_path: Path
) -> None:
    delivery = start(service, state_dir=tmp_path)
    assert delivery.last_critical_kill is None
    stream = delivery.spawn_kill_stream()
    try:
        connection = service.next_kill_connection()
        assert connection.last_event_id == "5"

        connection.send(kill_event(6, CRITICAL, SIGNER.sign(payload(6, "{}"))))

        last_kill_is(delivery, KillApplied(6, has_swapped=True))
        held = delivery.held
        assert held is not None
        assert held.serial == 6
        assert held.origin is BundleOrigin.KILL
        assert delivery.last_critical_kill == 6
        status = delivery.status
        assert status.kill_cursor == 6
        assert status.is_kill_stream_open
        kills = delivery.applied_kills
        assert len(kills) == 1
        assert kills[0].serial == 6
        assert kills[0].severity is KillSeverity.CRITICAL
        assert kills[0].target.pointer == "/parameters/temperature"
        assert kills[0].has_swapped
        assert kills[0].applied_at == NOW
        # The swap cleared the ETag, so the next poll asks for the whole bundle.
        delivery.poll()
        assert service.poll_requests[-1].etag == ""
    finally:
        stream.stop(WAIT_SECONDS)
    assert not stream.is_running

    # The swap reached the state directory: a restart with the service down holds the kill's
    # bundle.
    options = service.options(state_dir=tmp_path)
    service.stop()
    restarted = BundleDelivery.start(options)
    held = restarted.held
    assert held is not None
    assert held.serial == 6


def test_kills_sharing_a_bundle_are_each_applied_even_after_a_poll_brings_it(
    service: StubDelivery,
) -> None:
    delivery = start(service)
    latest = SIGNER.sign(payload(7, "{}"))
    stream = delivery.spawn_kill_stream()
    try:
        connection = service.next_kill_connection()
        connection.send(kill_event(6, BEST_EFFORT, latest))
        last_kill_is(delivery, KillApplied(6, has_swapped=True))
        held = delivery.held
        assert held is not None
        assert held.serial == 7
        assert delivery.last_critical_kill is None

        # The poll brings the held serial back: a re-sign, which leaves the cursor at the kill.
        service.script([full(latest, "e7")])
        delivery.poll()
        assert delivery.status.kill_cursor == 6

        connection.send(kill_event(7, UNSPECIFIED, latest))
        last_kill_is(delivery, KillApplied(7, has_swapped=False))
    finally:
        stream.stop(WAIT_SECONDS)

    assert [(kill.serial, kill.severity) for kill in delivery.applied_kills] == [
        (6, KillSeverity.BEST_EFFORT),
        (7, KillSeverity.CRITICAL),
    ]
    assert delivery.last_critical_kill == 7
    held = delivery.held
    assert held is not None
    assert held.origin is BundleOrigin.POLL


def test_a_kill_at_or_below_the_cursor_is_ignored_without_a_poll(service: StubDelivery) -> None:
    delivery = start(service)
    stream = delivery.spawn_kill_stream()
    try:
        connection = service.next_kill_connection()
        connection.send(kill_event(5, CRITICAL, SIGNER.sign(payload(9, "{}"))))
        last_kill_is(delivery, KillIgnored(serial=5, cursor=5))
    finally:
        stream.stop(WAIT_SECONDS)

    held = delivery.held
    assert held is not None
    assert held.serial == 5
    assert delivery.applied_kills == []
    assert len(service.poll_requests) == 1


def test_a_refused_kill_records_nothing_and_polls(service: StubDelivery) -> None:
    stranger = TestSigner("k9", 9)
    delivery = start(service)
    stream = delivery.spawn_kill_stream()
    try:
        connection = service.next_kill_connection()
        connection.send(kill_event(7, CRITICAL, SIGNER.sign(payload(6, "{}"))))
        last_kill_is(delivery, KillRefused(7, BundleOlderThanKillRefusal()))
        polls_reach(service, 2)

        connection.send(kill_event(8, CRITICAL, stranger.sign(payload(8, "{}"))))
        wait_for(
            delivery,
            lambda status: (
                isinstance(status.last_kill, KillRefused)
                and status.last_kill.serial == 8
                and isinstance(status.last_kill.refusal, VerificationRefusal)
                and isinstance(status.last_kill.refusal.error, UnknownKeyError)
            ),
        )
        polls_reach(service, 3)
    finally:
        stream.stop(WAIT_SECONDS)

    held = delivery.held
    assert held is not None
    assert held.serial == 5
    assert delivery.applied_kills == []
    assert delivery.status.kill_cursor == 5


def test_resync_and_unreadable_frames_poll_and_heartbeats_do_not(service: StubDelivery) -> None:
    delivery = start(service)
    stream = delivery.spawn_kill_stream()
    try:
        connection = service.next_kill_connection()
        connection.send(": heartbeat\n\n")
        connection.send("event: resync\ndata:\n\n")
        last_kill_is(delivery, KillResync())
        polls_reach(service, 2)

        unreadable_frames = [
            "event: something-new\ndata: 1\n\n",
            "id: 6\nevent: kill\ndata: not base64!\n\n",
            # Base64 that is not canonical: the padding bits are not zero.
            "id: 6\nevent: kill\ndata: AB==\n\n",
            "id: x6\n" + kill_event(6, CRITICAL, SIGNER.sign(payload(6, "{}"))).split("\n", 1)[1],
            "id: 0\n" + kill_event(6, CRITICAL, SIGNER.sign(payload(6, "{}"))).split("\n", 1)[1],
            "event: kill\ndata: \n\n",
        ]
        for index, frame in enumerate(unreadable_frames):
            connection.send(frame)
            last_kill_is(delivery, KillUnreadable())
            polls_reach(service, 3 + 2 * index)
            # A resync after each, so the next unreadable frame is a new last step.
            connection.send("event: resync\n\n")
            last_kill_is(delivery, KillResync())
            polls_reach(service, 4 + 2 * index)
    finally:
        stream.stop(WAIT_SECONDS)

    assert delivery.applied_kills == []


def test_a_silent_or_closed_connection_is_replaced_from_the_cursor_as_it_is_then(
    service: StubDelivery,
) -> None:
    delivery = start(service)
    stream = delivery.spawn_kill_stream()
    try:
        first = service.next_kill_connection()
        assert first.last_event_id == "5"
        first.send(kill_event(6, BEST_EFFORT, SIGNER.sign(payload(6, "{}"))))
        last_kill_is(delivery, KillApplied(6, has_swapped=True))

        # The first connection stays open but sends nothing: the replica drops it.
        second = service.next_kill_connection()
        assert second.last_event_id == "6"
        first.close()

        # Heartbeats keep a connection: nothing new opens while they come.
        for _ in range(4):
            time.sleep(IDLE_TIMEOUT_SECONDS / 2)
            second.send(": heartbeat\n\n")
        with pytest.raises(queue.Empty):
            service.next_kill_connection_within(0.05)

        second.close()
        third = service.next_kill_connection()
        assert third.last_event_id == "6"
    finally:
        stream.stop(WAIT_SECONDS)


def test_a_refused_connection_is_retried_until_the_stream_opens(service: StubDelivery) -> None:
    delivery = start(service)
    service.refuse_kills(refuses=True)
    stream = delivery.spawn_kill_stream()
    try:
        time.sleep(RECONNECT_DELAY_SECONDS * 4)
        assert not delivery.status.is_kill_stream_open

        service.refuse_kills(refuses=False)
        service.next_kill_connection()
        wait_for(delivery, lambda status: status.is_kill_stream_open)
    finally:
        stream.stop(WAIT_SECONDS)


def test_stopping_the_stream_ends_an_open_connection_at_once(service: StubDelivery) -> None:
    delivery = start(service)
    stream = delivery.spawn_kill_stream()
    service.next_kill_connection()
    wait_for(delivery, lambda status: status.is_kill_stream_open)

    started_at = time.monotonic()
    stream.stop(WAIT_SECONDS)

    assert not stream.is_running
    # Well under the idle timeout: the stop closed the connection instead of waiting it out.
    assert time.monotonic() - started_at < IDLE_TIMEOUT_SECONDS
