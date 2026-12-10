"""Delivery against a stub delivery service: every poll outcome, the signing keys, and the state
directory that lets a replica start while the service is down.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from typing import TYPE_CHECKING

import pytest
from google.protobuf.duration_pb2 import Duration

from tests.sdk.support import (
    ENVIRONMENT,
    WAIT_SECONDS,
    StubDelivery,
    TestSigner,
    delta,
    full,
    insert_all,
    key_list_body,
    no_bundle,
    not_modified,
    payload,
    sdk_too_old,
)
from triplecloud.agent_config.v1 import delivery_pb2
from triplecloud.evaluator import IMPLEMENTED_FEATURE_LEVEL
from triplecloud.sdk import (
    ExpiredBundleError,
    InvalidSignatureError,
    SdkTooOldError,
    UnknownKeyError,
)
from triplecloud.sdk.delivery import (
    BUNDLE_FILE,
    SDK_NAME,
    SIGNING_KEYS_FILE,
    BundleDelivery,
    BundleOrigin,
    DeliveryForm,
    IncompleteDiskRefusal,
    MalformedRefusal,
    OtherEnvironmentRefusal,
    PollApplied,
    PollNoBundle,
    PollNotModified,
    PollRefused,
    PollRejected,
    PollSdkTooOld,
    PollStale,
    PollUnreachable,
    UnreadableDiskRefusal,
    VerificationRefusal,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from tests.sdk.support import PollScript

DOCUMENT = '{"parameters":{"temperature":0.2}}'
SIGNER = TestSigner("k1", 1)


@pytest.fixture
def service() -> Iterator[StubDelivery]:
    stub = StubDelivery(key_list_body(SIGNER))
    yield stub
    stub.stop()


def scripted(service: StubDelivery, *scripts: PollScript) -> StubDelivery:
    service.script(scripts)
    return service


def test_start_holds_a_full_bundle_and_polls_with_its_etag_after(service: StubDelivery) -> None:
    scripted(service, full(SIGNER.sign(payload(5, DOCUMENT)), "e5"))

    delivery = service.start_delivery()

    held = delivery.held
    assert held is not None
    assert held.serial == 5
    assert held.origin is BundleOrigin.POLL
    assert delivery.status.last_poll == PollApplied(5, DeliveryForm.FULL)
    assert delivery.poll() == PollNotModified()
    requests = service.poll_requests
    assert len(requests) == 2
    assert requests[0].etag == ""
    assert requests[1].etag == "e5"
    assert requests[1].environment == ENVIRONMENT
    assert requests[1].sdk_name == SDK_NAME
    assert requests[1].sdk_feature_level == IMPLEMENTED_FEATURE_LEVEL


def test_a_delta_from_the_held_serial_is_applied(service: StubDelivery) -> None:
    following = SIGNER.sign(payload(6, '{"parameters":{"temperature":0.9}}'))
    scripted(
        service,
        full(SIGNER.sign(payload(5, DOCUMENT)), "e5"),
        delta(insert_all(5, following), "e6"),
    )
    delivery = service.start_delivery()

    assert delivery.poll() == PollApplied(6, DeliveryForm.DELTA)
    held = delivery.held
    assert held is not None
    assert held.bundle.envelope == following


def test_a_delta_from_another_base_is_discarded_and_the_whole_bundle_polled_again(
    service: StubDelivery,
) -> None:
    following = SIGNER.sign(payload(7, DOCUMENT))
    scripted(
        service,
        full(SIGNER.sign(payload(5, DOCUMENT)), "e5"),
        delta(insert_all(4, following), "e7"),
        full(following, "e7"),
    )
    delivery = service.start_delivery()

    assert delivery.poll() == PollApplied(7, DeliveryForm.FULL)
    requests = service.poll_requests
    assert len(requests) == 3
    # The retry after a discarded delta asks for the whole bundle.
    assert requests[2].etag == ""


def test_a_discarded_delta_reports_why_when_the_retry_brings_nothing(
    service: StubDelivery,
) -> None:
    scripted(
        service,
        full(SIGNER.sign(payload(5, DOCUMENT)), "e5"),
        delta(insert_all(4, SIGNER.sign(payload(7, DOCUMENT))), "e7"),
    )
    delivery = service.start_delivery()

    # The retry is answered `NotModified`, the step `poll` returns; the discard came first.
    assert delivery.poll() == PollNotModified()
    held = delivery.held
    assert held is not None
    assert held.serial == 5


def test_not_modified_no_bundle_and_sdk_too_old_keep_the_held_bundle(
    service: StubDelivery,
) -> None:
    scripted(
        service,
        full(SIGNER.sign(payload(5, DOCUMENT)), "e5"),
        not_modified(),
        no_bundle(),
        sdk_too_old(2),
    )
    delivery = service.start_delivery()

    assert delivery.poll() == PollNotModified()
    assert delivery.poll() == PollNoBundle()
    assert delivery.poll() == PollSdkTooOld(2)
    held = delivery.held
    assert held is not None
    assert held.serial == 5


def test_an_older_bundle_is_stale_and_changes_nothing(service: StubDelivery) -> None:
    scripted(
        service,
        full(SIGNER.sign(payload(5, DOCUMENT)), "e5"),
        full(SIGNER.sign(payload(4, DOCUMENT)), "e4"),
    )
    delivery = service.start_delivery()

    assert delivery.poll() == PollStale(held=5, offered=4)
    held = delivery.held
    assert held is not None
    assert held.serial == 5


def test_a_re_signed_bundle_of_the_held_serial_is_taken(service: StubDelivery) -> None:
    re_signed = SIGNER.sign(payload(5, DOCUMENT), datetime(2026, 12, 20, tzinfo=timezone.utc))
    scripted(service, full(SIGNER.sign(payload(5, DOCUMENT)), "e5"), full(re_signed, "e5b"))
    delivery = service.start_delivery()

    assert delivery.poll() == PollApplied(5, DeliveryForm.FULL)
    held = delivery.held
    assert held is not None
    assert held.bundle.envelope == re_signed


def test_bundles_that_fail_acceptance_are_refused(service: StubDelivery) -> None:
    tampered = SIGNER.sign(payload(6, DOCUMENT))
    tampered.signature = bytes([tampered.signature[0] ^ 1]) + tampered.signature[1:]
    scripted(
        service,
        full(SIGNER.sign(payload(5, DOCUMENT, environment="staging")), "e5"),
        full(tampered, "e6"),
        full(SIGNER.sign(payload(7, DOCUMENT, min_level=2)), "e7"),
        full(
            SIGNER.sign(payload(8, DOCUMENT), datetime(2026, 12, 7, 10, tzinfo=timezone.utc)), "e8"
        ),
    )
    delivery = service.start_delivery()

    assert delivery.status.last_poll == PollRefused(OtherEnvironmentRefusal())
    assert _verification_error(delivery.poll()) is InvalidSignatureError
    step = delivery.poll()
    assert _verification_error(step) is SdkTooOldError
    assert isinstance(step, PollRefused)
    assert isinstance(step.refusal, VerificationRefusal)
    assert isinstance(step.refusal.error, SdkTooOldError)
    assert step.refusal.error.required_level == 2
    assert _verification_error(delivery.poll()) is ExpiredBundleError
    assert delivery.held is None
    assert delivery.status.is_safe_mode


def test_an_answer_without_a_bundle_is_malformed(service: StubDelivery) -> None:
    scripted(
        service,
        delivery_pb2.PollResponse(),
        delivery_pb2.PollResponse(full=delivery_pb2.FullBundle(etag="e1")),
    )
    delivery = service.start_delivery()

    assert delivery.status.last_poll == PollRefused(MalformedRefusal())
    assert delivery.poll() == PollRefused(MalformedRefusal())


def test_a_bundle_signed_by_an_unknown_key_fetches_the_keys_again(service: StubDelivery) -> None:
    rotated = TestSigner("k2", 2)
    delivery = service.start_delivery()
    assert service.key_requests == 1

    service.set_keys(key_list_body(SIGNER, rotated))
    scripted(service, full(rotated.sign(payload(5, DOCUMENT)), "e5"))

    assert delivery.poll() == PollApplied(5, DeliveryForm.FULL)
    assert service.key_requests == 2


def test_the_signing_keys_are_fetched_again_with_their_etag(service: StubDelivery) -> None:
    delivery = service.start_delivery()
    scripted(service, full(TestSigner("k9", 9).sign(payload(5, DOCUMENT)), "e5"))

    # The unknown key makes the replica ask again; the stub answers 304 to the held ETag.
    assert _verification_error(delivery.poll()) is UnknownKeyError
    assert service.key_requests == 2


def test_a_rejected_or_failing_poll_is_recorded_and_keeps_the_bundle(
    service: StubDelivery,
) -> None:
    scripted(
        service,
        full(SIGNER.sign(payload(5, DOCUMENT)), "e5"),
        HTTPStatus.UNAUTHORIZED,
        HTTPStatus.BAD_GATEWAY,
    )
    delivery = service.start_delivery()

    assert delivery.poll() == PollRejected(401)
    assert delivery.poll() == PollUnreachable()
    held = delivery.held
    assert held is not None
    assert held.serial == 5


def test_a_cold_start_without_a_service_is_safe_mode() -> None:
    service = StubDelivery(b"")
    options = service.options()
    service.stop()

    delivery = BundleDelivery.start(options)

    assert delivery.status.is_safe_mode
    assert delivery.status.last_poll == PollUnreachable()
    assert delivery.held is None


def test_a_warm_state_directory_serves_while_the_service_is_down(tmp_path: Path) -> None:
    service = StubDelivery(key_list_body(SIGNER))
    scripted(service, full(SIGNER.sign(payload(5, DOCUMENT)), "e5"))
    first = service.start_delivery(state_dir=tmp_path)
    held = first.held
    assert held is not None
    assert held.serial == 5
    assert (tmp_path / BUNDLE_FILE).exists()
    assert (tmp_path / SIGNING_KEYS_FILE).exists()
    assert not (tmp_path / f"{BUNDLE_FILE}.tmp").exists()
    options = service.options(state_dir=tmp_path)
    service.stop()

    restarted = BundleDelivery.start(options)

    held = restarted.held
    assert held is not None
    assert held.serial == 5
    assert held.origin is BundleOrigin.DISK
    assert restarted.status.last_poll == PollUnreachable()
    assert restarted.status.kill_cursor == 5


@pytest.mark.parametrize(
    ("files", "refusal"),
    [
        ({BUNDLE_FILE: b""}, IncompleteDiskRefusal()),
        ({SIGNING_KEYS_FILE: b"{}"}, IncompleteDiskRefusal()),
        ({BUNDLE_FILE: b"\xff", SIGNING_KEYS_FILE: key_list_body(SIGNER)}, UnreadableDiskRefusal()),
        ({BUNDLE_FILE: b"", SIGNING_KEYS_FILE: b"not json"}, UnreadableDiskRefusal()),
    ],
)
def test_a_state_directory_that_cannot_start_a_replica_is_refused(
    service: StubDelivery, tmp_path: Path, files: dict[str, bytes], refusal: object
) -> None:
    for name, contents in files.items():
        (tmp_path / name).write_bytes(contents)

    delivery = service.start_delivery(state_dir=tmp_path)

    assert delivery.status.disk_refusal == refusal
    assert delivery.status.is_safe_mode


def test_a_stored_bundle_whose_key_was_never_stored_is_refused(
    service: StubDelivery, tmp_path: Path
) -> None:
    (tmp_path / BUNDLE_FILE).write_bytes(
        TestSigner("k9", 9).sign(payload(5, DOCUMENT)).SerializeToString()
    )
    (tmp_path / SIGNING_KEYS_FILE).write_bytes(key_list_body(SIGNER))

    delivery = service.start_delivery(state_dir=tmp_path)

    refusal = delivery.status.disk_refusal
    assert isinstance(refusal, VerificationRefusal)
    assert isinstance(refusal.error, UnknownKeyError)
    # A stored bundle is judged with the stored keys only: no key request was made for it.
    assert service.key_requests == 1


def test_a_held_bundle_past_its_expiry_is_still_served_and_reported_expired(
    service: StubDelivery,
) -> None:
    expires_at = datetime(2026, 12, 8, 10, tzinfo=timezone.utc)
    scripted(service, full(SIGNER.sign(payload(5, DOCUMENT), expires_at), "e5"))

    delivery = service.start_delivery()

    status = delivery.status
    assert status.expires_at == expires_at
    assert not status.is_expired_at(expires_at - timedelta(microseconds=1))
    assert status.is_expired_at(expires_at)
    held = delivery.held
    assert held is not None
    assert held.serial == 5


def test_the_poll_loop_polls_again_after_the_interval_the_answer_names(
    service: StubDelivery,
) -> None:
    answer = not_modified()
    answer.poll_interval.CopyFrom(Duration(nanos=20_000_000))
    scripted(service, answer)
    delivery = service.start_delivery()
    assert delivery.status.poll_interval_seconds == pytest.approx(0.02)

    task = delivery.spawn_poll_loop()
    try:
        assert delivery.wait_for_status(lambda _: len(service.poll_requests) >= 3, WAIT_SECONDS)
    finally:
        task.stop(WAIT_SECONDS)

    assert not task.is_running


def _verification_error(step: object) -> type[Exception] | None:
    if isinstance(step, PollRefused) and isinstance(step.refusal, VerificationRefusal):
        return type(step.refusal.error)
    return None
