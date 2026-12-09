"""The verifier beyond the control plane's vectors: the key list, the signing input, and the
boundaries of each check.
"""

from __future__ import annotations

import base64
import json
import struct
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from google.protobuf.timestamp_pb2 import Timestamp

from triplecloud.agent_config.v1 import bundle_pb2
from triplecloud.sdk import (
    BUNDLE_SIGNING_CONTEXT,
    BundleVerificationError,
    ExpiredBundleError,
    InvalidSignatureError,
    InvalidSigningKeyError,
    KeyNoLongerValidError,
    MalformedEnvelopeError,
    MalformedSigningKeyListError,
    SdkTooOldError,
    SigningKeyList,
    SigningKeyListError,
    UnknownSigningAlgorithmError,
    signing_input,
    verify_bundle,
)

SIGNING_KEY = Ed25519PrivateKey.from_private_bytes(bytes(range(32)))
PUBLIC_KEY = base64.b64encode(
    SIGNING_KEY.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
).decode()
WORKSPACE_ID = "ws"
SIGNED_AT = datetime(2026, 12, 1, tzinfo=timezone.utc)
EXPIRES_AT = datetime(2026, 12, 8, tzinfo=timezone.utc)
VALID_UNTIL = datetime(2026, 12, 19, tzinfo=timezone.utc)


def key_item(**changes: Any) -> dict[str, Any]:
    return {
        "key_id": "k1",
        "algorithm": "ed25519",
        "public_key": PUBLIC_KEY,
        "valid_until": None,
        **changes,
    }


def key_list(*items: dict[str, Any]) -> SigningKeyList:
    return SigningKeyList.from_json(json.dumps({"items": list(items)}).encode())


def timestamp(at: datetime, nanos: int = 0) -> Timestamp:
    return Timestamp(seconds=int(at.timestamp()), nanos=nanos)


def make_envelope(
    payload: bytes | None = None, expires_at: Timestamp | None = None
) -> bundle_pb2.SignedBundle:
    if payload is None:
        payload = bundle_pb2.BundlePayload(
            serial=9, workspace_id=WORKSPACE_ID, min_sdk_feature_level=1
        ).SerializeToString()
    envelope = bundle_pb2.SignedBundle(payload=payload, key_id="k1")
    envelope.signed_at.CopyFrom(timestamp(SIGNED_AT))
    envelope.expires_at.CopyFrom(expires_at or timestamp(EXPIRES_AT))
    envelope.signature = SIGNING_KEY.sign(
        signing_input(envelope.payload, "k1", envelope.signed_at, envelope.expires_at)
    )
    return envelope


def test_a_key_list_reads_ids_and_validity() -> None:
    keys = key_list(
        key_item(), key_item(key_id="k2", valid_until="2026-12-19T01:00:00.5+01:00", extra=1)
    )

    assert [key.id for key in keys.keys] == ["k1", "k2"]
    assert keys.keys[1].valid_until_unix_nanos == int(VALID_UNTIL.timestamp()) * 10**9 + 5 * 10**8
    assert keys.find("k2") is keys.keys[1]
    assert keys.find("k3") is None


@pytest.mark.parametrize(
    ("body", "error_type"),
    [
        (b"not json", MalformedSigningKeyListError),
        (b"{}", MalformedSigningKeyListError),
        (b'{"items": {}}', MalformedSigningKeyListError),
        (json.dumps({"items": [1]}).encode(), MalformedSigningKeyListError),
        (json.dumps({"items": [{"key_id": "k1"}]}).encode(), MalformedSigningKeyListError),
        (
            json.dumps({"items": [{k: v for k, v in key_item().items() if k != "valid_until"}]}),
            MalformedSigningKeyListError,
        ),
        (json.dumps({"items": [key_item(valid_until="soon")]}), MalformedSigningKeyListError),
        (json.dumps({"items": [key_item(key_id=1)]}), MalformedSigningKeyListError),
        # The whole body is read first, so a malformed later key wins over an earlier bad one.
        (
            json.dumps(
                {"items": [key_item(algorithm="rsa"), key_item(valid_until="2026-13-01T00:00:00Z")]}
            ),
            MalformedSigningKeyListError,
        ),
        (json.dumps({"items": [key_item(algorithm="rsa")]}), UnknownSigningAlgorithmError),
        (json.dumps({"items": [key_item(public_key=PUBLIC_KEY[:-4])]}), InvalidSigningKeyError),
        (
            json.dumps({"items": [key_item(public_key="!" + PUBLIC_KEY[1:])]}),
            InvalidSigningKeyError,
        ),
        # y = 2 is not the y of any point of Ed25519.
        (
            json.dumps(
                {"items": [key_item(public_key=base64.b64encode(bytes([2]) + bytes(31)).decode())]}
            ),
            InvalidSigningKeyError,
        ),
    ],
)
def test_a_key_list_that_cannot_be_read_is_refused_whole(
    body: bytes | str, error_type: type[SigningKeyListError]
) -> None:
    with pytest.raises(error_type):
        SigningKeyList.from_json(body.encode() if isinstance(body, str) else body)


def test_signing_input_has_the_documented_layout() -> None:
    signed = signing_input(b"pay", "ké", Timestamp(seconds=-1, nanos=5), Timestamp(seconds=2))

    assert signed == (
        BUNDLE_SIGNING_CONTEXT
        + struct.pack(">I", 3)
        + "ké".encode()
        + struct.pack(">qIqI", -1, 5, 2, 0)
        + struct.pack(">Q", 3)
        + b"pay"
    )


@pytest.mark.parametrize("nanos", [-1, 1_000_000_000])
def test_signing_input_refuses_nanos_outside_a_second(nanos: int) -> None:
    with pytest.raises(MalformedEnvelopeError):
        signing_input(b"", "k", Timestamp(seconds=0, nanos=nanos), Timestamp())


def verify(envelope: bundle_pb2.SignedBundle, now: datetime, **key_changes: Any) -> int:
    return verify_bundle(envelope, WORKSPACE_ID, key_list(key_item(**key_changes)), now, 1).serial


def test_a_bundle_is_accepted_until_the_nanosecond_before_its_expiry() -> None:
    envelope = make_envelope(expires_at=timestamp(EXPIRES_AT, nanos=1000))

    assert verify(envelope, EXPIRES_AT) == 9
    with pytest.raises(ExpiredBundleError):
        verify(envelope, EXPIRES_AT + timedelta(microseconds=1))


def test_a_retired_key_counts_until_its_end_and_not_at_it() -> None:
    valid_until = VALID_UNTIL.isoformat()
    now = VALID_UNTIL - timedelta(microseconds=1)

    assert verify(make_envelope(), now - timedelta(days=12), valid_until=valid_until) == 9
    with pytest.raises(KeyNoLongerValidError):
        verify(make_envelope(), VALID_UNTIL, valid_until=valid_until)
    assert now < VALID_UNTIL


@pytest.mark.parametrize(
    ("envelope", "error_type"),
    [
        (bundle_pb2.SignedBundle(key_id="k1"), MalformedEnvelopeError),
        (make_envelope(payload=b"\xff\xff"), MalformedEnvelopeError),
        (make_envelope(expires_at=Timestamp(seconds=253_402_300_800)), MalformedEnvelopeError),
        (
            make_envelope(
                payload=bundle_pb2.BundlePayload(
                    workspace_id=WORKSPACE_ID, min_sdk_feature_level=2
                ).SerializeToString()
            ),
            SdkTooOldError,
        ),
    ],
)
def test_each_failing_check_raises_its_own_error(
    envelope: bundle_pb2.SignedBundle, error_type: type[BundleVerificationError]
) -> None:
    with pytest.raises(error_type):
        verify(envelope, SIGNED_AT)


def test_a_signature_of_the_wrong_length_does_not_verify() -> None:
    envelope = make_envelope()
    envelope.signature = envelope.signature[:-1]

    with pytest.raises(InvalidSignatureError):
        verify(envelope, SIGNED_AT)


def test_a_time_without_a_zone_is_refused() -> None:
    with pytest.raises(ValueError, match="time zone"):
        verify(make_envelope(), datetime(2026, 12, 2))  # noqa: DTZ001
