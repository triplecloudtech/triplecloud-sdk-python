"""Delta application at the edges of the base payload."""

from __future__ import annotations

import pytest
from google.protobuf.timestamp_pb2 import Timestamp

from triplecloud.agent_config.v1 import delivery_pb2
from triplecloud.sdk import CopyOutsideBaseError, EmptyEditError, apply_bundle_delta

BASE = b"0123456789"


def copy(offset: int, length: int) -> delivery_pb2.PayloadEdit:
    return delivery_pb2.PayloadEdit(copy=delivery_pb2.PayloadCopy(offset=offset, length=length))


def insert(data: bytes) -> delivery_pb2.PayloadEdit:
    return delivery_pb2.PayloadEdit(insert=delivery_pb2.PayloadInsert(bytes=data))


def test_edits_rebuild_the_payload_and_carry_the_envelope_fields() -> None:
    delta = delivery_pb2.BundleDelta(
        edits=[copy(0, 2), insert(b"ab"), copy(8, 2), copy(0, 0)],
        key_id="k",
        signature=b"sig",
        signed_at=Timestamp(seconds=1),
        expires_at=Timestamp(seconds=2, nanos=3),
    )

    bundle = apply_bundle_delta(BASE, delta)

    assert bundle.payload == b"01ab89"
    assert (bundle.key_id, bundle.signature) == ("k", b"sig")
    assert (bundle.signed_at, bundle.expires_at) == (delta.signed_at, delta.expires_at)


def test_missing_timestamps_stay_missing() -> None:
    bundle = apply_bundle_delta(BASE, delivery_pb2.BundleDelta(edits=[copy(0, 1)]))

    assert not bundle.HasField("signed_at")
    assert not bundle.HasField("expires_at")


@pytest.mark.parametrize("edit", [copy(9, 2), copy(10, 1), copy(11, 0), copy(2**64 - 1, 2**64 - 1)])
def test_a_copy_past_the_base_is_refused(edit: delivery_pb2.PayloadEdit) -> None:
    with pytest.raises(CopyOutsideBaseError):
        apply_bundle_delta(BASE, delivery_pb2.BundleDelta(edits=[edit]))


def test_a_copy_reaching_the_last_byte_is_applied() -> None:
    bundle = apply_bundle_delta(BASE, delivery_pb2.BundleDelta(edits=[copy(9, 1), copy(10, 0)]))

    assert bundle.payload == b"9"


def test_an_edit_with_neither_copy_nor_insert_is_refused() -> None:
    with pytest.raises(EmptyEditError):
        apply_bundle_delta(BASE, delivery_pb2.BundleDelta(edits=[delivery_pb2.PayloadEdit()]))
