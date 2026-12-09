"""Rebuilding a signed bundle from a delta against the payload a replica holds."""

from __future__ import annotations

from triplecloud.agent_config.v1 import bundle_pb2, delivery_pb2


class BundleDeltaError(Exception):
    """A delta that cannot be applied; the replica discards it and polls with an empty `ETag`."""


class CopyOutsideBaseError(BundleDeltaError):
    """A copy edit names a range that does not lie inside the base payload."""


class EmptyEditError(BundleDeltaError):
    """An edit has neither a copy nor an insert."""


def apply_bundle_delta(
    base_payload: bytes, delta: delivery_pb2.BundleDelta
) -> bundle_pb2.SignedBundle:
    """The `SignedBundle` the edits of `delta` rebuild from `base_payload`, not yet verified.

    The caller first checks that `delta.base_serial` is the serial of `base_payload`, and
    verifies the result before holding it; on any failure it polls again with an empty `ETag`.

    Raises:
        BundleDeltaError: an edit is empty or copies outside `base_payload`.

    """
    chunks: list[bytes] = []
    for edit in delta.edits:
        kind = edit.WhichOneof("edit")
        if kind == "copy":
            end = edit.copy.offset + edit.copy.length
            if end > len(base_payload):
                raise CopyOutsideBaseError
            chunks.append(base_payload[edit.copy.offset : end])
        elif kind == "insert":
            chunks.append(edit.insert.bytes)
        else:
            raise EmptyEditError
    bundle = bundle_pb2.SignedBundle(
        payload=b"".join(chunks), key_id=delta.key_id, signature=delta.signature
    )
    if delta.HasField("signed_at"):
        bundle.signed_at.CopyFrom(delta.signed_at)
    if delta.HasField("expires_at"):
        bundle.expires_at.CopyFrom(delta.expires_at)
    return bundle
