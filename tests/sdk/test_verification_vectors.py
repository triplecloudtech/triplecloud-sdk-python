"""Runs `test-vectors/verify/vectors.json` and `test-vectors/delta/vectors.json`, which the
control plane's signer and delta builder made.
"""

from __future__ import annotations

import base64
import json
from datetime import datetime
from typing import Any

from tests.vectors import CaseError, load_vector_file, read_fields, run_cases
from triplecloud.agent_config.v1 import bundle_pb2, delivery_pb2
from triplecloud.sdk import (
    BundleDeltaError,
    BundleVerificationError,
    CopyOutsideBaseError,
    EmptyEditError,
    ExpiredBundleError,
    InvalidSignatureError,
    KeyNoLongerValidError,
    MalformedEnvelopeError,
    OtherWorkspaceError,
    SdkTooOldError,
    SigningKeyList,
    UnknownKeyError,
    apply_bundle_delta,
    verify_bundle,
)

VERIFY = load_vector_file("verify/vectors.json")
DELTA = load_vector_file("delta/vectors.json")
OUTCOME_BY_ERROR: dict[type[BundleVerificationError], str] = {
    UnknownKeyError: "unknown_key",
    KeyNoLongerValidError: "key_no_longer_valid",
    MalformedEnvelopeError: "malformed_envelope",
    InvalidSignatureError: "invalid_signature",
    ExpiredBundleError: "expired",
    OtherWorkspaceError: "other_workspace",
    SdkTooOldError: "sdk_too_old",
}
OUTCOME_BY_DELTA_ERROR: dict[type[BundleDeltaError], str] = {
    CopyOutsideBaseError: "copy_outside_base",
    EmptyEditError: "empty_edit",
}


def parse_instant(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def test_verify_vectors_pass() -> None:
    keys = SigningKeyList.from_json(json.dumps({"items": VERIFY["keys"]}).encode())

    def check_case(raw: Any) -> None:
        case = read_fields(raw, ["name", "now", "bundle", "expected"], ["serial"])
        envelope = bundle_pb2.SignedBundle.FromString(base64.b64decode(case["bundle"]))
        try:
            verified = verify_bundle(
                envelope,
                VERIFY["workspace_id"],
                keys,
                parse_instant(case["now"]),
                VERIFY["sdk_feature_level"],
            )
            actual: tuple[str, int | None] = ("accepted", verified.serial)
        except BundleVerificationError as error:
            actual = (OUTCOME_BY_ERROR[type(error)], None)
        if actual != (case["expected"], case.get("serial")):
            message = f"expected {case['expected']} {case.get('serial')}, got {actual}"
            raise CaseError(message)

    run_cases("verify cases", VERIFY["cases"], check_case)


def test_delta_vectors_pass() -> None:
    base = base64.b64decode(DELTA["base_payload"])

    def check_case(raw: Any) -> None:
        case = read_fields(raw, ["name", "delta", "expected"], ["bundle"])
        delta = delivery_pb2.BundleDelta.FromString(base64.b64decode(case["delta"]))
        try:
            bundle_bytes = apply_bundle_delta(base, delta).SerializeToString()
            actual: tuple[str, bytes | None] = ("applied", bundle_bytes)
        except BundleDeltaError as error:
            actual = (OUTCOME_BY_DELTA_ERROR[type(error)], None)
        expected_bundle = (
            base64.b64decode(case["bundle"]) if case.get("bundle") is not None else None
        )
        if actual != (case["expected"], expected_bundle):
            message = f"expected {case['expected']}, got {actual[0]} (or other bytes)"
            raise CaseError(message)

    run_cases("delta cases", DELTA["cases"], check_case)
