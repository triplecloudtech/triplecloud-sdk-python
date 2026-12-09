"""Runs `test-vectors/resolve.json`: reading payloads into snapshots and resolving configs."""

from __future__ import annotations

from typing import Any

from tests.vectors import (
    CaseError,
    bundle_payload,
    check_parameters,
    exactly_one,
    load_vector_file,
    raise_problems,
    read_fields,
    run_cases,
)
from triplecloud.evaluator import (
    DuplicateConfigError,
    DuplicatePinError,
    FeatureLevelTooHighError,
    InvalidConfig,
    NotInBundle,
    Resolution,
    ResolvedConfig,
    Snapshot,
    SnapshotError,
    UndecodablePayloadError,
)

VECTORS = load_vector_file("resolve.json")


def name_error(error: SnapshotError) -> str:
    kind_by_type: dict[type[SnapshotError], str] = {
        UndecodablePayloadError: "undecodable",
        FeatureLevelTooHighError: "feature_level_too_high",
        DuplicateConfigError: "duplicate_config",
        DuplicatePinError: "duplicate_pin",
    }
    return kind_by_type[type(error)]


def snapshot_case_payload(case: dict[str, Any]) -> bytes:
    source = exactly_one(case, "bundle", "payload_hex")
    if source is None:
        message = "neither bundle nor payload_hex is set"
        raise CaseError(message)
    name, value = source
    if name == "bundle":
        return bundle_payload(VECTORS["bundles"], value)
    try:
        return bytes.fromhex(value)
    except ValueError as error:
        raise CaseError(str(error)) from error


def check_snapshot_case(raw: Any) -> None:
    case = read_fields(raw, ["name", "expect"], ["bundle", "payload_hex"])
    payload = snapshot_case_payload(case)
    expect = case["expect"]
    try:
        snapshot = Snapshot.from_payload(payload)
    except SnapshotError as error:
        if "error" not in expect:
            message = f"expected a snapshot, got the error {name_error(error)}"
            raise CaseError(message) from error
        if name_error(error) != expect["error"]:
            message = f"expected the error {expect['error']}, got {name_error(error)}"
            raise CaseError(message) from error
        return
    if "error" in expect:
        message = f"expected the error {expect['error']}, got a snapshot"
        raise CaseError(message)
    identity = read_fields(expect, ["workspace_id", "environment", "serial"])
    actual = (snapshot.workspace_id, snapshot.environment, snapshot.serial)
    wanted = (identity["workspace_id"], identity["environment"], identity["serial"])
    if actual != wanted:
        message = f"expected identity {wanted!r}, got {actual!r}"
        raise CaseError(message)


def check_resolve_case(raw: Any) -> None:
    case = read_fields(raw, ["name", "bundle", "config", "expect"], ["end_user_org_id"])
    try:
        snapshot = Snapshot.from_payload(bundle_payload(VECTORS["bundles"], case["bundle"]))
    except SnapshotError as error:
        message = f"the bundle was refused: {name_error(error)}"
        raise CaseError(message) from error
    resolution = snapshot.resolve(case["config"], case.get("end_user_org_id"))
    expect = case["expect"]
    outcome = expect.get("outcome")
    if outcome == "not_in_bundle":
        read_fields(expect, ["outcome"])
        if not isinstance(resolution, NotInBundle):
            message = f"expected not_in_bundle, got {resolution!r}"
            raise CaseError(message)
    elif outcome == "invalid_document":
        check_invalid(read_fields(expect, ["outcome", "version_id", "is_pinned"]), resolution)
    elif outcome == "resolved":
        expected = read_fields(
            expect, ["outcome", "version_id", "is_pinned", "parameters"], ["parameter_text"]
        )
        check_resolved(expected, resolution)
    else:
        message = f"unknown outcome {outcome!r}"
        raise CaseError(message)


def check_invalid(expected: dict[str, Any], resolution: Resolution) -> None:
    if not isinstance(resolution, InvalidConfig):
        message = f"expected invalid_document, got {resolution!r}"
        raise CaseError(message)
    actual = (resolution.version_id, resolution.is_pinned)
    if actual != (expected["version_id"], expected["is_pinned"]):
        message = f"expected invalid_document {expected!r}, got {actual!r}"
        raise CaseError(message)


def check_resolved(expected: dict[str, Any], resolution: Resolution) -> None:
    if not isinstance(resolution, ResolvedConfig):
        message = f"expected resolved, got {resolution!r}"
        raise CaseError(message)
    problems = []
    if resolution.version_id != expected["version_id"]:
        problems.append(f"version_id: got {resolution.version_id!r}")
    if resolution.is_pinned != expected["is_pinned"]:
        problems.append(f"is_pinned: got {resolution.is_pinned}")
    problems += check_parameters(
        "parameters",
        expected["parameters"],
        "parameter_text",
        expected.get("parameter_text", {}),
        resolution.document.parameters,
    )
    raise_problems(problems)


def test_snapshot_cases_match_the_vectors() -> None:
    run_cases("snapshot cases", VECTORS["snapshot_cases"], check_snapshot_case)


def test_resolve_cases_match_the_vectors() -> None:
    run_cases("resolve cases", VECTORS["resolve_cases"], check_resolve_case)
