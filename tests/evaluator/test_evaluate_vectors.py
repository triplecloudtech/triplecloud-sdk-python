"""Runs `test-vectors/evaluate/studies.json` and `test-vectors/evaluate/tickets.json`."""

from __future__ import annotations

from typing import Any

from tests.vectors import (
    CaseError,
    bundle_payload,
    check_parameters,
    exactly_one,
    load_vector_file,
    raise_problems,
    read_context,
    read_fields,
    run_cases,
)
from triplecloud.evaluator import (
    ConfigDecision,
    Decision,
    EvaluatedConfig,
    InvalidConfig,
    NotInBundle,
    Snapshot,
    SnapshotError,
    StudyDecision,
    TicketInput,
    TicketKey,
)

STUDIES = load_vector_file("evaluate/studies.json")
TICKETS = load_vector_file("evaluate/tickets.json")


def check_study(raw: Any, actual: StudyDecision) -> list[str]:
    expected = read_fields(raw, ["study", "layer", "unit", "arm", "reason"])
    found = {
        "study": actual.study_name,
        "layer": actual.layer,
        # Compared with the wire name as a plain string, so the expectation is not read through
        # the package's own parser.
        "unit": actual.unit.value if actual.unit is not None else None,
        "arm": actual.arm_name,
        "reason": actual.reason.value,
    }
    if found != expected:
        return [f"study: expected {expected!r}, got {found!r}"]
    return []


def check_evaluated(expected: dict[str, Any], evaluated: EvaluatedConfig) -> list[str]:
    problems: list[str] = []
    if evaluated.version_id != expected["version_id"]:
        problems.append(f"version_id: got {evaluated.version_id!r}")
    if evaluated.is_pinned != expected["is_pinned"]:
        problems.append(f"is_pinned: got {evaluated.is_pinned}")
    problems += check_parameters(
        "overrides",
        expected["overrides"],
        "override_text",
        expected.get("override_text", {}),
        evaluated.overrides,
    )
    if len(expected["studies"]) != len(evaluated.studies):
        problems.append(
            f"studies: expected {len(expected['studies'])}, got {len(evaluated.studies)}"
        )
    else:
        for raw, actual in zip(expected["studies"], evaluated.studies, strict=True):
            problems += check_study(raw, actual)
    return problems


def check_config(raw: Any, decision: ConfigDecision) -> list[str]:
    outcome = raw.get("outcome") if isinstance(raw, dict) else None
    problems: list[str] = []
    if outcome == "not_in_bundle":
        expected = read_fields(raw, ["name", "outcome"])
        if not isinstance(decision.outcome, NotInBundle):
            problems.append(f"expected not_in_bundle, got {decision.outcome!r}")
    elif outcome == "invalid_document":
        expected = read_fields(raw, ["name", "outcome", "version_id", "is_pinned"])
        if not isinstance(decision.outcome, InvalidConfig):
            problems.append(f"expected invalid_document, got {decision.outcome!r}")
        elif (decision.outcome.version_id, decision.outcome.is_pinned) != (
            expected["version_id"],
            expected["is_pinned"],
        ):
            problems.append(f"expected {expected!r}, got {decision.outcome!r}")
    elif outcome == "evaluated":
        expected = read_fields(
            raw,
            ["name", "outcome", "version_id", "is_pinned", "overrides", "studies"],
            ["override_text"],
        )
        if not isinstance(decision.outcome, EvaluatedConfig):
            problems.append(f"expected evaluated, got {decision.outcome!r}")
        else:
            problems += check_evaluated(expected, decision.outcome)
    else:
        message = f"unknown outcome {outcome!r}"
        raise CaseError(message)
    if decision.name != expected["name"]:
        problems.append(f"name: expected {expected['name']!r}, got {decision.name!r}")
    return [f"{expected['name']}: {problem}" for problem in problems]


def check_configs(expected: Any, decision: Decision) -> list[str]:
    if not isinstance(expected, list) or len(expected) != len(decision.configs):
        return [f"expected {expected!r} configs, got {len(decision.configs)}"]
    problems: list[str] = []
    for raw, config in zip(expected, decision.configs, strict=True):
        problems += check_config(raw, config)
    return problems


def evaluate_case(bundles: Any, case: dict[str, Any], ticket: TicketInput | None) -> Decision:
    try:
        snapshot = Snapshot.from_payload(bundle_payload(bundles, case["bundle"]))
    except SnapshotError as error:
        message = f"the bundle was refused: {error}"
        raise CaseError(message) from error
    return snapshot.evaluate(case["configs"], read_context(case["context"]), ticket)


def check_studies_case(raw: Any) -> None:
    case = read_fields(raw, ["name", "bundle", "configs", "context", "expect"])
    decision = evaluate_case(STUDIES["bundles"], case, None)
    problems = check_configs(case["expect"], decision)
    if decision.ticket is not None or decision.is_ticket_rejected:
        problems.append("an evaluation without a ticket input issued or rejected a ticket")
    raise_problems(problems)


def test_studies_cases_match_the_vectors() -> None:
    run_cases("evaluate cases", STUDIES["cases"], check_studies_case)


def test_ticket_cases_match_the_vectors() -> None:
    key = TicketKey(bytes.fromhex(TICKETS["ticket_key_hex"]))
    issued_by_case: dict[str, str | None] = {}

    def check_ticket_case(raw: Any) -> None:
        case = read_fields(
            raw, ["name", "bundle", "configs", "context", "expect"], ["ticket", "ticket_from"]
        )
        expect = read_fields(case["expect"], ["configs", "ticket", "is_ticket_rejected"])
        issued_by_case[case["name"]] = expect["ticket"]
        source = exactly_one(case, "ticket", "ticket_from")
        held: str | None = None
        if source is not None and source[0] == "ticket":
            held = source[1]
        elif source is not None:
            held = issued_by_case.get(source[1])
            if held is None:
                message = f"ticket_from {source[1]!r} names no earlier case that expects a ticket"
                raise CaseError(message)
        decision = evaluate_case(TICKETS["bundles"], case, TicketInput(key, held))
        problems = check_configs(expect["configs"], decision)
        if decision.ticket != expect["ticket"]:
            problems.append(f"ticket: expected {expect['ticket']!r}, got {decision.ticket!r}")
        if decision.is_ticket_rejected != expect["is_ticket_rejected"]:
            problems.append(f"is_ticket_rejected: got {decision.is_ticket_rejected}")
        raise_problems(problems)

    run_cases("ticket cases", TICKETS["cases"], check_ticket_case)
