"""Runs `test-vectors/hash.json`, `uniformity.json` and `anti_shuffle.json`."""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from tests.vectors import CaseError, load_vector_file, read_context, read_fields, run_cases
from triplecloud.evaluator import (
    SLOT_COUNT,
    ConfigDocument,
    DocumentError,
    Study,
    StudyUnit,
    compute_slot,
    compute_slot_digest,
)

HASH_VECTORS = load_vector_file("hash.json")
UNIFORMITY = load_vector_file("uniformity.json")
ANTI_SHUFFLE = load_vector_file("anti_shuffle.json")
LOWERCASE_HEX_DIGEST_PREFIX = re.compile(r"[0-9a-f]{16}")


def read_unit(name: Any) -> StudyUnit:
    try:
        return StudyUnit(name)
    except ValueError as error:
        message = f"unknown unit {name!r}"
        raise CaseError(message) from error


def parse_study(unit: StudyUnit, fallback: Any, arms: list[Any]) -> Study:
    """A document of one study, parsed by the package, so the case's unit and fallback are
    checked by the parser's rules.
    """
    document = {
        "parameters": {},
        "studies": [
            {
                "name": "study",
                "unit": unit.value,
                "layer": "layer",
                "salt": "salt",
                "fallback": fallback,
                "arms": arms,
            }
        ],
    }
    try:
        return ConfigDocument.parse(json.dumps(document).encode()).studies[0]
    except DocumentError as error:
        message = f"the study was refused: {error}"
        raise CaseError(message) from error


def check_slot_case(raw: Any) -> None:
    case = read_fields(
        raw, ["name", "salt", "workspace_id", "unit", "unit_id", "digest_prefix_hex", "slot"]
    )
    if LOWERCASE_HEX_DIGEST_PREFIX.fullmatch(case["digest_prefix_hex"]) is None:
        message = "digest_prefix_hex is not 16 lowercase hexadecimal digits"
        raise CaseError(message)
    inputs = (case["salt"], case["workspace_id"], read_unit(case["unit"]), case["unit_id"])
    digest_prefix_hex = compute_slot_digest(*inputs)[:8].hex()
    slot = compute_slot(*inputs)
    if (digest_prefix_hex, slot) != (case["digest_prefix_hex"], case["slot"]):
        message = (
            f"expected ({case['digest_prefix_hex']}, {case['slot']}), got "
            f"({digest_prefix_hex}, {slot})"
        )
        raise CaseError(message)


def check_unit_case(raw: Any) -> None:
    case = read_fields(raw, ["name", "context", "unit", "fallback", "expect"])
    study = parse_study(
        read_unit(case["unit"]),
        case["fallback"],
        [{"name": "all", "slots": [0, SLOT_COUNT], "parameters": {}}],
    )
    selected = read_context(case["context"]).select_unit(study)
    actual = (
        "missing" if selected is None else {"unit": selected.unit.value, "unit_id": selected.id}
    )
    if actual != case["expect"]:
        message = f"expected {case['expect']!r}, got {actual!r}"
        raise CaseError(message)


def test_hash_slot_cases_match_the_vectors() -> None:
    run_cases("slot cases", HASH_VECTORS["slot_cases"], check_slot_case)


def test_hash_unit_cases_match_the_vectors() -> None:
    run_cases("unit cases", HASH_VECTORS["unit_cases"], check_unit_case)


def render_ids(id_template: str, id_count: int) -> list[str]:
    if id_template.count("{index}") != 1:
        message = f"the template {id_template!r} does not hold one {{index}}"
        raise CaseError(message)
    return [id_template.replace("{index}", str(index)) for index in range(id_count)]


def check_uniformity_unit(raw: Any) -> None:
    entry = read_fields(raw, ["unit", "id_template", "sum_squared_deviation"])
    unit = read_unit(entry["unit"])
    ids = render_ids(entry["id_template"], UNIFORMITY["id_count"])
    observed_by_slot = Counter(
        compute_slot(UNIFORMITY["salt"], UNIFORMITY["workspace_id"], unit, unit_id)
        for unit_id in ids
    )
    # id_count is a multiple of slot_count, so the expected count and the deviations are integers.
    expected = UNIFORMITY["id_count"] // UNIFORMITY["slot_count"]
    sum_squared_deviation = sum(
        (observed_by_slot[slot] - expected) ** 2 for slot in range(UNIFORMITY["slot_count"])
    )
    chi_square = sum_squared_deviation / expected
    if sum_squared_deviation != entry["sum_squared_deviation"]:
        message = (
            f"sum_squared_deviation: expected {entry['sum_squared_deviation']}, got "
            f"{sum_squared_deviation}"
        )
        raise CaseError(message)
    if chi_square > UNIFORMITY["max_chi_square"]:
        message = f"chi-square {chi_square} is above {UNIFORMITY['max_chi_square']}"
        raise CaseError(message)


def test_uniformity_matches_the_vectors() -> None:
    assert UNIFORMITY["slot_count"] == SLOT_COUNT
    assert UNIFORMITY["id_count"] % UNIFORMITY["slot_count"] == 0
    assert {entry["unit"] for entry in UNIFORMITY["units"]} == {unit.value for unit in StudyUnit}
    run_cases("uniformity units", UNIFORMITY["units"], check_uniformity_unit)


def parse_step_study(width: int) -> Study:
    """The study of one step, built by the package's own parser: treatment
    `[treatment_start, treatment_start + width)` and control `[control_start, control_start +
    width)`.
    """
    arms = [
        {
            "name": name,
            "slots": [start, start + width],
            "parameters": {},
        }
        for name, start in (
            ("treatment", ANTI_SHUFFLE["treatment_start"]),
            ("control", ANTI_SHUFFLE["control_start"]),
        )
    ]
    return parse_study(read_unit(ANTI_SHUFFLE["unit"]), {"exclude": True}, arms)


def test_anti_shuffle_matches_the_vectors() -> None:
    unit = read_unit(ANTI_SHUFFLE["unit"])
    ids = render_ids(ANTI_SHUFFLE["id_template"], ANTI_SHUFFLE["id_count"])
    slots = [compute_slot(ANTI_SHUFFLE["salt"], ANTI_SHUFFLE["workspace_id"], unit, i) for i in ids]
    failures: list[str] = []
    previous_arms: list[str | None] | None = None
    assert ANTI_SHUFFLE["steps"], "no steps"
    for raw_step in ANTI_SHUFFLE["steps"]:
        step = read_fields(raw_step, ["width", "treatment_count", "control_count"])
        try:
            study = parse_step_study(step["width"])
        except CaseError as error:
            failures.append(f"width {step['width']}: {error}")
            continue
        arms = [
            next((arm.name for arm in study.arms if arm.slots.contains(slot)), None)
            for slot in slots
        ]
        counts = (arms.count("treatment"), arms.count("control"))
        if counts != (step["treatment_count"], step["control_count"]):
            failures.append(
                f"width {step['width']}: expected counts "
                f"{(step['treatment_count'], step['control_count'])}, got {counts}"
            )
        if previous_arms is not None:
            moved = sum(
                1
                for before, after in zip(previous_arms, arms, strict=True)
                if before is not None and before != after
            )
            if moved:
                failures.append(f"width {step['width']}: {moved} ids left or changed their arm")
        previous_arms = arms
    assert not failures, "\n".join(failures)
