"""The request context: the ids of each unit and the unit a study selects."""

from __future__ import annotations

import pytest

from triplecloud.evaluator import (
    ChainFallback,
    ExcludeFallback,
    RequestContext,
    SelectedUnit,
    SlotRange,
    Study,
    StudyArm,
    StudyFallback,
    StudyUnit,
)


def make_study(unit: StudyUnit, fallback: StudyFallback) -> Study:
    return Study("s", unit, "l", "x", fallback, (StudyArm("a", SlotRange(0, 10), {}),))


def test_every_unit_maps_to_its_field() -> None:
    context = RequestContext(
        end_user_id="u", end_user_org_id="o", session_id="s", trace_id="t", call_sequence=0
    )

    assert {unit: context.unit_id(unit) for unit in StudyUnit} == {
        StudyUnit.END_USER: "u",
        StudyUnit.END_USER_ORG: "o",
        StudyUnit.SESSION: "s",
        StudyUnit.TRACE: "t",
        StudyUnit.LLM_REQUEST: "t/0",
    }


@pytest.mark.parametrize(
    ("trace_id", "call_sequence", "unit_id"),
    [
        ("t", 0, "t/0"),
        ("t", 2**32 - 1, "t/4294967295"),
        ("t", None, None),
        (None, 3, None),
        ("", 3, None),
    ],
)
def test_llm_request_is_the_trace_and_the_decimal_sequence_or_missing(
    trace_id: str | None, call_sequence: int | None, unit_id: str | None
) -> None:
    context = RequestContext(trace_id=trace_id, call_sequence=call_sequence)

    assert context.unit_id(StudyUnit.LLM_REQUEST) == unit_id


def test_an_empty_string_leaves_the_field_missing() -> None:
    context = RequestContext(end_user_id="", end_user_org_id="", session_id="", trace_id="")

    assert [context.unit_id(unit) for unit in StudyUnit] == [None] * len(StudyUnit)


@pytest.mark.parametrize("call_sequence", [-1, 2**32, True, 1.0])
def test_a_call_sequence_outside_u32_is_refused(call_sequence: int) -> None:
    with pytest.raises(ValueError, match="call sequence"):
        RequestContext(trace_id="t", call_sequence=call_sequence)


def test_an_id_with_a_lone_surrogate_is_refused() -> None:
    with pytest.raises(UnicodeEncodeError):
        RequestContext(session_id="\ud800")


def test_exclude_tries_only_the_study_unit() -> None:
    context = RequestContext(session_id="s")
    study = make_study(StudyUnit.END_USER, ExcludeFallback())

    assert context.select_unit(study) is None


def test_a_chain_takes_the_first_unit_present_in_its_own_order() -> None:
    context = RequestContext(end_user_org_id="o", session_id="s")
    study = make_study(
        StudyUnit.END_USER,
        ChainFallback((StudyUnit.END_USER, StudyUnit.SESSION, StudyUnit.END_USER_ORG)),
    )

    assert context.select_unit(study) == SelectedUnit(StudyUnit.SESSION, "s")


def test_a_chain_falls_through_an_llm_request_missing_a_part() -> None:
    context = RequestContext(trace_id="t")
    study = make_study(
        StudyUnit.LLM_REQUEST, ChainFallback((StudyUnit.LLM_REQUEST, StudyUnit.TRACE))
    )

    assert context.select_unit(study) == SelectedUnit(StudyUnit.TRACE, "t")
