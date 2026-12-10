"""The document parser: its JSON grammar, each rule and the pointer it names."""

from __future__ import annotations

import json
from typing import Any

import pytest

from triplecloud.evaluator import (
    ChainFallback,
    ChainRepeatsUnitError,
    ChainTooShortError,
    ChainWrongHeadError,
    ConfigDocument,
    DocumentError,
    DocumentShapeError,
    DuplicateArmNameError,
    DuplicateStudyNameError,
    EmptyStringError,
    ExcludeFallback,
    FallbackFormError,
    MixedSaltsInLayerError,
    MixedUnitsInLayerError,
    OverlappingArmsError,
    OverlappingArmsInLayerError,
    ParameterInTwoLayersError,
    SlotRange,
    SlotsOutOfRangeError,
    StudyUnit,
)


def arm(name: str, start: int, end: int, **parameters: Any) -> dict[str, Any]:
    return {"name": name, "slots": [start, end], "parameters": parameters}


def study(  # noqa: PLR0913
    name: str = "s",
    *,
    unit: str = "end_user",
    layer: str = "l",
    salt: str = "x",
    fallback: Any = None,
    arms: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "unit": unit,
        "layer": layer,
        "salt": salt,
        "fallback": {"exclude": True} if fallback is None else fallback,
        "arms": [arm("a", 0, 10)] if arms is None else arms,
    }


def encode(*studies: dict[str, Any], parameters: dict[str, Any] | None = None) -> bytes:
    return json.dumps({"parameters": parameters or {}, "studies": list(studies)}).encode()


def test_a_valid_document_keeps_its_parameters_and_studies() -> None:
    document = ConfigDocument.parse(
        encode(
            study(
                "planner",
                unit="session",
                fallback={"chain": ["session", "end_user"]},
                arms=[arm("control", 0, 5000), arm("treatment", 5000, 10000, model="o5")],
            ),
            parameters={"model": "gpt-5", "b": 1},
        )
    )

    assert list(document.parameters.items()) == [("b", "1"), ("model", '"gpt-5"')]
    assert len(document.studies) == 1
    parsed = document.studies[0]
    assert (parsed.name, parsed.unit, parsed.layer, parsed.salt) == (
        "planner",
        StudyUnit.SESSION,
        "l",
        "x",
    )
    assert parsed.fallback == ChainFallback((StudyUnit.SESSION, StudyUnit.END_USER))
    assert [(a.name, a.slots, dict(a.parameters)) for a in parsed.arms] == [
        ("control", SlotRange(0, 5000), {}),
        ("treatment", SlotRange(5000, 10000), {"model": '"o5"'}),
    ]


def test_an_exclude_fallback_is_kept() -> None:
    document = ConfigDocument.parse(encode(study()))

    assert document.studies[0].fallback == ExcludeFallback()


def test_parameter_values_keep_their_json_text() -> None:
    text = (
        b'{ "parameters" : { "big" : 123456789012345678901234567890 ,'
        b' "fine": 0.10000000000000000001, "nested": {"a": [1, 2.50, "\\u00e9"]},'
        b' "lone": "\\ud800" }, "studies": [] }'
    )

    parameters = ConfigDocument.parse(text).parameters

    assert dict(parameters) == {
        "big": "123456789012345678901234567890",
        "fine": "0.10000000000000000001",
        "lone": '"\\ud800"',
        "nested": '{"a": [1, 2.50, "\\u00e9"]}',
    }


def test_a_repeated_parameter_keeps_its_last_value() -> None:
    parameters = ConfigDocument.parse(b'{"parameters": {"a": 1, "a": 2}, "studies": []}').parameters

    assert dict(parameters) == {"a": "2"}


@pytest.mark.parametrize(
    "text",
    [
        b"",
        b"not json",
        b"[]",
        b'{"parameters": {}}',
        b'{"studies": []}',
        b'{"parameters": {}, "studies": [], "extra": 1}',
        b'{"parameters": {}, "studies": [], "studies": []}',
        b'{"parameters": null, "studies": []}',
        b'{"parameters": {}, "studies": [],}',
        b'{"parameters": {"a": 1,}, "studies": []}',
        b'{"parameters": {"a": NaN}, "studies": []}',
        b'{"parameters": {"a": Infinity}, "studies": []}',
        b'{"parameters": {"a": 01}, "studies": []}',
        b'{"parameters": {}, "studies": []} x',
        b'\xef\xbb\xbf{"parameters": {}, "studies": []}',
        b'{"parameters": {"\xff": 1}, "studies": []}',
        b'{"parameters": {"a": "\x01"}, "studies": []}',
        b'{"parameters": {"\\ud800": 1}, "studies": []}',
        '{"parameters": {}, "studies": []}'.encode("utf-16"),
    ],
)
def test_refuses_text_that_is_not_a_json_document(text: bytes) -> None:
    with pytest.raises(DocumentShapeError):
        ConfigDocument.parse(text)


@pytest.mark.parametrize(
    "changes",
    [
        {"extra": 1},
        {"unit": "user"},
        {"name": None},
        {"fallback": {}},
        {"fallback": {"exclude": True, "chain": ["end_user", "session"]}},
        {"fallback": {"exclude": True, "chain": None}},
        {"fallback": {"exclude": 1}},
        {"fallback": {"other": True}},
        {"fallback": {"chain": ["end_user", "user"]}},
        {"arms": [{"name": "a", "slots": [0, 10]}]},
        {"arms": [{"name": "a", "slots": [0, 10], "parameters": {}, "x": 1}]},
        {"arms": [{"name": "a", "slots": [0], "parameters": {}}]},
        {"arms": [{"name": "a", "slots": [0, 10, 20], "parameters": {}}]},
        {"arms": [{"name": "a", "slots": [0, 10.0], "parameters": {}}]},
        {"arms": [{"name": "a", "slots": [0, 1e3], "parameters": {}}]},
        {"arms": [{"name": "a", "slots": [False, 10], "parameters": {}}]},
        {"arms": [{"name": "a", "slots": [0, 2**63], "parameters": {}}]},
    ],
)
def test_refuses_a_study_that_is_not_the_m1_shape(changes: dict[str, Any]) -> None:
    with pytest.raises(DocumentShapeError):
        ConfigDocument.parse(encode({**study(), **changes}))


@pytest.mark.parametrize(
    ("studies", "error_type", "pointer"),
    [
        ([study(fallback={"exclude": False})], FallbackFormError, "/studies/0/fallback"),
        ([study(fallback={"chain": []})], ChainTooShortError, "/studies/0/fallback"),
        ([study(fallback={"chain": ["end_user"]})], ChainTooShortError, "/studies/0/fallback"),
        (
            [study(fallback={"chain": ["session", "end_user"]})],
            ChainWrongHeadError,
            "/studies/0/fallback",
        ),
        (
            [study(fallback={"chain": ["end_user", "session", "session"]})],
            ChainRepeatsUnitError,
            "/studies/0/fallback",
        ),
        ([study(arms=[arm("a", 5, 5)])], SlotsOutOfRangeError, "/studies/0/arms/0/slots"),
        ([study(arms=[arm("a", 6, 5)])], SlotsOutOfRangeError, "/studies/0/arms/0/slots"),
        ([study(arms=[arm("a", -1, 5)])], SlotsOutOfRangeError, "/studies/0/arms/0/slots"),
        ([study(arms=[arm("a", 0, 10_001)])], SlotsOutOfRangeError, "/studies/0/arms/0/slots"),
        ([study("")], EmptyStringError, "/studies/0/name"),
        ([study(layer="")], EmptyStringError, "/studies/0/layer"),
        ([study(salt="")], EmptyStringError, "/studies/0/salt"),
        ([study(arms=[arm("", 0, 5)])], EmptyStringError, "/studies/0/arms/0/name"),
        (
            [study(layer="l1"), study("t", layer="l2"), study("t", layer="l3")],
            DuplicateStudyNameError,
            "/studies/2/name",
        ),
        (
            [study(arms=[arm("a", 0, 5), arm("b", 5, 6), arm("a", 6, 7)])],
            DuplicateArmNameError,
            "/studies/0/arms/2/name",
        ),
    ],
)
def test_a_rule_refusal_names_the_pointer_of_the_offending_part(
    studies: list[dict[str, Any]], error_type: type[DocumentError], pointer: str
) -> None:
    with pytest.raises(error_type) as caught:
        ConfigDocument.parse(encode(*studies))

    assert caught.value.pointer == pointer  # type: ignore[attr-defined]


def test_slots_at_the_bounds_are_accepted() -> None:
    document = ConfigDocument.parse(encode(study(arms=[arm("a", 0, 1), arm("b", 9999, 10_000)])))

    assert [a.slots for a in document.studies[0].arms] == [
        SlotRange(0, 1),
        SlotRange(9999, 10_000),
    ]


@pytest.mark.parametrize(
    ("studies", "error_type", "pointer"),
    [
        (
            [study("a"), study("b", unit="session", arms=[arm("a", 10, 20)])],
            MixedUnitsInLayerError,
            "/studies/1/unit",
        ),
        (
            [study(arms=[arm("a", 0, 10), arm("b", 20, 30), arm("c", 25, 26), arm("d", 5, 6)])],
            OverlappingArmsError,
            "/studies/0/arms/0/slots",
        ),
        (
            [study(arms=[arm("a", 0, 10), arm("b", 20, 30), arm("c", 29, 31)])],
            OverlappingArmsError,
            "/studies/0/arms/1/slots",
        ),
        (
            [study("a"), study("b", salt="y", arms=[arm("a", 10, 20)])],
            MixedSaltsInLayerError,
            "/studies/1/salt",
        ),
        (
            [
                study("a", arms=[arm("a", 0, 10)]),
                study("b", arms=[arm("a", 20, 30)]),
                study("c", arms=[arm("a", 25, 40)]),
            ],
            OverlappingArmsInLayerError,
            "/studies/1/arms/0/slots",
        ),
        (
            [
                study("a", arms=[arm("a", 0, 10, model="x")]),
                study("b", layer="m", arms=[arm("a", 0, 10, **{"a/b~c": 1, "model": "y"})]),
            ],
            ParameterInTwoLayersError,
            "/studies/1/arms/0/parameters/model",
        ),
        (
            [
                study("a", arms=[arm("a", 0, 10, **{"a/b~c": 1})]),
                study("b", layer="m", arms=[arm("a", 0, 10, **{"a/b~c": 2})]),
            ],
            ParameterInTwoLayersError,
            "/studies/1/arms/0/parameters/a~1b~0c",
        ),
        # Units, overlaps and salts all broken: the unit rule comes first in the rule order.
        (
            [
                study("a", arms=[arm("a", 0, 10), arm("b", 5, 15)]),
                study("b", unit="session", salt="y", arms=[arm("a", 0, 10)]),
            ],
            MixedUnitsInLayerError,
            "/studies/1/unit",
        ),
        # Overlapping arms of one study come before mixed salts.
        (
            [
                study("a", arms=[arm("a", 0, 10), arm("b", 5, 15)]),
                study("b", salt="y", arms=[arm("a", 20, 30)]),
            ],
            OverlappingArmsError,
            "/studies/0/arms/0/slots",
        ),
    ],
)
def test_a_layer_rule_refusal_names_the_first_offender_in_rule_order(
    studies: list[dict[str, Any]], error_type: type[DocumentError], pointer: str
) -> None:
    with pytest.raises(error_type) as caught:
        ConfigDocument.parse(encode(*studies))

    assert caught.value.pointer == pointer  # type: ignore[attr-defined]


def test_accepts_layouts_the_layer_rules_allow() -> None:
    document = ConfigDocument.parse(
        encode(
            study("a", arms=[arm("a", 0, 10, model="x"), arm("b", 10, 20, model="y")]),
            study("b", arms=[arm("a", 20, 30, model="z")]),
            study("c", unit="session", layer="m", salt="y", arms=[arm("a", 0, 10, tone="t")]),
            parameters={"model": "base", "tone": "base"},
        )
    )

    assert [s.name for s in document.studies] == ["a", "b", "c"]
