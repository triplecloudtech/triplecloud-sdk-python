"""The config document of the registry: parameters and studies, read from canonical JSON.

`ConfigDocument.parse` checks the shape of a document, then the rules that span its studies and
arms: the control plane's rules that keep a layer exclusive, so that a unit falls in at most one
arm per layer and no parameter answers to two layers. They are checked here too because a bundle
may have been compiled before a rule existed.
"""

from __future__ import annotations

import enum
from collections.abc import Callable
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, TypeVar

from triplecloud.evaluator import _json

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence

SLOT_COUNT = 10_000
"""The number of slots a study's units are hashed into; slot ranges are half-open within it."""

_I64_MIN = -(2**63)
_I64_MAX = 2**63 - 1

_T = TypeVar("_T")


class DocumentError(Exception):
    """Why a document was refused. A refused document is never partly used.

    Every subclass but `DocumentShapeError` names the offending member by a JSON Pointer.
    """


class DocumentShapeError(DocumentError):
    """The bytes are not JSON of the document's shape: not UTF-8 JSON at all, a missing, repeated
    or unknown key, or a value of the wrong type.
    """


@dataclass(frozen=True)
class _PointedDocumentError(DocumentError):
    pointer: str
    """JSON Pointer of the offending member."""

    def __post_init__(self) -> None:
        super().__init__(f"{self.pointer}: {self.describe()}")

    def describe(self) -> str:
        """What is wrong with the member at `pointer`."""
        raise NotImplementedError


@dataclass(frozen=True)
class FallbackFormError(_PointedDocumentError):
    """A fallback is neither `{"exclude": true}` nor `{"chain": [...]}`."""

    def describe(self) -> str:
        """What is wrong with the fallback."""
        return 'a fallback is exactly {"exclude": true} or {"chain": [...]}'


@dataclass(frozen=True)
class ChainTooShortError(_PointedDocumentError):
    """A chain names fewer than two units."""

    found: int
    """How many units the chain names."""

    def describe(self) -> str:
        """What is wrong with the chain."""
        return f"a fallback chain needs at least two units, found {self.found}"


@dataclass(frozen=True)
class ChainRepeatsUnitError(_PointedDocumentError):
    """A chain names one unit more than once."""

    unit: str
    """The wire name of the repeated unit."""

    def describe(self) -> str:
        """What is wrong with the chain."""
        return f"the fallback chain repeats the unit {self.unit!r}"


@dataclass(frozen=True)
class ChainWrongHeadError(_PointedDocumentError):
    """A chain is not headed by the unit of its study."""

    expected: str
    """The wire name of the study's unit."""
    found: str
    """The wire name of the chain's first unit."""

    def describe(self) -> str:
        """What is wrong with the chain."""
        return (
            f"the fallback chain starts at {self.found!r} but the study's unit is {self.expected!r}"
        )


@dataclass(frozen=True)
class SlotsOutOfRangeError(_PointedDocumentError):
    """A slot range is empty, inverted, negative or reaches past `SLOT_COUNT`."""

    start: int
    """The start as written."""
    end: int
    """The end as written."""

    def describe(self) -> str:
        """What is wrong with the slots."""
        return f"slots [{self.start}, {self.end}) must satisfy 0 <= start < end <= {SLOT_COUNT}"


@dataclass(frozen=True)
class EmptyStringError(_PointedDocumentError):
    """A study's name, layer or salt, or an arm's name, is the empty string."""

    def describe(self) -> str:
        """What is wrong with the string."""
        return "the string must not be empty"


@dataclass(frozen=True)
class DuplicateStudyNameError(_PointedDocumentError):
    """Two studies carry one name; the pointer names the second."""

    name: str
    """The repeated name."""

    def describe(self) -> str:
        """What is wrong with the name."""
        return f"the study name {self.name!r} is already taken"


@dataclass(frozen=True)
class DuplicateArmNameError(_PointedDocumentError):
    """Two arms of one study carry one name; the pointer names the second."""

    name: str
    """The repeated name."""

    def describe(self) -> str:
        """What is wrong with the name."""
        return f"the arm name {self.name!r} is already taken in its study"


@dataclass(frozen=True)
class MixedUnitsInLayerError(_PointedDocumentError):
    """A study hashes another kind of unit than the first study of its layer."""

    def describe(self) -> str:
        """What is wrong with the unit."""
        return "studies sharing a layer must share a unit"


@dataclass(frozen=True)
class OverlappingArmsError(_PointedDocumentError):
    """Two arms of one study own a slot in common; the pointer names the slots of the first arm,
    in document order, that overlaps another.
    """

    def describe(self) -> str:
        """What is wrong with the slots."""
        return "an arm's slots must not overlap another arm's"


@dataclass(frozen=True)
class MixedSaltsInLayerError(_PointedDocumentError):
    """A study carries another salt than the first study of its layer."""

    def describe(self) -> str:
        """What is wrong with the salt."""
        return "studies sharing a layer must share a salt"


@dataclass(frozen=True)
class OverlappingArmsInLayerError(_PointedDocumentError):
    """Arms of two studies of one layer own a slot in common; the pointer names the slots of the
    first arm, in document order, that overlaps an arm of another study.
    """

    def describe(self) -> str:
        """What is wrong with the slots."""
        return "an arm's slots must not overlap an arm of another study in its layer"


@dataclass(frozen=True)
class ParameterInTwoLayersError(_PointedDocumentError):
    """Arms of studies of two layers override one parameter; the pointer names the first
    override, in document order, made from a layer other than the one that overrode it first.
    The document's own `parameters` are defaults and do not count.
    """

    def describe(self) -> str:
        """What is wrong with the override."""
        return "a parameter may be overridden by studies of one layer only"


class StudyUnit(enum.Enum):
    """The kind of unit a study hashes; the value is its wire name."""

    LLM_REQUEST = "llm_request"
    """One LLM call."""
    TRACE = "trace"
    """One trace."""
    SESSION = "session"
    """One session."""
    END_USER = "end_user"
    """One end user."""
    END_USER_ORG = "end_user_org"
    """One organization of end users."""

    @property
    def is_frozen_for_session(self) -> bool:
        """Whether a study of this unit keeps what it gave a session for the whole session,
        through the session ticket. A trace or an LLM call ends inside one session, so its own
        unit already bounds it.
        """
        return self in (StudyUnit.SESSION, StudyUnit.END_USER, StudyUnit.END_USER_ORG)


@dataclass(frozen=True)
class ExcludeFallback:
    """A request that lacks the study's unit is left out of the study."""


@dataclass(frozen=True)
class ChainFallback:
    """The units to try in order: at least two distinct units, the first the study's unit."""

    units: tuple[StudyUnit, ...]


StudyFallback = ExcludeFallback | ChainFallback
"""What a study does for a request that lacks the study's unit."""


@dataclass(frozen=True)
class SlotRange:
    """A half-open range of slots, `0 <= start < end <= SLOT_COUNT`."""

    start: int
    end: int

    def contains(self, slot: int) -> bool:
        """Whether `slot` lies in the range; the end is excluded."""
        return self.start <= slot < self.end


@dataclass(frozen=True)
class StudyArm:
    """An arm of a study: a range of slots and the parameters its units are served."""

    name: str
    """The arm's name, unique within its study."""
    slots: SlotRange
    """The slots whose units are served this arm."""
    parameters: Mapping[str, str]
    """The parameter values this arm overrides, each as the JSON text it was written with, in
    name order."""


@dataclass(frozen=True)
class Study:
    """A study: units hashed into slots, each arm owning a range of them."""

    name: str
    """The study's name, unique within the document."""
    unit: StudyUnit
    """The kind of unit this study hashes into slots."""
    layer: str
    """The layer the study belongs to."""
    salt: str
    """The salt mixed into the hash of a unit."""
    fallback: StudyFallback
    """What the study does for a request that lacks its unit."""
    arms: tuple[StudyArm, ...]
    """The arms of the study, in document order; names are unique within the study."""


@dataclass(frozen=True)
class ConfigDocument:
    """A parsed config document, holding to every rule `ConfigDocument.parse` enforces."""

    parameters: Mapping[str, str]
    """The parameter values of the config, each as the JSON text it was written with, in name
    order."""
    studies: tuple[Study, ...]
    """The studies of the config, in document order."""

    @classmethod
    def parse(cls, document: bytes) -> ConfigDocument:
        """Parses canonical JSON bytes of the registry into a document.

        Only the first problem is reported. The shape is checked first, so a repeated arm name
        or slots out of range are reported before any layer rule, although the control plane
        files them under its rule 6. A document of that shape is then refused when it breaks a
        layer rule, the first broken one in the control plane's order of those rules (4, 6, 7,
        8, 9). Within a rule, the first offending member in document order is named.

        Raises:
            DocumentShapeError: unknown, repeated or missing keys, or a value of the wrong type.
            DocumentError: the subclass of the first rule broken: a fallback that is not
                `{"exclude": true}` or a chain of at least two distinct units headed by the
                study's unit, slots outside `0 <= start < end <= SLOT_COUNT`, an empty study
                name, layer, salt or arm name, a repeated study name, a repeated arm name within
                a study, then the layer rules: `MixedUnitsInLayerError`, `OverlappingArmsError`,
                `MixedSaltsInLayerError`, `OverlappingArmsInLayerError` and
                `ParameterInTwoLayersError`.

        """
        try:
            raw = _read_raw_document(_json.decode_text(document))
        except _json.JsonShapeError as error:
            raise DocumentShapeError(str(error)) from error
        study_index = _find_repeated_name(study.name for study in raw.studies)
        if study_index is not None:
            raise DuplicateStudyNameError(
                f"/studies/{study_index}/name", raw.studies[study_index].name
            )
        studies = tuple(_build_study(study, index) for index, study in enumerate(raw.studies))
        _refuse_broken_layer_rules(studies)
        return cls(parameters=raw.parameters, studies=studies)


@dataclass(frozen=True)
class _RawArm:
    name: str
    slots: tuple[int, int]
    parameters: Mapping[str, str]


@dataclass(frozen=True)
class _RawStudy:
    name: str
    unit: StudyUnit
    layer: str
    salt: str
    fallback: tuple[str, object]
    arms: tuple[_RawArm, ...]


@dataclass(frozen=True)
class _RawDocument:
    parameters: Mapping[str, str]
    studies: tuple[_RawStudy, ...]


def _read_struct(
    text: str,
    index: int,
    member_readers: Mapping[str, Callable[[int], tuple[object, int]]],
) -> tuple[dict[str, object], int]:
    """The object at `index` holding exactly the keys of `member_readers`, each once."""
    values: dict[str, object] = {}

    def read_member(key: str, value_index: int) -> int:
        reader = member_readers.get(key)
        if reader is None:
            _json.fail_at(text, value_index, f"a known key, not {key!r}")
        if key in values:
            _json.fail_at(text, value_index, f"{key!r} only once")
        values[key], end = reader(value_index)
        return end

    end = _json.read_object(text, index, read_member)
    missing = [key for key in member_readers if key not in values]
    if missing:
        _json.fail_at(text, index, f"the key {missing[0]!r}")
    return values, end


def _read_parameters(text: str, index: int) -> tuple[Mapping[str, str], int]:
    """A parameter map; a repeated key keeps its last value, as the reference's map does."""
    text_by_name: dict[str, str] = {}

    def read_member(name: str, value_index: int) -> int:
        text_by_name[name], end = _json.read_text_value(text, value_index)
        return end

    end = _json.read_object(text, index, read_member)
    return MappingProxyType(dict(sorted(text_by_name.items()))), end


def _read_unit(text: str, index: int) -> tuple[StudyUnit, int]:
    name, end = _json.read_string(text, index)
    try:
        return StudyUnit(name), end
    except ValueError:
        _json.fail_at(text, index, f"a unit, not {name!r}")


def _read_list(
    text: str, index: int, read_element: Callable[[str, int], tuple[_T, int]]
) -> tuple[tuple[_T, ...], int]:
    elements: list[_T] = []

    def read_one(element_index: int) -> int:
        element, end = read_element(text, element_index)
        elements.append(element)
        return end

    end = _json.read_array(text, index, read_one)
    return tuple(elements), end


def _read_i64(text: str, index: int) -> tuple[int, int]:
    value, end = _json.read_value(text, index)
    if type(value) is not int or not _I64_MIN <= value <= _I64_MAX:
        _json.fail_at(text, index, "an integer that fits 64 bits")
    return value, end


def _read_slots(text: str, index: int) -> tuple[tuple[int, int], int]:
    bounds, end = _read_list(text, index, _read_i64)
    if len(bounds) != 2:  # noqa: PLR2004
        _json.fail_at(text, index, "two slot bounds")
    return (bounds[0], bounds[1]), end


def _read_fallback(text: str, index: int) -> tuple[tuple[str, object], int]:
    """The one member of a fallback object, its form checked; whether `exclude` is true is a
    rule checked later, as the reference's externally tagged enum leaves it.
    """
    members: list[tuple[str, object]] = []

    def read_member(key: str, value_index: int) -> int:
        if members:
            _json.fail_at(text, value_index, "a fallback of one key")
        if key == "exclude":
            flag, end = _json.read_value(text, value_index)
            if not isinstance(flag, bool):
                _json.fail_at(text, value_index, "a boolean")
            members.append((key, flag))
            return end
        if key != "chain":
            _json.fail_at(text, value_index, f"'exclude' or 'chain', not {key!r}")
        units, end = _read_list(text, value_index, _read_unit)
        members.append((key, units))
        return end

    end = _json.read_object(text, index, read_member)
    if not members:
        _json.fail_at(text, index, "a fallback of one key")
    return members[0], end


def _read_arm(text: str, index: int) -> tuple[_RawArm, int]:
    values, end = _read_struct(
        text,
        index,
        {
            "name": lambda at: _json.read_string(text, at),
            "slots": lambda at: _read_slots(text, at),
            "parameters": lambda at: _read_parameters(text, at),
        },
    )
    return _RawArm(**values), end  # type: ignore[arg-type]


def _read_study(text: str, index: int) -> tuple[_RawStudy, int]:
    values, end = _read_struct(
        text,
        index,
        {
            "name": lambda at: _json.read_string(text, at),
            "unit": lambda at: _read_unit(text, at),
            "layer": lambda at: _json.read_string(text, at),
            "salt": lambda at: _json.read_string(text, at),
            "fallback": lambda at: _read_fallback(text, at),
            "arms": lambda at: _read_list(text, at, _read_arm),
        },
    )
    return _RawStudy(**values), end  # type: ignore[arg-type]


def _read_raw_document(text: str) -> _RawDocument:
    values, end = _read_struct(
        text,
        _json.skip_whitespace(text, 0),
        {
            "parameters": lambda at: _read_parameters(text, at),
            "studies": lambda at: _read_list(text, at, _read_study),
        },
    )
    end = _json.skip_whitespace(text, end)
    if end != len(text):
        _json.fail_at(text, end, "the end of the document")
    return _RawDocument(**values)  # type: ignore[arg-type]


def _refuse_empty_string(value: str, pointer: str) -> None:
    if not value:
        raise EmptyStringError(pointer)


def _find_repeated_name(names: Iterable[str]) -> int | None:
    """The position of the first name that repeats an earlier one."""
    earlier_names: set[str] = set()
    for index, name in enumerate(names):
        if name in earlier_names:
            return index
        earlier_names.add(name)
    return None


def _build_fallback(raw: tuple[str, object], study_unit: StudyUnit, index: int) -> StudyFallback:
    pointer = f"/studies/{index}/fallback"
    form, value = raw
    if form == "exclude":
        if value is True:
            return ExcludeFallback()
        raise FallbackFormError(pointer)
    chain: tuple[StudyUnit, ...] = value  # type: ignore[assignment]
    if len(chain) < 2:  # noqa: PLR2004
        raise ChainTooShortError(pointer, len(chain))
    if chain[0] is not study_unit:
        raise ChainWrongHeadError(pointer, study_unit.value, chain[0].value)
    for position, unit in enumerate(chain):
        if unit in chain[:position]:
            raise ChainRepeatsUnitError(pointer, unit.value)
    return ChainFallback(chain)


def _build_arm(raw: _RawArm, study_index: int, arm_index: int) -> StudyArm:
    prefix = f"/studies/{study_index}/arms/{arm_index}"
    _refuse_empty_string(raw.name, f"{prefix}/name")
    start, end = raw.slots
    if not 0 <= start < end <= SLOT_COUNT:
        raise SlotsOutOfRangeError(f"{prefix}/slots", start, end)
    return StudyArm(raw.name, SlotRange(start, end), raw.parameters)


def _build_study(raw: _RawStudy, index: int) -> Study:
    _refuse_empty_string(raw.name, f"/studies/{index}/name")
    _refuse_empty_string(raw.layer, f"/studies/{index}/layer")
    _refuse_empty_string(raw.salt, f"/studies/{index}/salt")
    fallback = _build_fallback(raw.fallback, raw.unit, index)
    arm_index = _find_repeated_name(arm.name for arm in raw.arms)
    if arm_index is not None:
        raise DuplicateArmNameError(
            f"/studies/{index}/arms/{arm_index}/name", raw.arms[arm_index].name
        )
    arms = tuple(_build_arm(arm, index, position) for position, arm in enumerate(raw.arms))
    return Study(raw.name, raw.unit, raw.layer, raw.salt, fallback, arms)


@dataclass(frozen=True, order=True)
class _ArmPosition:
    """Where an arm sits in a document; orders as the document does."""

    study_index: int
    arm_index: int

    @property
    def slots_pointer(self) -> str:
        return f"/studies/{self.study_index}/arms/{self.arm_index}/slots"


@dataclass(frozen=True)
class _PlacedArm:
    position: _ArmPosition
    layer: str
    slots: SlotRange


def _place_arms(studies: Sequence[Study]) -> list[_PlacedArm]:
    return [
        _PlacedArm(_ArmPosition(study_index, arm_index), study.layer, arm.slots)
        for study_index, study in enumerate(studies)
        for arm_index, arm in enumerate(study.arms)
    ]


def _find_first_overlap(
    arms: Sequence[_PlacedArm], group: Callable[[_PlacedArm], Hashable]
) -> _ArmPosition | None:
    """The position, first in document order, of an arm whose slots overlap another arm of its
    `group` (its study, or its layer).

    One sort by group and start, then one sweep holding the arm of the group that reaches
    furthest so far. An arm overlaps an earlier-starting one exactly when it starts before the
    furthest end seen, so it and the held arm are marked; an arm that replaces the held one
    without starting before its end overlaps neither it nor anything after it.
    """
    ordered = sorted(arms, key=lambda arm: (group(arm), arm.slots.start))
    first: _ArmPosition | None = None
    furthest: _PlacedArm | None = None
    for arm in ordered:
        if (
            furthest is not None
            and group(furthest) == group(arm)
            and arm.slots.start < furthest.slots.end
        ):
            candidates = [arm.position, furthest.position]
            if first is not None:
                candidates.append(first)
            first = min(candidates)
            if arm.slots.end > furthest.slots.end:
                furthest = arm
        else:
            furthest = arm
    return first


def _find_layer_mismatch(studies: Sequence[Study], member: Callable[[Study], object]) -> int | None:
    """The index of the first study whose `member` differs from the first study of its layer."""
    member_by_layer: dict[str, object] = {}
    for index, study in enumerate(studies):
        value = member(study)
        first_value = member_by_layer.setdefault(study.layer, value)
        if first_value != value:
            return index
    return None


def _escape_pointer_segment(segment: str) -> str:
    # `~` is escaped before `/`, so `~1` is not read back as an escaped `/`.
    return segment.replace("~", "~0").replace("/", "~1")


def _find_parameter_in_two_layers(studies: Sequence[Study]) -> str | None:
    layer_by_parameter: dict[str, str] = {}
    for study_index, study in enumerate(studies):
        for arm_index, arm in enumerate(study.arms):
            for name in arm.parameters:
                owner = layer_by_parameter.setdefault(name, study.layer)
                if owner != study.layer:
                    return (
                        f"/studies/{study_index}/arms/{arm_index}/parameters/"
                        f"{_escape_pointer_segment(name)}"
                    )
    return None


def _refuse_broken_layer_rules(studies: Sequence[Study]) -> None:
    """The layer rules, in the control plane's rule order (its rules 4, 6, 7, 8 and 9)."""
    index = _find_layer_mismatch(studies, lambda study: study.unit)
    if index is not None:
        raise MixedUnitsInLayerError(f"/studies/{index}/unit")
    arms = _place_arms(studies)
    position = _find_first_overlap(arms, lambda arm: arm.position.study_index)
    if position is not None:
        raise OverlappingArmsError(position.slots_pointer)
    index = _find_layer_mismatch(studies, lambda study: study.salt)
    if index is not None:
        raise MixedSaltsInLayerError(f"/studies/{index}/salt")
    # The arms of each study are disjoint by now, so every overlap within a layer is between
    # arms of two studies.
    position = _find_first_overlap(arms, lambda arm: arm.layer)
    if position is not None:
        raise OverlappingArmsInLayerError(position.slots_pointer)
    pointer = _find_parameter_in_two_layers(studies)
    if pointer is not None:
        raise ParameterInTwoLayersError(pointer)
