"""What the caller knows about a request, and the unit a study hashes for it.

Ids are used exactly as given: nothing here trims, lowercases or re-encodes them. Their canonical
form is the SDK runtime's contract, and normalising here would hide a mismatch between what was
served and what is replayed later.
"""

from __future__ import annotations

from dataclasses import dataclass

from triplecloud.evaluator.document import ChainFallback, Study, StudyUnit

_U32_MAX = 2**32 - 1


def _drop_empty_id(id_text: str | None) -> str | None:
    """An empty string counts as missing, so it never reaches the hash."""
    if id_text is None or not id_text:
        return None
    # A lone surrogate has no UTF-8 form, so it could be neither hashed nor put in a ticket.
    id_text.encode("utf-8")
    return id_text


@dataclass(frozen=True)
class SelectedUnit:
    """The unit a study hashes for one request, and its id."""

    unit: StudyUnit
    """Which unit was selected; with a chain it may be a later one than the study's own."""
    id: str
    """The id of the unit, never empty."""


@dataclass(frozen=True, init=False)
class RequestContext:
    """The facts about one request that a study can hash.

    Every field is optional; an absent field and the empty string both mean the context lacks it.
    """

    end_user_id: str | None
    end_user_org_id: str | None
    session_id: str | None
    trace_id: str | None
    call_sequence: int | None
    """The number of this LLM call within its trace, counted from 0."""

    def __init__(
        self,
        *,
        end_user_id: str | None = None,
        end_user_org_id: str | None = None,
        session_id: str | None = None,
        trace_id: str | None = None,
        call_sequence: int | None = None,
    ) -> None:
        """A context of the ids given; `None` and `""` both leave an id missing.

        Raises:
            ValueError: `call_sequence` is not an integer in `0..2**32`, or an id holds a lone
                surrogate (`UnicodeEncodeError`).

        """
        if call_sequence is not None and (
            type(call_sequence) is not int or not 0 <= call_sequence <= _U32_MAX
        ):
            message = f"a call sequence is an integer in 0..2**32, not {call_sequence!r}"
            raise ValueError(message)
        object.__setattr__(self, "end_user_id", _drop_empty_id(end_user_id))
        object.__setattr__(self, "end_user_org_id", _drop_empty_id(end_user_org_id))
        object.__setattr__(self, "session_id", _drop_empty_id(session_id))
        object.__setattr__(self, "trace_id", _drop_empty_id(trace_id))
        object.__setattr__(self, "call_sequence", call_sequence)

    def unit_id(self, unit: StudyUnit) -> str | None:
        """The id of `unit` in this context: the field of the same name, except that an
        `llm_request` is the trace id, `/`, and the decimal call sequence. `None` when a part is
        missing.
        """
        if unit is StudyUnit.END_USER:
            return self.end_user_id
        if unit is StudyUnit.END_USER_ORG:
            return self.end_user_org_id
        if unit is StudyUnit.SESSION:
            return self.session_id
        if unit is StudyUnit.TRACE:
            return self.trace_id
        if self.trace_id is None or self.call_sequence is None:
            return None
        return f"{self.trace_id}/{self.call_sequence}"

    def select_unit(self, study: Study) -> SelectedUnit | None:
        """The unit `study` hashes for this request.

        An exclude fallback tries only the study's unit; a chain tries its units in order, so the
        unit returned may be a later one than the study's own. `None` when no tried unit is
        present: the request is left out of the study.
        """
        candidates = (
            study.fallback.units if isinstance(study.fallback, ChainFallback) else (study.unit,)
        )
        for candidate in candidates:
            unit_id = self.unit_id(candidate)
            if unit_id is not None:
                return SelectedUnit(candidate, unit_id)
        return None
