"""What the runtime writes into the customer's OpenTelemetry signals.

M6 analyses what each call was served from them without evaluating anything again: exposures and
stamps on the current span, and evaluation results as log records.

Spans are the current span of the OpenTelemetry context: with no tracer provider installed, every
write is a no-op and the decision still applies. Evaluation results go to the logger given in
`RuntimeOptions(evaluation_logger=...)`, as the Rust SDK's do.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

from opentelemetry import context, trace
from opentelemetry.logs import LogRecord

from triplecloud.sdk.telemetry import attributes

if TYPE_CHECKING:
    from collections.abc import Mapping

    from opentelemetry.logs import Logger
    from opentelemetry.util.types import AttributeValue

EXPOSURE_EVENT = "feature_flag.evaluation"
"""The name of an exposure event."""
PROVIDER_NAME = "triplecloud"
"""The provider name every exposure carries."""
DEFAULTED_PARAMETER_EVENT = "tc.parameter.defaulted"
"""The name of the event recording a parameter served its default for a reason worth seeing."""
EVALUATION_RESULT_EVENT = "gen_ai.evaluation.result"
"""The event name of an evaluation result log record."""

__all__ = [
    "DEFAULTED_PARAMETER_EVENT",
    "EVALUATION_RESULT_EVENT",
    "EXPOSURE_EVENT",
    "PROVIDER_NAME",
    "EvaluationResult",
    "attributes",
    "exposure_context_id",
]


def exposure_context_id(workspace_id: str, unit: str, unit_id: str) -> str:
    """The id an exposure groups its unit by.

    It is the lowercase hex SHA-256 of the UTF-8 text `<workspace id>:<unit type>:<unit id>`.
    The raw unit id, an end user's id among them, never leaves the process.
    `test-vectors/runtime/units.json` pins it.
    """
    return hashlib.sha256(f"{workspace_id}:{unit}:{unit_id}".encode()).hexdigest()


def add_span_event(name: str, event_attributes: Mapping[str, AttributeValue]) -> None:
    """Add an event to the current span."""
    trace.get_current_span().add_event(name, dict(event_attributes))


def set_span_attributes(span_attributes: Mapping[str, AttributeValue]) -> None:
    """Set attributes on the current span."""
    trace.get_current_span().set_attributes(dict(span_attributes))


@dataclass(frozen=True)
class EvaluationResult:
    """One evaluation of an LLM call's output, as the generative AI semantic conventions record
    it.
    """

    name: str
    """The evaluation."""
    score: float | None = None
    """The score."""
    label: str | None = None
    """The label of the score, such as `pass`."""
    explanation: str | None = None
    """Why the evaluation scored as it did."""


def emit_evaluation(logger: Logger, evaluation: EvaluationResult) -> None:
    """Emit `evaluation` through `logger` as a `gen_ai.evaluation.result` log record tied to the
    current span.
    """
    record_attributes: dict[str, AttributeValue] = {attributes.EVALUATION_NAME: evaluation.name}
    if evaluation.score is not None:
        record_attributes[attributes.EVALUATION_SCORE_VALUE] = evaluation.score
    if evaluation.label is not None:
        record_attributes[attributes.EVALUATION_SCORE_LABEL] = evaluation.label
    if evaluation.explanation is not None:
        record_attributes[attributes.EVALUATION_EXPLANATION] = evaluation.explanation
    logger.emit(
        LogRecord(
            context=context.get_current(),
            event_name=EVALUATION_RESULT_EVENT,
            attributes=record_attributes,
        )
    )
