"""What the runtime writes into OpenTelemetry, received by in-memory exporters: exposures and
defaulted parameters as span events, the stamps of an LLM call span, the ticket that did not fit
in Baggage, and evaluation results as log records.
"""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

import pytest
from opentelemetry import trace
from opentelemetry.context import get_current
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.logs.export import InMemoryLogRecordExporter, SimpleLogRecordProcessor

from tests.sdk.support import (
    ENVIRONMENT,
    EXPIRES_AT,
    NOW,
    SDK_KEY,
    WORKSPACE_ID,
    Spans,
    StubDelivery,
    TestSigner,
    events_named,
    full,
    key_list_body,
    payload,
    read_now,
)
from triplecloud.evaluator import EvaluatedConfig
from triplecloud.sdk import (
    EvaluationResult,
    Parameter,
    Runtime,
    RuntimeOptions,
    TraceId,
    TraceIdentity,
)
from triplecloud.sdk.delivery import BundleDelivery, DeliveryOptions
from triplecloud.sdk.telemetry import attributes
from triplecloud.sdk.trace import MAX_BAGGAGE_TICKET_BYTES

if TYPE_CHECKING:
    from collections.abc import Iterator

CONFIG = "support-agent"
# A session study on `tone` whose one arm takes every slot, a call study on `temperature` whose
# one arm takes every slot, and `model`, which no study overrides.
DOCUMENT = """{
    "parameters": {"tone": "long", "temperature": 0.2, "model": "base", "max_tokens": "many"},
    "studies": [
        {"name": "tone", "unit": "session", "layer": "writer", "salt": "tone-v1",
         "fallback": {"exclude": true},
         "arms": [{"name": "short", "slots": [0, 10000], "parameters": {"tone": "short"}}]},
        {"name": "per-call", "unit": "llm_request", "layer": "calls", "salt": "calls-v1",
         "fallback": {"exclude": true},
         "arms": [{"name": "hot", "slots": [0, 10000], "parameters": {"temperature": 1.5}}]}
    ]
}"""
# The hex SHA-256 of `<workspace>:<unit>:<id>` for the stub's workspace, the Rust SDK's
# constants.
SESSION_4_CONTEXT_ID = "7256bc6c7e70b968b4eb0136b7e7a503bdfbe8ea33fad25a4a88e9b823a33c91"
FIRST_CALL_CONTEXT_ID = "f60fb93b3f4457322bcf7822c45cb54cffaadfb80ec38c9738251ca3b5c0df73"
TRACE_ID = TraceId.from_hex("1" * 32)
SIGNER = TestSigner("k1", 1)


@pytest.fixture
def service() -> Iterator[StubDelivery]:
    stub = StubDelivery(key_list_body(SIGNER))
    stub.script([full(SIGNER.sign(payload(5, DOCUMENT)), "e5")])
    yield stub
    stub.stop()


def test_an_arm_is_exposed_once_per_trace_and_a_per_call_arm_once_per_call(
    service: StubDelivery,
) -> None:
    runtime = Runtime(service.start_delivery())
    spans = Spans()
    scope = runtime.join_trace(TraceIdentity(TRACE_ID, session_id="session-4"))
    tone = Parameter("tone", str, "")
    temperature = Parameter("temperature", float, 0.0)
    model = Parameter("model", str, "")

    def first_call() -> None:
        call = scope.begin_call(CONFIG)
        call.stamp_span()
        assert call.read(tone).value == "short"
        assert call.read(tone).value == "short"
        assert call.read(temperature).value == 1.5
        assert call.read(model).value == "base"

    def second_call() -> None:
        call = scope.begin_call(CONFIG)
        assert call.read(tone).value == "short"
        assert call.read(temperature).value == 1.5

    spans.run_in_span("first", first_call)
    spans.run_in_span("second", second_call)

    exposures = events_named(spans.finished("first"), "feature_flag.evaluation")
    # Tone once, per-call once, model never.
    assert len(exposures) == 2
    expected = [
        ("support-agent/tone", "short", "session", "assigned", SESSION_4_CONTEXT_ID),
        ("support-agent/per-call", "hot", "llm_request", "assigned", FIRST_CALL_CONTEXT_ID),
    ]
    for exposure, (key, variant, unit, reason, context_id) in zip(exposures, expected, strict=True):
        assert exposure[attributes.FEATURE_FLAG_KEY] == key
        assert exposure[attributes.FEATURE_FLAG_VARIANT] == variant
        assert exposure[attributes.UNIT] == unit
        assert exposure[attributes.STUDY_REASON] == reason
        assert exposure[attributes.FEATURE_FLAG_CONTEXT_ID] == context_id
        assert exposure[attributes.FEATURE_FLAG_PROVIDER] == "triplecloud"
        assert exposure[attributes.FEATURE_FLAG_VERSION] == "v5"
        assert exposure[attributes.BUNDLE_SERIAL] == 5
        # The raw unit id never leaves the process.
        assert all("session-4" not in str(value) for value in exposure.values())
    # The second call is a unit of its own for the per-call study, so it is exposed again; the
    # session study is exposed once per trace.
    second_exposures = events_named(spans.finished("second"), "feature_flag.evaluation")
    assert len(second_exposures) == 1
    assert second_exposures[0][attributes.FEATURE_FLAG_KEY] == "support-agent/per-call"
    assert second_exposures[0][attributes.FEATURE_FLAG_CONTEXT_ID] != FIRST_CALL_CONTEXT_ID


def test_a_call_in_a_baseline_arm_that_overrides_nothing_is_exposed() -> None:
    # `control` holds all slots but the last, so the session lands in it.
    document = """{
        "parameters": {"tone": "long"},
        "studies": [
            {"name": "tone", "unit": "session", "layer": "writer", "salt": "tone-v1",
             "fallback": {"exclude": true},
             "arms": [
                {"name": "control", "slots": [0, 9999], "parameters": {}},
                {"name": "short", "slots": [9999, 10000], "parameters": {"tone": "short"}}
             ]}
        ]
    }"""
    stub = StubDelivery(key_list_body(SIGNER))
    stub.script([full(SIGNER.sign(payload(5, document)), "e5")])
    try:
        runtime = Runtime(stub.start_delivery())
        spans = Spans()
        scope = runtime.join_trace(TraceIdentity(TRACE_ID, session_id="session-4"))

        def call() -> None:
            decision = scope.begin_call(CONFIG)
            served = decision.served
            assert isinstance(served, EvaluatedConfig)
            assert served.studies[0].arm_name == "control"
            assert decision.read(Parameter("tone", str, "")).value == "long"
            decision.read(Parameter("unrelated", int, 0))

        spans.run_in_span("call", call)
    finally:
        stub.stop()

    exposures = events_named(spans.finished("call"), "feature_flag.evaluation")
    assert len(exposures) == 1
    assert exposures[0][attributes.FEATURE_FLAG_VARIANT] == "control"
    assert exposures[0][attributes.FEATURE_FLAG_CONTEXT_ID] == SESSION_4_CONTEXT_ID


def test_an_arm_kept_by_the_session_ticket_is_exposed_as_from_ticket(
    service: StubDelivery,
) -> None:
    runtime = Runtime(service.start_delivery())
    spans = Spans()
    tone = Parameter("tone", str, "")
    first = runtime.join_trace(TraceIdentity(TRACE_ID, session_id="session-4"))
    first.begin_call(CONFIG)
    next_turn = runtime.join_trace(
        TraceIdentity(TraceId.from_hex("2" * 32), session_id="session-4", ticket=first.ticket)
    )

    spans.run_in_span("turn", lambda: next_turn.begin_call(CONFIG).read(tone))

    exposures = events_named(spans.finished("turn"), "feature_flag.evaluation")
    assert len(exposures) == 1
    assert exposures[0][attributes.STUDY_REASON] == "from_ticket"
    assert exposures[0][attributes.FEATURE_FLAG_CONTEXT_ID] == SESSION_4_CONTEXT_ID


def test_a_default_served_for_a_reason_worth_seeing_is_recorded_with_it(
    service: StubDelivery,
) -> None:
    runtime = Runtime(service.start_delivery())
    spans = Spans()
    scope = runtime.join_trace(TraceIdentity(TRACE_ID))

    def calls() -> None:
        call = scope.begin_call(CONFIG)
        # The document says "many"; the code declares a number.
        assert call.read(Parameter("max_tokens", int, 256)).value == 256
        assert call.read(Parameter("unset", int, 1)).value == 1
        other = scope.begin_call("unknown-agent")
        assert other.read(Parameter("tone", str, "")).value == ""

    spans.run_in_span("call", calls)

    defaulted = [
        (
            event[attributes.CONFIG_NAME],
            event[attributes.PARAMETER_NAME],
            event[attributes.PARAMETER_REASON],
        )
        for event in events_named(spans.finished("call"), "tc.parameter.defaulted")
    ]
    assert defaulted == [
        (CONFIG, "max_tokens", "override_mismatch"),
        ("unknown-agent", "tone", "not_in_bundle"),
    ]


def test_an_llm_call_span_is_stamped_with_what_the_call_was_served(
    service: StubDelivery,
) -> None:
    runtime = Runtime(service.start_delivery())
    spans = Spans()
    scope = runtime.join_trace(TraceIdentity(TRACE_ID))

    for name in ("first", "second"):
        spans.run_in_span(name, lambda: scope.begin_call(CONFIG).stamp_span())

    stamps = dict(spans.finished("second").attributes or {})
    assert stamps == {
        attributes.CONFIG_NAME: CONFIG,
        attributes.CONFIG_VERSION: "v5",
        attributes.BUNDLE_SERIAL: 5,
        attributes.ROLLOUT_STAGE: ENVIRONMENT,
        attributes.LIMIT_STEP: 2,
        attributes.KILLED: False,
        attributes.BUNDLE_EXPIRED: False,
        attributes.SAFE_MODE: False,
    }


def test_a_call_in_safe_mode_is_stamped_without_a_bundle() -> None:
    runtime = Runtime(
        BundleDelivery.start(
            DeliveryOptions(
                "http://127.0.0.1:9", SDK_KEY, WORKSPACE_ID, ENVIRONMENT, clock=read_now
            )
        )
    )
    spans = Spans()
    scope = runtime.join_trace(TraceIdentity(TRACE_ID))

    def call() -> None:
        decision = scope.begin_call(CONFIG)
        decision.stamp_span()
        decision.read(Parameter("tone", str, ""))

    spans.run_in_span("call", call)

    span = spans.finished("call")
    assert dict(span.attributes or {}) == {
        attributes.CONFIG_NAME: CONFIG,
        attributes.LIMIT_STEP: 1,
        attributes.KILLED: False,
        attributes.SAFE_MODE: True,
    }
    # Safe mode is in the stamps and the status; a read records nothing more.
    assert not span.events


def test_a_bundle_held_past_its_expiry_is_stamped_expired_and_still_served(
    service: StubDelivery,
) -> None:
    instants = [NOW]
    runtime = Runtime(service.start_delivery(clock=lambda: instants[-1]))
    spans = Spans()
    scope = runtime.join_trace(TraceIdentity(TRACE_ID))
    # A day past every test bundle's expiry.
    instants.append(EXPIRES_AT + timedelta(days=1))

    def late_call() -> float:
        call = scope.begin_call(CONFIG)
        call.stamp_span()
        return call.read(Parameter("temperature", float, 0.0)).value

    assert spans.run_in_span("late", late_call) == 1.5
    assert (spans.finished("late").attributes or {})[attributes.BUNDLE_EXPIRED] is True


def test_a_ticket_too_large_for_baggage_is_recorded_on_the_span(service: StubDelivery) -> None:
    runtime = Runtime(service.start_delivery())
    spans = Spans()
    scope = runtime.join_trace(TraceIdentity(TRACE_ID, ticket="t" * (MAX_BAGGAGE_TICKET_BYTES + 1)))

    spans.run_in_span("handoff", lambda: scope.context_with_ticket(get_current()))
    spans.run_in_span(
        "no-ticket",
        lambda: runtime.join_trace(TraceIdentity(TraceId.from_hex("3" * 32))).context_with_ticket(),
    )

    assert (spans.finished("handoff").attributes or {})[attributes.TICKET_PROPAGATED] is False
    assert attributes.TICKET_PROPAGATED not in (spans.finished("no-ticket").attributes or {})


def test_an_evaluation_result_is_a_log_record_tied_to_the_current_span(
    service: StubDelivery,
) -> None:
    logs = InMemoryLogRecordExporter()
    logger_provider = LoggerProvider()
    logger_provider.add_log_record_processor(SimpleLogRecordProcessor(logs))
    runtime = Runtime(
        service.start_delivery(),
        RuntimeOptions(evaluation_logger=logger_provider.get_logger("triplecloud")),
    )
    spans = Spans()

    def judge() -> trace.SpanContext:
        runtime.record_evaluation(
            EvaluationResult(
                "helpfulness", score=0.8, label="pass", explanation="answered the question"
            )
        )
        runtime.record_evaluation(EvaluationResult("toxicity"))
        return trace.get_current_span().get_span_context()

    span_context = spans.run_in_span("judged", judge)

    records = [exported.log_record for exported in logs.get_finished_logs()]
    assert len(records) == 2
    assert records[0].event_name == "gen_ai.evaluation.result"
    assert dict(records[0].attributes or {}) == {
        attributes.EVALUATION_NAME: "helpfulness",
        attributes.EVALUATION_SCORE_VALUE: 0.8,
        attributes.EVALUATION_SCORE_LABEL: "pass",
        attributes.EVALUATION_EXPLANATION: "answered the question",
    }
    assert records[0].trace_id == span_context.trace_id
    assert records[0].span_id == span_context.span_id
    assert dict(records[1].attributes or {}) == {attributes.EVALUATION_NAME: "toxicity"}


def test_without_a_span_or_a_logger_the_decision_still_applies(service: StubDelivery) -> None:
    runtime = Runtime(service.start_delivery())
    scope = runtime.join_trace(TraceIdentity(TRACE_ID))

    call = scope.begin_call(CONFIG)
    call.stamp_span()
    runtime.record_evaluation(EvaluationResult("helpfulness", score=1.0))

    assert call.read(Parameter("temperature", float, 0.0)).value == 1.5
