"""Token buckets, run guards and tool modes, read from the bundle: a bucket refusing and refilling,
each guard tripping with what it stamps, the cost of a call, and each tool mode.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import pytest

from tests.sdk.support import (
    CONFIG,
    Spans,
    StubDelivery,
    TestSigner,
    events_named,
    full,
    key_list_body,
    payload,
)
from triplecloud.sdk import (
    Guard,
    GuardTrippedError,
    LimitKind,
    RateLimitedError,
    RetryBudgetSpentError,
    RetryGuardTrippedError,
    Runtime,
    ToolDecision,
    TraceId,
    TraceIdentity,
    Usage,
)
from triplecloud.sdk.telemetry import EXPOSURE_EVENT, attributes

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

SIGNER = TestSigner("k1", 1)
PRICED = """
    "tc.prices": {
        "gpt-x": {"input_usd_per_million": 2.0, "output_usd_per_million": 8.0},
        "gpt-y": {
            "input_usd_per_million": 1.0,
            "output_usd_per_million": 1.0,
            "cached_input_usd_per_million": 0.0
        }
    }"""


@pytest.fixture
def start_runtime() -> Iterator[Callable[[str], Runtime]]:
    """Starts a runtime whose first poll brings a bundle of the given document."""
    services: list[StubDelivery] = []

    def start(document: str) -> Runtime:
        service = StubDelivery(key_list_body(SIGNER))
        services.append(service)
        service.script([full(SIGNER.sign(payload(5, document)), "e5")])
        return Runtime(service.start_delivery())

    yield start
    for service in services:
        service.stop()


def document(parameters: str) -> str:
    return f'{{"parameters": {parameters}, "studies": []}}'


def trace(seed: int) -> TraceId:
    return TraceId.from_bytes(bytes([seed]) * 16)


def test_a_bucket_refuses_a_call_it_has_no_room_for_and_refills(
    start_runtime: Callable[[str], Runtime],
) -> None:
    # 600,000 tokens a minute refill 10 a millisecond.
    runtime = start_runtime(
        document('{"tc.rate_limits": {"fast": {"interactive": {"tokens_per_minute": 600000}}}}')
    )
    call = runtime.join_trace(TraceIdentity(trace(1))).begin_call(CONFIG)

    grant = call.take_capacity("fast", "interactive", 600_000)
    with pytest.raises(RateLimitedError) as refused:
        call.take_capacity("fast", "interactive", 600_000)
    assert refused.value.model == "fast"
    assert refused.value.priority == "interactive"
    assert refused.value.limit is LimitKind.TOKENS
    retry_after = refused.value.retry_after_seconds
    assert retry_after is not None
    assert 0 < retry_after <= 60
    with pytest.raises(RateLimitedError) as beyond_the_limit:
        call.take_capacity("fast", "interactive", 600_001)
    assert beyond_the_limit.value.retry_after_seconds is None
    # Another class, and a model without limits, are not this bucket.
    call.settle_capacity(call.take_capacity("fast", "batch", 600_000), 600_000)
    call.settle_capacity(call.take_capacity("slow", "interactive", 2**64 - 1), 2**64 - 1)

    time.sleep(0.02)
    call.settle_capacity(call.take_capacity("fast", "interactive", 100), 100)

    # The first call used a tenth of its estimate: the rest is back for the next trace's calls.
    call.settle_capacity(grant, 60_000)
    next_call = runtime.join_trace(TraceIdentity(trace(2))).begin_call(CONFIG)
    next_call.settle_capacity(next_call.take_capacity("fast", "interactive", 500_000), 500_000)


def test_the_steps_guard_refuses_the_call_past_it_and_stamps_it(
    start_runtime: Callable[[str], Runtime],
) -> None:
    runtime = start_runtime(document('{"tc.guards": {"max_steps": 2}}'))
    spans = Spans()
    scope = runtime.join_trace(TraceIdentity(trace(1)))

    assert scope.begin_call(CONFIG).call_sequence == 0
    assert scope.begin_call(CONFIG).call_sequence == 1

    def third_call() -> None:
        with pytest.raises(GuardTrippedError) as refused:
            scope.begin_call(CONFIG)
        assert refused.value.guard is Guard.STEPS

    spans.run_in_span("third", third_call)

    assert spans.stamps("third")[attributes.GUARD_TRIPPED] == "max_steps"
    # A refused call takes no number: the guard stays tripped, and the trace's steps stay two.
    with pytest.raises(GuardTrippedError):
        scope.begin_call(CONFIG)
    # A config the bundle does not hold has no guards.
    assert scope.begin_call("unknown-agent").call_sequence == 2
    assert runtime.join_trace(TraceIdentity(trace(2))).begin_call(CONFIG).call_sequence == 0


def test_the_retries_guard_refuses_a_calls_retry_past_it_and_stamps_it(
    start_runtime: Callable[[str], Runtime],
) -> None:
    runtime = start_runtime(
        document(
            """{
                "tc.guards": {"max_retries_per_call": 2},
                "tc.retry_budget": {"ratio": 0.0, "min_retries_per_second": 100.0}
            }"""
        )
    )
    spans = Spans()
    scope = runtime.join_trace(TraceIdentity(trace(1)))
    call = scope.begin_call(CONFIG)

    def retry_three_times() -> None:
        call.try_retry()
        call.try_retry()
        with pytest.raises(RetryGuardTrippedError) as denied:
            call.try_retry()
        assert denied.value.guard is Guard.RETRIES_PER_CALL

    spans.run_in_span("call", retry_three_times)

    stamps = spans.stamps("call")
    assert stamps[attributes.GUARD_TRIPPED] == "max_retries_per_call"
    assert attributes.RETRY_DENIED not in stamps
    # The next call of the trace has retries of its own.
    scope.begin_call(CONFIG).try_retry()


def test_a_retry_the_budget_denies_is_not_counted_against_the_guard(
    start_runtime: Callable[[str], Runtime],
) -> None:
    runtime = start_runtime(
        document(
            """{
                "tc.guards": {"max_retries_per_call": 1},
                "tc.retry_budget": {"ratio": 0.0, "min_retries_per_second": 0.0}
            }"""
        )
    )
    call = runtime.join_trace(TraceIdentity(trace(1))).begin_call(CONFIG)

    for _ in range(3):
        with pytest.raises(RetryBudgetSpentError):
            call.try_retry()


def test_the_run_cost_guard_trips_on_the_cost_the_trace_reported(
    start_runtime: Callable[[str], Runtime],
) -> None:
    runtime = start_runtime(document(f'{{"tc.guards": {{"max_run_cost_usd": 0.01}}, {PRICED}}}'))
    spans = Spans()
    scope = runtime.join_trace(TraceIdentity(trace(1)))
    call = scope.begin_call(CONFIG)

    # 1,000 input and 1,000 output tokens of gpt-x: 0.002 + 0.008.
    cost = spans.run_in_span("call", lambda: call.record_usage(Usage("gpt-x", 1_000, 1_000)))

    assert cost == 0.01
    stamps = spans.stamps("call")
    assert stamps[attributes.COST_USD] == 0.01
    assert attributes.PRICE_UNKNOWN not in stamps
    with pytest.raises(GuardTrippedError) as refused:
        scope.begin_call(CONFIG)
    assert refused.value.guard is Guard.RUN_COST
    # The guard is the trace's: another trace of the agent begins.
    runtime.join_trace(TraceIdentity(trace(2))).begin_call(CONFIG)


def test_a_model_without_a_price_costs_nothing_and_says_so(
    start_runtime: Callable[[str], Runtime],
) -> None:
    runtime = start_runtime(
        document(f'{{"tc.guards": {{"max_run_cost_usd": 0.000001}}, {PRICED}}}')
    )
    spans = Spans()
    scope = runtime.join_trace(TraceIdentity(trace(1)))
    call = scope.begin_call(CONFIG)

    costs = spans.run_in_span(
        "call",
        lambda: (
            call.record_usage(Usage("gpt-unknown", 1_000_000, 1_000_000)),
            call.record_usage(Usage("gpt-y", 0, 0, cached_input_tokens=1_000_000)),
        ),
    )

    assert costs == (None, 0.0)
    assert spans.stamps("call")[attributes.PRICE_UNKNOWN] is True
    scope.begin_call(CONFIG)


def test_the_hourly_cost_guard_trips_for_the_agent_across_its_traces(
    start_runtime: Callable[[str], Runtime],
) -> None:
    runtime = start_runtime(document(f'{{"tc.guards": {{"max_hourly_cost_usd": 0.02}}, {PRICED}}}'))
    spans = Spans()
    for seed in (1, 2):
        call = runtime.join_trace(TraceIdentity(trace(seed))).begin_call(CONFIG)
        call.record_usage(Usage("gpt-x", 1_000, 1_000))
    scope = runtime.join_trace(TraceIdentity(trace(3)))

    def third_trace() -> None:
        with pytest.raises(GuardTrippedError) as refused:
            scope.begin_call(CONFIG)
        assert refused.value.guard is Guard.HOURLY_COST

    spans.run_in_span("call", third_trace)

    assert spans.stamps("call")[attributes.GUARD_TRIPPED] == "max_hourly_cost_usd"
    # The cost is the agent's: another agent on the replica begins.
    scope.begin_call("unknown-agent")


def test_each_tool_mode_decides_what_the_adapter_does(
    start_runtime: Callable[[str], Runtime],
) -> None:
    runtime = start_runtime(
        document('{"tc.tool_modes": {"search": "live", "payments": "stub", "files": "read_only"}}')
    )
    scope = runtime.join_trace(TraceIdentity(trace(1)))
    call = scope.begin_call(CONFIG)

    assert call.decide_tool("search", is_read_only=False) is ToolDecision.RUN
    assert call.decide_tool("payments", is_read_only=True) is ToolDecision.USE_RECORDED_OUTPUT
    assert call.decide_tool("files", is_read_only=True) is ToolDecision.RUN
    assert call.decide_tool("files", is_read_only=False) is ToolDecision.REFUSE
    assert call.decide_tool("calendar", is_read_only=False) is ToolDecision.RUN
    # A config the bundle does not hold runs every tool live.
    unknown = scope.begin_call("unknown-agent")
    assert unknown.decide_tool("payments", is_read_only=False) is ToolDecision.RUN


def test_a_study_of_the_guards_records_its_exposure_when_the_call_begins(
    start_runtime: Callable[[str], Runtime],
) -> None:
    runtime = start_runtime(
        """{
            "parameters": {},
            "studies": [
                {"name": "short-runs", "unit": "session", "layer": "guards", "salt": "guards-v1",
                 "fallback": {"exclude": true},
                 "arms": [{"name": "one-step", "slots": [0, 10000],
                           "parameters": {"tc.guards": {"max_steps": 1}}}]}
            ]
        }"""
    )
    spans = Spans()
    scope = runtime.join_trace(TraceIdentity(trace(1), session_id="session-1"))

    spans.run_in_span("call", lambda: scope.begin_call(CONFIG))

    exposures = events_named(spans.finished("call"), EXPOSURE_EVENT)
    assert [exposure[attributes.FEATURE_FLAG_KEY] for exposure in exposures] == [
        "support-agent/short-runs"
    ]
    with pytest.raises(GuardTrippedError) as refused:
        scope.begin_call(CONFIG)
    assert refused.value.guard is Guard.STEPS
