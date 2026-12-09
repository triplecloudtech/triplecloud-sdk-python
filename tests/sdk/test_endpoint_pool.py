"""A call's endpoint pool and retry budget, read from the bundle: the region filter, a retry sent
elsewhere after a failure, a model without a pool, and a retry storm the budget denies, with what
each stamps on the call's span.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests.sdk.support import (
    CONFIG,
    Spans,
    StubDelivery,
    TestSigner,
    full,
    key_list_body,
    payload,
)
from triplecloud.sdk import (
    EndpointAnswered,
    EndpointFailed,
    NoEndpointAvailableError,
    QuotaReport,
    RetryBudgetSpentError,
    Runtime,
    TraceId,
    TraceIdentity,
)
from triplecloud.sdk.telemetry import attributes

if TYPE_CHECKING:
    from collections.abc import Iterator

SIGNER = TestSigner("k1", 1)
# `fast` has an endpoint per region and one in none; `closed` has none enabled. The replica may
# use `eu` only. The budget allows one retry per window without successes, and none per success.
DOCUMENT = """{
    "parameters": {
        "tc.endpoints": {
            "fast": [
                {"id": "openai-us", "region": "us"},
                {"id": "openai-eu", "region": "eu", "weight": 3},
                {"id": "azure-any"}
            ],
            "closed": [{"id": "off", "enabled": false}]
        },
        "tc.region": ["eu"],
        "tc.retry_budget": {"ratio": 0.0, "min_retries_per_second": 0.1}
    },
    "studies": []
}"""
ALLOWED = ("openai-eu", "azure-any")


@pytest.fixture
def runtime() -> Iterator[Runtime]:
    service = StubDelivery(key_list_body(SIGNER))
    service.script([full(SIGNER.sign(payload(5, DOCUMENT)), "e5")])
    with service.start_delivery() as delivery:
        yield Runtime(delivery)
    service.stop()


def trace(seed: int) -> TraceId:
    return TraceId.from_bytes(bytes([seed]) * 16)


def test_a_call_is_sent_within_its_region_and_a_retry_elsewhere_after_a_failure(
    runtime: Runtime,
) -> None:
    spans = Spans()
    call = runtime.join_trace(TraceIdentity(trace(1))).begin_call(CONFIG)

    def choose_twice() -> tuple[str | None, str | None]:
        first = call.choose_endpoint("fast")
        assert first is not None
        call.report_endpoint(first, EndpointFailed(503))
        return first, call.choose_endpoint("fast", [first])

    first, retry = spans.run_in_span("llm", choose_twice)

    assert first in ALLOWED
    assert retry in ALLOWED
    assert first != retry
    assert spans.stamps("llm")[attributes.ENDPOINT_ID] == retry

    # The failed endpoint stays ejected for the next call of another trace; it answers once
    # ejected endpoints are all that is left.
    next_call = runtime.join_trace(TraceIdentity(trace(2))).begin_call(CONFIG)
    assert all(next_call.choose_endpoint("fast") == retry for _ in range(20))
    assert retry is not None
    next_call.report_endpoint(retry, EndpointFailed())
    both_ejected = next_call.choose_endpoint("fast")
    assert both_ejected in ALLOWED
    next_call.report_endpoint(both_ejected, EndpointAnswered(QuotaReport()))


def test_a_model_without_a_pool_uses_the_callers_client_and_an_empty_pool_is_an_error(
    runtime: Runtime,
) -> None:
    call = runtime.join_trace(TraceIdentity(trace(1))).begin_call(CONFIG)

    assert call.choose_endpoint("slow") is None
    with pytest.raises(NoEndpointAvailableError) as refused:
        call.choose_endpoint("closed")
    assert refused.value.model == "closed"


def test_the_retry_budget_denies_a_storm_and_stamps_the_denial(runtime: Runtime) -> None:
    spans = Spans()
    call = runtime.join_trace(TraceIdentity(trace(1))).begin_call(CONFIG)

    def is_retry_allowed() -> bool:
        try:
            call.try_retry()
        except RetryBudgetSpentError:
            return False
        return True

    outcomes = spans.run_in_span("storm", lambda: [is_retry_allowed() for _ in range(50)])

    # The bundle's budget: 0.1 retries per second over the window, and nothing per success.
    assert outcomes == [True] + [False] * 49
    assert spans.stamps("storm")[attributes.RETRY_DENIED] is True
    # The budget is the replica's: another trace finds it spent too.
    with pytest.raises(RetryBudgetSpentError):
        runtime.join_trace(TraceIdentity(trace(2))).begin_call(CONFIG).try_retry()
