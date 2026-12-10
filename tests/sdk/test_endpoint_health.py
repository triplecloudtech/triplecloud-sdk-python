"""The replica's endpoint health and retry window on their own clock: weighted draws, quota,
regions, ejection and its doubling, retries elsewhere, and the retry budget.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

import pytest

from triplecloud.sdk.parameters import Endpoint, RetryBudget
from triplecloud.sdk.pool import (
    BASE_EJECTION_SECONDS,
    MAX_EJECTION_SECONDS,
    RETRY_BUDGET_WINDOW_SECONDS,
    EndpointAnswered,
    EndpointFailed,
    EndpointHealth,
    NoEndpointAvailableError,
    QuotaReport,
    RetryWindow,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

SECOND_NS = 1_000_000_000
MILLISECOND_NS = 1_000_000
START_NS = 1_000 * SECOND_NS
BASE_EJECTION_NS = BASE_EJECTION_SECONDS * SECOND_NS
PAIR = (Endpoint(id="a"), Endpoint(id="b"))


def endpoint(endpoint_id: str, weight: int, region: str | None = None) -> Endpoint:
    return Endpoint(id=endpoint_id, weight=weight, region=region)


def quota(remaining: int, limit: int) -> EndpointAnswered:
    return EndpointAnswered(QuotaReport(remaining_requests=remaining, limit_requests=limit))


def tally(  # noqa: PLR0913 - every input of a choice, as the tests vary them
    health: EndpointHealth,
    endpoints: Sequence[Endpoint],
    *,
    regions: Sequence[str] = (),
    tried: Sequence[str] = (),
    now_ns: int = START_NS,
    draw_range: int = 2,
) -> Counter[str]:
    """The ids chosen for draw pairs `(first, second)` over every value below `draw_range`."""
    return Counter(
        health.choose(
            "fast", endpoints, regions=regions, tried=tried, now_ns=now_ns, draws=(first, second)
        ).id
        for first in range(draw_range)
        for second in range(draw_range)
    )


def test_with_no_reports_both_draws_count_and_the_first_wins_ties_so_weights_set_the_share() -> (
    None
):
    # Draw values 0..4 cover the total weight once: a holds 0..3 and b holds 3.
    chosen = tally(EndpointHealth(), [endpoint("a", 3), endpoint("b", 1)], draw_range=4)

    # Ties keep the first draw, so the share is the first draw's: 3 of 4 for a.
    assert chosen == Counter({"a": 12, "b": 4})


def test_the_draw_with_more_quota_left_wins() -> None:
    health = EndpointHealth()
    health.report("a", quota(10, 100), START_NS)
    health.report("b", quota(90, 100), START_NS)

    # The second draw always differs from the first, so every choice compares a with b.
    assert tally(health, PAIR) == Counter({"b": 4})


@pytest.mark.parametrize(
    ("report", "expected"),
    [
        (QuotaReport(), QuotaReport()),
        (
            QuotaReport(
                remaining_requests=50, limit_requests=100, remaining_tokens=10, limit_tokens=100
            ),
            QuotaReport(remaining_requests=1, limit_requests=10),
        ),
        (
            QuotaReport(remaining_tokens=30, limit_tokens=0, remaining_requests=3),
            QuotaReport(),
        ),
        (QuotaReport(remaining_requests=200, limit_requests=100), QuotaReport()),
    ],
)
def test_the_remaining_share_is_the_smaller_known_one_and_whole_when_none_is_known(
    report: QuotaReport, expected: QuotaReport
) -> None:
    share = report.remaining_share()
    expected_share = expected.remaining_share()

    assert not share < expected_share
    assert not expected_share < share


def test_the_remaining_share_is_exact_at_sizes_a_float_would_round() -> None:
    limit = 1 << 60
    almost = QuotaReport(remaining_tokens=limit - 1, limit_tokens=limit).remaining_share()

    assert almost < QuotaReport(remaining_tokens=limit, limit_tokens=limit).remaining_share()


def test_disabled_zero_weight_and_other_region_endpoints_are_never_chosen() -> None:
    endpoints = [
        Endpoint(id="disabled", weight=5, enabled=False),
        endpoint("zero", 0),
        endpoint("west", 5, "us-west"),
        endpoint("east", 1, "us-east"),
        endpoint("anywhere", 1),
    ]

    chosen = tally(EndpointHealth(), endpoints, regions=["us-east"], draw_range=4)

    assert sorted(chosen) == ["anywhere", "east"]


def test_a_pool_with_nothing_usable_is_an_error() -> None:
    endpoints = [endpoint("west", 1, "us-west"), endpoint("zero", 0)]

    with pytest.raises(NoEndpointAvailableError) as refused:
        EndpointHealth().choose(
            "fast", endpoints, regions=["us-east"], tried=(), now_ns=START_NS, draws=(0, 0)
        )
    assert refused.value.model == "fast"
    with pytest.raises(NoEndpointAvailableError):
        EndpointHealth().choose("fast", [], regions=(), tried=(), now_ns=START_NS, draws=(0, 0))


def test_an_ejected_endpoint_is_passed_over_until_its_time_runs_out_and_doubles_on_repeat() -> None:
    health = EndpointHealth()

    def chosen_at(now_ns: int) -> set[str]:
        return set(tally(health, PAIR, now_ns=now_ns))

    health.report("a", EndpointFailed(503), START_NS)
    assert chosen_at(START_NS) == {"b"}
    assert chosen_at(START_NS + BASE_EJECTION_NS - MILLISECOND_NS) == {"b"}
    assert chosen_at(START_NS + BASE_EJECTION_NS) == {"a", "b"}

    # A second failure before any answer ejects for twice as long.
    again_ns = START_NS + BASE_EJECTION_NS
    health.report("a", EndpointFailed(429), again_ns)
    assert chosen_at(again_ns + BASE_EJECTION_NS) == {"b"}
    assert chosen_at(again_ns + 2 * BASE_EJECTION_NS) == {"a", "b"}

    # An answer ends the doubling: the next ejection is the base again.
    recovered_ns = again_ns + 2 * BASE_EJECTION_NS
    health.report("a", quota(1, 1), recovered_ns)
    health.report("a", EndpointFailed(), recovered_ns)
    assert chosen_at(recovered_ns + BASE_EJECTION_NS) == {"a", "b"}


def test_ejection_is_capped() -> None:
    health = EndpointHealth()
    for _ in range(40):
        health.report("a", EndpointFailed(500), START_NS)

    chosen = tally(health, PAIR, now_ns=START_NS + MAX_EJECTION_SECONDS * SECOND_NS)

    assert set(chosen) == {"a", "b"}


def test_a_client_error_other_than_429_does_not_eject() -> None:
    health = EndpointHealth()
    for status in (400, 401, 404, 499):
        health.report("a", EndpointFailed(status), START_NS)

    assert set(tally(health, PAIR)) == {"a", "b"}


def test_the_last_endpoint_is_never_ejected_out_of_its_pool() -> None:
    health = EndpointHealth()
    health.report("a", EndpointFailed(500), START_NS)
    health.report("b", EndpointFailed(500), START_NS)

    assert set(tally(health, PAIR)) == {"a", "b"}
    alone = health.choose(
        "fast", [endpoint("a", 1)], regions=(), tried=(), now_ns=START_NS, draws=(0, 0)
    )
    assert alone.id == "a"


def test_a_retry_goes_to_an_endpoint_it_has_not_tried_while_one_remains() -> None:
    health = EndpointHealth()

    assert set(tally(health, PAIR, tried=["a"])) == {"b"}
    assert set(tally(health, PAIR, tried=["a", "b"])) == {"a", "b"}


def test_the_budget_allows_its_minimum_then_its_share_of_successes_and_denies_a_storm() -> None:
    window = RetryWindow(START_NS)
    # A minimum of 0.1 per second over the window allows one retry with no success at all.
    budget = RetryBudget(ratio=0.5, min_retries_per_second=0.1)

    assert window.try_retry(budget, START_NS)
    assert not window.try_retry(budget, START_NS)
    for _ in range(4):
        window.record_success(START_NS)
    # 1 (the minimum) + 0.5 * 4 successes = 3 retries in all, 1 of them taken.
    assert window.try_retry(budget, START_NS)
    assert window.try_retry(budget, START_NS)
    assert not any(window.try_retry(budget, START_NS) for _ in range(100))


def test_the_budget_forgets_what_left_the_window() -> None:
    window = RetryWindow(START_NS)
    budget = RetryBudget(ratio=0.0, min_retries_per_second=0.1)
    window_end_ns = START_NS + RETRY_BUDGET_WINDOW_SECONDS * SECOND_NS
    assert window.try_retry(budget, START_NS)
    assert not window.try_retry(budget, window_end_ns - MILLISECOND_NS)

    assert window.try_retry(budget, window_end_ns)


def test_the_budget_counts_successes_across_the_window() -> None:
    window = RetryWindow(START_NS)
    budget = RetryBudget(ratio=1.0, min_retries_per_second=0.0)
    window.record_success(START_NS)
    window.record_success(START_NS + 5 * SECOND_NS)

    later_ns = START_NS + 9 * SECOND_NS
    assert window.try_retry(budget, later_ns)
    assert window.try_retry(budget, later_ns)
    assert not window.try_retry(budget, later_ns)
