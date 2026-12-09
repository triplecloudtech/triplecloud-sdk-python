"""The replica's token buckets on their own clock: refusing, refilling, settling and resizing."""

from __future__ import annotations

from triplecloud.sdk.limits import CapacityGrant, LimitKind, RateBuckets
from triplecloud.sdk.parameters import RateLimit

SECOND_NS = 1_000_000_000
MINUTE_NS = 60 * SECOND_NS
START_NS = 1_000 * SECOND_NS
MAX_U64 = (1 << 64) - 1


def limit(tokens_per_minute: int | None, requests_per_minute: int | None = None) -> RateLimit:
    return RateLimit(tokens_per_minute=tokens_per_minute, requests_per_minute=requests_per_minute)


def grant(estimated_tokens: int) -> CapacityGrant:
    return CapacityGrant("fast", "interactive", estimated_tokens)


def test_a_bucket_refuses_when_empty_and_refills_with_time() -> None:
    buckets = RateBuckets()
    tokens = limit(600)

    assert buckets.take("fast", "interactive", tokens, 500, START_NS) is None
    # 100 left; 200 more need 100 more, which 600 per minute refill in 10 seconds.
    assert buckets.take("fast", "interactive", tokens, 200, START_NS) == (
        LimitKind.TOKENS,
        10 * SECOND_NS,
    )
    almost_ns = START_NS + 10 * SECOND_NS - 1
    assert buckets.take("fast", "interactive", tokens, 200, almost_ns) is not None
    assert buckets.take("fast", "interactive", tokens, 200, START_NS + 10 * SECOND_NS) is None


def test_a_full_bucket_holds_no_more_than_its_limit() -> None:
    buckets = RateBuckets()
    tokens = limit(100)
    later_ns = START_NS + 10 * MINUTE_NS

    assert buckets.take("fast", "interactive", tokens, 100, later_ns) is None
    assert buckets.take("fast", "interactive", tokens, 1, later_ns) is not None


def test_a_call_larger_than_the_limit_never_fits() -> None:
    buckets = RateBuckets()

    assert buckets.take("fast", "interactive", limit(100), 101, START_NS) == (
        LimitKind.TOKENS,
        None,
    )
    assert buckets.take("fast", "batch", limit(None, 0), 0, START_NS) == (LimitKind.REQUESTS, None)


def test_requests_are_limited_apart_from_tokens_and_a_refusal_takes_nothing() -> None:
    buckets = RateBuckets()
    both = limit(1_000, 2)

    assert buckets.take("fast", "interactive", both, 1, START_NS) is None
    assert buckets.take("fast", "interactive", both, 1, START_NS) is None
    # The request bucket is empty for 30 seconds; the token bucket still holds 998.
    assert buckets.take("fast", "interactive", both, 998, START_NS) == (
        LimitKind.REQUESTS,
        30 * SECOND_NS,
    )
    assert buckets.take("fast", "interactive", both, 998, START_NS + 30 * SECOND_NS) is None


def test_a_call_both_limits_refuse_is_told_the_longer_wait() -> None:
    buckets = RateBuckets()
    both = limit(60, 2)
    assert buckets.take("fast", "interactive", both, 30, START_NS) is None
    assert buckets.take("fast", "interactive", both, 30, START_NS) is None

    # Both buckets are empty; a request refills in 30 seconds, a token in one.
    assert buckets.take("fast", "interactive", both, 1, START_NS) == (
        LimitKind.REQUESTS,
        MINUTE_NS // 2,
    )
    assert buckets.take("fast", "interactive", both, 60, START_NS) == (LimitKind.TOKENS, MINUTE_NS)
    assert buckets.take("fast", "interactive", both, 61, START_NS) == (LimitKind.TOKENS, None)


def test_classes_are_apart_and_a_class_without_a_limit_allows_everything() -> None:
    buckets = RateBuckets()
    tokens = limit(10)

    assert buckets.take("fast", "interactive", tokens, 10, START_NS) is None
    assert buckets.take("fast", "batch", tokens, 10, START_NS) is None
    assert buckets.take("slow", "interactive", tokens, 10, START_NS) is None
    assert buckets.take("fast", "interactive", None, MAX_U64, START_NS) is None
    assert buckets.take("fast", "interactive", limit(None), MAX_U64, START_NS) is None


def test_settling_returns_what_a_call_did_not_use_and_takes_what_it_used_past_its_estimate() -> (
    None
):
    buckets = RateBuckets()
    tokens = limit(600)

    assert buckets.take("fast", "interactive", tokens, 600, START_NS) is None
    buckets.settle(grant(600), 100, START_NS)
    assert buckets.take("fast", "interactive", tokens, 500, START_NS) is None
    assert buckets.take("fast", "interactive", tokens, 1, START_NS) is not None

    # A call that used 600 more than it took leaves a debt of 600: a minute to wait out.
    buckets.settle(grant(0), 600, START_NS)
    assert buckets.take("fast", "interactive", tokens, 1, START_NS) == (
        LimitKind.TOKENS,
        MINUTE_NS + 100_000_000,
    )


def test_settling_never_fills_past_the_limit() -> None:
    buckets = RateBuckets()
    tokens = limit(100)

    assert buckets.take("fast", "interactive", tokens, 10, START_NS) is None
    buckets.settle(grant(1_000), 0, START_NS)
    assert buckets.take("fast", "interactive", tokens, 100, START_NS) is None
    assert buckets.take("fast", "interactive", tokens, 1, START_NS) is not None


def test_a_smaller_limit_cuts_the_bucket_and_a_larger_one_refills_it() -> None:
    buckets = RateBuckets()

    assert buckets.take("fast", "interactive", limit(1_000), 0, START_NS) is None
    small = limit(100)
    assert buckets.take("fast", "interactive", small, 101, START_NS) == (LimitKind.TOKENS, None)
    assert buckets.take("fast", "interactive", small, 100, START_NS) is None

    # Grown to 6,000 per minute, the empty bucket gains 100 a second.
    assert buckets.take("fast", "interactive", limit(6_000), 100, START_NS) == (
        LimitKind.TOKENS,
        SECOND_NS,
    )
