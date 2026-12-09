"""The endpoint pool of a logical model, and the retry budget of the replica.

A call's pool is `tc.endpoints` for its logical model, filtered by `tc.region`, without disabled
endpoints and, while others remain, without ejected ones. The choice is weighted power of two
choices on remaining quota. The health it judges by, ejections and the quota the adapter reports,
belongs to the replica and outlives calls and bundles.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import deque
from dataclasses import dataclass, field
from itertools import accumulate
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from triplecloud.sdk.parameters import Endpoint, RetryBudget

BASE_EJECTION_SECONDS = 5
"""How long the first ejection of an endpoint lasts; each ejection that follows before a success
doubles it, up to `MAX_EJECTION_SECONDS`."""
MAX_EJECTION_SECONDS = 300
"""The longest an endpoint is ejected for."""
RETRY_BUDGET_WINDOW_SECONDS = 10
"""The sliding window the retry budget counts successes and retries over."""

_NS_PER_SECOND = 1_000_000_000
_TOO_MANY_REQUESTS = 429
_FIRST_SERVER_ERROR = 500


@dataclass(frozen=True)
class QuotaReport:
    """What the provider said of an endpoint's remaining quota, from the rate-limit headers of its
    last response. A missing pair is unknown and does not count.
    """

    remaining_requests: int | None = None
    """Requests left in the provider's current window."""
    limit_requests: int | None = None
    """Requests the window allows."""
    remaining_tokens: int | None = None
    """Tokens left in the provider's current window."""
    limit_tokens: int | None = None
    """Tokens the window allows."""

    def remaining_share(self) -> _QuotaShare:
        """The share of quota left: the smaller of the request and token shares that are known;
        a whole quota when neither is.
        """
        shares = [
            _QuotaShare(min(remaining, limit), limit)
            for remaining, limit in (
                (self.remaining_requests, self.limit_requests),
                (self.remaining_tokens, self.limit_tokens),
            )
            if remaining is not None and limit is not None and limit > 0
        ]
        return min(shares, default=_WHOLE_SHARE)


@dataclass(frozen=True)
class _QuotaShare:
    """A share of quota left, `remaining / limit` with `remaining <= limit` and `limit > 0`,
    compared exactly.
    """

    remaining: int
    limit: int

    def __lt__(self, other: _QuotaShare) -> bool:
        return self.remaining * other.limit < other.remaining * self.limit


_WHOLE_SHARE = _QuotaShare(1, 1)


@dataclass(frozen=True)
class EndpointAnswered:
    """The endpoint answered; its rate-limit headers, read into a report."""

    quota: QuotaReport = field(default_factory=QuotaReport)


@dataclass(frozen=True)
class EndpointFailed:
    """The endpoint answered with HTTP status `status`, or `None` for a transport failure."""

    status: int | None = None

    @property
    def is_ejecting(self) -> bool:
        """Whether the failure ejects the endpoint: a 5xx, a 429, or no answer at all."""
        return (
            self.status is None
            or self.status == _TOO_MANY_REQUESTS
            or self.status >= _FIRST_SERVER_ERROR
        )


EndpointOutcome = EndpointAnswered | EndpointFailed
"""How a call to an endpoint ended, as the adapter reports it."""


class PoolError(Exception):
    """Why no endpoint was chosen."""


class NoEndpointAvailableError(PoolError):
    """The logical model has a pool, but none of its endpoints is enabled, allowed by the region
    filter, and weighted above zero.
    """

    def __init__(self, model: str) -> None:
        """The refusal for logical model `model`."""
        super().__init__(f"no endpoint of logical model {model!r} is enabled in an allowed region")
        self.model = model
        """The logical model."""


@dataclass
class _EndpointState:
    ejected_until_ns: int | None = None
    ejection_count: int = 0
    """Ejections since the last answer; the next one lasts twice as long."""
    quota: QuotaReport | None = None


def _narrow(endpoints: list[Endpoint], keep: Callable[[Endpoint], bool]) -> list[Endpoint]:
    """`endpoints` without those `keep` refuses, unless that leaves none."""
    kept = [endpoint for endpoint in endpoints if keep(endpoint)]
    return kept or endpoints


def _draw_weighted(candidates: Sequence[Endpoint], draw: int, excluded: int | None) -> int:
    """The index of the endpoint `draw` lands on, by weight, among `candidates` without
    `excluded`.
    """
    weights = [
        0 if index == excluded else endpoint.weight for index, endpoint in enumerate(candidates)
    ]
    cumulative_weights = list(accumulate(weights))
    # The first endpoint whose cumulative weight passes the point holds it; an excluded one adds
    # nothing, so it never does.
    return bisect_right(cumulative_weights, draw % cumulative_weights[-1])


class EndpointHealth:
    """The health of every endpoint the replica has used. Instants are `time.monotonic_ns()`
    readings. Not thread-safe: the runtime locks it.
    """

    def __init__(self) -> None:
        """No endpoint has been used yet."""
        self._state_by_endpoint: dict[str, _EndpointState] = {}

    def choose(  # noqa: PLR0913 - the Rust reference's inputs, one per rule of the choice
        self,
        model: str,
        endpoints: Sequence[Endpoint],
        *,
        regions: Sequence[str],
        tried: Sequence[str],
        now_ns: int,
        draws: tuple[int, int],
    ) -> Endpoint:
        """Choose among `endpoints`, the pool of `model`, the endpoint for a call at `now_ns`:
        endpoints `tried` already by this call are passed over while others remain. `draws` are
        two uniform random non-negative integers.

        Raises:
            NoEndpointAvailableError: no endpoint is enabled, weighted and in an allowed region.

        """
        usable = [
            endpoint
            for endpoint in endpoints
            if endpoint.enabled
            and endpoint.weight > 0
            and (not regions or endpoint.region is None or endpoint.region in regions)
        ]
        # Each narrowing applies only while it leaves an endpoint: ejection never empties a pool,
        # and a retry with nowhere else to go goes back where it was.
        narrowed = _narrow(usable, lambda endpoint: not self._is_ejected(endpoint.id, now_ns))
        candidates = _narrow(narrowed, lambda endpoint: endpoint.id not in tried)
        if not candidates:
            raise NoEndpointAvailableError(model)
        if len(candidates) == 1:
            return candidates[0]
        first = _draw_weighted(candidates, draws[0], None)
        second = _draw_weighted(candidates, draws[1], first)
        first_share = self._remaining_share(candidates[first].id)
        second_share = self._remaining_share(candidates[second].id)
        return candidates[second] if first_share < second_share else candidates[first]

    def report(self, endpoint_id: str, outcome: EndpointOutcome, now_ns: int) -> None:
        """Take `outcome` of a call to `endpoint_id` at `now_ns`. An answer keeps the quota report
        and ends the doubling; an ejecting failure ejects the endpoint.
        """
        state = self._state_by_endpoint.setdefault(endpoint_id, _EndpointState())
        if isinstance(outcome, EndpointAnswered):
            state.quota = outcome.quota
            state.ejection_count = 0
            state.ejected_until_ns = None
        elif outcome.is_ejecting:
            ejection_seconds = min(
                BASE_EJECTION_SECONDS * 2**state.ejection_count, MAX_EJECTION_SECONDS
            )
            state.ejected_until_ns = now_ns + ejection_seconds * _NS_PER_SECOND
            state.ejection_count += 1

    def _is_ejected(self, endpoint_id: str, now_ns: int) -> bool:
        state = self._state_by_endpoint.get(endpoint_id)
        return (
            state is not None
            and state.ejected_until_ns is not None
            and now_ns < state.ejected_until_ns
        )

    def _remaining_share(self, endpoint_id: str) -> _QuotaShare:
        state = self._state_by_endpoint.get(endpoint_id)
        if state is None or state.quota is None:
            return _WHOLE_SHARE
        return state.quota.remaining_share()


class RetryWindow:
    """The successes and retries of the last `RETRY_BUDGET_WINDOW_SECONDS`, whole seconds at a
    time. Instants are `time.monotonic_ns()` readings. Not thread-safe: the runtime locks it.
    """

    def __init__(self, started_at_ns: int) -> None:
        """Counts seconds from `started_at_ns`."""
        self._started_at_ns = started_at_ns
        # [second since the start, successes, retries], oldest first.
        self._counts_by_second: deque[list[int]] = deque()

    def record_success(self, now_ns: int) -> None:
        """Count a successful call at `now_ns`."""
        self._current_second(now_ns)[1] += 1

    def try_retry(self, budget: RetryBudget, now_ns: int) -> bool:
        """Take a retry at `now_ns` if `budget` allows one: the window's retries, this one
        included, stay within its share of the window's successes plus the minimum over the
        window.
        """
        self._current_second(now_ns)
        successes = sum(counts[1] for counts in self._counts_by_second)
        retries = sum(counts[2] for counts in self._counts_by_second)
        allowance = (
            budget.ratio * successes + budget.min_retries_per_second * RETRY_BUDGET_WINDOW_SECONDS
        )
        if retries + 1 <= allowance:
            self._current_second(now_ns)[2] += 1
            return True
        return False

    def _current_second(self, now_ns: int) -> list[int]:
        """The counts of the second `now_ns` falls in, after dropping the seconds the window has
        left.
        """
        second = max(now_ns - self._started_at_ns, 0) // _NS_PER_SECOND
        oldest_kept = max(second - (RETRY_BUDGET_WINDOW_SECONDS - 1), 0)
        while self._counts_by_second and self._counts_by_second[0][0] < oldest_kept:
            self._counts_by_second.popleft()
        if not self._counts_by_second or self._counts_by_second[-1][0] < second:
            self._counts_by_second.append([second, 0, 0])
        return self._counts_by_second[-1]
