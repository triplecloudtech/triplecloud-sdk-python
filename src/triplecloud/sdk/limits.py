"""Token buckets: one per logical model and priority class, sized from `tc.rate_limits` until M5
leases replace them.

A call takes its estimated tokens and one request before it starts and settles the difference
from the usage it reports after. A call that cannot take is refused at once; the adapter decides
whether to wait.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from triplecloud.sdk.parameters import RateLimit

# A bucket counts in this many parts of a token or request, so that a bucket of `n` per minute
# gains exactly `n` parts each nanosecond and refills without rounding.
_PARTS_PER_UNIT = 60_000_000_000
_NS_PER_SECOND = 1_000_000_000


class LimitKind(enum.Enum):
    """Which limit of a class refused a call; the value is its name in `tc.rate_limits`."""

    TOKENS = "tokens_per_minute"
    """Tokens per minute."""
    REQUESTS = "requests_per_minute"
    """Requests per minute."""


class RateLimitedError(Exception):
    """A call the token bucket of its class refused. Nothing was taken."""

    def __init__(
        self, model: str, priority: str, limit: LimitKind, retry_after_ns: int | None
    ) -> None:
        """The refusal of a call of `model` and `priority` by `limit`."""
        super().__init__(f"{model}/{priority} has no room under its {limit.value} for this call")
        self.model = model
        """The logical model of the call."""
        self.priority = priority
        """The priority class of the call."""
        self.limit = limit
        """The limit that refused it."""
        self._retry_after_ns = retry_after_ns

    @property
    def retry_after_seconds(self) -> float | None:
        """How long until the bucket holds what the call asked for, if nothing else takes from
        it; `None` when the call asks for more than the whole limit, which no wait helps.
        """
        if self._retry_after_ns is None:
            return None
        return self._retry_after_ns / _NS_PER_SECOND


@dataclass(frozen=True)
class CapacityGrant:
    """What a call took from its bucket, to settle once its usage is known."""

    model: str
    priority: str
    estimated_tokens: int
    """The tokens the call took before it started."""


class _Bucket:
    """One limit of one class. Its level is in parts; below zero when calls used more than they
    took, so later calls wait out the debt.
    """

    __slots__ = ("level", "per_minute", "refilled_at_ns")

    def __init__(self, per_minute: int, now_ns: int) -> None:
        self.per_minute = per_minute
        self.level = per_minute * _PARTS_PER_UNIT
        self.refilled_at_ns = now_ns

    def refill(self, per_minute: int, now_ns: int) -> None:
        """Add what the bucket gained since it was last refilled, at its old size, and resize it
        to `per_minute`: a smaller limit cuts what the bucket holds down to it.
        """
        gained = max(now_ns - self.refilled_at_ns, 0) * self.per_minute
        self.per_minute = per_minute
        self.level = min(self.level + gained, per_minute * _PARTS_PER_UNIT)
        self.refilled_at_ns = max(self.refilled_at_ns, now_ns)

    def wait_for(self, amount: int) -> tuple[bool, int | None]:
        """Whether the bucket holds `amount`; if not, the nanoseconds until it does, `None` for
        never.
        """
        if amount > self.per_minute:
            return False, None
        missing = amount * _PARTS_PER_UNIT - self.level
        if missing <= 0:
            return True, None
        # `amount <= per_minute` makes `per_minute` non-zero here.
        return False, -(-missing // self.per_minute)

    def take(self, amount: int) -> None:
        self.level -= amount * _PARTS_PER_UNIT

    def adjust(self, returned: int) -> None:
        """Give back `returned` units, or take `-returned` more. What passes the capacity is cut
        at the next refill, which every read of the level follows.
        """
        self.level += returned * _PARTS_PER_UNIT


class _ClassBuckets:
    """The buckets of one class; a limit the bundle does not set has none."""

    __slots__ = ("requests", "tokens")

    def __init__(self) -> None:
        self.tokens: _Bucket | None = None
        self.requests: _Bucket | None = None


def _resize_bucket(bucket: _Bucket | None, per_minute: int | None, now_ns: int) -> _Bucket | None:
    """`bucket` brought to `per_minute`: a new limit starts full, a removed one is dropped."""
    if per_minute is None:
        return None
    if bucket is None:
        return _Bucket(per_minute, now_ns)
    bucket.refill(per_minute, now_ns)
    return bucket


class RateBuckets:
    """The token buckets of the replica. Instants are `time.monotonic_ns()` readings. Not
    thread-safe: the runtime locks it.
    """

    def __init__(self) -> None:
        """No class has a bucket yet."""
        self._classes_by_model: dict[str, dict[str, _ClassBuckets]] = {}

    def take(
        self,
        model: str,
        priority: str,
        limit: RateLimit | None,
        estimated_tokens: int,
        now_ns: int,
    ) -> tuple[LimitKind, int | None] | None:
        """Take one request and `estimated_tokens` from the class of `model` and `priority`,
        sized by `limit`, or nothing when it has no room for either; no limit takes nothing and
        allows.

        Returns `None` when taken; otherwise the limit that refused and the nanoseconds until it
        has room (`None` for never), the longer wait when both lack it.
        """
        if limit is None or (limit.tokens_per_minute is None and limit.requests_per_minute is None):
            self._classes_by_model.get(model, {}).pop(priority, None)
            return None
        class_buckets = self._classes_by_model.setdefault(model, {}).setdefault(
            priority, _ClassBuckets()
        )
        class_buckets.tokens = _resize_bucket(class_buckets.tokens, limit.tokens_per_minute, now_ns)
        class_buckets.requests = _resize_bucket(
            class_buckets.requests, limit.requests_per_minute, now_ns
        )
        tokens_fit, token_wait_ns = (
            class_buckets.tokens.wait_for(estimated_tokens)
            if class_buckets.tokens is not None
            else (True, None)
        )
        requests_fit, request_wait_ns = (
            class_buckets.requests.wait_for(1)
            if class_buckets.requests is not None
            else (True, None)
        )
        if tokens_fit and requests_fit:
            if class_buckets.tokens is not None:
                class_buckets.tokens.take(estimated_tokens)
            if class_buckets.requests is not None:
                class_buckets.requests.take(1)
            return None
        if not requests_fit and (tokens_fit or _is_shorter_wait(token_wait_ns, request_wait_ns)):
            return LimitKind.REQUESTS, request_wait_ns
        return LimitKind.TOKENS, token_wait_ns

    def settle(self, grant: CapacityGrant, used_tokens: int, now_ns: int) -> None:
        """Settle `grant` against the `used_tokens` the call reported: what it did not use goes
        back, what it used past its estimate is taken, into debt if the bucket is short.
        """
        class_buckets = self._classes_by_model.get(grant.model, {}).get(grant.priority)
        if class_buckets is None or class_buckets.tokens is None:
            return
        bucket = class_buckets.tokens
        bucket.refill(bucket.per_minute, now_ns)
        bucket.adjust(grant.estimated_tokens - used_tokens)


def _is_shorter_wait(token_wait_ns: int | None, request_wait_ns: int | None) -> bool:
    """Whether the token wait is shorter than the request wait; `None`, never, is the longest,
    and a tie goes to tokens.
    """
    if token_wait_ns is None:
        return False
    if request_wait_ns is None:
        return True
    return token_wait_ns < request_wait_ns
