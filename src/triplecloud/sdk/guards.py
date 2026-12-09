"""Run guards, from `tc.guards`, and the cost they count.

The guards are the steps of a trace, the retries of one call, the cost of a trace, and the cost of
one agent on the replica over the last hour. A tripped guard refuses the next call, or retry, with
an error naming it.

Cost comes from the usage a call reports and `tc.prices`; a model with no price costs nothing.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from triplecloud.sdk.parameters import ModelPrice

HOURLY_COST_WINDOW_SECONDS = 3600
"""How far back the hourly cost of an agent reaches."""
# The hourly cost is kept per minute: a call's cost leaves the window within a minute of the hour
# passing.
_HOURLY_COST_SLOT_NS = 60 * 1_000_000_000
_HOURLY_COST_SLOTS = HOURLY_COST_WINDOW_SECONDS // 60
_TOKENS_PER_MILLION = 1_000_000.0


class Guard(enum.Enum):
    """A run guard of `tc.guards`; the value is its name there, and the value of
    `tc.guard.tripped`.
    """

    STEPS = "max_steps"
    """LLM calls per trace."""
    RETRIES_PER_CALL = "max_retries_per_call"
    """Retries of one call."""
    RUN_COST = "max_run_cost_usd"
    """The cost of one trace."""
    HOURLY_COST = "max_hourly_cost_usd"
    """The cost of one agent on the replica over the last hour."""


@dataclass(frozen=True)
class Usage:
    """The token usage a provider reported for one call.

    `input_tokens` counts the input tokens not read from the provider's cache; those that were
    are `cached_input_tokens`. `provider_model` is the model the provider names, the key of
    `tc.prices`.
    """

    provider_model: str
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        """Every token of the call, cached or not, as its token bucket counts them."""
        return self.input_tokens + self.cached_input_tokens + self.output_tokens

    def cost_usd(self, price: ModelPrice) -> float:
        """The cost of the usage at `price`, in US dollars. Cached input tokens cost as input
        when the price sets no price of their own.
        """
        cached_price = price.cached_input_usd_per_million
        if cached_price is None:
            cached_price = price.input_usd_per_million
        return (
            self.input_tokens * price.input_usd_per_million
            + (
                self.cached_input_tokens * cached_price
                + self.output_tokens * price.output_usd_per_million
            )
        ) / _TOKENS_PER_MILLION


class HourlyCost:
    """The cost of each agent on the replica over the last `HOURLY_COST_WINDOW_SECONDS`, kept per
    minute. Instants are `time.monotonic_ns()` readings. Not thread-safe: the runtime locks it.
    """

    def __init__(self, started_at_ns: int) -> None:
        """Counts minutes from `started_at_ns`."""
        self._started_at_ns = started_at_ns
        # Config name -> (minute since the start, cost of that minute) per slot. A slot whose
        # minute left the window counts nothing.
        self._slots_by_config: dict[str, list[tuple[int, float]]] = {}

    def add(self, config: str, cost_usd: float, now_ns: int) -> None:
        """Count `cost_usd` against `config` at `now_ns`."""
        minute = self._minute_of(now_ns)
        slots = self._slots_by_config.setdefault(config, [(0, 0.0)] * _HOURLY_COST_SLOTS)
        index = minute % _HOURLY_COST_SLOTS
        slot_minute, slot_cost = slots[index]
        slots[index] = (minute, slot_cost + cost_usd if slot_minute == minute else cost_usd)

    def total(self, config: str, now_ns: int) -> float:
        """The cost of `config` over the window that ends at `now_ns`."""
        minute = self._minute_of(now_ns)
        oldest_kept = max(minute - (_HOURLY_COST_SLOTS - 1), 0)
        slots = self._slots_by_config.get(config, ())
        return sum(cost for slot_minute, cost in slots if oldest_kept <= slot_minute <= minute)

    def _minute_of(self, now_ns: int) -> int:
        return max(now_ns - self._started_at_ns, 0) // _HOURLY_COST_SLOT_NS
