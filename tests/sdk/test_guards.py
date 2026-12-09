"""What a call costs, and the hourly cost of each agent on the replica's own clock."""

from __future__ import annotations

from triplecloud.sdk.guards import HOURLY_COST_WINDOW_SECONDS, HourlyCost, Usage
from triplecloud.sdk.parameters import ModelPrice

SECOND_NS = 1_000_000_000
WINDOW_NS = HOURLY_COST_WINDOW_SECONDS * SECOND_NS
START_NS = 1_000 * SECOND_NS


def price(input_usd: float, output_usd: float, cached_input_usd: float | None) -> ModelPrice:
    return ModelPrice(
        input_usd_per_million=input_usd,
        output_usd_per_million=output_usd,
        cached_input_usd_per_million=cached_input_usd,
    )


def test_usage_is_priced_per_million_tokens_with_cached_input_apart() -> None:
    usage = Usage("gpt-x", 1_000_000, 500_000, cached_input_tokens=2_000_000)

    assert usage.cost_usd(price(2.0, 8.0, 0.5)) == 2.0 + 1.0 + 4.0
    assert usage.cost_usd(price(2.0, 8.0, None)) == 2.0 + 4.0 + 4.0
    assert usage.total_tokens == 3_500_000


def test_the_hourly_cost_sums_an_agents_last_hour_and_forgets_what_left_it() -> None:
    hourly = HourlyCost(START_NS)
    hourly.add("support-agent", 1.0, START_NS)
    hourly.add("support-agent", 2.0, START_NS + 30 * SECOND_NS)
    hourly.add("support-agent", 4.0, START_NS + WINDOW_NS // 2)
    hourly.add("billing-agent", 8.0, START_NS)

    assert hourly.total("support-agent", START_NS + WINDOW_NS // 2) == 7.0
    assert hourly.total("billing-agent", START_NS) == 8.0
    assert hourly.total("unknown-agent", START_NS) == 0.0
    assert hourly.total("support-agent", START_NS + WINDOW_NS - SECOND_NS) == 7.0
    assert hourly.total("support-agent", START_NS + WINDOW_NS) == 4.0

    # The slot of minute 0 is reused at minute 60 and starts from nothing.
    hourly.add("support-agent", 16.0, START_NS + WINDOW_NS)
    assert hourly.total("support-agent", START_NS + WINDOW_NS) == 20.0
    assert hourly.total("support-agent", START_NS + 2 * WINDOW_NS) == 0.0
