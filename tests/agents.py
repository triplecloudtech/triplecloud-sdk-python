"""What the adapters' tests share: the agent's config, prompts and fake model, the sample
scenario's document, and replicas started against a stub delivery service.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tests.sdk.support import (
    StubDelivery,
    TestSigner,
    events_named,
    full,
    key_list_body,
    payload,
)
from triplecloud.sdk import Runtime, RuntimeOptions
from triplecloud.sdk.telemetry import EXPOSURE_EVENT, attributes

if TYPE_CHECKING:
    from collections.abc import Iterator

    from opentelemetry.sdk.trace import ReadableSpan

CONFIG = "support-agent"
"""The agent's config: the stub's bundles carry one config of this name."""
SIGNER = TestSigner("k1", 1)
TICKET_KEY = bytes([7]) * 32
SESSION = "session-1"
FAKE_MODEL = "fake-gpt-1"
"""The model the fake reports it is, the key of `tc.prices`."""
INPUT_TOKENS = 1_000
"""The input tokens of each answer of the fake."""
OUTPUT_TOKENS = 100
"""The output tokens of each answer of the fake."""

DEFAULT_PROMPT = "You are a support agent."
CONCISE_PROMPT = "You are a support agent. Answer in one sentence."
FRIENDLY_PROMPT = "You are a support agent. Answer warmly."


def document_of(parameters: str) -> str:
    """A document of `parameters` and no study."""
    return f'{{"parameters": {parameters}, "studies": []}}'


def sample_document(concise_end: int) -> str:
    """The sample's document: arm `concise` of the prompt study owns slots `[0, concise_end)`
    and `friendly` the rest; the temperature study splits calls in half. With the stub's
    workspace and salt `tone-v1`, `session-1` lands in slot 5677, so it is `friendly` at 5000
    and `concise` once the ramp reaches 9000.
    """
    return f"""{{
        "parameters": {{
            "system_prompt": "{DEFAULT_PROMPT}",
            "tc.prices": {{"{FAKE_MODEL}": {{
                "input_usd_per_million": 2.0, "output_usd_per_million": 8.0
            }}}}
        }},
        "studies": [
            {{"name": "prompt", "unit": "session", "layer": "prompt", "salt": "tone-v1",
              "fallback": {{"exclude": true}},
              "arms": [
                {{"name": "concise", "slots": [0, {concise_end}],
                  "parameters": {{"system_prompt": "{CONCISE_PROMPT}"}}}},
                {{"name": "friendly", "slots": [{concise_end}, 10000],
                  "parameters": {{"system_prompt": "{FRIENDLY_PROMPT}"}}}}
              ]}},
            {{"name": "temperature", "unit": "llm_request", "layer": "sampling",
              "salt": "temperature-v1", "fallback": {{"exclude": true}},
              "arms": [
                {{"name": "cool", "slots": [0, 5000], "parameters": {{"temperature": 0.2}}}},
                {{"name": "warm", "slots": [5000, 10000], "parameters": {{"temperature": 0.9}}}}
              ]}}
        ]
    }}"""


class Services:
    """The stub delivery services a test starts, stopped when it ends."""

    def __init__(self) -> None:
        self._services: list[StubDelivery] = []

    def start_runtime(
        self, document: str, *, serial: int = 5, ticket_key: bytes | None = None
    ) -> tuple[StubDelivery, Runtime]:
        """A stub whose first poll brings bundle `serial` of `document`, and a runtime started
        against it.
        """
        service = StubDelivery(key_list_body(SIGNER))
        self._services.append(service)
        service.script([full(SIGNER.sign(payload(serial, document)), f"e{serial}")])
        runtime = Runtime(service.start_delivery(), RuntimeOptions(ticket_key=ticket_key))
        return service, runtime

    def stop(self) -> None:
        for service in self._services:
            service.stop()


def poll_in(service: StubDelivery, runtime: Runtime, serial: int, document: str) -> None:
    """Make the replica's next poll bring bundle `serial` of `document`, and poll."""
    service.script([full(SIGNER.sign(payload(serial, document)), f"e{serial}")])
    runtime.delivery.poll()
    held = runtime.delivery.held
    assert held is not None
    assert held.serial == serial


def services() -> Iterator[Services]:
    """The body of a fixture of the test's stub services."""
    started = Services()
    yield started
    started.stop()


def exposures(span: ReadableSpan) -> list[tuple[Any, Any, Any]]:
    """The flag key, variant and reason of each exposure on `span`."""
    return [
        (
            exposure[attributes.FEATURE_FLAG_KEY],
            exposure[attributes.FEATURE_FLAG_VARIANT],
            exposure[attributes.STUDY_REASON],
        )
        for exposure in events_named(span, EXPOSURE_EVENT)
    ]
