"""The Pydantic AI sample agent and the done test of its adapter: a support agent whose system
prompt a session study varies and whose temperature a call study varies, run against a fake
model and a stub delivery service serving signed bundles.

Two replicas with one ticket key serve turns of one session alternately, each given the
conversation's message history, and keep it on one arm; a ramp of the study reaches both and
does not move the session; a third replica resumes it from the ticket stored in the history; and
an in-memory OpenTelemetry exporter receives each request's span, with its exposures and stamps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest
from pydantic_ai import Agent

from tests.agents import (
    CONCISE_PROMPT,
    CONFIG,
    DEFAULT_PROMPT,
    FRIENDLY_PROMPT,
    SESSION,
    TICKET_KEY,
    Services,
    exposures,
    poll_in,
    sample_document,
    services,
)
from tests.pydantic_ai_adapter.fake import FakeLlm
from tests.sdk.support import Spans
from triplecloud.pydantic_ai import TripleCloudCapability
from triplecloud.sdk import ParameterSet
from triplecloud.sdk.agents import AgentParameters
from triplecloud.sdk.telemetry import attributes

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pydantic_ai.messages import ModelMessage

    from tests.sdk.support import StubDelivery
    from triplecloud.sdk import Runtime


@pytest.fixture
def started() -> Iterator[Services]:
    yield from services()


@dataclass
class Replica:
    """A replica: its delivery stub, runtime, fake model and agent."""

    service: StubDelivery
    runtime: Runtime
    llm: FakeLlm
    agent: Agent[None, str]

    @classmethod
    def start(cls, started: Services, spans: Spans, serial: int, concise_end: int) -> Replica:
        service, runtime = started.start_runtime(
            sample_document(concise_end), serial=serial, ticket_key=TICKET_KEY
        )
        llm = FakeLlm()
        agent: Agent[None, str] = Agent(
            llm.model,
            instructions=DEFAULT_PROMPT,
            capabilities=[
                TripleCloudCapability(
                    runtime,
                    CONFIG,
                    AgentParameters.with_system_prompt(DEFAULT_PROMPT),
                    tracer_provider=spans.provider,
                )
            ],
        )
        return cls(service, runtime, llm, agent)

    def turn(self, history: list[ModelMessage], text: str) -> str | None:
        """One turn of the session, which adds to its `history`; the system prompt it was
        sent.
        """
        result = self.agent.run_sync(text, message_history=history, conversation_id=SESSION)
        history.extend(result.new_messages())
        return self.llm.requests[-1].instructions


def test_a_session_keeps_its_arm_across_replicas_a_ramp_and_a_resume(started: Services) -> None:
    spans = Spans()
    history: list[ModelMessage] = []
    first = Replica.start(started, spans, 5, 5000)
    second = Replica.start(started, spans, 5, 5000)

    # The parameters the agent declares, as its CI publishes them.
    declared = ParameterSet(CONFIG)
    AgentParameters.with_system_prompt(DEFAULT_PROMPT).declare_into(declared)
    assert declared.declares("system_prompt")
    assert declared.declares("temperature")

    # Turns alternate between the replicas: the session is assigned once, then kept.
    assert first.turn(history, "Hi, my order is late.") == FRIENDLY_PROMPT
    assert second.turn(history, "It is order 42.") == FRIENDLY_PROMPT

    # The ramp reaches both replicas; the session stays where its ticket says.
    poll_in(first.service, first.runtime, 6, sample_document(9000))
    poll_in(second.service, second.runtime, 6, sample_document(9000))
    assert first.turn(history, "Any news?") == FRIENDLY_PROMPT
    assert second.turn(history, "Thanks.") == FRIENDLY_PROMPT

    # A third replica, started on the ramped bundle, resumes the session from the stored ticket.
    third = Replica.start(started, spans, 6, 9000)
    assert third.turn(history, "One more thing.") == FRIENDLY_PROMPT
    # Without that ticket the ramped bundle puts the session in `concise`.
    assert third.turn([], "Hello.") == CONCISE_PROMPT
    # The conversation went on across the replicas: the third was sent the turns before it.
    assert len(third.llm.requests[0].messages) > 8

    # Each request's temperature is its arm's.
    for llm in (first.llm, second.llm, third.llm):
        assert all(request.settings["temperature"] in (0.2, 0.9) for request in llm.requests)

    finished = spans.exporter.get_finished_spans()
    calls = [span for span in finished if span.name == "chat"]
    assert len(calls) == 6
    for index, call in enumerate(calls):
        stamps = dict(call.attributes or {})
        assert stamps[attributes.CONFIG_NAME] == CONFIG
        assert stamps[attributes.BUNDLE_SERIAL] == (5 if index < 2 else 6)
        assert stamps[attributes.LIMIT_STEP] == 1
        assert stamps[attributes.COST_USD] == pytest.approx(0.002 + 0.0008)
        # Each run is its own trace, opened under the agent's `invoke_agent` span.
        assert call.parent is not None
        (parent,) = [span for span in finished if span.context.span_id == call.parent.span_id]
        assert parent.name == f"invoke_agent {CONFIG}"

        exposed = exposures(call)
        # The first turn and the turn without a ticket are assigned; the rest keep the ticket's
        # arm.
        prompt_reason = "assigned" if index in (0, 5) else "from_ticket"
        prompt_arm = "concise" if index == 5 else "friendly"
        assert (f"{CONFIG}/prompt", prompt_arm, prompt_reason) in exposed
        (temperature,) = [arm for key, arm, _ in exposed if key == f"{CONFIG}/temperature"]
        assert temperature in ("cool", "warm")
