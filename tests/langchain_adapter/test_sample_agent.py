"""The LangChain sample agent and the done test of its adapter: a support agent whose system
prompt a session study varies and whose temperature a call study varies, run against a fake
chat model and a stub delivery service serving signed bundles.

Two replicas with one ticket key, sharing the checkpointer the session's thread is kept in,
serve turns of one session alternately and keep it on one arm; a ramp of the study reaches both
and does not move the session; a third replica resumes it from the ticket stored with the thread;
and an in-memory OpenTelemetry exporter receives each call's span, with its exposures and stamps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pytest
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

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
from tests.langchain_adapter.fake import FakeChat
from tests.sdk.support import Spans
from triplecloud.langchain import TripleCloudMiddleware
from triplecloud.sdk import ParameterSet
from triplecloud.sdk.agents import AgentParameters
from triplecloud.sdk.telemetry import attributes

if TYPE_CHECKING:
    from collections.abc import Iterator

    from langgraph.checkpoint.base import BaseCheckpointSaver

    from tests.sdk.support import StubDelivery
    from triplecloud.sdk import Runtime


@pytest.fixture
def started() -> Iterator[Services]:
    yield from services()


@dataclass
class Replica:
    """A replica: its delivery stub, runtime and fake chat model."""

    service: StubDelivery
    runtime: Runtime
    llm: FakeChat
    spans: Spans

    @classmethod
    def start(cls, started: Services, spans: Spans, serial: int, concise_end: int) -> Replica:
        service, runtime = started.start_runtime(
            sample_document(concise_end), serial=serial, ticket_key=TICKET_KEY
        )
        return cls(service, runtime, FakeChat(), spans)

    def agent(self, checkpointer: BaseCheckpointSaver[Any]) -> Any:
        """The sample agent on this replica, its threads kept by `checkpointer`."""
        return create_agent(
            self.llm,
            system_prompt=DEFAULT_PROMPT,
            middleware=[
                TripleCloudMiddleware(
                    self.runtime,
                    CONFIG,
                    AgentParameters.with_system_prompt(DEFAULT_PROMPT),
                    model_name="default",
                    tracer_provider=self.spans.provider,
                )
            ],
            checkpointer=checkpointer,
        )

    def turn(self, checkpointer: BaseCheckpointSaver[Any], text: str) -> str | None:
        """One turn of the session's thread; the system prompt it was sent."""
        self.agent(checkpointer).invoke(
            {"messages": [{"role": "user", "content": text}]},
            {"configurable": {"thread_id": SESSION}},
        )
        return self.llm.requests[-1].system_prompt


def test_a_session_keeps_its_arm_across_replicas_a_ramp_and_a_resume(started: Services) -> None:
    spans = Spans()
    threads = InMemorySaver()
    first = Replica.start(started, spans, 5, 5000)
    second = Replica.start(started, spans, 5, 5000)

    # The parameters the agent declares, as its CI publishes them.
    declared = ParameterSet(CONFIG)
    AgentParameters.with_system_prompt(DEFAULT_PROMPT).declare_into(declared)
    assert declared.declares("system_prompt")
    assert declared.declares("temperature")

    # Turns alternate between the replicas: the session is assigned once, then kept.
    assert first.turn(threads, "Hi, my order is late.") == FRIENDLY_PROMPT
    assert second.turn(threads, "It is order 42.") == FRIENDLY_PROMPT

    # The ramp reaches both replicas; the session stays where its ticket says.
    poll_in(first.service, first.runtime, 6, sample_document(9000))
    poll_in(second.service, second.runtime, 6, sample_document(9000))
    assert first.turn(threads, "Any news?") == FRIENDLY_PROMPT
    assert second.turn(threads, "Thanks.") == FRIENDLY_PROMPT

    # A third replica, started on the ramped bundle, resumes the session from the stored ticket.
    third = Replica.start(started, spans, 6, 9000)
    assert third.turn(threads, "One more thing.") == FRIENDLY_PROMPT
    # Without that ticket the ramped bundle puts the session in `concise`.
    assert third.turn(InMemorySaver(), "Hello.") == CONCISE_PROMPT
    # The conversation went on across the replicas: the third was sent the turns before it.
    assert len(third.llm.requests[0].messages) > 8

    # Each call's temperature is its arm's.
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
