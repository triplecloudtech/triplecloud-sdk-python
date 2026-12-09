"""The Pydantic AI capability against a stub delivery service and a fake model: the model and
settings a request is served, buckets, tool modes, guards, the ticket in the message history,
and spans.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import pytest
from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelHTTPError

from tests.agents import CONFIG, DEFAULT_PROMPT, Services, document_of, services
from tests.pydantic_ai_adapter.fake import FakeLlm, tool_call
from tests.sdk.support import Spans
from triplecloud.pydantic_ai import TICKET_METADATA_KEY, TripleCloudCapability, ticket_in
from triplecloud.sdk import GuardTrippedError, RateLimitedError
from triplecloud.sdk.agents import AgentParameters, RunSession
from triplecloud.sdk.telemetry import attributes

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from triplecloud.sdk import Runtime

PARAMETERS = AgentParameters.with_system_prompt(DEFAULT_PROMPT)
TOOL_RUNS: list[str] = []


@pytest.fixture
def started() -> Iterator[Services]:
    yield from services()


@pytest.fixture
def start_runtime(started: Services) -> Callable[[str], Runtime]:
    return lambda parameters: started.start_runtime(document_of(parameters))[1]


def capability(
    runtime: Runtime, spans: Spans | None = None, **options: Any
) -> TripleCloudCapability:
    return TripleCloudCapability(
        runtime,
        CONFIG,
        PARAMETERS,
        tracer_provider=spans.provider if spans is not None else None,
        **options,
    )


def agent_of(llm: FakeLlm, adapter: TripleCloudCapability, **options: Any) -> Agent[None, str]:
    agent: Agent[None, str] = Agent(
        llm.model, instructions="The agent's own instructions.", capabilities=[adapter], **options
    )
    for name in ("lookup", "refund", "search", "notes"):
        agent.tool_plain(name=name)(_tool_named(name))
    return agent


def _tool_named(name: str) -> Callable[[], str]:
    def run() -> str:
        TOOL_RUNS.append(name)
        return f"{name} ran"

    run.__doc__ = f"The {name} tool."
    return run


def test_a_request_is_served_its_settings_and_goes_to_the_model_its_parameters_and_pool_choose(
    start_runtime: Callable[[str], Runtime],
) -> None:
    runtime = start_runtime(
        """{"model": "strong", "temperature": 0.3, "max_tokens": 64, "tools": ["search"],
            "tc.endpoints": {"strong": [{"id": "strong-eu"}]}}"""
    )
    default, strong, strong_eu = FakeLlm(), FakeLlm(), FakeLlm(model_name="strong-eu")
    adapter = capability(runtime, models={"strong": strong.model, "strong-eu": strong_eu.model})

    agent_of(default, adapter).run_sync("Hi")

    assert [len(llm.requests) for llm in (default, strong, strong_eu)] == [0, 0, 1]
    (request,) = strong_eu.requests
    assert request.instructions == DEFAULT_PROMPT
    assert request.settings == {"temperature": 0.3, "max_tokens": 64}
    assert request.tools == ["search"]


def test_a_model_the_capability_was_not_given_stops_the_run(
    start_runtime: Callable[[str], Runtime],
) -> None:
    runtime = start_runtime('{"model": "strong"}')
    llm = FakeLlm()

    with pytest.raises(LookupError, match="strong"):
        agent_of(llm, capability(runtime)).run_sync("Hi")
    assert llm.requests == []


def test_a_bucket_without_room_refuses_the_request(
    start_runtime: Callable[[str], Runtime],
) -> None:
    runtime = start_runtime(
        '{"tc.rate_limits": {"fake-gpt-1": {"batch": {"requests_per_minute": 1}}}}'
    )
    llm = FakeLlm()
    agent = agent_of(llm, capability(runtime, priority="batch"))

    agent.run_sync("Hi")
    with pytest.raises(RateLimitedError):
        agent.run_sync("Hi")

    assert len(llm.requests) == 1


def test_a_request_settles_its_bucket_from_the_usage_it_reports(
    start_runtime: Callable[[str], Runtime],
) -> None:
    # Each answer reports 1,100 tokens; a short prompt estimates far fewer.
    runtime = start_runtime(
        '{"tc.rate_limits": {"fake-gpt-1": {"default": {"tokens_per_minute": 1500}}}}'
    )
    llm = FakeLlm()
    agent = agent_of(llm, capability(runtime))

    agent.run_sync("Hi")
    agent.run_sync("Hi")
    # The second request's usage left the bucket in debt: the third is refused.
    with pytest.raises(RateLimitedError):
        agent.run_sync("Hi")

    assert len(llm.requests) == 2


def test_each_tool_mode_runs_stubs_or_refuses_the_call(
    start_runtime: Callable[[str], Runtime],
) -> None:
    runtime = start_runtime(
        '{"tc.tool_modes": {"lookup": "stub", "refund": "read_only", "search": "read_only"}}'
    )
    llm = FakeLlm(
        [
            tool_call("call-1", "lookup"),
            tool_call("call-2", "refund"),
            tool_call("call-3", "search"),
            tool_call("call-4", "notes"),
        ]
    )
    adapter = capability(
        runtime,
        read_only_tools=frozenset({"search"}),
        recorded_outputs=lambda name, _: "order 42 shipped" if name == "lookup" else None,
    )
    TOOL_RUNS.clear()

    agent_of(llm, adapter).run_sync("Where is my order?")

    assert sorted(TOOL_RUNS) == ["notes", "search"]
    results = llm.requests[-1].tool_returns
    assert results["lookup"] == "order 42 shipped"
    assert "refund is not read-only" in results["refund"]
    assert results["search"] == "search ran"


def test_a_stubbed_tool_without_a_recorded_output_is_refused(
    start_runtime: Callable[[str], Runtime],
) -> None:
    runtime = start_runtime('{"tc.tool_modes": {"lookup": "stub"}}')
    llm = FakeLlm([tool_call("call-1", "lookup")])
    TOOL_RUNS.clear()

    agent_of(llm, capability(runtime)).run_sync("Hi")

    assert TOOL_RUNS == []
    assert "no recorded output" in llm.requests[-1].tool_returns["lookup"]


def test_a_tripped_guard_stops_the_run_at_its_next_request_and_is_stamped_on_its_span(
    start_runtime: Callable[[str], Runtime],
) -> None:
    runtime = start_runtime('{"tc.guards": {"max_steps": 1}}')
    spans = Spans()
    llm = FakeLlm([tool_call("call-1", "notes")])
    TOOL_RUNS.clear()

    with pytest.raises(GuardTrippedError, match="max_steps"):
        agent_of(llm, capability(runtime, spans)).run_sync("Take notes")

    assert (len(llm.requests), TOOL_RUNS) == (1, ["notes"])
    calls = [span for span in spans.exporter.get_finished_spans() if span.name == "chat"]
    assert [dict(call.attributes or {}).get(attributes.GUARD_TRIPPED) for call in calls] == [
        None,
        "max_steps",
    ]
    assert spans.finished(f"invoke_agent {CONFIG}") is not None


SESSION_STUDY = """{"parameters": {}, "studies": [
    {"name": "prompt", "unit": "session", "layer": "prompt", "salt": "tone-v1",
     "fallback": {"exclude": true},
     "arms": [{"name": "concise", "slots": [0, 10000],
               "parameters": {"system_prompt": "Be brief."}}]}
]}"""


def test_the_ticket_is_kept_in_the_message_history(started: Services) -> None:
    _, runtime = started.start_runtime(SESSION_STUDY)
    llm = FakeLlm()
    agent = agent_of(llm, capability(runtime))

    first = agent.run_sync("Hi", conversation_id="session-1").all_messages()
    ticket = ticket_in(first)
    second = agent.run_sync("Again", message_history=first).new_messages()

    assert ticket is not None
    assert ticket_in(second) == ticket
    assert first[-1].metadata == {TICKET_METADATA_KEY: ticket}
    assert llm.requests[-1].instructions == "Be brief."


def test_a_caller_names_the_session_and_its_ticket(started: Services) -> None:
    _, runtime = started.start_runtime(SESSION_STUDY)
    issued: list[str] = []

    def session_of(ctx: Any) -> RunSession:
        del ctx
        return RunSession(session_id="session-1", ticket=issued[0] if issued else None)

    agent = agent_of(FakeLlm(), capability(runtime, session_of=session_of))
    ticket = ticket_in(agent.run_sync("Hi").all_messages())
    assert ticket is not None
    issued.append(ticket)

    assert ticket_in(agent.run_sync("Again").all_messages()) == ticket


def test_a_run_in_the_callers_span_is_its_trace(start_runtime: Callable[[str], Runtime]) -> None:
    runtime = start_runtime("{}")
    spans = Spans()
    agent = agent_of(FakeLlm(), capability(runtime, spans))

    spans.run_in_span("handle request", lambda: asyncio.run(agent.run("Hi")))

    caller = spans.finished("handle request")
    call = spans.finished("chat")
    assert call.parent is not None
    assert call.parent.span_id == caller.context.span_id
    assert not [
        span for span in spans.exporter.get_finished_spans() if span.name.startswith("invoke_agent")
    ]
    assert spans.stamps("chat")[attributes.CONFIG_NAME] == CONFIG


def test_a_failed_request_ejects_its_endpoint_and_ends_its_span(
    start_runtime: Callable[[str], Runtime],
) -> None:
    runtime = start_runtime('{"tc.endpoints": {"fake-gpt-1": [{"id": "a"}, {"id": "b"}]}}')
    spans = Spans()
    endpoints = {name: FakeLlm(model_name=name) for name in ("a", "b")}

    def fail(*args: Any) -> Any:
        del args
        raise ModelHTTPError(503, "a")

    endpoints["a"].model.function = fail
    adapter = capability(
        runtime, spans, models={name: llm.model for name, llm in endpoints.items()}
    )
    agent = agent_of(FakeLlm(), adapter)

    # Until `a` is chosen and fails; then every request goes to `b` while `a` is ejected.
    def fails() -> bool:
        try:
            agent.run_sync("Hi")
        except ModelHTTPError:
            return True
        return False

    assert any(fails() for _ in range(50)), "endpoint a was never chosen"
    answered = len(endpoints["b"].requests)
    for _ in range(10):
        agent.run_sync("Hi")

    assert len(endpoints["b"].requests) == answered + 10
    failed = [span for span in spans.exporter.get_finished_spans() if span.name == "chat"][answered]
    assert not failed.status.is_ok
    assert dict(failed.attributes or {})[attributes.ENDPOINT_ID] == "a"


def test_a_client_error_other_than_429_leaves_its_endpoint_in_the_pool(
    start_runtime: Callable[[str], Runtime],
) -> None:
    runtime = start_runtime('{"tc.endpoints": {"fake-gpt-1": [{"id": "a"}, {"id": "b"}]}}')
    endpoints = {name: FakeLlm(model_name=name) for name in ("a", "b")}

    def refuse(*args: Any) -> Any:
        del args
        raise ModelHTTPError(400, "a")

    endpoints["a"].model.function = refuse
    adapter = capability(runtime, models={name: llm.model for name, llm in endpoints.items()})
    agent = agent_of(FakeLlm(), adapter)

    def is_refused() -> bool:
        try:
            agent.run_sync("Hi")
        except ModelHTTPError:
            return True
        return False

    # Half the requests go to `a`: an ejected `a` would take none after the first.
    assert sum(is_refused() for _ in range(40)) > 1
