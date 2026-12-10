"""The LangChain middleware against a stub delivery service and a fake chat model: the model and
settings a call is served, buckets, tool modes, guards, the ticket in the state, and spans.
"""

from __future__ import annotations

import gc
from typing import TYPE_CHECKING, Any

import pytest
from langchain.agents import create_agent
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from tests.agents import CONFIG, DEFAULT_PROMPT, Services, document_of, services
from tests.langchain_adapter.fake import FakeChat, tool_call
from tests.sdk.support import Spans
from triplecloud.langchain import TICKET_STATE_KEY, TripleCloudMiddleware
from triplecloud.sdk import GuardTrippedError, RateLimitedError
from triplecloud.sdk.agents import AgentParameters, RunSession
from triplecloud.sdk.telemetry import attributes

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from triplecloud.sdk import Runtime

PARAMETERS = AgentParameters.with_system_prompt(DEFAULT_PROMPT)
MODEL = "default"
TOOL_RUNS: list[str] = []


@pytest.fixture
def started() -> Iterator[Services]:
    yield from services()


@pytest.fixture
def start_runtime(started: Services) -> Callable[[str], Runtime]:
    return lambda parameters: started.start_runtime(document_of(parameters))[1]


def middleware(
    runtime: Runtime, spans: Spans | None = None, **options: Any
) -> TripleCloudMiddleware:
    return TripleCloudMiddleware(
        runtime,
        CONFIG,
        PARAMETERS,
        model_name=MODEL,
        tracer_provider=spans.provider if spans is not None else None,
        **options,
    )


def ask(agent: Any, text: str = "Hi", thread: str | None = None) -> dict[str, Any]:
    config = {"configurable": {"thread_id": thread}} if thread is not None else None
    result: dict[str, Any] = agent.invoke({"messages": [{"role": "user", "content": text}]}, config)
    return result


@tool
def lookup() -> str:
    """Look the order up."""
    TOOL_RUNS.append("lookup")
    return "lookup ran"


@tool
def refund() -> str:
    """Refund the order."""
    TOOL_RUNS.append("refund")
    return "refund ran"


@tool
def search() -> str:
    """Search the knowledge base."""
    TOOL_RUNS.append("search")
    return "search ran"


@tool
def notes() -> str:
    """Take notes."""
    TOOL_RUNS.append("notes")
    return "notes ran"


def test_a_call_is_served_its_settings_and_goes_to_the_model_its_parameters_and_pool_choose(
    start_runtime: Callable[[str], Runtime],
) -> None:
    runtime = start_runtime(
        """{"model": "strong", "temperature": 0.3, "max_tokens": 64, "tools": ["search"],
            "tc.endpoints": {"strong": [{"id": "strong-eu"}]}}"""
    )
    default, strong, strong_eu = FakeChat(), FakeChat(), FakeChat()
    agent = create_agent(
        default,
        tools=[lookup, search],
        system_prompt="The agent's own prompt.",
        middleware=[middleware(runtime, models={"strong": strong, "strong-eu": strong_eu})],
    )

    ask(agent)

    assert [len(llm.requests) for llm in (default, strong, strong_eu)] == [0, 0, 1]
    (request,) = strong_eu.requests
    assert request.system_prompt == DEFAULT_PROMPT
    assert request.settings == {"temperature": 0.3, "max_tokens": 64}
    assert request.tools == ["search"]


def test_a_model_the_middleware_was_not_given_stops_the_run(
    start_runtime: Callable[[str], Runtime],
) -> None:
    runtime = start_runtime('{"model": "strong"}')
    llm = FakeChat()
    agent = create_agent(llm, middleware=[middleware(runtime)])

    with pytest.raises(LookupError, match="strong"):
        ask(agent)
    assert llm.requests == []


def test_a_bucket_without_room_refuses_the_call(
    start_runtime: Callable[[str], Runtime],
) -> None:
    runtime = start_runtime(
        '{"tc.rate_limits": {"default": {"batch": {"requests_per_minute": 1}}}}'
    )
    llm = FakeChat()
    agent = create_agent(llm, middleware=[middleware(runtime, priority="batch")])

    ask(agent)
    with pytest.raises(RateLimitedError):
        ask(agent)

    assert len(llm.requests) == 1


def test_a_call_settles_its_bucket_from_the_usage_it_reports(
    start_runtime: Callable[[str], Runtime],
) -> None:
    # Each answer reports 1,100 tokens; a short prompt estimates far fewer.
    runtime = start_runtime(
        '{"tc.rate_limits": {"default": {"default": {"tokens_per_minute": 1500}}}}'
    )
    llm = FakeChat()
    agent = create_agent(llm, middleware=[middleware(runtime)])

    ask(agent)
    ask(agent)
    # The second call's usage left the bucket in debt: the third is refused.
    with pytest.raises(RateLimitedError):
        ask(agent)

    assert len(llm.requests) == 2


def test_each_tool_mode_runs_stubs_or_refuses_the_call(
    start_runtime: Callable[[str], Runtime],
) -> None:
    runtime = start_runtime(
        '{"tc.tool_modes": {"lookup": "stub", "refund": "read_only", "search": "read_only"}}'
    )
    llm = FakeChat.scripted(
        [
            tool_call("call-1", "lookup"),
            tool_call("call-2", "refund"),
            tool_call("call-3", "search"),
            tool_call("call-4", "notes"),
        ]
    )
    agent = create_agent(
        llm,
        tools=[lookup, refund, search, notes],
        middleware=[
            middleware(
                runtime,
                read_only_tools=["search"],
                recorded_outputs=lambda name, _: "order 42 shipped" if name == "lookup" else None,
            )
        ],
    )
    TOOL_RUNS.clear()

    messages = ask(agent, "Where is my order?")["messages"]

    assert sorted(TOOL_RUNS) == ["notes", "search"]
    results = {message.name: message for message in messages if isinstance(message, ToolMessage)}
    assert results["lookup"].content == "order 42 shipped"
    assert results["refund"].status == "error"
    assert "refund is not read-only" in str(results["refund"].content)
    assert results["search"].content == "search ran"


def test_a_stubbed_tool_without_a_recorded_output_is_refused(
    start_runtime: Callable[[str], Runtime],
) -> None:
    runtime = start_runtime('{"tc.tool_modes": {"lookup": "stub"}}')
    agent = create_agent(
        FakeChat.scripted([tool_call("call-1", "lookup")]),
        tools=[lookup],
        middleware=[middleware(runtime)],
    )
    TOOL_RUNS.clear()

    messages = ask(agent)["messages"]

    assert TOOL_RUNS == []
    (result,) = [message for message in messages if isinstance(message, ToolMessage)]
    assert result.status == "error"
    assert "no recorded output" in str(result.content)


def test_a_tripped_guard_stops_the_run_at_its_next_call_and_is_stamped_on_its_span(
    start_runtime: Callable[[str], Runtime],
) -> None:
    runtime = start_runtime('{"tc.guards": {"max_steps": 1}}')
    spans = Spans()
    llm = FakeChat.scripted([tool_call("call-1", "notes")])
    agent = create_agent(llm, tools=[notes], middleware=[middleware(runtime, spans)])
    TOOL_RUNS.clear()

    with pytest.raises(GuardTrippedError, match="max_steps"):
        ask(agent, "Take notes")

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


def test_the_ticket_is_kept_in_the_threads_state(started: Services) -> None:
    _, runtime = started.start_runtime(SESSION_STUDY)
    agent = create_agent(FakeChat(), middleware=[middleware(runtime)], checkpointer=InMemorySaver())

    first = ask(agent, "Hi", thread="session-1")[TICKET_STATE_KEY]
    second = ask(agent, "Again", thread="session-1")[TICKET_STATE_KEY]

    assert isinstance(first, str)
    assert second == first


def test_a_caller_names_the_session_and_its_ticket(started: Services) -> None:
    _, runtime = started.start_runtime(SESSION_STUDY)
    issued: list[str] = []

    def session_of(graph_runtime: Any) -> RunSession:
        del graph_runtime
        return RunSession(session_id="session-1", ticket=issued[0] if issued else None)

    agent = create_agent(FakeChat(), middleware=[middleware(runtime, session_of=session_of)])
    issued.append(ask(agent)[TICKET_STATE_KEY])

    assert ask(agent)[TICKET_STATE_KEY] == issued[0]
    assert runtime.open_trace_count == 0


def test_a_run_in_the_callers_span_is_its_trace(start_runtime: Callable[[str], Runtime]) -> None:
    runtime = start_runtime("{}")
    spans = Spans()
    agent = create_agent(FakeChat(), middleware=[middleware(runtime, spans)])

    spans.run_in_span("handle request", lambda: ask(agent))

    caller = spans.finished("handle request")
    call = spans.finished("chat")
    assert call.parent is not None
    assert call.parent.span_id == caller.context.span_id
    assert not [
        span for span in spans.exporter.get_finished_spans() if span.name.startswith("invoke_agent")
    ]
    assert spans.stamps("chat")[attributes.CONFIG_NAME] == CONFIG


class UnavailableError(Exception):
    status_code = 503


class BadRequestError(Exception):
    status_code = 400


class FailingChat(FakeChat):
    """A chat model whose provider answers every request with `error`."""

    error: type[Exception] = UnavailableError

    def _generate(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise self.error


def test_a_failed_call_ends_its_run(start_runtime: Callable[[str], Runtime]) -> None:
    runtime = start_runtime("{}")
    spans = Spans()

    agent = create_agent(FailingChat(), middleware=[middleware(runtime, spans)])

    with pytest.raises(UnavailableError):
        ask(agent)

    # The failed call's frames and traceback held the scope until collected.
    gc.collect()
    assert runtime.open_trace_count == 0
    assert not spans.finished("chat").status.is_ok
    assert spans.finished(f"invoke_agent {CONFIG}") is not None


def test_a_client_error_other_than_429_leaves_its_endpoint_in_the_pool(
    start_runtime: Callable[[str], Runtime],
) -> None:
    runtime = start_runtime('{"tc.endpoints": {"default": [{"id": "a"}, {"id": "b"}]}}')
    agent = create_agent(
        FakeChat(),
        middleware=[
            middleware(runtime, models={"a": FailingChat(error=BadRequestError), "b": FakeChat()})
        ],
    )

    def is_refused() -> bool:
        try:
            ask(agent)
        except BadRequestError:
            return True
        return False

    # Half the calls go to `a`: an ejected `a` would take none after the first.
    assert sum(is_refused() for _ in range(40)) > 1
