"""A fake Pydantic AI model: it answers each request from a script, or with a short text,
reports the same usage every time, and keeps the requests it was sent.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from tests.agents import FAKE_MODEL, INPUT_TOKENS, OUTPUT_TOKENS

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pydantic_ai.messages import ModelMessage


@dataclass(frozen=True)
class FakeRequest:
    """One request the fake was sent."""

    messages: list[ModelMessage]
    instructions: str | None
    settings: dict[str, Any]
    tools: list[str]

    @property
    def tool_returns(self) -> dict[str, Any]:
        """The content of each tool return the request carries, by tool."""
        return {
            part.tool_name: part.content
            for message in self.messages
            for part in getattr(message, "parts", ())
            if isinstance(part, ToolReturnPart)
        }


def tool_call(call_id: str, name: str) -> ModelResponse:
    """An answer calling tool `name` with no arguments."""
    return ModelResponse(parts=[ToolCallPart(name, {}, tool_call_id=call_id)])


class FakeLlm:
    """The fake, and the model that answers through it."""

    def __init__(self, script: Iterable[ModelResponse] = (), model_name: str = FAKE_MODEL) -> None:
        self._script = deque(script)
        self.requests: list[FakeRequest] = []
        self.model = FunctionModel(self._answer, model_name=model_name)

    def _answer(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.requests.append(
            FakeRequest(
                list(messages),
                info.instructions,
                dict(info.model_settings or {}),
                [tool.name for tool in info.function_tools],
            )
        )
        answer = (
            self._script.popleft()
            if self._script
            else ModelResponse(parts=[TextPart("Happy to help.")])
        )
        answer.usage = RequestUsage(input_tokens=INPUT_TOKENS, output_tokens=OUTPUT_TOKENS)
        return answer
