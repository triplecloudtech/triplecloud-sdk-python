"""A fake LangChain chat model: it answers each request from a script, or with a short text,
reports the same usage every time, and keeps the requests it was sent.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr

from tests.agents import FAKE_MODEL, INPUT_TOKENS, OUTPUT_TOKENS

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from langchain_core.callbacks import CallbackManagerForLLMRun
    from langchain_core.language_models import LanguageModelInput
    from langchain_core.runnables import Runnable
    from langchain_core.tools import BaseTool


@dataclass(frozen=True)
class FakeRequest:
    """One request the fake was sent."""

    messages: list[BaseMessage]
    settings: dict[str, Any]
    tools: list[str]

    @property
    def system_prompt(self) -> str | None:
        first = self.messages[0] if self.messages else None
        return first.text if isinstance(first, SystemMessage) else None


def tool_call(call_id: str, name: str) -> AIMessage:
    """An answer calling tool `name` with no arguments."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": {}, "id": call_id}])


class FakeChat(BaseChatModel):
    """The fake. Its requests are kept across copies, as LangChain binds them."""

    _script: deque[AIMessage] = PrivateAttr(default_factory=deque)
    _requests: list[FakeRequest] = PrivateAttr(default_factory=list)

    @classmethod
    def scripted(cls, script: Iterable[AIMessage]) -> FakeChat:
        """A fake answering with `script` in order, then with a short text."""
        fake = cls()
        fake._script.extend(script)
        return fake

    @property
    def _llm_type(self) -> str:
        return "fake"

    @property
    def requests(self) -> list[FakeRequest]:
        return list(self._requests)

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        return self.bind(tools=list(tools), tool_choice=tool_choice, **kwargs)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager
        tools = kwargs.pop("tools", [])
        kwargs.pop("tool_choice", None)
        self._requests.append(
            FakeRequest(list(messages), kwargs, [getattr(tool, "name", "") for tool in tools])
        )
        answer = self._script.popleft() if self._script else AIMessage(content="Happy to help.")
        message = answer.model_copy(
            update={
                "usage_metadata": {
                    "input_tokens": INPUT_TOKENS,
                    "output_tokens": OUTPUT_TOKENS,
                    "total_tokens": INPUT_TOKENS + OUTPUT_TOKENS,
                },
                "response_metadata": {"model_name": FAKE_MODEL},
            }
        )
        return ChatResult(generations=[ChatGeneration(message=message)])
