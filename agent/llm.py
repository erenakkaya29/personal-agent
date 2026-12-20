from dataclasses import dataclass
from typing import Protocol

from .config import Config
from .executor import ToolResult


@dataclass(frozen=True)
class ToolCall:
    call_id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ModelResponse:
    status: str
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()


class Provider(Protocol):
    def start(self, message: str, history: list[dict]) -> None: ...
    def respond(self, tools: list[dict]) -> ModelResponse: ...
    def add_tool_result(self, call: ToolCall, result: ToolResult) -> None: ...


class OpenAIResponsesAdapter:
    """Owns OpenAI history, including opaque reasoning output items.

    start() begins an independent run. One instance serves one run at a time.
    The client is injected, so tests never need an API key.
    """

    def __init__(self, client, config: Config):
        self.client = client
        self.config = config
        self._history = []

    def start(self, message: str, history: list[dict]) -> None:
        self._history = [
            {"role": "developer", "content": self.config.instructions},
            *history,
            {"role": "user", "content": message},
        ]

    def respond(self, tools):
        response = self.client.responses.create(
            model=self.config.model,
            input=list(self._history),
            tools=[{"type": "function", "strict": True, **tool} for tool in tools],
            reasoning={"effort": self.config.reasoning_effort},
            max_output_tokens=self.config.max_output_tokens,
            parallel_tool_calls=False,
        )
        calls = ()
        if response.status == "completed":
            # Preserve ALL output, not just text and function calls.
            self._history.extend(response.output)
            calls = tuple(
                ToolCall(item.call_id, item.name, item.arguments)
                for item in response.output if item.type == "function_call"
            )
        return ModelResponse(response.status, response.output_text or "", calls)

    def add_tool_result(self, call, result):
        self._history.append({
            "type": "function_call_output", "call_id": call.call_id,
            "output": result.to_json(),
        })
