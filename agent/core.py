import logging
import re

from dataclasses import dataclass

from .memory import MemoryManager
from .config import Config
from .executor import ToolExecutor
from .llm import Provider
from .registry import ToolRegistry


@dataclass(frozen=True)
class AgentResult:
    status: str
    text: str = ""
    iterations: int = 0


def _log_provider_error(stage, error):
    # Never log exception messages, bodies, headers, prompts or tracebacks.
    def safe(value):
        if isinstance(value, int):
            return str(value)
        if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.\[\]-]{1,120}", value):
            return value
        return "-"
    logging.getLogger(__name__).warning(
        "provider_error stage=%s exception=%s status=%s code=%s param=%s request_id=%s",
        stage, safe(type(error).__name__), safe(getattr(error, "status_code", None)),
        safe(getattr(error, "code", None)), safe(getattr(error, "param", None)),
        safe(getattr(error, "request_id", None)),
    )


class Agent:
    def __init__(
        self,
        provider: Provider,
        registry: ToolRegistry,
        executor: ToolExecutor,
        config: Config,
        memory: MemoryManager
    ):
        self.provider = provider
        self.registry = registry
        self.executor = executor
        self.config = config
        self.memory = memory

    def run(
        self,
        message: str,
        user_id: str,
        session_id: str
    ) -> AgentResult:

        history = self.memory.get_history(user_id, session_id)

        try:
            self.provider.start(message, history)
        except Exception as error:
            _log_provider_error("start", error)
            return AgentResult("provider_error")

        for iteration in range(1, self.config.max_iterations + 1):
            try:
                response = self.provider.respond(
                    self.registry.definitions()
                )
            except Exception as error:
                _log_provider_error("respond", error)
                return AgentResult(
                    "provider_error",
                    iterations=iteration
                )

            if response.status != "completed":
                return AgentResult(
                    response.status,
                    iterations=iteration
                )

            if not response.tool_calls:
                self.memory.add_message(
                    user_id, session_id, "user", message
                )

                self.memory.add_message(
                    user_id, session_id, "assistant", response.text
                )

                return AgentResult(
                    "completed", response.text, iteration
                )

            for call in response.tool_calls:

                result = self.executor.execute(call)


                try:
                    self.provider.add_tool_result(call, result)
                except Exception as error:
                    _log_provider_error("add_tool_result", error)
                    return AgentResult(
                        "provider_error",
                        iterations=iteration
                    )

        return AgentResult(
            "max_iterations",
            iterations=self.config.max_iterations
        )
