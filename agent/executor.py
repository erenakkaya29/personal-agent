import json
from dataclasses import asdict, dataclass

from .registry import ToolRegistry


@dataclass(frozen=True)
class ToolResult:
    success: bool
    result: object = None
    error_type: str | None = None
    error: str | None = None

    def to_json(self):
        return json.dumps(asdict(self), ensure_ascii=False, allow_nan=False)


class ToolExecutor:
    def __init__(self, registry: ToolRegistry):
        self.registry = registry

    def execute(self, call):
        tool = self.registry.get(call.name)
        if tool is None:
            return ToolResult(False, error_type="UnknownTool", error="Tool is not registered.")
        try:
            arguments = json.loads(call.arguments)
            self.registry.validate(tool, arguments)
        except (ValueError, TypeError, RecursionError):
            return ToolResult(False, error_type="InvalidArguments", error="Arguments do not match tool schema.")
        try:
            result = ToolResult(True, result=tool.function(**arguments))
            result.to_json()  # Reject values that cannot be sent back as JSON.
            return result
        except Exception as error:
            # Exception messages may contain credentials or private input.
            return ToolResult(False, error_type=type(error).__name__, error="Tool execution failed.")
