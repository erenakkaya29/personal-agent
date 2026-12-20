import inspect
import math
from copy import deepcopy
from dataclasses import dataclass
from typing import Callable, get_type_hints


TYPE_MAPPING = {int: "integer", float: "number", str: "string", bool: "boolean"}


@dataclass(frozen=True)
class Tool:
    function: Callable
    parameters: dict
    description: str


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def tool(self, function):
        """Register a function; also usable as @registry.tool."""
        name = function.__name__
        if name in self._tools:
            raise ValueError(f"Duplicate tool: {name}")
        properties = {}
        hints = get_type_hints(function)
        for key, parameter in inspect.signature(function).parameters.items():
            if parameter.kind not in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            ):
                raise ValueError("Tools need named parameters.")
            annotation = hints.get(key)
            if annotation not in TYPE_MAPPING:
                raise ValueError(f"Unsupported annotation: {key}")
            if parameter.default is not inspect.Parameter.empty:
                raise ValueError("All tool parameters must be required.")
            properties[key] = {"type": TYPE_MAPPING[annotation]}
        parameters = {
            "type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False,
        }
        self._tools[name] = Tool(function, parameters, inspect.getdoc(function) or "")
        return function

    def definitions(self):
        """Provider-neutral definitions; adapters choose their wire format."""
        return [
            {"name": name, "description": tool.description,
             "parameters": deepcopy(tool.parameters)}
            for name, tool in self._tools.items()
        ]

    def get(self, name):
        return self._tools.get(name)

    def validate(self, tool, arguments):
        if not isinstance(arguments, dict):
            raise ValueError("Arguments must be an object.")
        properties = tool.parameters["properties"]
        if arguments.keys() != properties.keys():
            raise ValueError("Arguments must match required parameters exactly.")
        for name, value in arguments.items():
            kind = properties[name]["type"]
            valid = {
                "integer": type(value) is int,
                "number": type(value) in (int, float),
                "string": type(value) is str,
                "boolean": type(value) is bool,
            }[kind]
            if not valid or (type(value) is float and not math.isfinite(value)):
                raise ValueError("Argument type does not match schema.")
