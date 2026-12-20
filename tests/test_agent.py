import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from agent.config import Config
from agent.core import Agent
from agent.executor import ToolExecutor, ToolResult
from agent.llm import ModelResponse, OpenAIResponsesAdapter, ToolCall
from agent.registry import ToolRegistry
from agent.memory import MemoryManager
from tools.calculator import add, register_calculator


class FakeProvider:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.results = []
        self.requests = 0

    def start(self, message, history):
        self.message = message
        self.history = history

    def respond(self, tools):
        self.requests += 1
        return next(self.responses)

    def add_tool_result(self, call, result):
        self.results.append((call, result))


class RegistryTests(unittest.TestCase):
    def test_decorator_and_instance_isolation(self):
        first, second = ToolRegistry(), ToolRegistry()
        self.assertIs(first.tool(add), add)
        self.assertIsNone(second.get("add"))
        self.assertEqual(add(2, 3), 5)

    def test_strict_schema_and_defensive_copy(self):
        registry = ToolRegistry()
        registry.tool(add)
        schema = registry.definitions()[0]["parameters"]
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(schema["required"], ["a", "b"])
        self.assertEqual(schema["properties"]["a"], {"type": "integer"})
        schema["properties"].clear()
        self.assertIn("a", registry.definitions()[0]["parameters"]["properties"])

    def test_duplicate_and_unsupported_signatures(self):
        registry = ToolRegistry()
        registry.tool(add)
        with self.assertRaises(ValueError):
            registry.tool(add)
        def missing(a): pass
        def default(a: int = 1): pass
        def variadic(*a: int): pass
        def positional(a: int, /): pass
        for function in (missing, default, variadic, positional):
            with self.subTest(function=function.__name__), self.assertRaises(ValueError):
                registry.tool(function)


class ExecutorTests(unittest.TestCase):
    def setUp(self):
        self.registry = ToolRegistry()
        register_calculator(self.registry)
        self.executor = ToolExecutor(self.registry)

    def execute(self, name, arguments):
        return self.executor.execute(ToolCall("call-1", name, arguments))

    def test_four_calculations(self):
        for name, a, b, expected in (
            ("add", 3, 2, 5), ("subtract", 3, 2, 1),
            ("multiply", 3, 2, 6), ("divide", 3, 2, 1.5),
        ):
            with self.subTest(name=name):
                result = self.execute(name, json.dumps({"a": a, "b": b}))
                self.assertTrue(result.success)
                self.assertEqual(result.result, expected)

    def test_unknown_tool(self):
        self.assertEqual(self.execute("missing", "{}").error_type, "UnknownTool")

    def test_invalid_arguments_never_execute(self):
        for arguments in ('bad', '[]', 'null', '{}', '{"a":1}',
                          '{"a":1,"b":2,"extra":3}', '{"a":true,"b":2}',
                          '{"a":"1","b":2}', '{"a":1.5,"b":2}'):
            with self.subTest(arguments=arguments):
                self.assertEqual(self.execute("add", arguments).error_type, "InvalidArguments")
        self.assertFalse(self.execute("divide", '{"a":NaN,"b":1}').success)

    def test_exception_is_structured_and_redacted(self):
        result = self.execute("divide", '{"a":1,"b":0}')
        self.assertFalse(result.success)
        self.assertEqual(result.error_type, "ZeroDivisionError")
        @self.registry.tool
        def broken():
            raise RuntimeError("PRIVATE_SECRET_SENTINEL")
        self.assertNotIn("PRIVATE_SECRET_SENTINEL", self.execute("broken", '{}').to_json())

    def test_non_json_result(self):
        @self.registry.tool
        def unsupported():
            return object()
        self.assertFalse(self.execute("unsupported", '{}').success)


class AgentTests(unittest.TestCase):
    def make_agent(self, provider, limit=5):
        registry = ToolRegistry()
        register_calculator(registry)
        return Agent(provider, registry, ToolExecutor(registry), Config(max_iterations=limit), MemoryManager())

    def test_tool_then_final_response(self):
        call = ToolCall("c1", "add", '{"a":2,"b":3}')
        provider = FakeProvider([ModelResponse("completed", tool_calls=(call,)),
                                 ModelResponse("completed", "5")])
        result = self.make_agent(provider).run("Hesapla", "user_1", "session_1")
        self.assertEqual((result.status, result.text, result.iterations), ("completed", "5", 2))
        self.assertEqual(provider.results[0][1].result, 5)

    def test_tool_error_returns_to_provider(self):
        call = ToolCall("c", "divide", '{"a":1,"b":0}')
        provider = FakeProvider([ModelResponse("completed", tool_calls=(call,)),
                                 ModelResponse("completed", "Sıfıra bölünemez.")])
        self.assertEqual(self.make_agent(provider).run("x", "user_1", "session_1").status, "completed")
        self.assertFalse(provider.results[0][1].success)

    def test_status_stops_before_execution(self):
        for status in ("incomplete", "failed", "cancelled", "in_progress"):
            provider = FakeProvider([ModelResponse(status, tool_calls=(ToolCall("c", "add", '{}'),))])
            self.assertEqual(self.make_agent(provider).run("x", "user_1", "session_1").status, status)
            self.assertEqual(provider.results, [])

    def test_iteration_bound(self):
        response = ModelResponse("completed", tool_calls=(ToolCall("c", "add", '{"a":1,"b":1}'),))
        provider = FakeProvider([response] * 6)
        result = self.make_agent(provider).run("x", "user_1", "session_1")
        self.assertEqual((result.status, result.iterations, provider.requests), ("max_iterations", 5, 5))

    def test_provider_errors(self):
        provider = FakeProvider([])
        self.assertEqual(self.make_agent(provider).run("x", "user_1", "session_1").status, "provider_error")
        provider.start = Mock(side_effect=RuntimeError("private"))
        self.assertEqual(self.make_agent(provider).run("x", "user_1", "session_1").iterations, 0)

    def test_sequential_results(self):
        calls = (ToolCall("1", "add", '{"a":1,"b":2}'),
                 ToolCall("2", "multiply", '{"a":3,"b":4}'))
        provider = FakeProvider([ModelResponse("completed", tool_calls=calls), ModelResponse("completed", "done")])
        self.make_agent(provider).run("x", "user_1", "session_1")
        self.assertEqual([call.call_id for call, _ in provider.results], ["1", "2"])

    def test_invalid_limit(self):
        with self.assertRaises(ValueError):
            Config(max_iterations=0)


class AdapterTests(unittest.TestCase):
    def test_history_reasoning_and_wire_format(self):
        reasoning = SimpleNamespace(type="reasoning", id="reasoning-1")
        call = SimpleNamespace(type="function_call", call_id="c", name="add", arguments='{"a":1,"b":2}')
        client = Mock()
        client.responses.create.side_effect = [
            SimpleNamespace(status="completed", output=[reasoning, call], output_text=""),
            SimpleNamespace(status="completed", output=[], output_text="3"),
        ]
        registry = ToolRegistry()
        registry.tool(add)
        adapter = OpenAIResponsesAdapter(client, Config())
        adapter.start("hello", [])
        response = adapter.respond(registry.definitions())
        adapter.add_tool_result(response.tool_calls[0], ToolResult(True, 3))
        self.assertEqual(adapter.respond(registry.definitions()).text, "3")
        first, second = [call.kwargs for call in client.responses.create.call_args_list]
        self.assertEqual(len(first["input"]), 2)
        self.assertIs(second["input"][2], reasoning)
        self.assertIs(second["input"][3], call)
        self.assertEqual(second["input"][4]["call_id"], "c")
        self.assertTrue(first["tools"][0]["strict"])
        self.assertFalse(first["parallel_tool_calls"])
        self.assertEqual(first["model"], "gpt-6-luna")
        self.assertEqual(first["reasoning"], {"effort": "low"})
        self.assertEqual(first["max_output_tokens"], 1000)
        adapter.start("new run", [])
        self.assertEqual(len(adapter._history), 2)

    def test_incomplete_output_is_not_committed(self):
        client = Mock()
        client.responses.create.return_value = SimpleNamespace(status="incomplete", output=[object()], output_text="partial")
        adapter = OpenAIResponsesAdapter(client, Config())
        adapter.start("x", [])
        self.assertEqual(adapter.respond([]).tool_calls, ())
        self.assertEqual(len(adapter._history), 2)


class MemoryIntegrationTests(unittest.TestCase):
    """Exercise the real Agent, adapter and memory without a network client."""

    def setUp(self):
        self.client = Mock()
        self.client.responses.create.return_value = SimpleNamespace(
            status="completed", output=[], output_text="Merhaba")
        self.memory = MemoryManager()
        self.adapter = OpenAIResponsesAdapter(self.client, Config())
        registry = ToolRegistry()
        self.agent = Agent(self.adapter, registry, ToolExecutor(registry),
                           Config(max_iterations=1), self.memory)

    def test_second_turn_receives_history(self):
        self.assertEqual(self.agent.run("Ben Eren", "u", "s").status, "completed")
        self.assertEqual(self.agent.run("Adim ne?", "u", "s").status, "completed")
        first, second = [call.kwargs["input"]
                         for call in self.client.responses.create.call_args_list]
        self.assertEqual(first[1:], [{"role": "user", "content": "Ben Eren"}])
        self.assertEqual(second[1:], [
            {"role": "user", "content": "Ben Eren"},
            {"role": "assistant", "content": "Merhaba"},
            {"role": "user", "content": "Adim ne?"},
        ])

    def test_user_and_session_isolation(self):
        for user, session, message in [("u1", "s1", "A"), ("u2", "s1", "B"),
                                       ("u1", "s2", "C"), ("u1", "s1", "D")]:
            self.assertEqual(self.agent.run(message, user, session).status, "completed")
        inputs = [call.kwargs["input"][1:]
                  for call in self.client.responses.create.call_args_list]
        for index, message in enumerate(["A", "B", "C"]):
            self.assertEqual(inputs[index], [{"role": "user", "content": message}])
        self.assertEqual(inputs[3], [
            {"role": "user", "content": "A"},
            {"role": "assistant", "content": "Merhaba"},
            {"role": "user", "content": "D"},
        ])

    def test_default_sliding_window_reaches_provider(self):
        for index in range(12):
            self.agent.run(str(index), "u", "s")
        history = self.client.responses.create.call_args.kwargs["input"][1:-1]
        self.assertEqual(len(history), 20)
        self.assertEqual(history[0], {"role": "user", "content": "1"})
        self.assertEqual(history[-1], {"role": "assistant", "content": "Merhaba"})

    def test_failed_turns_do_not_commit_and_next_run_resets_wire_history(self):
        for failure in ("start", "respond", "tool_result", "failed", "incomplete",
                        "cancelled", "in_progress", "max_iterations"):
            with self.subTest(failure=failure):
                self.setUp()
                self.agent.run("saved", "u", "s")
                before = self.memory.get_history("u", "s")
                if failure in ("start", "tool_result"):
                    method = "start" if failure == "start" else "add_tool_result"
                    original = getattr(self.adapter, method)
                    setattr(self.adapter, method, Mock(side_effect=RuntimeError("private")))
                if failure == "respond":
                    self.client.responses.create.side_effect = RuntimeError("private")
                elif failure in ("tool_result", "max_iterations"):
                    self.client.responses.create.return_value = SimpleNamespace(
                        status="completed", output_text="", output=[SimpleNamespace(
                            type="function_call", call_id="c", name="missing", arguments="{}")])
                elif failure != "start":
                    self.client.responses.create.return_value = SimpleNamespace(
                        status=failure, output=[object()], output_text="partial")
                result = self.agent.run("failed message", "u", "s")
                expected = "provider_error" if failure in ("start", "respond", "tool_result") else failure
                self.assertEqual(result.status, expected)
                self.assertEqual(self.memory.get_history("u", "s"), before)
                if failure in ("start", "tool_result"):
                    setattr(self.adapter, method, original)
                self.client.responses.create.side_effect = None
                self.client.responses.create.return_value = SimpleNamespace(
                    status="completed", output=[], output_text="recovered")
                self.assertEqual(self.agent.run("retry", "u", "s").status, "completed")
                self.assertEqual(self.client.responses.create.call_args.kwargs["input"][1:],
                                 before + [{"role": "user", "content": "retry"}])


if __name__ == "__main__":
    unittest.main()
