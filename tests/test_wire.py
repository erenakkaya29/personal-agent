import json
import unittest
try:
    import httpx2 as httpx
    from openai import OpenAI
except ImportError:
    httpx = None
from agent.config import Config
from agent.llm import OpenAIResponsesAdapter
from agent.core import Agent, _log_provider_error
from agent.memory import MemoryManager
from agent.registry import ToolRegistry
from agent.executor import ToolExecutor
from tools.calculator import register_calculator
from tools.text import register_text


class WireTests(unittest.TestCase):
    @unittest.skipIf(httpx is None, "SDK dependencies unavailable")
    def test_real_sdk_nonempty_history_without_network(self):
        requests = []
        def handle(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={
                "id": "resp_test", "object": "response", "created_at": 0,
                "model": "offline", "status": "completed", "output": [],
            })
        with OpenAI(api_key="offline-placeholder", max_retries=0,
                    http_client=httpx.Client(transport=httpx.MockTransport(handle))) as client:
            adapter = OpenAIResponsesAdapter(client, Config())
            history = [{"role": "user", "content": "karpuz"},
                       {"role": "assistant", "content": "Not ettim."}]
            adapter.start("hangi meyve?", history)
            adapter.respond([])
            self.assertEqual(requests[0]["input"][1:-1], history)
            self.assertEqual(requests[0]["input"][-1],
                             {"role": "user", "content": "hangi meyve?"})

    @unittest.skipIf(httpx is None, "SDK dependencies unavailable")
    def test_two_agent_turns_with_real_sdk_and_registered_tools(self):
        requests = []
        def handle(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={
                "id": "resp_test", "object": "response", "created_at": 0,
                "model": "offline", "status": "completed",
                "output": [{"type": "message", "id": "msg_test",
                            "role": "assistant", "status": "completed",
                            "content": [{"type": "output_text", "text": "Karpuz.",
                                         "annotations": []}]}],
            })
        registry = ToolRegistry()
        register_calculator(registry)
        register_text(registry)
        memory = MemoryManager()
        with OpenAI(api_key="offline-placeholder", max_retries=0,
                    http_client=httpx.Client(transport=httpx.MockTransport(handle))) as client:
            agent = Agent(OpenAIResponsesAdapter(client, Config()), registry,
                          ToolExecutor(registry), Config(), memory)
            for message in ("en sevdigim meyve karpuz", "hangi meyveyi severim", "?"):
                self.assertEqual(agent.run(message, "u", "s").status, "completed")
        self.assertEqual(len(requests), 3)
        self.assertEqual(requests[1]["input"][2],
                         {"role": "assistant", "content": "Karpuz."})
        self.assertEqual(len(requests[2]["input"]), 6)
        self.assertTrue(requests[1]["tools"])
        self.assertTrue(all(tool["strict"] for tool in requests[1]["tools"]))

    def test_diagnostics_exclude_body_and_unsafe_fields(self):
        error = RuntimeError("SECRET prompt body")
        error.status_code = 400
        error.code = "invalid_request"
        error.param = "input[2].content"
        error.request_id = "req_test"
        with self.assertLogs("agent.core", level="WARNING") as logs:
            _log_provider_error("respond", error)
        output = " ".join(logs.output)
        self.assertNotIn("SECRET", output)
        self.assertIn("status=400", output)
        self.assertIn("request_id=req_test", output)
        error.code = "SECRET with spaces"
        with self.assertLogs("agent.core", level="WARNING") as logs:
            _log_provider_error("start", error)
        self.assertNotIn("SECRET", " ".join(logs.output))
