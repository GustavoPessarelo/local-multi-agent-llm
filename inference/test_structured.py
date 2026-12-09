import json
from unittest import TestCase

from fastapi.testclient import TestClient

from .backend import GenerationResult
from .server import create_app
from .structured import StructuredOutputError, parse, validate_request
from .test_server import Backend


TOOLS = [{"type": "function", "function": {"name": "multiply", "parameters": {
    "type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}}}]
ENVELOPE = json.dumps({"type": "tool_calls", "tool_calls": [
    {"name": "multiply", "arguments": {"a": 3}}, {"name": "multiply", "arguments": {"a": 4}}]})


class StructuredTests(TestCase):
    def test_multiple_calls_pairing_and_choice(self):
        message, finish = parse(ENVELOPE, "stop", "json_envelope", TOOLS, "auto")
        self.assertEqual(finish, "tool_calls")
        self.assertIsNone(message["content"])
        ids = [call["id"] for call in message["tool_calls"]]
        self.assertEqual(len(set(ids)), 2)
        history = [{"role": "user", "content": "calculate"}, message]
        with self.assertRaises(ValueError):
            validate_request(history, TOOLS, "auto")
        results = [{"role": "tool", "tool_call_id": i, "content": "actual result"} for i in ids]
        validate_request(history + results, TOOLS, "auto")
        results[0]["tool_call_id"] = "unknown"
        with self.assertRaises(ValueError):
            validate_request(history + results, TOOLS, "auto")
        with self.assertRaises(StructuredOutputError):
            parse(ENVELOPE, "stop", "json_envelope", TOOLS, "none")

    def test_malformed_truncated_and_native_calls(self):
        for text, finish in [(ENVELOPE, "length"), (ENVELOPE[:-1], "stop"), ('{"type":"tool_calls","tool_calls":[]}', "stop")]:
            with self.assertRaises(StructuredOutputError):
                parse(text, finish, "json_envelope", TOOLS, "auto")
        for text in ['<tool_call', '<tool_call>{"name":"multiply","arguments":{}}', '<tool_call>{bad}</tool_call>']:
            with self.assertRaises(StructuredOutputError):
                parse(text, "stop", "qwen_tool_call", TOOLS, "auto")
        message, finish = parse('<tool_call>{"name":"multiply","arguments":{"a":3}}</tool_call>' * 2,
                                 "stop", "qwen_tool_call", TOOLS, "auto")
        self.assertEqual(len(message["tool_calls"]), 2)

    def test_http_streams_only_complete_calls_and_counts_rendered_prompt(self):
        class StructuredBackend(Backend):
            context_limit = 4096

            def encode(self, messages):
                self.rendered = messages
                return list(range(sum(len(m.get("content") or "") for m in messages)))

            def generate(self, prompt, options, trace, cancelled, emit):
                self.last_trace = trace
                self.assert_no_emit = emit is None
                return GenerationResult(ENVELOPE, "stop", {"prompt_tokens": len(prompt), "generated_tokens": 20}, [])

        backend = StructuredBackend()
        with TestClient(create_app(backend)) as client:
            body = {"model": "fixture", "messages": [{"role": "user", "content": "calculate"}], "tools": TOOLS}
            response = client.post("/v1/chat/completions", json=body, headers={"x-local-agent-protocol": "delegate-v1"})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertFalse(backend.last_trace.route_protocol)
            self.assertTrue(backend.assert_no_emit)
            self.assertGreater(response.json()["usage"]["prompt_tokens"], len("calculate"))
            response = client.post("/v1/chat/completions", json={**body, "stream": True})
            events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]
            calls = events[1]["choices"][0]["delta"]["tool_calls"]
            self.assertEqual([c["index"] for c in calls], [0, 1])
            self.assertEqual(events[-1]["choices"][0]["finish_reason"], "tool_calls")
            self.assertNotIn('"type":"tool_calls"', response.text)
            self.assertEqual(client.post("/v1/chat/completions", json={**body, "max_tokens": 4096}).status_code, 400)
