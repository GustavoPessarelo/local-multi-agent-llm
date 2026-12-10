import json
from unittest import TestCase

from fastapi.testclient import TestClient

from .backend import GenerationResult
from .server import create_app
from .structured import StructuredOutputError, complete_tool_output, parse, validate_arguments, validate_request
from .test_server import Backend
from .scheduling import validate_successors  # Initialize Torch on the test runner thread, not TestClient's event loop.


TOOLS = [{"type": "function", "function": {"name": "multiply", "parameters": {
    "type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}}}]
ENVELOPE = json.dumps({"type": "tool_calls", "tool_calls": [
    {"name": "multiply", "arguments": {"a": 3}}, {"name": "multiply", "arguments": {"a": 4}}]})


class StructuredTests(TestCase):
    def test_native_valid_boundary_stops_before_fabricated_continuation(self):
        call = '<tool_call>{"name":"multiply","arguments":{"a":3}}</tool_call>'
        for index in range(len(call)):
            self.assertFalse(complete_tool_output(call[:index], 'qwen_tool_call', TOOLS, 'auto'))
        self.assertTrue(complete_tool_output(call, 'qwen_tool_call', TOOLS, 'auto'))
        self.assertFalse(complete_tool_output(call.replace('3', '"bad"'), 'qwen_tool_call', TOOLS, 'auto'))
        self.assertTrue(complete_tool_output(ENVELOPE, 'json_envelope', TOOLS, 'auto'))
        self.assertEqual(len(parse(call * 2, 'length', 'qwen_tool_call', TOOLS, 'auto')[0]['tool_calls']), 2)
        with self.assertRaises(StructuredOutputError):
            parse(call + '<tool_call>user', 'length', 'qwen_tool_call', TOOLS, 'auto')

    def test_failed_output_diagnostics_survive_both_response_modes(self):
        class BrokenBackend(Backend):
            context_limit = 4096
            def encode(self, messages):
                return [1] * 8
            def generate(self, prompt, options, trace, cancelled, emit):
                return GenerationResult('{"type":"tool_calls",', 'length', {'prompt_tokens': 8, 'generated_tokens': 12}, [])
        with TestClient(create_app(BrokenBackend())) as client:
            body = {'model': 'fixture', 'messages': [{'role': 'user', 'content': 'calculate'}], 'tools': TOOLS, 'max_tokens': 12}
            for stream in (False, True):
                response = client.post('/v1/chat/completions', json={**body, 'stream': stream}, headers={'x-local-inference-metrics': '1'})
                payload = next(json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: {') and '"error"' in line) if stream else response.json()
                diagnostic = payload['error']['diagnostics']
                self.assertEqual(diagnostic['raw_output'], '{"type":"tool_calls",')
                self.assertEqual((diagnostic['prompt_tokens'], diagnostic['context_limit'], diagnostic['effective_max_tokens'], diagnostic['generated_tokens']), (8, 4096, 12, 12))

    def test_complete_fallback_calls_discard_tail_but_never_repair_invalid_calls(self):
        for tail in ['', '>{"type":"final","content":"premature"}', ' incomplete answer']:
            for finish in ("stop", "length"):
                message, reason = parse(ENVELOPE + tail, finish, "json_envelope", TOOLS, "auto")
                self.assertEqual(reason, "tool_calls")
                self.assertEqual(len(message["tool_calls"]), 2)
                self.assertIsNone(message["content"])
        invalid = [
            '{"type":"tool_calls","tool_calls":[{"name":"multiply","arguments":{"a":"3"}}]}',
            '{"type":"tool_calls","tool_calls":[{"name":"multiply","arguments":{}}]}',
            '{"type":"tool_calls","tool_calls":[{"name":"multiply","arguments":{"a":3,"a":4}}]}',
            ENVELOPE[:-1],
        ]
        for text in invalid:
            with self.assertRaises(StructuredOutputError):
                parse(text + ENVELOPE, "stop", "json_envelope", TOOLS, "auto")
        with self.assertRaises(StructuredOutputError):
            parse('{"type":"final","content":"answer"}' + ENVELOPE, "stop", "json_envelope", TOOLS, "auto")

    def test_execution_schema_rejects_wrong_types_missing_and_extra_arguments(self):
        schema = {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                  "required": ["a", "b"], "additionalProperties": False}
        validate_arguments({"a": 17, "b": 23}, schema)
        for arguments in [{"a": True, "b": 23}, {"a": "17", "b": 23}, {"a": 17}, {"a": 17, "b": 23, "extra": 1}]:
            with self.assertRaises(ValueError):
                validate_arguments(arguments, schema)

    def test_final_text_only_when_tools_disabled_and_generation_complete(self):
        message, reason = parse("The actual product is 391.", "stop", "json_envelope", TOOLS, "none")
        self.assertEqual(message["content"], "The actual product is 391.")
        self.assertEqual(reason, "stop")
        for text, finish, choice in [('The product is 391.', 'length', 'none'),
                                     ('The product is 391.', 'stop', 'auto'),
                                     ('The product is 391. {"type":"tool_calls","tool_calls":[]}', 'stop', 'none'),
                                     ('{"type":"tool_calls",', 'stop', 'none')]:
            with self.assertRaises(StructuredOutputError):
                parse(text, finish, "json_envelope", TOOLS, choice)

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
        for text, finish in [(ENVELOPE[:-1], "length"), (ENVELOPE[:-1], "stop"), ('{"type":"tool_calls","tool_calls":[]}', "stop")]:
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
            counted = client.post("/v1/chat/tokenize", json=body).json()
            self.assertEqual(counted["prompt_tokens"], response.json()["usage"]["prompt_tokens"])
            self.assertEqual(counted["context_limit"], backend.context_limit)
            response = client.post("/v1/chat/completions", json={**body, "stream": True})
            events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]
            calls = events[1]["choices"][0]["delta"]["tool_calls"]
            self.assertEqual([c["index"] for c in calls], [0, 1])
            self.assertEqual(events[-1]["choices"][0]["finish_reason"], "tool_calls")
            self.assertNotIn('"type":"tool_calls"', response.text)
            self.assertEqual(client.post("/v1/chat/completions", json={**body, "max_tokens": 4096}).status_code, 400)
