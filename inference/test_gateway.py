import json
from unittest import TestCase

import httpx
from fastapi.testclient import TestClient

from .gateway import create_gateway
from .test_structured import TOOLS, ENVELOPE


class GatewayTests(TestCase):
    def config(self):
        return {"engines": {"vllm": {"url": "http://127.0.0.1:1238/v1",
                                     "models": {"vllm/test": "native"}}}}

    def test_models_routing_stream_usage_and_private_headers(self):
        def upstream(request):
            body = json.loads(request.content)
            self.assertEqual(body["model"], "native")
            self.assertNotIn("x-local-successors", request.headers)
            return httpx.Response(200, text='data: {"model":"native","choices":[{"delta":{"content":"OK"}}]}\n\n'
                'data: {"model":"native","choices":[],"usage":{"completion_tokens":1}}\n\ndata: [DONE]\n\n')
        with TestClient(create_gateway(self.config(), httpx.MockTransport(upstream))) as client:
            self.assertEqual(client.get("/v1/models").json()["data"][0]["owned_by"], "vllm")
            response = client.post("/v1/chat/completions", json={"model": "vllm/test", "stream": True},
                                   headers={"x-local-successors": "[]"})
            self.assertIn('"model": "vllm/test"', response.text)
            self.assertIn('"completion_tokens": 1', response.text)
            self.assertTrue(response.text.endswith("data: [DONE]\n\n"))

    def test_unavailable_backend_does_not_fall_back(self):
        def unavailable(request):
            raise httpx.ConnectError("offline")
        with TestClient(create_gateway(self.config(), httpx.MockTransport(unavailable))) as client:
            self.assertEqual(client.get("/health").json()["engines"]["vllm"], "unavailable")
            self.assertEqual(client.post("/v1/chat/completions", json={"model": "vllm/test"}).status_code, 503)
            self.assertEqual(client.post("/v1/chat/completions", json={"model": "unknown"}).status_code, 404)
            self.assertEqual(client.post("/v1/chat/completions", json=[]).status_code, 400)

    def test_remote_engine_is_rejected(self):
        config = self.config()
        config["engines"]["vllm"]["url"] = "https://example.com/v1"
        with self.assertRaises(ValueError):
            create_gateway(config)

    def test_pytorch_aliases_translate_successors_and_keep_trace(self):
        config = {"engines": {"pytorch": {"url": "http://127.0.0.1:1237/v1",
                                            "models": {"pytorch/test": "native"}}}}
        def upstream(request):
            self.assertEqual(request.headers["x-local-agent-id"], "router")
            self.assertEqual(json.loads(request.headers["x-local-successors"])[0]["model"], "native")
            return httpx.Response(200, json={"model": "native", "choices": [], "usage": {"completion_tokens": 2}})
        with TestClient(create_gateway(config, httpx.MockTransport(upstream))) as client:
            result = client.post("/v1/chat/completions", json={"model": "pytorch/test"}, headers={
                "x-local-agent-id": "router", "x-local-successors": '[{"agent_id":"next","model":"pytorch/test"}]'})
            self.assertEqual(result.json()["model"], "pytorch/test")

    def test_native_structured_forwarding_normalization_and_stream_usage(self):
        config = self.config()
        config["engines"]["vllm"]["tool_calling"] = "native"
        def upstream(request):
            body = json.loads(request.content)
            self.assertEqual(body["tools"], TOOLS)
            self.assertEqual(body["tool_choice"], "required")
            self.assertFalse(body["stream"])
            return httpx.Response(200, json={"id": "native-1", "model": "native", "choices": [{
                "index": 0, "message": {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "call_native", "type": "function", "function": {"name": "multiply", "arguments": '{"a":3}'}}]},
                "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 42, "completion_tokens": 12}})
        with TestClient(create_gateway(config, httpx.MockTransport(upstream))) as client:
            body = {"model": "vllm/test", "messages": [{"role": "user", "content": "calculate"}],
                    "tools": TOOLS, "tool_choice": "required"}
            response = client.post("/v1/chat/completions", json=body)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["choices"][0]["finish_reason"], "tool_calls")
            response = client.post("/v1/chat/completions", json={**body, "stream": True,
                "stream_options": {"include_usage": True}})
            self.assertIn('"finish_reason":"tool_calls"', response.text)
            self.assertIn('"prompt_tokens":42', response.text)

    def test_adapter_admission_discards_premature_final_after_complete_call(self):
        from unittest.mock import patch
        config = self.config()
        config["engines"]["vllm"].update(tool_calling="json_envelope", context_limit=4096, tokenizers={"vllm/test": "fixture"})
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return list(range(sum(len(m.get("content") or "") for m in messages)))
        def upstream(request):
            body = json.loads(request.content)
            self.assertNotIn("tools", body)
            self.assertIn("JSON Schema", body["messages"][0]["content"])
            return httpx.Response(200, json={"model": "native", "choices": [{"index": 0,
                "message": {"role": "assistant", "content": ENVELOPE + '>{"type":"final","content":"invented"}'},
                "finish_reason": "stop"}]})
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=Tokenizer()):
            with TestClient(create_gateway(config, httpx.MockTransport(upstream))) as client:
                body = {"model": "vllm/test", "messages": [{"role": "user", "content": "calculate"}], "tools": TOOLS}
                response = client.post("/v1/chat/completions", json=body)
                self.assertEqual(response.status_code, 200, response.text)
                choice = response.json()["choices"][0]
                self.assertEqual(choice["finish_reason"], "tool_calls")
                self.assertIsNone(choice["message"]["content"])
                self.assertNotIn("invented", response.text)
                counted = client.post("/v1/chat/tokenize", json=body)
                self.assertEqual(counted.status_code, 200, counted.text)
                self.assertGreater(counted.json()["prompt_tokens"], len("calculate"))
                self.assertEqual(counted.json()["context_limit"], 4096)
                self.assertEqual(client.post("/v1/chat/completions", json={**body, "max_tokens": 4096}).status_code, 400)
        with TestClient(create_gateway(self.config(), httpx.MockTransport(upstream))) as client:
            self.assertEqual(client.post("/v1/chat/completions", json=body).json()["error"]["code"], "unsupported_tools")

    def test_native_schema_profiles_forward_constraints_and_disable_them_for_direct_answers(self):
        from unittest.mock import patch
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs): return [1] * 100
        for profile in ('vllm_json_schema', 'trtllm_json_schema'):
            config = self.config()
            config['engines']['vllm'].update(tool_calling='json_envelope', structured_output=profile,
                context_limit=4096, tokenizers={'vllm/test': 'fixture'})
            def upstream(request):
                body = json.loads(request.content)
                if body['messages'][0]['content'].startswith('Tools are disabled'):
                    self.assertNotIn('response_format', body)
                    text = 'The result is 5.'
                else:
                    format = body['response_format']
                    schema = format['json_schema']['schema'] if profile == 'vllm_json_schema' else format['schema']
                    self.assertIn('anyOf', schema)
                    text = '{"type":"final","content":"The result is 5."}'
                return httpx.Response(200, json={'choices': [{'message': {'role': 'assistant', 'content': text}, 'finish_reason': 'stop'}]})
            with patch('transformers.AutoTokenizer.from_pretrained', return_value=Tokenizer()):
                with TestClient(create_gateway(config, httpx.MockTransport(upstream))) as client:
                    for choice in ('auto', 'none'):
                        response = client.post('/v1/chat/completions', json={'model': 'vllm/test',
                            'messages': [{'role': 'user', 'content': 'Calculate'}], 'tools': TOOLS, 'tool_choice': choice})
                        self.assertEqual(response.status_code, 200, response.text)
                        self.assertEqual(response.json()['choices'][0]['message']['content'], 'The result is 5.')
