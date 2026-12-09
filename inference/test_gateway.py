import json
from unittest import TestCase

import httpx
from fastapi.testclient import TestClient

from .gateway import create_gateway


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
