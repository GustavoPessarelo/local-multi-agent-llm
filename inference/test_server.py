import json
from threading import Event
from unittest import TestCase

import anyio
from fastapi.testclient import TestClient

from .backend import CapacityError, GenerationResult
from .server import create_app


class Backend:
    model_id = "fixture"
    context_limit = 32
    default_max_tokens = 4

    def __init__(self):
        self.started = Event()
        self.stopped = Event()

    def load(self):
        pass

    def unload(self):
        pass

    def encode(self, messages):
        return list(range(len(messages[0]["content"].split())))

    def generate(self, prompt, options, trace, cancelled, emit):
        self.last_trace = trace
        if trace.run_id == "disconnect":
            self.started.set()
            if cancelled.wait(2):
                self.stopped.set()
        if trace.run_id == "oom":
            raise CapacityError("Fixture exhausted its CUDA budget.")
        if emit and not cancelled.is_set():
            emit("hello")
        return GenerationResult("hello", "stop", {"prompt_tokens": len(prompt), "generated_tokens": 2}, [1, 2])


class ServerTest(TestCase):
    url = "/v1/chat/completions"
    payload = {"model": "fixture", "messages": [{"role": "user", "content": "hello"}]}

    def test_graph_metadata_validation_and_trace_forwarding(self):
        backend = Backend()
        with TestClient(create_app(backend)) as client:
            hints = [{"agent_id": "worker", "model": "fixture", "probability": .8,
                      "parent_agent_id": "router", "depth": 1}]
            response = client.post(self.url, json=self.payload, headers={
                "x-local-successors": json.dumps(hints), "x-local-graph-id": "version-3", "x-local-session-id": "chat-4",
                "x-local-agent-id": "router", "x-local-agent-role": "routing", "x-local-agent-protocol": "delegate-v1",
                "x-local-invocation-id": "inv-child", "x-local-parent-invocation-id": "inv-parent"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(backend.last_trace.successors, tuple(hints))
            self.assertEqual(backend.last_trace.graph_id, "version-3")
            self.assertEqual(backend.last_trace.session_id, "chat-4")
            self.assertEqual(backend.last_trace.agent_role, "routing")
            self.assertEqual(backend.last_trace.invocation_id, "inv-child")
            self.assertEqual(backend.last_trace.parent_invocation_id, "inv-parent")
            self.assertTrue(backend.last_trace.route_protocol)
            hints[0]["probability"] = float("nan")
            self.assertEqual(client.post(self.url, json=self.payload,
                                         headers={"x-local-successors": json.dumps(hints)}).status_code, 400)

    def test_usage_and_finish_reason_in_both_modes(self):
        with TestClient(create_app(Backend())) as client:
            self.assertEqual(client.get("/v1/models").json()["data"][0]["id"], "fixture")
            response = client.post(self.url, json=self.payload).json()
            self.assertEqual(response["choices"][0]["message"]["content"], "hello")
            self.assertEqual(response["usage"]["total_tokens"], 3)
            self.assertNotIn("local_metrics", response)
            response = client.post(
                self.url, json={**self.payload, "stream": True, "stream_options": {"include_usage": True}},
                headers={"x-local-inference-metrics": "1"},
            )
            events = [line.removeprefix("data: ") for line in response.text.splitlines() if line.startswith("data: ")]
            self.assertEqual(events.pop(), "[DONE]")
            role, text, finish, usage = map(json.loads, events)
            self.assertEqual(role["choices"][0]["delta"]["role"], "assistant")
            self.assertEqual(text["choices"][0]["delta"]["content"], "hello")
            self.assertEqual(finish["choices"][0]["finish_reason"], "stop")
            self.assertEqual(usage["choices"], [])
            self.assertEqual(usage["usage"]["completion_tokens"], 2)
            self.assertEqual(usage["local_metrics"]["generated_tokens"], 2)

    def test_capacity_and_context_errors_reach_the_client(self):
        with TestClient(create_app(Backend())) as client:
            response = client.post(self.url, json={**self.payload, "max_tokens": 32, "stream": True})
            self.assertEqual(response.status_code, 400)
            headers = {"x-local-run-id": "oom"}
            response = client.post(self.url, json=self.payload, headers=headers)
            self.assertEqual(response.status_code, 503)
            response = client.post(self.url, json={**self.payload, "stream": True}, headers=headers)
            self.assertIn('"code":"capacity_exceeded"', response.text)
            self.assertNotIn('"finish_reason":"stop"', response.text)

    def test_disconnect_stops_active_generation(self):
        backend = Backend()
        app = create_app(backend)

        async def exercise():
            request_sent = False

            async def receive():
                nonlocal request_sent
                if not request_sent:
                    request_sent = True
                    return {"type": "http.request", "body": json.dumps({**self.payload, "stream": True}).encode()}
                if not await anyio.to_thread.run_sync(backend.started.wait, 1):
                    raise AssertionError("Generation never started")
                return {"type": "http.disconnect"}

            async def send(message):
                pass

            scope = {
                "type": "http", "method": "POST", "path": self.url, "headers": [
                    (b"content-type", b"application/json"), (b"x-local-run-id", b"disconnect"),
                ], "query_string": b"", "scheme": "http",
            }
            with anyio.fail_after(2):
                await app(scope, receive, send)

        anyio.run(exercise)
        self.assertTrue(backend.stopped.is_set())

    def test_punctuation_and_split_utf8_stream_without_waiting_for_whitespace(self):
        from .pytorch_backend import ChatTextStreamer

        class ByteTokenizer:
            def decode(self, tokens, **kwargs):
                return bytes(tokens).decode("utf-8", errors="replace")

        chunks = []
        streamer = ChatTextStreamer(ByteTokenizer(), ("XYZ",), chunks.append)
        streamer.put(ord(","))
        self.assertEqual(chunks, [","])
        for byte in "🙂".encode()[:-1]:
            streamer.put(byte)
            self.assertEqual(chunks, [","])
        streamer.put("🙂".encode()[-1])
        self.assertEqual(chunks, [",", "🙂"])
        for byte in b"XYZ":
            streamer.put(byte)
        streamer.end()
        self.assertTrue(streamer.stopped)
        self.assertEqual(chunks, [",", "🙂"])
