"""Focused client protocol checks; no database or worker is needed."""
import json
from unittest.mock import patch

import httpx
from django.test import SimpleTestCase, override_settings

from . import local_llm

TOOLS = [{"type": "function", "function": {"name": "multiply", "parameters": {"type": "object"}}}]


@override_settings(LOCAL_LLM_BASE_URL="http://127.0.0.1:1235/v1", LOCAL_LLM_SEED=None)
class StructuredClientTests(SimpleTestCase):
    def test_textual_call_cannot_be_published_as_final_content(self):
        for text in ('>{"name":"call_agent","arguments":{"agent_id":"memory","task":"Check"}}',
                     '{"arguments":{},"function":"call_agent"}', '<tool_call>{}</tool_call>'):
            with self.assertRaises(local_llm.InferenceProtocolError):
                local_llm._structured_choice({'message': {'role': 'assistant', 'content': text}, 'finish_reason': 'stop'}, TOOLS)

    def test_complete_preserves_nullable_content_and_tool_ids(self):
        choice = {"index": 0, "finish_reason": "tool_calls", "message": {"role": "assistant", "content": None,
            "tool_calls": [{"id": "call_actual", "type": "function", "function": {"name": "multiply", "arguments": '{"a":17,"b":23}'}}]}}
        response = httpx.Response(200, json={"choices": [choice]}, request=httpx.Request("POST", "http://127.0.0.1"))
        with patch.object(local_llm.httpx, "post", return_value=response) as post:
            self.assertEqual(local_llm.complete("model", [], tools=TOOLS, tool_choice="required"), choice)
            self.assertEqual(post.call_args.kwargs["json"]["tool_choice"], "required")

    def test_stream_assembles_fragments_and_rejects_length(self):
        def frames(finish):
            return [
                {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "multiply", "arguments": '{"a":'}}]}}]},
                {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '17}'}}]}}]},
                {"choices": [{"delta": {}, "finish_reason": finish}]},
            ]
        class Stream:
            def __init__(self, finish): self.finish = finish
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def raise_for_status(self): pass
            def iter_lines(self):
                return iter(["data: " + json.dumps(f) for f in frames(self.finish)] + ["data: [DONE]"])
        with patch.object(local_llm.httpx, "stream", return_value=Stream("tool_calls")):
            results = list(local_llm.stream_structured_chat("model", [], tools=TOOLS))
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["message"]["tool_calls"][0]["function"]["arguments"], '{"a":17}')
        with patch.object(local_llm.httpx, "stream", return_value=Stream("length")):
            with self.assertRaises(RuntimeError):
                list(local_llm.stream_structured_chat("model", [], tools=TOOLS))
