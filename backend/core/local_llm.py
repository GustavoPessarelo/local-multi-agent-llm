"""Cliente para servidores OpenAI-compatible acessíveis somente em loopback."""
from __future__ import annotations

import json
import re
from time import monotonic
from urllib.parse import urlparse

import httpx
from django.conf import settings


class InferenceProtocolError(RuntimeError):
    pass


def _loopback_url(value: str, setting: str) -> str:
    value = value.rstrip("/")
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError(f"{setting} deve apontar somente para localhost.")
    return value


def base_url() -> str:
    return _loopback_url(settings.LOCAL_LLM_BASE_URL, "LOCAL_LLM_BASE_URL")


def list_models() -> dict:
    response = httpx.get(f"{base_url()}/models", timeout=10)
    response.raise_for_status()
    return response.json()


def release_invocation(invocation_id, session_id, status):
    try:
        response = httpx.post(f'{base_url()}/invocations/release', json={
            'invocation_id': invocation_id, 'session_id': session_id, 'status': status}, timeout=10)
        return response.is_success or response.status_code in {404, 405}
    except httpx.HTTPError:
        return False


def _inference_headers(run_id, agent_id, successors, on_metrics, graph_id=None, route_protocol=False, session_id=None, agent_role=None):
    headers = {}
    if run_id is not None:
        headers["X-Local-Run-Id"] = str(run_id)
    if agent_id:
        headers["X-Local-Agent-Id"] = agent_id
    if agent_role:
        headers["X-Local-Agent-Role"] = agent_role
    if successors:
        headers["X-Local-Successors"] = json.dumps(successors, separators=(",", ":"))
    if graph_id is not None:
        headers["X-Local-Graph-Id"] = str(graph_id)
    if route_protocol:
        headers["X-Local-Agent-Protocol"] = "delegate-v1"
    if session_id is not None:
        headers["X-Local-Session-Id"] = str(session_id)
    if on_metrics is not None:
        headers["X-Local-Inference-Metrics"] = "1"
    return headers


def _chat_payload(model, messages, stream, tools=None, tool_choice="auto"):
    if tools is not None:
        return {**_chat_payload(model, messages, stream), "tools": tools, "tool_choice": tool_choice}
    payload = {"model": model, "messages": messages, "stream": stream, "temperature": 0.2}
    if settings.LOCAL_LLM_SEED is not None:
        payload["seed"] = settings.LOCAL_LLM_SEED
    return payload


def stream_chat(model: str, messages: list[dict], should_cancel=None, *,
                run_id=None, agent_id=None, successors=(), on_metrics=None, graph_id=None, route_protocol=False, session_id=None, agent_role=None):
    payload = _chat_payload(model, messages, stream=True)
    headers = _inference_headers(run_id, agent_id, successors, on_metrics, graph_id, route_protocol, session_id, agent_role)
    if should_cancel and should_cancel():
        return
    next_cancel_check = monotonic() + 0.1
    with httpx.stream("POST", f"{base_url()}/chat/completions", json=payload, headers=headers, timeout=120) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            now = monotonic()
            if should_cancel and now >= next_cancel_check:
                if should_cancel():
                    return
                next_cancel_check = now + 0.1
            if not line or not line.startswith("data: "):
                continue
            raw = line[6:]
            if raw == "[DONE]":
                break
            try:
                chunk = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(chunk, dict):
                continue
            if isinstance(chunk.get("error"), dict):
                raise RuntimeError(chunk["error"].get("message", "Local inference failed."))
            if on_metrics is not None and isinstance(chunk.get("local_metrics"), dict):
                on_metrics(chunk["local_metrics"])
            try:
                delta = chunk["choices"][0].get("delta", {}).get("content", "")
            except (KeyError, IndexError, TypeError, AttributeError):
                continue
            if delta:
                yield delta


def complete(model: str, messages: list[dict], response_format: dict | None = None, *, tools=None, tool_choice="auto"):
    """Text callers retain strings; tool callers receive the complete structured choice."""
    payload = _chat_payload(model, messages, stream=False, tools=tools, tool_choice=tool_choice)
    if response_format:
        payload["response_format"] = response_format
    response = httpx.post(f"{base_url()}/chat/completions", json=payload, timeout=120)
    response.raise_for_status()
    choice = response.json()["choices"][0]
    if tools is not None:
        return _structured_choice(choice, tools, tool_choice)
    return (choice["message"].get("content") or "").strip()


def embed_text(text: str) -> list[float]:
    payload = {"model": settings.LOCAL_EMBEDDING_MODEL, "input": text[:20_000]}
    url = (_loopback_url(settings.LOCAL_EMBEDDING_BASE_URL, "LOCAL_EMBEDDING_BASE_URL")
           if settings.LOCAL_EMBEDDING_BASE_URL else base_url())
    response = httpx.post(f"{url}/embeddings", json=payload, timeout=20)
    response.raise_for_status()
    return [float(value) for value in response.json()["data"][0]["embedding"]]


def _structured_choice(choice, tools=None, tool_choice="auto"):
    """Validate complete responses before exposing executable function calls."""
    message = choice["message"]
    calls = message.get("tool_calls") or []
    text = message.get('content') or ''
    if not calls and (re.search(r'<\/?tool_call|"(?:tool_calls|tool_call_id)"\s*:|\bcall_agent\s*\(', text)
                      or (re.search(r'"arguments"\s*:', text) and re.search(r'"(?:name|function)"\s*:', text))):
        error = InferenceProtocolError('A textual tool call cannot be published as a final answer; no tools were executed.')
        error.diagnostics = {'raw_output': text, 'finish_reason': choice.get('finish_reason')}
        raise error
    if choice.get("finish_reason") not in {"stop", "tool_calls"}:
        raise RuntimeError("Structured response is incomplete: " + str(choice.get("finish_reason")))
    if bool(calls) != (choice.get("finish_reason") == "tool_calls"):
        raise RuntimeError("Inconsistent tool_calls finish reason.")
    ids = set()
    for call in calls:
        fn = call.get("function", {})
        if call.get("type") != "function" or not isinstance(fn.get("name"), str):
            raise RuntimeError("Invalid function call.")
        try:
            arguments = json.loads(fn["arguments"])
        except (KeyError, ValueError, TypeError) as exc:
            raise RuntimeError("Invalid function arguments.") from exc
        if not isinstance(arguments, dict):
            raise RuntimeError("Function arguments must be a JSON object.")
        if tools is not None and fn["name"] not in {t["function"]["name"] for t in tools}:
            raise RuntimeError("Unavailable function requested.")
        if tool_choice == "none" or (isinstance(tool_choice, dict) and fn["name"] != tool_choice["function"]["name"]):
            raise RuntimeError("Response did not honor tool_choice.")
        if not call.get("id") or call["id"] in ids:
            raise RuntimeError("Missing or duplicate tool call ID.")
        ids.add(call["id"])
    if not calls and (tool_choice == "required" or isinstance(tool_choice, dict)):
        raise RuntimeError("Missing required tool calls.")
    if message.get("role") != "assistant" or (not calls and not isinstance(message.get("content"), str)):
        raise RuntimeError("Invalid structured assistant message.")
    return choice


def stream_structured_chat(model, messages, *, tools, tool_choice="auto", should_cancel=None,
                           on_metrics=None, on_status=None, **metadata):
    """Yield one validated choice after all deltas; never expose partial calls."""
    payload = _chat_payload(model, messages, True, tools, tool_choice)
    payload["stream_options"] = {"include_usage": True}
    payload["temperature"] = metadata.get("temperature", 0.2)
    if metadata.get("max_tokens"):
        payload["max_tokens"] = metadata["max_tokens"]
    headers = _inference_headers(metadata.get("run_id"), metadata.get("agent_id"),
        metadata.get("successors", ()), on_metrics, metadata.get("graph_id"), False,
        metadata.get("session_id"), metadata.get("agent_role"))
    for field in ("invocation_id", "parent_invocation_id"):
        if metadata.get(field):
            headers["X-Local-" + field.replace("_", "-")] = metadata[field]
    message, calls, finish, usage = {"role": "assistant", "content": None}, {}, None, None
    if should_cancel and should_cancel():
        return
    with httpx.stream("POST", f"{base_url()}/chat/completions", json=payload, headers=headers, timeout=120) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if should_cancel and should_cancel():
                return
            if not line.startswith("data: "):
                continue
            if line[6:] == "[DONE]":
                break
            chunk = json.loads(line[6:])
            if on_status and chunk.get("local_status"):
                on_status(chunk["local_status"])
            if chunk.get("error"):
                if chunk["error"].get("code") == "invalid_tool_output":
                    error = InferenceProtocolError(chunk["error"].get("message", "Invalid structured output."))
                    error.diagnostics = chunk["error"].get("diagnostics")
                    raise error
                raise RuntimeError(chunk["error"].get("message", "Local inference failed."))
            if on_metrics and chunk.get("local_metrics"):
                on_metrics(chunk["local_metrics"])
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices", []):
                if choice.get("index", 0) != 0:
                    raise RuntimeError("Only one structured choice is supported.")
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta", {})
                if delta.get("content"):
                    message["content"] = (message["content"] or "") + delta["content"]
                for call in delta.get("tool_calls", []):
                    current = calls.setdefault(call["index"], {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    current["id"] += call.get("id", "")
                    for field in ("name", "arguments"):
                        current["function"][field] += call.get("function", {}).get(field, "")
    if calls:
        message["tool_calls"] = [calls[i] for i in sorted(calls)]
    yield {**_structured_choice({"index": 0, "message": message, "finish_reason": finish}, tools, tool_choice), "usage": usage}


def ensure_model_backend(model, *, on_status=None, should_cancel=None):
    """Wait with progress/cancellation; standalone OpenAI servers need no manager."""
    with httpx.stream("POST", f"{base_url()}/backends/ensure", json={"model": model}, timeout=660) as response:
        if response.status_code in {404, 405}:
            return
        if response.is_error:
            response.read()
            raise RuntimeError(response.json().get('error', {}).get('message', response.text))
        response.raise_for_status()
        ready = False
        for line in response.iter_lines():
            if should_cancel:
                should_cancel()
            if not line.startswith("data: "):
                continue
            status = json.loads(line[6:])
            if on_status:
                on_status(status)
            if status.get("state") == "error":
                raise RuntimeError(status["message"])
            ready |= status.get("state") == "ready"
        if not ready:
            raise RuntimeError("Backend readiness stream ended before the model was ready.")


def count_chat_tokens(model, messages, *, tools, tool_choice="auto"):
    response = httpx.post(f"{base_url()}/chat/tokenize", json={"model": model, "messages": messages,
        "tools": tools, "tool_choice": tool_choice}, timeout=660)
    response.raise_for_status()
    counts = response.json()
    if type(counts.get("prompt_tokens")) is not int or type(counts.get("context_limit")) is not int:
        raise RuntimeError("Inference service did not supply rendered token counts.")
    return counts
