"""Cliente para servidores OpenAI-compatible acessíveis somente em loopback."""
from __future__ import annotations

import json
from time import monotonic
from urllib.parse import urlparse

import httpx
from django.conf import settings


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


def _chat_payload(model, messages, stream):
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


def complete(model: str, messages: list[dict], response_format: dict | None = None) -> str:
    payload = _chat_payload(model, messages, stream=False)
    if response_format:
        payload["response_format"] = response_format
    response = httpx.post(f"{base_url()}/chat/completions", json=payload, timeout=120)
    response.raise_for_status()
    return response.json()["choices"][0]["message"].get("content", "").strip()


def embed_text(text: str) -> list[float]:
    payload = {"model": settings.LOCAL_EMBEDDING_MODEL, "input": text[:20_000]}
    url = (_loopback_url(settings.LOCAL_EMBEDDING_BASE_URL, "LOCAL_EMBEDDING_BASE_URL")
           if settings.LOCAL_EMBEDDING_BASE_URL else base_url())
    response = httpx.post(f"{url}/embeddings", json=payload, timeout=20)
    response.raise_for_status()
    return [float(value) for value in response.json()["data"][0]["embedding"]]
