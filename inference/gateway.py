"""Local OpenAI gateway; native engines retain their own batching and caches."""
import argparse
from contextlib import asynccontextmanager, nullcontext
import json
from threading import Event
from types import SimpleNamespace
from pathlib import Path
from urllib.parse import urlparse

import httpx
import anyio
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask
import uvicorn

from . import structured
from .server import ChatRequest, ChatStream
from .lifecycle import BackendManager, BackendLeaseMiddleware
from .catalog import catalog, launch_settings, resolve_model


def normalize_choice(choice, tools, tool_choice):
    message = choice["message"]
    calls = message.get("tool_calls") or []
    if calls:
        if choice.get("finish_reason") != "tool_calls":
            raise structured.StructuredOutputError("Incomplete native tool calls.")
        envelope = {"type": "tool_calls", "tool_calls": calls}
    else:
        envelope = {"type": "final", "content": message.get("content")}
    normalized, finish = structured.parse(json.dumps(envelope),
        "stop" if choice.get("finish_reason") in {"stop", "tool_calls"} else choice.get("finish_reason"),
        "json_envelope", tools, tool_choice)
    if calls:
        normalized["content"] = message.get("content")
    choice.update(message=normalized, finish_reason=finish)


def normalize_payload(payload, adapter, tools, tool_choice, public):
    payload["model"] = public
    choice = payload["choices"][0]
    if adapter:
        choice["message"], choice["finish_reason"] = structured.parse(
            choice["message"].get("content"), choice["finish_reason"], adapter, tools, tool_choice)
    else:
        normalize_choice(choice, tools, tool_choice)
    return payload


def create_gateway(config, transport=None):
    engines = config["engines"]
    active_backend = config.get('active_backend')
    unified = catalog(engines, active_backend) if active_backend else None
    routes = {}
    tokenizers = {}
    for engine, spec in engines.items():
        url = urlparse(spec["url"])
        if url.scheme != "http" or url.hostname not in {"localhost", "127.0.0.1", "::1"} or url.username or url.password:
            raise ValueError("Engine endpoints must be local HTTP URLs.")
        for public, native in spec["models"].items():
            if public in routes:
                raise ValueError("Duplicate public model ID.")
            routes[public] = (engine, native)
    if unified:
        routes = {alias: (active_backend, row['native_model']) for row in unified if row['supported'] for alias in row['aliases']
                  if not (alias.startswith(('vllm/', 'trtllm/')) and row['precision'] != 'bfloat16')}
        # Fallback tokenizer lookups use public aliases, all pointing to the
        # same unchanged checkpoint configured for this native backend.
        if active_backend != 'pytorch':
            tokenizers_by_id = engines[active_backend].setdefault('tokenizers', {})
            for row in unified:
                source = tokenizers_by_id.get(f'{active_backend}/{row["id"].split("/")[-1]}')
                if source:
                    tokenizers_by_id.update({alias: source for alias in row['aliases']})

    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(timeout=httpx.Timeout(600, connect=3), transport=transport,
                                     trust_env=False) as client:
            app.state.client = client
            app.state.backends = BackendManager(engines, client)
            if config.get("managed"):
                app.state.backends.claim()
                if active_backend:
                    for other in engines:
                        if other != active_backend and await app.state.backends.process('status', other):
                            await app.state.backends.process('stop', other)
            try:
                yield
            finally:
                if config.get("managed"):
                    app.state.backends.close()

    app = FastAPI(lifespan=lifespan)
    app.state.routes = routes
    app.state.catalog = unified
    if config.get("managed"):
        app.add_middleware(BackendLeaseMiddleware)
    agent_slot = anyio.Lock()

    @app.post("/v1/backends/ensure")
    async def ensure_backend(request: Request):
        body = await request.json()
        if unified:
            try:
                resolve_model(body.get('model', ''), unified)
            except ValueError as exc:
                return JSONResponse({'error': {'message': str(exc)}}, status_code=400)
        route = routes.get(body.get("model"))
        if not route:
            return JSONResponse({"error": {"message": "Unknown model."}}, status_code=404)

        async def frames():
            sender, receiver = anyio.create_memory_object_stream(8)
            async def prepare():
                async with sender:
                    try:
                        if config.get("managed"):
                            async with app.state.backends.use(*route, emit=sender.send):
                                pass
                        else:
                            await sender.send({"state": "ready", "message": "External backend selected."})
                    except (RuntimeError, TimeoutError, OSError) as exc:
                        await sender.send({"state": "error", "message": str(exc) or "Backend startup timed out."})
            async with anyio.create_task_group() as group:
                group.start_soon(prepare)
                async with receiver:
                    while True:
                        with anyio.move_on_after(1) as heartbeat:
                            try:
                                payload = await receiver.receive()
                            except anyio.EndOfStream:
                                break
                            yield "data: " + json.dumps(payload) + "\n\n"
                        if heartbeat.cancel_called:
                            yield ": keep-alive\n\n"
        return StreamingResponse(frames(), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post('/v1/invocations/release')
    async def release_invocation(request: Request):
        if active_backend == 'pytorch':
            response = await app.state.client.post(engines['pytorch']['url'] + '/invocations/release', json=await request.json())
            return Response(response.content, status_code=response.status_code, media_type='application/json')
        return {'released': True, 'native_cache_managed': True}

    async def render_fallback(spec, public, body):
        from transformers import AutoTokenizer
        source = spec["tokenizers"][public]
        if source not in tokenizers:
            tokenizers[source] = await anyio.to_thread.run_sync(
                lambda: AutoTokenizer.from_pretrained(source, local_files_only=True))
        tokenizer = tokenizers[source]
        rendered = []

        def encode(messages):
            rendered.extend(messages)
            return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)

        target = SimpleNamespace(encode=encode)
        if spec.get("tool_calling") == "native":
            target.tokenizer = tokenizer
        prompt, mode = await anyio.to_thread.run_sync(structured.encode, target,
            body["messages"], body.get("tools") or [], body.get("tool_choice", "auto"), bool(spec.get('structured_output')))
        return prompt, mode, rendered

    @app.post("/v1/chat/tokenize")
    async def tokenize(request: Request):
        try:
            body = (await request.json())
            parsed = ChatRequest.model_validate(body)
            if unified:
                resolve_model(body['model'], unified)
            structured.validate_request(body["messages"], parsed.tools or [], parsed.tool_choice)
            engine, native = routes[body["model"]]
            spec = engines[engine]
            if engine == "pytorch":
                response = await app.state.client.post(spec["url"].rstrip("/") + "/chat/tokenize",
                    json={**body, "model": native})
                return Response(response.content, status_code=response.status_code, media_type="application/json")
            prompt, mode, _ = await render_fallback(spec, body["model"], body)
            return {"prompt_tokens": len(prompt), "context_limit": spec["context_limit"], "tool_format": mode}
        except (ValueError, KeyError, TypeError, OSError) as exc:
            return JSONResponse({"error": {"message": str(exc), "code": "context_unavailable"}}, status_code=400)
        except httpx.HTTPError:
            return JSONResponse({"error": {"message": "Tokenizer backend unavailable.", "code": "backend_unavailable"}}, status_code=503)

    @app.get("/health")
    async def health():
        status = {}
        for engine, spec in engines.items():
            try:
                response = await app.state.client.get(spec["url"].rstrip("/") + "/models", timeout=2)
                status[engine] = "ready" if response.is_success else "unavailable"
            except httpx.HTTPError:
                status[engine] = "unavailable"
        return {"status": "ready" if "ready" in status.values() else "unavailable", "engines": status,
                "lifecycle": app.state.backends.states}

    @app.get("/health/live")
    async def live():
        # Service readiness must not depend on GPU engines that start on demand.
        return {"status": "ready", "service": "local-inference-gateway", "managed": bool(config.get("managed")), 'active_backend': active_backend}

    @app.get("/v1/models")
    async def models():
        if unified:
            data = [{**row, 'object': 'model'} for row in unified]
            if active_backend == 'pytorch':
                for row in data:
                    row['lifecycle'] = 'unloaded'
            runtime = {}
            if active_backend == 'pytorch':
                try:
                    response = await app.state.client.get(engines['pytorch']['url'].removesuffix('/v1') + '/health', timeout=2)
                    if response.is_success:
                        runtime = response.json()
                        states = {m['id']: m for m in runtime.get('models', [])}
                        for row in data:
                            row.update({k: states[row['id']][k] for k in ('lifecycle', 'disk_loads', 'host_resident', 'gpu_resident') if row['id'] in states and k in states[row['id']]})
                except httpx.HTTPError:
                    pass
            return {'object': 'list', 'active_backend': active_backend, 'data': data, 'runtime': runtime}
        # Configured choices remain visible; managed engines start on demand.
        return {"object": "list", "data": [{"id": public, "object": "model", "created": 0,
            "owned_by": engine, "backend": engine, "precision": engines[engine].get("precision", "backend default"),
            "context_limit": engines[engine].get("context_limit"),
            "capabilities": {"tool_calling": "upstream" if engine == "pytorch" else engines[engine].get("tool_calling", "unsupported"),
                             "context_admission": "upstream" if engines[engine].get("tool_calling") != "json_envelope" else "rendered_tokens",
                             "structured_streaming": "buffered"}}
            for public, (engine, _) in routes.items()]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        try:
            body = await request.json()
            if not isinstance(body, dict) or not isinstance(body.get("model"), str):
                raise ValueError("model is required")
            if "messages" in body and (not isinstance(body["messages"], list) or
                                       any(not isinstance(m, dict) for m in body["messages"])):
                raise ValueError("messages must be a list of objects")
        except (ValueError, UnicodeError):
            return JSONResponse({"error": {"message": "Expected a JSON chat request with a model.",
                                            "code": "invalid_request_error"}}, status_code=400)
        public = body["model"]
        if unified:
            try:
                resolve_model(public, unified)
            except ValueError as exc:
                return JSONResponse({'error': {'message': str(exc), 'code': 'unsupported_model_configuration'}}, status_code=400)
        if public not in routes:
            return JSONResponse({"error": {"message": "Unknown model.", "code": "model_not_found"}}, status_code=404)
        engine, native = routes[public]
        spec = engines[engine]
        tools, tool_choice = body.get("tools") or [], body.get("tool_choice", "auto")
        is_structured = "tools" in body or any(m.get("tool_calls") or m.get("role") == "tool"
                                               for m in body.get("messages", []))
        requested_stream = body.get("stream", False)
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        adapter = None
        if is_structured:
            try:
                ChatRequest.model_validate(body)
                structured.validate_request(body.get("messages", []), tools, tool_choice)
                if engine != "pytorch":
                    capability = spec.get("tool_calling", "unsupported")
                    if capability == "unsupported":
                        return JSONResponse({"error": {"message": f"{engine} tool calling is not configured. Configure native parser support or a json_envelope tokenizer adapter.",
                            "code": "unsupported_tools"}}, status_code=400)
                    if capability == "json_envelope":
                        # Only tokenization is local; generation stays in the selected native engine.
                        prompt, adapter, rendered = await render_fallback(spec, public, body)
                        limit = spec["context_limit"]
                        maximum = body.get("max_completion_tokens") or body.get("max_tokens") or min(512, limit - len(prompt))
                        if maximum <= 0 or len(prompt) + maximum > limit:
                            raise ValueError(f"Rendered prompt and completion must fit within {limit} tokens.")
                        body["messages"] = rendered
                        body["max_tokens"] = maximum
                        body.pop("max_completion_tokens", None)
                        body.pop("tools", None)
                        body.pop("tool_choice", None)
                        if tools and tool_choice != 'none' and spec.get('structured_output'):
                            schema = structured.decision_schema(tools, tool_choice)
                            if spec['structured_output'] == 'vllm_json_schema':
                                body['response_format'] = {'type': 'json_schema', 'json_schema': {'name': 'agent_decision', 'schema': schema}}
                            elif spec['structured_output'] == 'trtllm_json_schema':
                                body['response_format'] = {'type': 'json', 'schema': schema}
                            else:
                                raise ValueError('Unknown native structured-output capability.')
                    elif capability != "native":
                        raise ValueError("Unknown tool_calling capability.")
                    # Buffer structured native output too: partial calls cannot escape validation.
                    body["stream"] = False
                    body.pop("stream_options", None)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                return JSONResponse({"error": {"message": str(exc), "code": "invalid_request_error"}}, status_code=400)
        body["model"] = native
        headers = {k: v for k, v in request.headers.items() if k.startswith("x-local-")}
        if engine == "pytorch" and "x-local-successors" in headers:
            try:
                hints = json.loads(headers["x-local-successors"])
                if isinstance(hints, list):
                    for hint in hints:
                        route = routes.get(hint.get("model")) if isinstance(hint, dict) else None
                        if route and route[0] == engine:
                            hint["model"] = route[1]
                    headers["x-local-successors"] = json.dumps(hints)
            except (ValueError, TypeError):
                pass  # Preserve invalid metadata for the PyTorch validator.
        if engine != "pytorch":
            # Graph scheduling belongs to our engine; native engines must not
            # receive private controls they cannot implement.
            headers = {}
        if is_structured and engine != "pytorch" and requested_stream:
            async def generate_native(emit):
                # Agent calls are serial across this gateway. Ordinary native
                # clients retain their existing batching behavior. The slot is
                # released before a caller can execute tools or invoke a child.
                async with agent_slot if request.headers.get("x-local-invocation-id") else nullcontext():
                    response = await app.state.client.post(spec["url"].rstrip("/") + "/chat/completions", json=body)
                if not response.is_success:
                    raise structured.StructuredOutputError(f"{engine} returned HTTP {response.status_code}: {response.text[:500]}")
                payload = normalize_payload(response.json(), adapter, tools, tool_choice, public)
                choice = payload["choices"][0]
                counts = payload.get("usage") or {}
                if include_usage and not {"prompt_tokens", "completion_tokens"} <= counts.keys():
                    raise structured.StructuredOutputError("Native backend omitted requested token usage.")
                stream_info.update({k: payload[k] for k in ("id", "created") if k in payload})
                return SimpleNamespace(assistant_message=choice["message"], finish_reason=choice["finish_reason"],
                    metrics={"prompt_tokens": counts.get("prompt_tokens", 0), "generated_tokens": counts.get("completion_tokens", 0)})

            stream_info = {"model": public, "object": "chat.completion.chunk"}

            def chunk(delta=None, finish=None):
                payload = {**stream_info, "choices": [] if delta is None else [
                    {"index": 0, "delta": delta, "finish_reason": finish}]}
                if include_usage:
                    payload["usage"] = None
                return payload

            # Heartbeats remain available while buffering. A disconnect cancels
            # the HTTP await and closes its socket, releasing native execution.
            return ChatStream(generate_native, Event(), chunk, include_usage, False)
        try:
            upstream = await app.state.client.send(app.state.client.build_request("POST",
                engines[engine]["url"].rstrip("/") + "/chat/completions", json=body, headers=headers), stream=True)
        except httpx.HTTPError:
            return JSONResponse({"error": {"message": f"{engine} is unavailable; start its isolated service.",
                                            "code": "backend_unavailable"}}, status_code=503)
        if body.get("stream") and upstream.is_success:
            async def frames():
                try:
                    async for line in upstream.aiter_lines():
                        if line.startswith("data: ") and line != "data: [DONE]":
                            try:
                                payload = json.loads(line[6:])
                                payload["model"] = public
                                line = "data: " + json.dumps(payload, ensure_ascii=False)
                            except (ValueError, TypeError):
                                pass
                        yield line + "\n"
                finally:
                    # Disconnect cancels this iterator and closes the upstream
                    # stream, allowing the native engine to abort generation.
                    with anyio.CancelScope(shield=True):
                        await upstream.aclose()
            return StreamingResponse(frames(), media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
                background=BackgroundTask(upstream.aclose))
        try:
            content = await upstream.aread()
            if upstream.is_success:
                payload = json.loads(content)
                payload["model"] = public
                if is_structured and engine != "pytorch":
                    try:
                        normalize_payload(payload, adapter, tools, tool_choice, public)
                    except (ValueError, KeyError, TypeError) as exc:
                        details = {}
                        if request.headers.get("x-local-inference-metrics") == "1":
                            details = {"native_choices": payload.get("choices")}
                        return JSONResponse({"error": {"message": str(exc), "code": "invalid_tool_output", **details}}, status_code=502)
                return JSONResponse(payload)
            return Response(content, status_code=upstream.status_code, media_type="application/json")
        finally:
            await upstream.aclose()

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("inference/engines.example.json"))
    parser.add_argument("--port", type=int, default=1235)
    parser.add_argument('--backend', choices=('pytorch', 'vllm', 'trtllm'))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    config['active_backend'] = args.backend or launch_settings()['backend']
    uvicorn.run(create_gateway(config), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
