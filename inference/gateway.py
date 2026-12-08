"""Local OpenAI gateway; native engines retain their own batching and caches."""
import argparse
from contextlib import asynccontextmanager
import json
from pathlib import Path
from urllib.parse import urlparse

import httpx
import anyio
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask
import uvicorn


def create_gateway(config, transport=None):
    engines = config["engines"]
    routes = {}
    for engine, spec in engines.items():
        url = urlparse(spec["url"])
        if url.scheme != "http" or url.hostname not in {"localhost", "127.0.0.1", "::1"} or url.username or url.password:
            raise ValueError("Engine endpoints must be local HTTP URLs.")
        for public, native in spec["models"].items():
            if public in routes:
                raise ValueError("Duplicate public model ID.")
            routes[public] = (engine, native)

    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(timeout=httpx.Timeout(600, connect=3), transport=transport,
                                     trust_env=False) as client:
            app.state.client = client
            yield

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        status = {}
        for engine, spec in engines.items():
            try:
                response = await app.state.client.get(spec["url"].rstrip("/") + "/models", timeout=2)
                status[engine] = "ready" if response.is_success else "unavailable"
            except httpx.HTTPError:
                status[engine] = "unavailable"
        return {"status": "ready" if "ready" in status.values() else "unavailable", "engines": status}

    @app.get("/v1/models")
    async def models():
        # Configured choices stay visible when an engine is stopped. Selecting
        # one returns an explicit 503, never a silent change of engine/precision.
        return {"object": "list", "data": [{"id": public, "object": "model", "created": 0,
            "owned_by": engine} for public, (engine, _) in routes.items()]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        try:
            body = await request.json()
            if not isinstance(body, dict) or not isinstance(body.get("model"), str):
                raise ValueError("model is required")
        except (ValueError, UnicodeError):
            return JSONResponse({"error": {"message": "Expected a JSON chat request with a model.",
                                            "code": "invalid_request_error"}}, status_code=400)
        public = body["model"]
        if public not in routes:
            return JSONResponse({"error": {"message": "Unknown model.", "code": "model_not_found"}}, status_code=404)
        engine, native = routes[public]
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
                return JSONResponse(payload)
            return Response(content, status_code=upstream.status_code, media_type="application/json")
        finally:
            await upstream.aclose()

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("inference/engines.example.json"))
    parser.add_argument("--port", type=int, default=1235)
    args = parser.parse_args()
    uvicorn.run(create_gateway(json.loads(args.config.read_text(encoding="utf-8"))), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
