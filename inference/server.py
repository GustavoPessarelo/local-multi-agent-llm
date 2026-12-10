"""Run with `python -m inference.server` from the repository root."""
import argparse
import json
import logging
import os
import re
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from threading import Event
from time import perf_counter, time
from typing import Literal
from uuid import uuid4

import anyio
import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from .backend import (
    BASELINE_MODEL, BASELINE_REVISION, LARGE_MODEL, LARGE_REVISION,
    CapacityError, GenerationOptions, InferenceBackend, ModelKey, RequestTrace,
)
from . import structured


logger = logging.getLogger("local_inference")


class Message(BaseModel):
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[dict] | None = None
    tool_call_id: str | None = None


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatRequest(BaseModel):
    model: str
    messages: list[Message] = Field(min_length=1)
    stream: bool = False
    stream_options: StreamOptions | None = None
    max_tokens: int | None = Field(default=None, gt=0)
    max_completion_tokens: int | None = Field(default=None, gt=0)
    temperature: float = Field(default=1.0, ge=0, le=2)
    top_p: float = Field(default=1.0, gt=0, le=1)
    seed: int | None = Field(default=None, ge=-(2**63), le=2**63 - 1)
    stop: str | list[str] | None = None
    n: Literal[1] = 1
    response_format: dict | None = None
    tools: list[dict] | None = None
    tool_choice: str | dict = "auto"


def error(message, code, status):
    return JSONResponse({"error": {"message": message, "type": code, "code": code}}, status_code=status)


def sse(payload):
    return f"data: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}\n\n"


def usage(result):
    prompt, generated = result.metrics["prompt_tokens"], result.metrics["generated_tokens"]
    return {"prompt_tokens": prompt, "completion_tokens": generated, "total_tokens": prompt + generated}


async def watch_disconnect(receive, cancelled, scope):
    while True:
        if (await receive())["type"] == "http.disconnect":
            cancelled.set()
            scope.cancel()
            return


class ChatStream(StreamingResponse):
    def __init__(self, run_chat, cancelled, chunk, include_usage, include_metrics):
        self.run_chat = run_chat
        self.cancelled = cancelled
        self.chunk = chunk
        self.include_usage = include_usage
        self.include_metrics = include_metrics
        self.sender, self.receiver = anyio.create_memory_object_stream(16)
        super().__init__(self.frames(), media_type="text/event-stream",
                         headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    async def produce(self):
        async with self.sender:
            def emit(text):
                anyio.from_thread.run(self.sender.send, sse(self.chunk({"content": text})))

            def status(state, message, model=None):
                if self.include_metrics:
                    anyio.from_thread.run(self.sender.send, sse({"local_status": {
                        "state": state, "message": message, "model": model or self.chunk()["model"]}}))
            emit.status = status

            try:
                result = await self.run_chat(emit)
                if hasattr(result, "assistant_message"):
                    delta = {k: v for k, v in result.assistant_message.items() if k != "role"}
                    if "tool_calls" in delta:
                        delta["tool_calls"] = [{"index": i, **call} for i, call in enumerate(delta["tool_calls"])]
                    await self.sender.send(sse(self.chunk(delta)))
                await self.sender.send(sse(self.chunk({}, result.finish_reason)))
                if self.include_usage or self.include_metrics:
                    payload = self.chunk()
                    if self.include_usage:
                        payload["usage"] = usage(result)
                    if self.include_metrics:
                        payload["local_metrics"] = result.metrics
                    await self.sender.send(sse(payload))
            except structured.StructuredOutputError as exc:
                await self.sender.send(sse({"error": {"message": str(exc), "code": "invalid_tool_output",
                    **({"diagnostics": exc.diagnostics} if self.include_metrics and hasattr(exc, "diagnostics") else {})}}))
            except CapacityError as exc:
                await self.sender.send(sse({"error": {"message": str(exc), "code": "capacity_exceeded"}}))
            except Exception:
                logger.exception("Streaming generation failed")
                await self.sender.send(sse({"error": {"message": "Generation failed.", "code": "inference_error"}}))
            await self.sender.send("data: [DONE]\n\n")

    async def frames(self):
        yield sse(self.chunk({"role": "assistant", "content": ""}))
        async with self.receiver:
            while True:
                try:
                    with anyio.move_on_after(0.2) as heartbeat:
                        frame = await self.receiver.receive()
                except anyio.EndOfStream:
                    return
                yield ": keep-alive\n\n" if heartbeat.cancelled_caught else frame

    async def __call__(self, scope, receive, send):
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(watch_disconnect, receive, self.cancelled, tasks.cancel_scope)
            tasks.start_soon(self.produce)
            try:
                async with aclosing(self.body_iterator):
                    await self.stream_response(send)
            except OSError:
                pass
            finally:
                self.cancelled.set()
                tasks.cancel_scope.cancel()


def chat_messages(body):
    messages = [item.model_dump(exclude_none=True) for item in body.messages]
    for item in messages:
        item.setdefault("content", None)
        if item["role"] == "developer":
            item["role"] = "system"
    if not body.response_format or body.response_format.get("type") == "text":
        return messages
    kind = body.response_format.get("type")
    instruction = "Respond with a valid JSON object only."
    if kind == "json_schema":
        schema = body.response_format.get("json_schema")
        if not isinstance(schema, dict) or not isinstance(schema.get("schema"), dict):
            raise ValueError("response_format.json_schema.schema must be an object.")
        instruction += " Follow this schema: " + json.dumps(schema["schema"], ensure_ascii=False)
    elif kind != "json_object":
        raise ValueError("Unsupported response_format type.")
    if messages[0]["role"] == "system":
        messages[0]["content"] += "\n" + instruction
    else:
        messages.insert(0, {"role": "system", "content": instruction})
    return messages


class RequestTiming:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            scope.setdefault("state", {})["received_at"] = perf_counter()
        await self.app(scope, receive, send)


def create_app(backend: InferenceBackend, *, manage_backend: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        if manage_backend:
            await anyio.to_thread.run_sync(backend.load)
            if getattr(backend, 'preload_on_start', False):
                await anyio.to_thread.run_sync(backend.preload)
        try:
            yield
        finally:
            if manage_backend:
                await anyio.to_thread.run_sync(backend.unload)

    app = FastAPI(lifespan=lifespan)
    app.add_middleware(RequestTiming)
    generation_slot = anyio.Lock()

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        issue = exc.errors()[0]
        return error(f"{'.'.join(map(str, issue['loc']))}: {issue['msg']}", "invalid_request_error", 400)

    @app.get("/v1/models")
    async def models():
        ids = backend.model_ids() if hasattr(backend, "model_ids") else [backend.model_id]
        data = []
        for model_id in ids:
            target = backend.resolve(model_id) if hasattr(backend, "resolve") else backend
            data.append({"id": model_id, "object": "model", "created": 0, "owned_by": "local",
                         "context_limit": target.context_limit, "capabilities": {
                             "tools": True, "tool_format": structured.mode_for(target), "structured_streaming": "buffered"}})
        return {"object": "list", "data": data}

    @app.get("/health")
    async def health():
        return {"status": "ready", 'service_pid': os.getpid(), **backend.capabilities(), "memory": await anyio.to_thread.run_sync(backend.memory_stats)}

    @app.post('/v1/invocations/release')
    async def release_invocation(request: Request):
        body = await request.json()
        if hasattr(backend, 'release_invocation'):
            return await anyio.to_thread.run_sync(backend.release_invocation, body['invocation_id'], body.get('session_id'), body.get('status'))
        return {'released': True, 'scope': 'request resources only'}

    @app.post("/v1/chat/completions")
    async def chat(request: Request, body: ChatRequest):
        from .scheduling import validate_successors
        if hasattr(backend, "resolve"):
            try:
                target = backend.resolve(body.model)
            except KeyError:
                return error(f"Model {body.model!r} is not registered.", "model_not_found", 404)
        else:
            target = backend
            if body.model != backend.model_id:
                return error(f"Model {body.model!r} is not loaded.", "model_not_found", 404)
        completion_id = f"chatcmpl-{uuid4().hex}"
        try:
            successors = json.loads(request.headers.get("x-local-successors", "[]"))
            validate_successors(successors)
            role = request.headers.get("x-local-agent-role")
            if role is not None and not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", role):
                raise ValueError("Agent role must use 1–80 letters, numbers, underscores or hyphens.")
            stops = (body.stop,) if isinstance(body.stop, str) else tuple(body.stop or ())
            if len(stops) > 4 or any(not stop or len(stop) > 256 for stop in stops):
                raise ValueError("Provide up to four nonempty stop strings of at most 256 characters.")
            messages = chat_messages(body)
            structured.validate_request(messages, body.tools or [], body.tool_choice)
            is_structured = body.tools is not None or any(m.get("tool_calls") or m["role"] == "tool" for m in messages)
            mode = None
            if is_structured:
                if body.response_format:
                    raise ValueError("Use tools or response_format, not both.")
                prompt, mode = await anyio.to_thread.run_sync(structured.encode, target, messages, body.tools or [], body.tool_choice, True)
            else:
                prompt = await anyio.to_thread.run_sync(target.encode, messages)
            remaining = target.context_limit - len(prompt)
            max_tokens = body.max_completion_tokens or body.max_tokens or min(target.default_max_tokens, remaining)
            if not prompt or not 0 < max_tokens <= remaining:
                raise ValueError(f"Prompt and completion must fit within {target.context_limit} tokens.")
        except ValueError as exc:
            return error(str(exc), "invalid_request_error", 400)
        trace = RequestTrace(completion_id, request.state.received_at, request.headers.get("x-local-run-id"),
                             request.headers.get("x-local-agent-id"), tuple(successors),
                             request.headers.get("x-local-graph-id"),
                             request.headers.get("x-local-agent-protocol") == "delegate-v1" and not is_structured,
                             request.headers.get("x-local-session-id"), request.headers.get("x-local-agent-role"),
                             request.headers.get("x-local-invocation-id"), request.headers.get("x-local-parent-invocation-id"))
        constraint = None
        if mode == 'json_decision':
            try:
                from .constrained import SchemaConstraint
                tokenizer = structured.tokenizer_for(target)
                if tokenizer is not None:
                    constraint = await anyio.to_thread.run_sync(SchemaConstraint, tokenizer,
                        structured.decision_schema(body.tools or [], body.tool_choice))
            except (ValueError, TypeError) as exc:
                return error('Unsupported structured decoding schema: ' + str(exc), 'unsupported_schema', 400)
        options = GenerationOptions(max_tokens, body.temperature, body.top_p, body.seed, stops,
            (lambda text: structured.complete_decision(text, body.tools or [], body.tool_choice)) if mode == 'json_decision' else
            (lambda text: structured.complete_tool_output(text, mode, body.tools or [], body.tool_choice)) if is_structured and mode != 'text' else None,
            constraint.allowed if constraint else None)
        cancelled = Event()
        info = {"id": completion_id, "created": int(time()), "model": body.model}
        include_metrics = request.headers.get("x-local-inference-metrics") == "1"

        async def run_chat(emit=None):
            async with generation_slot:
                status_options = {}
                if hasattr(target, "registry") and emit is not None:
                    status_options["on_status"] = emit.status
                result = await anyio.to_thread.run_sync(lambda: target.generate(prompt, options, trace, cancelled,
                                                       None if is_structured else emit, **status_options))
                if is_structured and not cancelled.is_set():
                    try:
                        result.assistant_message, result.finish_reason = structured.parse(
                            result.text, result.finish_reason, mode, body.tools or [], body.tool_choice)
                    except structured.StructuredOutputError as exc:
                        exc.diagnostics = {"request_id": completion_id, "raw_output": result.text,
                            "raw_output_with_special_tokens": structured.tokenizer_for(target).decode(result.token_ids, skip_special_tokens=False)
                                if structured.tokenizer_for(target) else result.text,
                            "prompt_tokens": len(prompt), "context_limit": target.context_limit,
                            "requested_max_tokens": body.max_completion_tokens or body.max_tokens,
                            "effective_max_tokens": max_tokens, "generated_tokens": result.metrics["generated_tokens"],
                            "finish_reason": result.finish_reason, "tool_format": mode,
                            "eos_token_ids": result.metrics.get("eos_token_ids"),
                            "run_id": trace.run_id, "invocation_id": trace.invocation_id}
                        path = Path('.logs/structured-failures.jsonl')
                        path.parent.mkdir(exist_ok=True)
                        with path.open('a', encoding='utf-8') as output:
                            output.write(json.dumps(exc.diagnostics, ensure_ascii=False) + '\n')
                        raise
                return result

        if body.stream:
            include_usage = bool(body.stream_options and body.stream_options.include_usage)

            def chunk(delta=None, finish=None):
                choices = [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}]
                payload = {**info, "object": "chat.completion.chunk", "choices": choices}
                if include_usage:
                    payload["usage"] = None
                return payload

            return ChatStream(run_chat, cancelled, chunk, include_usage, include_metrics)

        result = None
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(watch_disconnect, request.receive, cancelled, tasks.cancel_scope)
            try:
                result = await run_chat()
            except structured.StructuredOutputError as exc:
                return JSONResponse({"error": {"message": str(exc), "code": "invalid_tool_output",
                    **({"diagnostics": exc.diagnostics} if include_metrics and hasattr(exc, "diagnostics") else {})}}, status_code=502)
            except CapacityError as exc:
                return error(str(exc), "capacity_exceeded", 503)
            except Exception:
                logger.exception("Generation failed")
                return error("Generation failed.", "inference_error", 500)
            finally:
                tasks.cancel_scope.cancel()
        if cancelled.is_set():
            return Response(status_code=499)
        payload = {**info, "object": "chat.completion", "usage": usage(result),
                   "choices": [{"index": 0, "message": getattr(result, "assistant_message", {"role": "assistant", "content": result.text}),
                                "finish_reason": result.finish_reason}]}
        if include_metrics:
            payload["local_metrics"] = result.metrics
        return payload

    @app.post("/v1/chat/tokenize")
    async def tokenize(body: ChatRequest):
        try:
            target = backend.resolve(body.model) if hasattr(backend, "resolve") else backend
            if not hasattr(backend, "resolve") and body.model != backend.model_id:
                raise KeyError(body.model)
            messages = chat_messages(body)
            structured.validate_request(messages, body.tools or [], body.tool_choice)
            if body.tools is not None or any(m.get("tool_calls") or m["role"] == "tool" for m in messages):
                prompt, mode = await anyio.to_thread.run_sync(structured.encode, target, messages, body.tools or [], body.tool_choice, True)
            else:
                prompt = await anyio.to_thread.run_sync(target.encode, messages)
                mode = "text"
            return {"prompt_tokens": len(prompt), "context_limit": target.context_limit, "tool_format": mode}
        except KeyError:
            return error("Model is not registered.", "model_not_found", 404)
        except ValueError as exc:
            return error(str(exc), "invalid_request_error", 400)

    return app


def baseline_args(parser):
    parser.add_argument("--checkpoint-dir", default=os.getenv("INFERENCE_CHECKPOINT_DIR"))
    parser.add_argument("--model-size", choices=("3b", "7b"), default="3b")
    parser.add_argument("--host-budget-mib", type=int)
    parser.add_argument("--offload-ratio", type=float, help="Minimum fraction of decoder layers resident in RAM")
    parser.add_argument("--cpu-layers", nargs="+", type=int, default=[], help="Zero-based decoder indices")
    parser.add_argument("--accelerate-reference", action="store_true")
    parser.add_argument("--context-limit", type=int, default=4096)
    parser.add_argument("--gpu-budget-mib", type=int, default=None)
    parser.add_argument("--metrics", type=Path, default=Path("data/inference/metrics.jsonl"))
    parser.add_argument("--transfer-mode", choices=("sync", "pinned", "async", "double", "packed", "adaptive"), default="sync")
    parser.add_argument("--pinned-budget-mib", type=int, default=12288)
    parser.add_argument("--transfer-chunk-mib", type=int, default=64)
    parser.add_argument("--prefetch-depth", type=int, default=1)
    parser.add_argument("--measure-transfers", action="store_true")
    parser.add_argument("--pin-scope", choices=("offload", "model"), default="offload")
    parser.add_argument("--attention-kernel", choices=("auto", "cudnn"), default="auto")


def transfer_options(args):
    if args.transfer_mode == "sync" and not args.measure_transfers:
        return None
    from .transfers import TransferOptions
    return TransferOptions(args.transfer_mode, args.pinned_budget_mib * 1024**2,
                           args.transfer_chunk_mib * 1024**2, args.prefetch_depth, args.measure_transfers, args.pin_scope)


def baseline_backend(args):
    from .pytorch_backend import PyTorchBackend

    if args.context_limit < 2:
        raise ValueError("Context limit must be at least 2.")
    model, revision = BASELINE_MODEL, BASELINE_REVISION
    if args.model_size == "7b":
        model, revision = LARGE_MODEL, LARGE_REVISION
    if args.checkpoint_dir:
        config_path = Path(args.checkpoint_dir) / "config.json"
        if not config_path.is_file():
            raise ValueError("--checkpoint-dir must contain the model config.json.")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        expected_shape = (36, 2048) if args.model_size == "3b" else (28, 3584)
        shape = (config.get("num_hidden_layers"), config.get("hidden_size"))
        if config.get("model_type") != "qwen2" or shape != expected_shape:
            raise ValueError(f"Local checkpoint does not match the selected {model} architecture.")
    options = None
    if (args.model_size == "7b" or args.offload_ratio is not None or args.cpu_layers
            or args.host_budget_mib is not None or args.accelerate_reference):
        from .offload import OffloadOptions
        options = OffloadOptions(args.offload_ratio or 0, tuple(args.cpu_layers),
                                 None if args.host_budget_mib is None else args.host_budget_mib * 1024**2,
                                 args.accelerate_reference)
    backend = PyTorchBackend(
        ModelKey(model, revision, "bfloat16"), args.checkpoint_dir or model,
        args.context_limit, 512, args.gpu_budget_mib * 1024**2 if args.gpu_budget_mib is not None else None, args.metrics, options,
    )
    backend.attention_kernel = args.attention_kernel
    return backend


def main():
    from .scheduling import SchedulerOptions
    from .kv_cache import KVOptions
    parser = argparse.ArgumentParser(description=__doc__)
    baseline_args(parser)
    parser.add_argument("--registry", type=Path, help="JSON model registry configuration")
    parser.add_argument('--preload', action='store_true')
    parser.add_argument('--context-limits', type=Path)
    parser.add_argument("--weight-precision", choices=("bfloat16", "int8", "int4", "nf4"), default="bfloat16")
    parser.add_argument("--quantization-method", choices=("torchao", "bitsandbytes"))
    parser.add_argument("--quantization-group-size", type=int, default=128)
    parser.add_argument("--precision-overrides", type=Path, help="Ordered JSON module pattern to precision mapping")
    parser.add_argument("--residency-policy", choices=("on-demand", "lru", "lfu", "cost", "capacity", "graph", "graph-prefetch"), default="lru")
    parser.add_argument("--graph-prefetch-budget-mib", type=int, default=1024)
    parser.add_argument("--graph-prefetch-chunk-mib", type=int, default=64)
    parser.add_argument("--graph-min-probability", type=float, default=.6)
    parser.add_argument("--graph-max-copy-ms", type=float, default=12)
    parser.add_argument("--graph-prefetch-ttl", type=float, default=30)
    parser.add_argument("--kv-cache", action="store_true", help="Enable persistent compatible prefix caching")
    parser.add_argument("--kv-gpu-budget-mib", type=int, default=512)
    parser.add_argument("--kv-host-budget-mib", type=int, default=1024)
    parser.add_argument("--kv-residency", choices=("gpu", "cpu", "auto"), default="auto")
    parser.add_argument("--kv-policy", choices=("lru", "cost"), default="cost")
    parser.add_argument("--kv-block-tokens", type=int, default=128)
    parser.add_argument("--kv-max-entries", type=int, default=128)
    parser.add_argument("--kv-pool-budget-mib", type=int, default=256)
    parser.add_argument("--kv-no-pooling", action="store_true")
    parser.add_argument("--kv-no-joint", action="store_true")
    parser.add_argument("--kv-min-prefix-tokens", type=int, default=64)
    parser.add_argument("--kv-pack-restores", action="store_true")
    parser.add_argument("--port", type=int, default=1235)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    transfers = transfer_options(args)
    kv_options = KVOptions(args.kv_cache, args.kv_gpu_budget_mib * 1024**2, args.kv_host_budget_mib * 1024**2,
                           args.kv_residency, args.kv_policy, not args.kv_no_pooling, args.kv_block_tokens,
                           args.kv_max_entries, args.kv_pool_budget_mib * 1024**2, not args.kv_no_joint,
                           args.kv_min_prefix_tokens, args.kv_pack_restores)
    scheduler_options = SchedulerOptions(args.graph_prefetch_budget_mib * 1024**2,
                                         args.graph_prefetch_chunk_mib * 1024**2,
                                         args.graph_min_probability, args.graph_max_copy_ms,
                                         prefetch_ttl_seconds=args.graph_prefetch_ttl)
    if transfers is not None and args.accelerate_reference:
        parser.error("The Accelerate reference requires the original synchronous transfer path.")
    if args.registry:
        from .registry import registry_from_file
        backend = registry_from_file(
            args.registry, (8192 if args.gpu_budget_mib is None else args.gpu_budget_mib) * 1024**2,
            (32768 if args.host_budget_mib is None else args.host_budget_mib) * 1024**2,
            args.residency_policy, args.metrics, transfers, scheduler_options, kv_options=kv_options,
            attention_kernel=args.attention_kernel,
            context_limits=json.loads(args.context_limits.read_text()) if args.context_limits else None,
        )
        backend.preload_on_start = args.preload
    elif transfers is not None or args.kv_cache or args.weight_precision != "bfloat16" or args.precision_overrides:
        from .registry import ModelRegistry, ModelSpec
        from .quantization import QuantizationConfig
        base = baseline_backend(args)
        quantization = None if args.weight_precision == "bfloat16" and not args.precision_overrides else QuantizationConfig(
            args.quantization_method or ("bitsandbytes" if args.weight_precision == "nf4" else "torchao"),
            "bf16" if args.weight_precision == "bfloat16" else args.weight_precision, args.quantization_group_size,
            tuple(json.loads(args.precision_overrides.read_text()).items()) if args.precision_overrides else ())
        spec = ModelSpec(base.model_id, base.key.checkpoint, base.key.revision, base.source,
                         precision="mixed" if args.precision_overrides else args.weight_precision, quantization=quantization,
                         context_limit=base.context_limit, default_max_tokens=base.default_max_tokens,
                         offload_ratio=args.offload_ratio or 0, cpu_layers=tuple(args.cpu_layers))
        backend = ModelRegistry(
            [spec], (8192 if args.gpu_budget_mib is None else args.gpu_budget_mib) * 1024**2,
            (32768 if args.host_budget_mib is None else args.host_budget_mib) * 1024**2,
            args.residency_policy, args.metrics, transfers, scheduler_options, kv_options=kv_options,
            attention_kernel=args.attention_kernel,
        )
    else:
        backend = baseline_backend(args)
    uvicorn.run(create_app(backend), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
