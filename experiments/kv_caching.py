"""Matched BF16 cache ablations, reusable-prefix workloads and capacity probes."""
import argparse
from dataclasses import replace
import gc
import json
from pathlib import Path
import subprocess
import sys
from threading import Event
from time import perf_counter

import torch
from transformers import DynamicCache
from accelerate.utils import set_module_tensor_to_device
from safetensors.torch import load_file, save_file

from experiments.residency import ACCESS, start
from inference.backend import CapacityError, GenerationOptions, RequestTrace
from inference.kv_cache import KVOptions
from inference.kv_cache import KVCacheManager
from inference.registry import ModelRegistry, ModelSpec
from inference.scheduling import GraphScheduler
from inference.telemetry import record_metrics
from inference.transfers import TransferOptions


MODES = {
    "baseline": KVOptions(),
    "prefix": KVOptions(True, residency="gpu", policy="lru", pooled=False, joint=False),
    "pooled": KVOptions(True, residency="gpu", policy="lru", joint=False),
    "cpu": KVOptions(True, gpu_bytes=0, residency="cpu", policy="lru", joint=False),
    "cost": KVOptions(True, residency="cpu", policy="cost", joint=False),
    "joint": KVOptions(True, residency="auto", policy="cost", joint=True),
}
COUNT = [{"role": "user", "content": "Count from 1 to 100, separated by commas."}]


def specs(path, context=None, selected=None):
    rows = json.loads(path.read_text())["models"]
    result = []
    for index, row in enumerate(rows):
        if selected is not None and index != selected:
            continue
        row = dict(row)
        row["cpu_layers"] = tuple(row.get("cpu_layers", []))
        row.setdefault("source", row["checkpoint"])
        if context:
            row["context_limit"] = context
        result.append(ModelSpec(**row))
    return result


def cache_options(args, mode):
    kv_options = replace(MODES[mode], host_bytes=2 * 1024**3) if args.capacity else MODES[mode]
    if args.pressure:
        kv_options = replace(MODES[mode], gpu_bytes=128 * 1024**2, host_bytes=256 * 1024**2,
                             max_entries=4, pool_bytes=64 * 1024**2)
    return replace(kv_options, pack_restores=getattr(args, "kv_pack_restores", False))


def make_backend(args, model_specs, mode, metrics):
    kv_options = cache_options(args, mode)
    return ModelRegistry(model_specs, args.gpu_budget_mib * 1024**2, 32768 * 1024**2,
        "graph-prefetch", metrics, TransferOptions("packed", 12288 * 1024**2, 64 * 1024**2, 1, True),
        kv_options=kv_options, attention_kernel="cudnn" if args.capacity else "auto")


def clear(backend, weights=False):
    if backend.scheduler:
        backend.scheduler.discard("experiment_reset")
    if backend.kv_cache:
        backend.kv_cache.close()
    if weights:
        for entry in backend.entries.values():
            backend._drop_gpu(entry)
    gc.collect()
    torch.cuda.reset_peak_memory_stats(backend.monitor.device)


def padded(handle, length, suffix="Return only the number 42."):
    tokenizer = handle.entry.tokenizer
    prefix = tokenizer.apply_chat_template([{"role": "system", "content":
        "Read the reference text. Answer the final question briefly and exactly."}], tokenize=True)
    ending = tokenizer.apply_chat_template([{"role": "user", "content": suffix}], tokenize=True,
                                           add_generation_prompt=True)
    pattern = tokenizer.encode("Reference: the project uses local inference, reusable prefixes and causal attention. ",
                                add_special_tokens=False)
    count = length - len(prefix) - len(ending)
    assert count >= 0
    return prefix + (pattern * (count // len(pattern) + 1))[:count] + ending


def execute(backend, model, prompt, output, case, index, max_tokens=4, successors=()):
    started = perf_counter()
    result = backend.resolve(model).generate(prompt, GenerationOptions(max_tokens),
        RequestTrace(f"{case}-{index}", started, f"session-{index % 8}", f"agent-{index}", successors, "kv-benchmark"),
        Event())
    row = {"case": case, "index": index, "selected_model": model, "token_ids": result.token_ids,
           "output": result.text, "end_to_end_ms": (perf_counter() - started) * 1000, **result.metrics}
    record_metrics("kv_request", row, output)
    return result


@torch.inference_mode()
def native_prefix(backend, prompt, previous, minimum=64, max_tokens=4):
    """Independent Transformers DynamicCache prefix/crop reference, no manager."""
    prefix = 0
    if previous:
        for a, b in zip(prompt[:-1], previous[0]):
            if a != b:
                break
            prefix += 1
    if prefix < minimum:
        prefix = 0
    cache = DynamicCache(config=backend.model.config)
    if prefix:
        for source, destination in zip(previous[1].layers, cache.layers):
            destination.update(source.keys[..., :prefix, :].clone(), source.values[..., :prefix, :].clone())
    inputs = torch.tensor([prompt[prefix:]], device=backend.device)
    consumed, tokens, values = list(prompt[:prefix]), [], []
    chunk = prompt[prefix:]
    pipeline = backend.offload_state.pipeline
    if pipeline:
        pipeline.reset()
    for _ in range(max_tokens):
        result = backend.forward_cached(inputs, cache)
        consumed.extend(chunk)
        scores = result.logits[:, -1]
        inputs = scores.argmax(-1, keepdim=True)
        token = inputs.item()
        if pipeline:
            pipeline.collect()
        values.append(scores.float().cpu())
        tokens.append(token)
        chunk = [token]
        if token in backend.eos_ids:
            break
    return torch.stack(values), tokens, (consumed, cache)


def numerical(backend, ids, output, reference, mode):
    for index in (1, 2):
        model = ids[index]
        handle = backend.resolve(model)
        base = padded(handle, 512)
        previous = None
        # Include a non-block-aligned partial prefix and an exact repetition.
        for variation, prompt in enumerate((base, base, base[:333] + base[377:])):
            backend._activate(handle.entry, Event())
            original = handle.entry.backend.tokens
            captured = []

            def capture(*args):
                for token, logits, started, ended in original(*args):
                    captured.append(logits.float().cpu())
                    yield token, logits, started, ended

            handle.entry.backend.tokens = capture
            try:
                result = handle.generate(prompt, GenerationOptions(4), RequestTrace("numerical", perf_counter()), Event())
            finally:
                del handle.entry.backend.tokens
            path = reference / f"model-{index}-{variation}.safetensors"
            values = torch.stack(captured)
            if mode == "baseline":
                save_file({"logits": values, "tokens": torch.tensor(result.token_ids)}, str(path))
            expected = load_file(path)
            difference = values - expected["logits"]
            native, native_tokens, previous = native_prefix(handle.entry.backend, prompt, previous)
            native_difference = values - native
            log_p = expected["logits"].log_softmax(-1)
            log_q = values.log_softmax(-1)
            kl = (log_p.exp() * (log_p - log_q)).sum(-1).mean().item()
            row = {"model": model, "variation": variation, "max_abs": difference.abs().max().item(),
                   "rmse": difference.square().mean().sqrt().item(),
                   "kl_divergence": kl, "native_prefix_max_abs": native_difference.abs().max().item(),
                   "native_prefix_rmse": native_difference.square().mean().sqrt().item(),
                   "tokens_equal": torch.equal(torch.tensor(result.token_ids), expected["tokens"]),
                   "kv_cache": result.metrics.get("kv_cache", {})}
            record_metrics("kv_numerical", row, output / "numerical.jsonl")
            if not row["tokens_equal"]:
                raise RuntimeError(f"Cached generation changed tokens: {row}")
            if mode != "baseline":
                assert result.token_ids == native_tokens
                torch.testing.assert_close(values, native, atol=.25, rtol=.02)
                assert kl < .05, row
            del original, capture, captured
        del previous
        clear(backend)


def matched(args, mode, backend=None, retain=False):
    output = args.output / mode
    output.mkdir(parents=True, exist_ok=True)
    if (output / "completed.json").exists():
        print(mode, "preserved completed run", flush=True)
        return backend
    if backend is None:
        backend = make_backend(args, specs(args.registry), mode, output / "service.jsonl")
        backend.load()
    else:
        clear(backend, weights=True)
        backend._cancel_host_prefetches(wait=True)
        backend.scheduler = GraphScheduler(backend, backend.scheduler.options)
        backend.clock = 0
        backend.counters = dict.fromkeys(backend.counters, 0)
        for entry in backend.entries.values():
            entry.hits = entry.gpu_last_used = entry.host_last_used = entry.gpu_restore_ms = 0
        torch.cuda.empty_cache()
        backend.kv_options = cache_options(args, mode)
        backend.kv_cache = KVCacheManager(backend, backend.kv_options) if backend.kv_options.enabled else None
        backend.metrics_path = output / "service.jsonl"
    try:
        ids = backend.model_ids()
        for model in ids:
            print(mode, "warming", model, flush=True)
            handle = backend.resolve(model)
            handle.generate(handle.encode(COUNT), GenerationOptions(4), RequestTrace("warmup", perf_counter()), Event())
        reference = args.output / "reference"
        reference.mkdir(exist_ok=True)
        numerical(backend, ids, output, reference, mode)
        print(mode, "numerical validation completed", flush=True)
        for repeat in range(args.repeats):
            clear(backend, weights=True)
            file = output / f"replay-{repeat + 1}.jsonl"
            for index, model_index in enumerate(ACCESS):
                hints = ({"agent_id": f"agent-{index+1}", "model": ids[ACCESS[index+1]]},) if index+1 < len(ACCESS) else ()
                handle = backend.resolve(ids[model_index])
                execute(backend, ids[model_index], handle.encode(COUNT), file, "matched-replay", index, 8, hints)
            print(mode, "matched replay", repeat + 1, "completed", flush=True)
            clear(backend)
            file = output / f"reuse-{repeat + 1}.jsonl"
            small = backend.resolve(ids[1])
            shared = padded(small, 1536)
            for index, prompt in enumerate((shared, shared, shared[:1203] + shared[1210:], shared,
                                           shared[:1307] + shared[1320:])):
                execute(backend, ids[1], prompt, file, "shared-and-branching", index)
            messages = [{"role": "system", "content": small.entry.tokenizer.decode(shared[:900], skip_special_tokens=True)},
                        {"role": "user", "content": "What is 2 plus 2? Reply only with the number."}]
            for turn in range(3):
                result = execute(backend, ids[1], small.encode(messages), file, "multi-turn", turn)
                messages.extend([{"role": "assistant", "content": result.text},
                                 {"role": "user", "content": "Add one. Reply only with the number."}])
            for index in range(8):
                prompt = padded(small, 1024, f"Session {index}: return only the number {42+index}.")
                execute(backend, ids[1], prompt, file, "retained-sessions", index)
            for index, model_index in enumerate((1, 2, 1, 2, 1, 2)):
                handle = backend.resolve(ids[model_index])
                prompt = padded(handle, 1024)
                execute(backend, ids[model_index], prompt, file, "alternating-model-pressure", index)
            print(mode, "reuse workloads", repeat + 1, "completed", flush=True)
        if args.workflows:
            clear(backend, weights=True)
            server, thread = start(backend, args.port, manage_backend=False)
            try:
                mapping = output / "agent-models.json"
                mapping.write_text(json.dumps({"triage": ids[1], "math": ids[2], "code": ids[2],
                                                "data": ids[2], "writing": ids[1]}))
                subprocess.run([args.django_python, "-m", "experiments.workflows", "--model", ids[1],
                    "--base-url", f"http://127.0.0.1:{args.port}/v1", "--limit", "12", "--metrics",
                    str(output / "workflows.jsonl"), "--agent-models", str(mapping)], check=True)
            finally:
                server.should_exit = True
                thread.join()
        (output / "completed.json").write_text(json.dumps({"mode": mode, "complete": True}))
        print(mode, "completed", flush=True)
        return backend
    finally:
        if not retain:
            backend.unload()


def reconfigure_context(backend, entry, length):
    """Capacity-only placement changes reuse immutable CPU master weights."""
    clear(backend, weights=True)
    entry.spec = replace(entry.spec, context_limit=length)
    _, _, placement, _ = backend._placement(entry, entry.host_model if entry.host_model is not None else entry.template)
    if entry.host_model is None:
        return
    # Detach masters from the old pin layout before its leases are recycled.
    copied = {}
    for name, parameter in entry.host_model.named_parameters(remove_duplicate=False):
        if parameter.is_pinned():
            pointer = parameter.data_ptr()
            if pointer not in copied:
                tensor = torch.empty(parameter.shape, dtype=parameter.dtype)
                tensor.copy_(parameter)
                copied[pointer] = tensor
            set_module_tensor_to_device(entry.host_model, name, "cpu", value=copied[pointer])
    entry.host_model.tie_weights()
    if entry.host_layers:
        entry.host_layers.close()
    entry.host_layers, targets = backend.resources.prepare_host(entry.host_model, placement)
    targets.update(entry.host_layers.materialize_pageable())
    for name, target in targets.items():
        target.copy_(entry.host_model.get_parameter(name))
        set_module_tensor_to_device(entry.host_model, name, "cpu", value=target)
    entry.host_model.tie_weights()
    entry.host_layers.bind(entry.host_model)
    backend.scheduler.candidates.clear()
    gc.collect()


def pressure(args, backend=None):
    """Independent sessions force real block eviction under fixed KV sublimits."""
    try:
        for mode in MODES if args.mode == "all" else (args.mode,):
            file = args.output / "pressure" / f"{mode}.jsonl"
            if file.exists():
                last = json.loads(file.read_text().splitlines()[-1])
                if last.get("kind") != "pressure_complete":
                    raise RuntimeError(f"Preserve unfinished pressure data and choose a fresh directory: {file}")
                continue
            if backend is None:
                backend = make_backend(args, specs(args.registry), mode, args.output / "pressure/service.jsonl")
                backend.load()
                for model in backend.model_ids():
                    handle = backend.resolve(model)
                    handle.generate(handle.encode(COUNT), GenerationOptions(4), RequestTrace("warmup", perf_counter()), Event())
            else:
                clear(backend, weights=True)
                backend.kv_options = cache_options(args, mode)
                backend.kv_cache = KVCacheManager(backend, backend.kv_options) if backend.kv_options.enabled else None
                backend.scheduler = GraphScheduler(backend, backend.scheduler.options)
            ids = backend.model_ids()
            clear(backend, weights=True)
            sequence = [(1, session) for session in range(8)] + [
                (1, 0), (2, 0), (1, 1), (2, 1), (1, 7), (2, 0),
                (1, 0), (2, 2), (1, 7), (2, 0), (1, 1), (2, 1)]
            for index, (model_index, session) in enumerate(sequence):
                handle = backend.resolve(ids[model_index])
                prompt = padded(handle, 1536)
                # Different early tokens prevent cross-session block deduplication.
                prompt[16:20] = [40 + session] * 4
                execute(backend, ids[model_index], prompt, file, "pressure", index)
            if backend.kv_cache:
                backend.kv_cache.collect()
            record_metrics("pressure_complete", {"mode": mode, "gpu_budget_bytes": backend.gpu_budget_bytes,
                "host_budget_bytes": backend.host_budget_bytes, "kv_options": backend.kv_options.__dict__,
                "kv_totals": dict(backend.kv_cache.totals) if backend.kv_cache else {},
                "memory": backend.memory_stats()}, file)
            print("pressure", mode, "completed", flush=True)
    finally:
        if backend:
            backend.unload()
    baseline = args.output / "pressure/baseline.jsonl"
    if baseline.exists():
        expected = [json.loads(s)["token_ids"] for s in baseline.read_text().splitlines()[:-1]]
        for mode in MODES:
            path = args.output / "pressure" / f"{mode}.jsonl"
            if path.exists():
                assert [json.loads(s)["token_ids"] for s in path.read_text().splitlines()[:-1]] == expected, mode


def capacity(args, mode):
    output = args.output / "capacity" / mode
    output.mkdir(parents=True, exist_ok=True)
    backend = make_backend(args, specs(args.registry), mode, output / "service.jsonl")
    try:
        backend.load()
        ids = backend.model_ids()
        for selected in args.models:
            clear(backend, weights=True)
            for other in backend.entries.values():
                if other.spec.id != ids[selected] and backend._host_present(other):
                    backend._drop_host(other)
            for length in args.contexts:
                file = output / f"model-{selected}-{length}.jsonl"
                if file.exists():
                    last = json.loads(file.read_text().splitlines()[-1])
                    if last.get("kind") not in {"capacity_complete", "capacity_rejected"}:
                        raise RuntimeError(f"Preserve unfinished capacity data and choose a fresh directory: {file}")
                    print("preserved capacity", file, flush=True)
                    continue
                try:
                    entry = backend.aliases[ids[selected]]
                    reconfigure_context(backend, entry, length)
                    model = ids[selected]
                    handle = backend.resolve(model)
                    # Fixed lengths and full causal attention; placement changes are
                    # recorded separately from the original 2K matched registry.
                    handle.generate(handle.encode(COUNT), GenerationOptions(4), RequestTrace("warmup", perf_counter()), Event())
                    clear(backend)
                    prompt = padded(handle, length - 8)
                    for repeat in range(2):
                        backend._activate(handle.entry, Event())
                        original = handle.entry.backend.tokens
                        logits = []

                        def capture(*items):
                            for token, scores, started, ended in original(*items):
                                logits.append(scores.detach())
                                yield token, scores, started, ended

                        handle.entry.backend.tokens = capture
                        try:
                            result = execute(backend, model, prompt, file, f"capacity-{length}", repeat, 8)
                        except BaseException:
                            logits.clear()
                            raise
                        finally:
                            del handle.entry.backend.tokens
                            original = None  # Never retain a failed model through a bound method.
                        # Device results are copied only after timed execution.
                        values = torch.stack(logits).float().cpu()
                        reference = args.output / "capacity" / f"reference-{selected}-{length}-{repeat}.safetensors"
                        if mode == "baseline":
                            save_file({"logits": values, "tokens": torch.tensor(result.token_ids)}, str(reference))
                        elif reference.exists():
                            expected = load_file(reference)
                            difference = values - expected["logits"]
                            equal = torch.equal(torch.tensor(result.token_ids), expected["tokens"])
                            log_p = expected["logits"].log_softmax(-1)
                            log_q = values.log_softmax(-1)
                            kl = (log_p.exp() * (log_p - log_q)).sum(-1).mean().item()
                            record_metrics("capacity_numerical", {"max_abs": difference.abs().max().item(),
                                "rmse": difference.square().mean().sqrt().item(), "kl_divergence": kl,
                                "tokens_equal": equal}, file)
                            assert equal, (mode, selected, length, repeat)
                            assert kl < .05, (mode, selected, length, repeat, kl)
                        del original, capture, logits
                    if mode != "baseline":
                        backend.kv_cache.collect()
                        backend.kv_cache.pool.trim(0, 0, wait=True)
                        _, _, previous = native_prefix(handle.entry.backend, prompt, None, max_tokens=8)
                        native, native_tokens, previous = native_prefix(handle.entry.backend, prompt, previous, max_tokens=8)
                        difference = values - native
                        native_log_p = native.log_softmax(-1)
                        native_kl = (native_log_p.exp() * (native_log_p - values.log_softmax(-1))).sum(-1).mean().item()
                        record_metrics("capacity_native_prefix", {"max_abs": difference.abs().max().item(),
                            "rmse": difference.square().mean().sqrt().item(), "kl_divergence": native_kl,
                            "atol": .5, "rtol": .02, "tokens_equal": result.token_ids == native_tokens}, file)
                        assert result.token_ids == native_tokens
                        # cuDNN can select a different BF16 reduction plan for
                        # padded K/V strides. Bound logits and distribution drift.
                        torch.testing.assert_close(values, native, atol=.5, rtol=.02)
                        assert native_kl < .01
                        del previous
                    record_metrics("capacity_complete", {"model": model, "context": length,
                        "gpu_budget_mib": args.gpu_budget_mib, "per_model_gpu_bytes": handle.entry.spec.gpu_budget_bytes,
                        "attention_kernel": backend.attention_kernel,
                        "kv_options": backend.kv_options.__dict__}, file)
                    print(mode, selected, length, "completed", flush=True)
                except CapacityError as exc:
                    cause = str(exc.__cause__) if exc.__cause__ else None
                    record_metrics("capacity_rejected", {"model_index": selected, "context": length, "reason": str(exc),
                                                          "cause": cause}, file)
                    print(mode, selected, length, "inadmissible", str(exc), cause or "", flush=True)
    finally:
        backend.unload()


def compare(args):
    baseline = args.output / "baseline"
    for mode in MODES:
        if mode == "baseline" or not (args.output / mode / "completed.json").exists():
            continue
        for repeat in range(1, args.repeats + 1):
            for prefix in ("replay", "reuse"):
                name = f"{prefix}-{repeat}.jsonl"
                first = [json.loads(s) for s in (baseline/name).read_text().splitlines()]
                second = [json.loads(s) for s in (args.output/mode/name).read_text().splitlines()]
                assert [(r["selected_model"], r["token_ids"], r["output"]) for r in first] == [
                    (r["selected_model"], r["token_ids"], r["output"]) for r in second], (mode, name)
    print("All completed matched cache ablations preserve generated tokens and output.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("all", *MODES), default="all")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--workflows", action="store_true")
    parser.add_argument("--capacity", action="store_true")
    parser.add_argument("--pressure", action="store_true")
    parser.add_argument("--contexts", nargs="+", type=int, default=[2048, 8192, 16384, 32768])
    parser.add_argument("--models", nargs="+", type=int, choices=(1, 2), default=[1, 2])
    parser.add_argument("--kv-pack-restores", action="store_true")
    parser.add_argument("--gpu-budget-mib", type=int, default=8192)
    parser.add_argument("--django-python", default=".venv314/Scripts/python.exe")
    parser.add_argument("--port", type=int, default=1236)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    if args.pressure:
        if args.capacity:
            parser.error("Choose capacity or pressure experiments separately.")
        pressure(args)
    elif args.mode == "all":
        shared = None
        try:
            for mode in MODES:
                if args.capacity:
                    capacity(args, mode)
                else:
                    shared = matched(args, mode, shared, retain=True)
        finally:
            if shared:
                shared.unload()
        if not args.capacity:
            compare(args)
    elif args.capacity:
        capacity(args, args.mode)
    else:
        matched(args, args.mode)


if __name__ == "__main__":
    main()
