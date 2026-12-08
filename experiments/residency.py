"""Reproducible model-access replay and Django multi-model workflows."""
import argparse
import gc
import json
import logging
from pathlib import Path
import subprocess
import sys
from threading import Thread
from time import perf_counter, sleep
from threading import Event

import httpx
import torch
import uvicorn

from inference.registry import registry_from_file
from inference.server import baseline_args, baseline_backend, create_app, transfer_options
from inference.telemetry import record_metrics
from inference.backend import GenerationOptions, RequestTrace

# Repeated specialists followed by a large model pressure GPU residency.
ACCESS = [1, 1, 1, 0, 2, 0, 1, 0, 1, 2, 0, 1]
POLICIES = ["on-demand", "lru", "lfu", "cost"]


def start(backend, port, *, manage_backend=True):
    server = uvicorn.Server(uvicorn.Config(create_app(backend, manage_backend=manage_backend), host="127.0.0.1", port=port,
                                         access_log=False, log_level="warning"))
    thread = Thread(target=server.run)
    thread.start()
    deadline = perf_counter() + 120
    while not server.started:
        if not thread.is_alive() or perf_counter() > deadline:
            server.should_exit = True
            thread.join()
            raise RuntimeError("Benchmark server did not start.")
        sleep(.05)
    return server, thread


def workflows(args, variant):
    cfg = json.loads(args.registry.read_text(encoding="utf-8"))
    ids = [row["id"] for row in cfg["models"]]
    metrics = args.output / f"{variant}-service.jsonl"
    if variant == "single":
        parser = argparse.ArgumentParser()
        baseline_args(parser)
        base = parser.parse_args([])
        base.checkpoint_dir = cfg["models"][1]["source"]
        base.gpu_budget_mib = args.gpu_budget_mib
        base.context_limit = 2048
        base.metrics = metrics
        backend = baseline_backend(base)
    else:
        backend = registry_from_file(args.registry, args.gpu_budget_mib * 1024**2, args.host_budget_mib * 1024**2,
                                     args.residency_policy, metrics, transfer_options(args))
    server, thread = start(backend, args.port)
    try:
        if args.warm_all_models:
            with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", timeout=300) as client:
                for model in backend.model_ids():
                    client.post("/v1/chat/completions", json={"model": model, "messages": [
                        {"role": "user", "content": "Count from 1 to 100, separated by commas."}],
                        "temperature": 0, "max_tokens": 8}).raise_for_status()
        command = [args.django_python, "-m", "experiments.workflows", "--model", ids[1],
                   "--base-url", f"http://127.0.0.1:{args.port}/v1", "--limit", str(args.workflow_tasks),
                   "--metrics", str(args.output / f"{variant}-workflows.jsonl")]
        if variant in {"multi", "router"}:
            assignments = {"triage": ids[1], "math": ids[2], "code": ids[2], "data": ids[2], "writing": ids[1]}
            if variant == "router":
                assignments.update(triage=ids[0], code=ids[1])
            mapping = args.output / f"{variant}-agent-models.json"
            mapping.write_text(json.dumps(assignments), encoding="utf-8")
            command += ["--agent-models", str(mapping)]
        subprocess.run(command, check=True)
    finally:
        server.should_exit = True
        thread.join()


def replay(args, policy):
    backend = registry_from_file(args.registry, args.gpu_budget_mib * 1024**2, args.host_budget_mib * 1024**2,
                                 policy, args.output / f"{policy}-service.jsonl", transfer_options(args))
    server, thread = start(backend, args.port)
    try:
        models = backend.model_ids()
        payload = {"messages": [{"role": "user", "content": "Count from 1 to 100, separated by commas."}],
                   "temperature": 0, "max_tokens": 8}
        with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", timeout=180) as client:
            # Match warm model execution and disk conditions. Residency starts empty.
            for model in models:
                client.post("/v1/chat/completions", json={**payload, "model": model}).raise_for_status()
            if args.logit_reference:
                from safetensors.torch import load_file, save_file
                args.logit_reference.mkdir(parents=True, exist_ok=True)
                for index, model in enumerate(models):
                    client.post("/v1/chat/completions", json={**payload, "model": model}).raise_for_status()
                    entry = backend.aliases[model]
                    original = entry.backend.tokens
                    observed = []

                    def capture(*token_args):
                        for token, logits, started, ended in original(*token_args):
                            observed.append((token, logits.float().cpu()))
                            yield token, logits, started, ended

                    entry.backend.tokens = capture
                    try:
                        client.post("/v1/chat/completions", json={**payload, "model": model}).raise_for_status()
                    finally:
                        del entry.backend.tokens
                    values = {"tokens": torch.tensor([t for t, _ in observed]),
                              "logits": torch.stack([logits for _, logits in observed])}
                    path = args.logit_reference / f"model-{index}.safetensors"
                    if args.write_logit_reference:
                        save_file(values, path)
                    reference = load_file(path)
                    delta = values["logits"] - reference["logits"]
                    parity = {"model": model, "token_agreement": torch.equal(values["tokens"], reference["tokens"]),
                              "max_abs": delta.abs().max().item(), "rmse": delta.square().mean().sqrt().item()}
                    record_metrics("numerical", parity, args.output / f"{policy}-numerical.jsonl")
                    if not parity["token_agreement"] or parity["max_abs"] != 0:
                        raise RuntimeError(f"Transfer changes corrupted logits or tokens: {parity}")
                    # A bound observer method would keep the evicted GPU model alive.
                    del original, capture, observed
            if args.profile_trace:
                model = models[2]
                client.post("/v1/chat/completions", json={**payload, "model": model}).raise_for_status()
                handle = backend.resolve(model)
                prompt = handle.encode(payload["messages"])
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                    profile_memory=True,
                ) as profile:
                    handle.generate(prompt, GenerationOptions(8), RequestTrace("profile", perf_counter()), Event())
                args.profile_trace.parent.mkdir(parents=True, exist_ok=True)
                profile.export_chrome_trace(str(args.profile_trace))
                operators = [{"operator": event.key, "count": event.count, "self_cpu_time_us": event.self_cpu_time_total,
                              "self_device_time_us": event.self_device_time_total} for event in profile.key_averages()]
                record_metrics("profile", {"operators": operators}, args.output / f"{policy}-profile.jsonl")
                del profile, operators
                gc.collect()
            for entry in backend.entries.values():
                backend._drop_gpu(entry)
                entry.hits = entry.host_last_used = entry.gpu_last_used = 0
            backend.clock = 0
            backend.counters = dict.fromkeys(backend.counters, 0)
            expected = {}
            results = []
            started = perf_counter()
            for index, model_index in enumerate(ACCESS):
                model = models[model_index]
                response = client.post("/v1/chat/completions", json={**payload, "model": model},
                                       headers={"x-local-inference-metrics": "1"}).raise_for_status().json()
                output = response["choices"][0]["message"]["content"]
                expected.setdefault(model, output)
                if output != expected[model]:
                    raise RuntimeError(f"Model reuse changed greedy output for {model}.")
                row = {"kind": "access", "index": index, "model": model, "output": output,
                       "usage": response["usage"], **response["local_metrics"]}
                record_metrics("access", row, args.output / f"{policy}-access.jsonl")
                results.append(row)
                print(policy, index, model, row["residency"], flush=True)
            elapsed = perf_counter() - started
            record_metrics("policy_summary", {
                "policy": policy, "access": ACCESS, "elapsed_seconds": elapsed, "requests": len(results),
                "counters": dict(backend.counters),
                "activation_h2d_bytes": sum(r["residency"]["activation_h2d_weight_bytes"] for r in results),
                "decode_weight_h2d_bytes": sum(r.get("weight_h2d_bytes", 0) for r in results),
                "generated_tokens": sum(r["generated_tokens"] for r in results),
            }, args.output / f"{policy}-access.jsonl")
    finally:
        server.should_exit = True
        thread.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--django-python", default=".venv314/Scripts/python.exe")
    parser.add_argument("--gpu-budget-mib", type=int, default=8192)
    parser.add_argument("--host-budget-mib", type=int, default=32768)
    parser.add_argument("--workflow-tasks", type=int, default=12)
    parser.add_argument("--residency-policy", choices=(*POLICIES, "capacity", "graph", "graph-prefetch"), default="lru")
    parser.add_argument("--warm-all-models", action="store_true")
    parser.add_argument("--port", type=int, default=1236)
    parser.add_argument("--transfer-mode", choices=("sync", "pinned", "async", "double", "packed", "adaptive"), default="sync")
    parser.add_argument("--pinned-budget-mib", type=int, default=12288)
    parser.add_argument("--transfer-chunk-mib", type=int, default=64)
    parser.add_argument("--prefetch-depth", type=int, default=1)
    parser.add_argument("--measure-transfers", action="store_true")
    parser.add_argument("--pin-scope", choices=("offload", "model"), default="offload")
    parser.add_argument("--logit-reference", type=Path)
    parser.add_argument("--write-logit-reference", action="store_true")
    parser.add_argument("--profile-trace", type=Path)
    parser.add_argument("--variant", choices=[*POLICIES, "single", "multi", "router"])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.WARNING)
    torch.set_num_threads(8)
    if args.variant is None:
        for variant in [*POLICIES, "single", "multi", "router"]:
            subprocess.run([sys.executable, "-m", "experiments.residency", *sys.argv[1:], "--variant", variant], check=True)
        # Compare identical model responses across policies.
        expected = None
        for policy in POLICIES:
            rows = [json.loads(line) for line in (args.output / f"{policy}-access.jsonl").read_text(encoding="utf-8").splitlines()]
            responses = [(r["model"], r["output"], r["usage"]) for r in rows if r["kind"] == "access"]
            if expected is None:
                expected = responses
            if responses != expected:
                raise RuntimeError(f"Policy {policy} changed outputs or token counts.")
        print("All policy replays returned identical outputs and token counts.")
    elif args.variant in POLICIES:
        replay(args, args.variant)
    else:
        workflows(args, args.variant)


if __name__ == "__main__":
    main()
