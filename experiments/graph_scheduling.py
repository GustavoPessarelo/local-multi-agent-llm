"""Matched BF16 graph residency/prefetch experiments and real Django workflows."""
import argparse
import gc
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from threading import Event
from time import perf_counter

import torch

from experiments.residency import ACCESS, start
from inference.backend import GenerationOptions, RequestTrace
from inference.registry import registry_from_file
from inference.scheduling import GraphScheduler, OfflineOracle, SchedulerOptions
from inference.telemetry import record_metrics
from inference.transfers import TransferOptions

POLICIES = ("on-demand", "lru", "lfu", "cost", "capacity", "graph", "graph-prefetch", "oracle")
CASES = {"chain": ACCESS, "repeat": [1, 0, 1, 0, 1, 0, 2, 0, 1, 0, 1],
         "branch": [1, 0, 1, 1, 2, 1, 1, 2, 1, 1, 0, 1],
         "wrong": [1, 0, 1, 0, 1, 0]}
MESSAGES = [{"role": "user", "content": "Count from 1 to 100, separated by commas."}]


def hints(case, index, ids):
    if case in {"chain", "repeat"}:
        sequence = CASES[case]
        return tuple({"parent_agent_id": f"a{i - 1}", "agent_id": f"a{i}",
                      "model": ids[sequence[i]], "depth": i - index}
                     for i in range(index + 1, min(len(sequence), index + 5)))
    if case == "branch":
        return ({"agent_id": "small", "model": ids[0]}, {"agent_id": "large", "model": ids[2]},
                {"parent_agent_id": "small", "agent_id": "review", "model": ids[1], "depth": 2},
                {"parent_agent_id": "large", "agent_id": "review", "model": ids[1], "depth": 2}) if index % 3 == 0 else (
                    ({"agent_id": "review", "model": ids[1]},) if index % 3 == 1 else ())
    return ({"agent_id": "small", "model": ids[0], "probability": .1},
            {"agent_id": "large", "model": ids[2], "probability": .9}) if index % 2 == 0 else ()


def agent(case, index, model_index):
    if case in {"chain", "repeat"}:
        return f"a{index}"
    if case == "branch":
        return "router" if index % 3 == 0 else ("review" if index % 3 == 2 else "small" if model_index == 0 else "large")
    return "router" if index % 2 == 0 else "small"


def reset(backend):
    if backend.scheduler:
        backend.scheduler.discard("experiment_reset")
    backend._cancel_host_prefetches(wait=True)
    for entry in backend.entries.values():
        backend._drop_gpu(entry)
        entry.hits = entry.gpu_last_used = entry.host_last_used = 0
    backend.clock = 0
    backend.counters = dict.fromkeys(backend.counters, 0)
    gc.collect()
    torch.cuda.reset_peak_memory_stats(backend.monitor.device)


def numerical(backend, ids, reference, output, completed=()):
    from safetensors.torch import load_file
    for index, model in enumerate(ids):
        if model in completed:
            continue
        entry = backend.aliases[model]
        if backend.policy == "graph-prefetch":
            reset(backend)
            producer = ids[1] if index != 1 else ids[0]
            handle = backend.resolve(producer)
            trace = RequestTrace("prefetch-numerical", perf_counter(), "numerical-run", "producer",
                                 ({"agent_id": "target", "model": model},), "prefetch-numerical")
            handle.generate(handle.encode(MESSAGES), GenerationOptions(8), trace, Event())
        activation = backend._activate(entry, Event())
        if backend.policy == "graph-prefetch" and activation["prefetched_weight_bytes"] == 0:
            raise RuntimeError("Numerical prefetch validation did not exercise cached weights.")
        original = entry.backend.tokens
        values = []

        def capture(*args):
            for token, logits, started, ended in original(*args):
                values.append((token, logits.float().cpu()))
                yield token, logits, started, ended

        entry.backend.tokens = capture
        try:
            backend.resolve(model).generate(backend.resolve(model).encode(MESSAGES), GenerationOptions(8),
                                             RequestTrace("numerical", perf_counter()), Event())
        finally:
            del entry.backend.tokens
        expected = load_file(reference / f"model-{index}.safetensors")
        actual = torch.stack([logits for _, logits in values])
        difference = actual - expected["logits"]
        record = {"model": model, "token_agreement": torch.equal(torch.tensor([v[0] for v in values]), expected["tokens"]),
                  "max_abs": difference.abs().max().item(), "rmse": difference.square().mean().sqrt().item(),
                  "prefetched_weight_bytes": activation["prefetched_weight_bytes"]}
        record_metrics("numerical", record, output)
        if not record["token_agreement"] or record["max_abs"] != 0:
            raise RuntimeError(f"Graph execution changed logits or tokens: {record}")
        del original, capture, values


def misprediction_stress(backend, ids, output):
    """High-confidence wrong priors test real DMA cancellation after admission.

    The regular wrong-prior case may correctly reject all copies on cost. This
    paired stress also measures what happens when an admitted prediction fails.
    """
    expected = None
    for mode in ("capacity", "graph-prefetch"):
        backend.policy = mode
        backend.scheduler = GraphScheduler(backend, SchedulerOptions()) if mode == "graph-prefetch" else None
        for repeat in range(2):
            reset(backend)
            file = output / f"misprediction-{mode}-{repeat + 1}.jsonl"
            before = dict(backend.scheduler.totals) if backend.scheduler else {}
            rows = []
            started = perf_counter()
            for index, model_index in enumerate(CASES["wrong"]):
                successor = ({"agent_id": "small", "model": ids[0], "probability": .01},
                             {"agent_id": "large", "model": ids[2], "probability": .99}) if index % 2 == 0 else ()
                trace = RequestTrace(f"stress-{index}", perf_counter(), f"stress-{repeat}-{index // 2}",
                                     "router" if index % 2 == 0 else "small", successor, "misprediction-stress")
                handle = backend.resolve(ids[model_index])
                result = handle.generate(handle.encode(MESSAGES), GenerationOptions(8), trace, Event())
                row = {"selected_model": ids[model_index], "token_ids": result.token_ids, "output": result.text, **result.metrics}
                record_metrics("stress_request", row, file)
                rows.append(row)
            if backend.scheduler:
                backend.scheduler.discard("stress_finished")
            elapsed = perf_counter() - started
            actual = [(r["selected_model"], r["token_ids"], r["output"]) for r in rows]
            if expected is None:
                expected = actual
            if actual != expected:
                raise RuntimeError("Incorrect speculative predictions changed functional output.")
            totals = {k: v - before.get(k, 0) for k, v in (backend.scheduler.totals.items() if backend.scheduler else [])}
            summary = {"policy": mode, "repeat": repeat + 1, "elapsed_seconds": elapsed,
                       "demand_switch_h2d_bytes": sum(r["residency"]["activation_h2d_weight_bytes"] for r in rows),
                       "scheduler": totals, "generated_tokens": sum(r["generated_tokens"] for r in rows),
                       "peak_allocated_bytes": max(r["peak_allocated_bytes"] for r in rows),
                       "peak_process_rss_bytes": max(r["peak_process_rss_bytes"] for r in rows)}
            if totals.get("speculative_h2d_bytes", 0) != totals.get("wasted_prefetch_bytes", 0):
                raise RuntimeError("Unused speculative DMA ownership was not fully reclaimed.")
            record_metrics("misprediction_summary", summary, file)
            print(json.dumps(summary), flush=True)
        if backend.scheduler:
            backend.scheduler.discard("stress_finished")
    backend.scheduler = None
    backend.policy = "capacity"


def run(args, policy):
    output = args.output / policy
    output.mkdir(parents=True, exist_ok=True)
    if args.resume and (output / "completed.json").exists():
        print(policy, "already completed", flush=True)
        return
    expected_files = [output / f"{case}-{repeat}.jsonl" for case in CASES for repeat in range(1, args.repeats + 1)]
    replay_done = all(file.exists() and json.loads(file.read_text().splitlines()[-1]).get("kind") == "graph_summary"
                      for file in expected_files)
    workflow_file = output / "workflows.jsonl"
    workflow_done = (not args.workflows or policy == "oracle" or (workflow_file.exists() and
                     json.loads(workflow_file.read_text().splitlines()[-1]).get("kind") == "workflow_summary"))
    if args.resume and replay_done and workflow_done:
        (output / "completed.json").write_text(json.dumps({"policy": policy, "complete": True}) + "\n")
        print(policy, "preserved completed measurements", flush=True)
        return
    backend = registry_from_file(args.registry, 8192 * 1024**2, 32768 * 1024**2,
                                 "lru" if policy == "oracle" else policy, output / "service.jsonl",
                                 TransferOptions("packed", 12288 * 1024**2, 64 * 1024**2, 1, True))
    backend.load()
    try:
        ids = backend.model_ids()
        for model in ids:
            handle = backend.resolve(model)
            handle.generate(handle.encode(MESSAGES), GenerationOptions(8), RequestTrace("warmup", perf_counter()), Event())
        if args.reference:
            numerical_file = output / "numerical.jsonl"
            previous = [json.loads(s) for s in numerical_file.read_text().splitlines()] if args.resume and numerical_file.exists() else []
            completed = {r["model"] for r in previous if r["token_agreement"] and r["max_abs"] == 0
                         and (policy != "graph-prefetch" or r.get("prefetched_weight_bytes", 0) > 0)}
            numerical(backend, ids, args.reference, numerical_file, completed)
        charges = {e.spec.id: e.gpu_charge for e in backend.entries.values() if e.backend}
        # Record exact request admission charges for every model, independent of final cache membership.
        for model in ids:
            backend._activate(backend.aliases[model], Event())
            entry = backend.aliases[model]
            pipeline = entry.backend.offload_state.pipeline
            charges[model] = pipeline.request_budget(len(backend.resolve(model).encode(MESSAGES)), 8)[1] if pipeline else entry.gpu_charge
        restore = {e.spec.id: e.gpu_restore_bytes for e in backend.entries.values()}
        for case, sequence in CASES.items():
            for repeat in range(args.repeats):
                file = output / f"{case}-{repeat + 1}.jsonl"
                if file.exists():
                    previous = [json.loads(s) for s in file.read_text().splitlines()]
                    if args.resume and previous and previous[-1].get("kind") == "graph_summary":
                        continue
                    raise RuntimeError(f"Use a fresh directory for unfinished experiment {file}")
                reset(backend)
                backend.policy = policy
                if policy == "oracle":
                    backend.oracle = OfflineOracle([ids[i] for i in sequence], charges, restore, backend.gpu_budget_bytes)
                if backend.scheduler:
                    # Independent development labels; evaluation choices are not supplied to the predictor.
                    backend.scheduler.predictor.histories.clear()
                    backend.scheduler.lengths.clear()
                    if case == "branch":
                        development = RequestTrace("development", perf_counter(), "dev", "router", hints(case, 0, ids), case)
                        for route in ("large", "small", "large", "large"):
                            backend.scheduler.predictor.observe(development, route)
                    before = dict(backend.scheduler.totals)
                else:
                    before = {}
                rows = []
                started = perf_counter()
                for index, model_index in enumerate(sequence):
                    model = ids[model_index]
                    run_id = f"{case}-{repeat}-{index // 3 if case == 'branch' else index // 2 if case == 'wrong' else 0}"
                    trace = RequestTrace(f"{case}-{index}", perf_counter(), run_id,
                                         agent(case, index, model_index), hints(case, index, ids), case)
                    handle = backend.resolve(model)
                    result = handle.generate(handle.encode(MESSAGES), GenerationOptions(8), trace, Event())
                    row = {"index": index, "selected_model": model, "token_ids": result.token_ids,
                           "output": result.text, **result.metrics}
                    record_metrics("graph_request", row, file)
                    rows.append(row)
                if backend.scheduler:
                    backend.scheduler.discard("trace_finished")
                elapsed = perf_counter() - started
                totals = {k: value - before.get(k, 0) for k, value in (backend.scheduler.totals.items() if backend.scheduler else [])}
                speculative = totals.get("speculative_h2d_bytes", 0)
                useful = totals.get("useful_prefetch_bytes", 0)
                summary = {"policy": policy, "case": case, "repeat": repeat + 1,
                           "models": ids, "access": sequence, "gpu_budget_bytes": backend.gpu_budget_bytes,
                           "host_budget_bytes": backend.host_budget_bytes, "precision": "bfloat16",
                           "elapsed_seconds": elapsed, "requests": len(rows), "generated_tokens": sum(r["generated_tokens"] for r in rows),
                           "switch_ms": sum(r["residency"]["model_switch_ms"] for r in rows),
                           "demand_switch_h2d_bytes": sum(r["residency"]["activation_h2d_weight_bytes"] for r in rows),
                           "prefetch_credit_bytes": sum(r["residency"]["prefetched_weight_bytes"] for r in rows),
                           "speculative_h2d_bytes": speculative, "useful_prefetch_bytes": useful,
                           "wasted_prefetch_bytes": totals.get("wasted_prefetch_bytes", 0),
                           "useful_prefetch_byte_rate": useful / speculative if speculative else None,
                           "useful_prefetch_model_rate": totals.get("useful_prefetch_models", 0) / totals["prefetch_models_started"]
                           if totals.get("prefetch_models_started") else None,
                           "layer_h2d_bytes": sum(r["transfers"]["wire_h2d_bytes"] for r in rows),
                           "exposed_layer_transfer_ms": sum(r["transfers"]["exposed_copy_wait_ms"] for r in rows),
                           "median_tpot_ms": median(r["tpot_ms"] for r in rows),
                           "model_tpot_ms": {model: median(r["tpot_ms"] for r in rows if r["selected_model"] == model)
                                             for model in dict.fromkeys(r["selected_model"] for r in rows)},
                           "peak_allocated_bytes": max(r["peak_allocated_bytes"] for r in rows),
                           "peak_reserved_bytes": max(r["peak_reserved_bytes"] for r in rows),
                           "peak_process_rss_bytes": max(r["peak_process_rss_bytes"] for r in rows),
                           "peak_speculative_allocated_bytes": max(r.get("graph_scheduler", {}).get("peak_speculative_allocated_bytes", 0) for r in rows),
                           "counters": dict(backend.counters), "scheduler": totals,
                           "oracle_minimum_switch_bytes": backend.oracle.cost(0, ()) if policy == "oracle" else None}
                if policy == "oracle" and summary["demand_switch_h2d_bytes"] != summary["oracle_minimum_switch_bytes"]:
                    raise RuntimeError("Executed oracle residency differs from its minimum-transfer solution.")
                if useful + summary["wasted_prefetch_bytes"] != speculative:
                    raise RuntimeError("Speculative transfer ownership was not fully accounted for.")
                record_metrics("graph_summary", summary, file)
                print(json.dumps(summary), flush=True)
        if policy == "capacity":
            misprediction_stress(backend, ids, output)
        backend.policy = "lru" if policy == "oracle" else policy
        backend.oracle = None
        if args.workflows and policy != "oracle":
            if not workflow_done:
                reset(backend)
                server, thread = start(backend, args.port)
                try:
                    mapping = output / "agent-models.json"
                    mapping.write_text(json.dumps({"triage": ids[1], "math": ids[2], "code": ids[2],
                                                    "data": ids[2], "writing": ids[1]}))
                    subprocess.run([args.django_python, "-m", "experiments.workflows", "--model", ids[1],
                                    "--base-url", f"http://127.0.0.1:{args.port}/v1", "--limit", str(args.workflow_tasks),
                                    "--metrics", str(workflow_file), "--agent-models", str(mapping)], check=True)
                finally:
                    server.should_exit = True
                    thread.join()
        (output / "completed.json").write_text(json.dumps({"policy": policy, "complete": True}) + "\n")
    finally:
        backend.unload()


def compare(args):
    for case in CASES:
        for repeat in range(1, args.repeats + 1):
            expected = None
            for policy in POLICIES:
                path = args.output / policy / f"{case}-{repeat}.jsonl"
                if not path.exists():
                    continue
                rows = [json.loads(s) for s in path.read_text().splitlines()]
                outputs = [(r["selected_model"], r["token_ids"], r["output"]) for r in rows[:-1]]
                if expected is None:
                    expected = outputs
                if outputs != expected:
                    raise RuntimeError(f"{case}/{policy} changed generated tokens or output")
    print("All controlled graph replays preserve generated tokens and output.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", choices=("all", *POLICIES), default="all")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--workflows", action="store_true")
    parser.add_argument("--workflow-tasks", type=int, default=12)
    parser.add_argument("--django-python", default=".venv314/Scripts/python.exe")
    parser.add_argument("--port", type=int, default=1236)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    if args.policy == "all":
        for policy in POLICIES:
            subprocess.run([sys.executable, "-u", "-m", "experiments.graph_scheduling", *sys.argv[1:],
                            "--policy", policy], check=True)
        compare(args)
    else:
        run(args, args.policy)


if __name__ == "__main__":
    main()
