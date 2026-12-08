"""Cumulative transfer ablations on the exact Step 3 registry and access sequence."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

from experiments.residency import POLICIES

STAGES = {"sync": ("sync", 0), "pinned": ("pinned", 0), "async": ("async", 0),
          "double": ("double", 1), "packed": ("packed", 1), "adaptive": ("adaptive", 3),
          "deep": ("packed", 3)}


def union(intervals):
    result = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def trace_metrics(path):
    events = json.loads(path.read_text(encoding="utf-8"))["traceEvents"]
    copies = union([(e["ts"], e["ts"] + e["dur"]) for e in events
                    if e.get("cat") == "gpu_memcpy" and "HtoD" in e.get("name", "")])
    kernels = union([(e["ts"], e["ts"] + e["dur"]) for e in events if e.get("cat") == "kernel"])
    overlap = 0
    copy_index = kernel_index = 0
    while copy_index < len(copies) and kernel_index < len(kernels):
        start, end = copies[copy_index]
        a, b = kernels[kernel_index]
        overlap += max(0, min(end, b) - max(start, a))
        if end <= b:
            copy_index += 1
        else:
            kernel_index += 1
    copy_ms = sum(end - start for start, end in copies) / 1000
    kernel_ms = sum(end - start for start, end in kernels) / 1000
    return {"trace": str(path), "h2d_copy_ms": copy_ms, "kernel_ms": kernel_ms,
            "actual_h2d_kernel_overlap_ms": overlap / 1000,
            "h2d_without_kernel_ms": copy_ms - overlap / 1000,
            "kernel_intervals": len(kernels), "copy_intervals": len(copies)}


def summarize(folder, policy):
    rows = [json.loads(line) for line in (folder / f"{policy}-access.jsonl").read_text(encoding="utf-8").splitlines()]
    requests = rows[:-1]
    summary = rows[-1]
    transfers = [r["transfers"] for r in requests]
    copy_ms = sum(t["copy_device_ms"] for t in transfers)
    wire_bytes = sum(t["wire_h2d_bytes"] for t in transfers)
    row = {
        "policy": policy, "elapsed_seconds": summary["elapsed_seconds"], "counters": summary["counters"],
        "switch_h2d_bytes": summary["activation_h2d_bytes"], "layer_h2d_bytes": wire_bytes,
        "copy_device_ms": copy_ms, "effective_h2d_gb_s": wire_bytes / copy_ms / 1e6 if copy_ms else None,
        "exposed_copy_wait_ms": sum(t["exposed_copy_wait_ms"] for t in transfers),
        "compute_span_overlap_ms": sum(t["copy_compute_span_overlap_ms"] for t in transfers),
        "median_prefill_ms": median(r["prefill_ms"] for r in requests),
        "median_ttft_ms": median(r["ttft_ms"] for r in requests),
        "median_tpot_ms": median(r["tpot_ms"] for r in requests),
        "generated_tokens": summary["generated_tokens"],
        "aggregate_tokens_per_second": summary["generated_tokens"] / summary["elapsed_seconds"],
        "total_switch_ms": sum(r["residency"]["model_switch_ms"] for r in requests),
        "peak_allocated_bytes": max(r["peak_allocated_bytes"] for r in requests),
        "peak_reserved_bytes": max(r["peak_reserved_bytes"] for r in requests),
        "peak_process_rss_bytes": max(r["peak_process_rss_bytes"] for r in requests),
        "peak_device_used_bytes": max(r["peak_device_used_bytes"] for r in requests),
        "pinned_reserved_bytes": max(r["transfer_resources"]["pinned_reserved_bytes"] for r in requests),
        "pinned_active_bytes": max(r["transfer_resources"]["pinned_peak_active_bytes"] for r in requests),
        "pinned_allocator_peak_bytes": max(r["transfer_resources"].get("pinned_allocator_peak_bytes", 0) for r in requests),
        "stage_allocation_ms": sum(t["stage_allocation_ms"] for t in transfers),
        "stage_allocations": sum(t["stage_allocations"] for t in transfers),
        "pooled_stage_allocations": max(r["transfer_resources"]["staging_allocations"] for r in requests),
        "pooled_stage_reuses": max(r["transfer_resources"]["staging_pool_reuses"] for r in requests),
    }
    row["models"] = {}
    for model in dict.fromkeys(r["model"]["checkpoint"] for r in requests):
        selected = [r for r in requests if r["model"]["checkpoint"] == model]
        row["models"][model] = {
            "median_prefill_ms": median(r["prefill_ms"] for r in selected),
            "median_ttft_ms": median(r["ttft_ms"] for r in selected),
            "median_tpot_ms": median(r["tpot_ms"] for r in selected),
            "median_output_tokens_per_second": median(r["output_tokens_per_second"] for r in selected),
            "exposed_copy_wait_ms": sum(r["transfers"]["exposed_copy_wait_ms"] for r in selected),
            "stage_buffer_counts": sorted({r["transfers"]["stage_buffer_count"] for r in selected}),
        }
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=["all", *STAGES], default="all")
    parser.add_argument("--policy", choices=["all", *POLICIES], default="all")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--workflows", action="store_true")
    parser.add_argument("--workflow-tasks", type=int, default=12)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Skip completed replays and workflows in this output directory")
    parser.add_argument("--logit-reference", type=Path)
    parser.add_argument("--pinned-budget-mib", type=int, default=12288)
    parser.add_argument("--pin-scope", choices=("offload", "model"), default="offload")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    stages = list(STAGES) if args.stage == "all" else [args.stage]
    policies = POLICIES if args.policy == "all" else [args.policy]
    args.output.mkdir(parents=True, exist_ok=True)
    reference = args.logit_reference or args.output / "logit-reference"
    expected = None
    for stage in stages:
        mode, depth = STAGES[stage]
        for repeat in range(1, args.repeats + 1):
            folder = args.output / stage / str(repeat)
            folder.mkdir(parents=True, exist_ok=True)
            for index, policy in enumerate(policies):
                access_file = folder / f"{policy}-access.jsonl"
                previous = [json.loads(s) for s in access_file.read_text().splitlines()] if access_file.exists() else []
                completed = args.resume and len(previous) == 13 and previous[-1].get("kind") == "policy_summary"
                if previous and not completed:
                    raise RuntimeError(f"Use a fresh output directory for incomplete or existing replay {access_file}")
                command = [sys.executable, "-u", "-m", "experiments.residency", "--registry", str(args.registry),
                           "--output", str(folder), "--variant", policy, "--transfer-mode", mode,
                           "--prefetch-depth", str(depth), "--pinned-budget-mib", str(args.pinned_budget_mib),
                           "--pin-scope", args.pin_scope,
                           "--measure-transfers"]
                if repeat == 1 and index == 0:
                    command += ["--logit-reference", str(reference)]
                    if stage == "sync" and not list(reference.glob("*.safetensors")):
                        command.append("--write-logit-reference")
                    if args.profile:
                        command += ["--profile-trace", str(folder / f"{policy}-timeline.json")]
                if not completed:
                    subprocess.run(command, check=True)
                rows = [json.loads(s) for s in (folder / f"{policy}-access.jsonl").read_text(encoding="utf-8").splitlines()]
                outputs = [(r["model"], r["output"], r["usage"]) for r in rows[:-1]]
                if expected is None:
                    expected = outputs
                if outputs != expected:
                    raise RuntimeError(f"{stage}/{policy} changed replay output or token counts.")
                summary = summarize(folder, policy)
                summary.update(stage=stage, repeat=repeat)
                if not completed:
                    with (args.output / "measurements.jsonl").open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(summary) + "\n")
                print(json.dumps(summary), flush=True)
            if args.workflows:
                workflow_file = folder / "multi-workflows.jsonl"
                done = (args.resume and workflow_file.exists()
                        and json.loads(workflow_file.read_text().splitlines()[-1]).get("kind") == "workflow_summary")
                if not done:
                    subprocess.run([sys.executable, "-u", "-m", "experiments.residency", "--registry", str(args.registry),
                                "--output", str(folder), "--variant", "multi", "--transfer-mode", mode,
                                "--prefetch-depth", str(depth), "--pinned-budget-mib", str(args.pinned_budget_mib),
                                "--pin-scope", args.pin_scope,
                                "--measure-transfers", "--workflow-tasks", str(args.workflow_tasks)], check=True)
            trace = folder / f"{policies[0]}-timeline.json"
            if trace.exists():
                timeline = {"stage": stage, "repeat": repeat, **trace_metrics(trace)}
                (folder / "timeline-metrics.json").write_text(json.dumps(timeline) + "\n", encoding="utf-8")
                print(json.dumps(timeline), flush=True)


if __name__ == "__main__":
    main()
