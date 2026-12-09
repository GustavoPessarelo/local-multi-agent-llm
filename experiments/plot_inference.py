"""Render saved measurements only. No inference imports, model loading or GPU use.

python experiments/plot_inference.py
python experiments/plot_inference.py --snapshot docs/figures/measurements.json

The committed snapshot contains derived values, sample counts and source hashes,
so figures remain reproducible without publishing the ignored raw artifacts.
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODES = ["bf16", "int8", "int4", "mixed", "nf4"]
LABELS = ["BF16", "INT8", "INT4", "Mixed", "NF4"]
COLORS = ["#475569", "#0072B2", "#E69F00", "#CC79A7", "#009E73"]
MODELS = ["Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct"]
POLICIES = ["on-demand", "lru", "lfu", "cost", "graph", "graph-prefetch", "oracle"]
GIB = 2**30


class Artifacts:
    def __init__(self, root):
        self.root, self.sources = root, {}

    def read(self, name):
        path = self.root / name
        content = path.read_bytes()
        self.sources[name] = hashlib.sha256(content).hexdigest()
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in content.decode().splitlines() if line.strip()]
        return json.loads(content)


def unique(rows, key):
    """Interrupted/resumed append-only runs: last complete record per key wins."""
    return list({key(row): row for row in rows}.values())


def extract(root):
    a = Artifacts(root)
    d = {"quantization": {}, "cuda": {}, "graph": {}, "kv": {}, "engines": {}}
    signatures = None
    workflow_signature = None
    for mode in MODES:
        folder = f"quant-step7/{mode}"
        footprints = {r["model"]: r for r in a.read(f"{folder}/footprint.jsonl")}
        completed = a.read(f"{folder}/completed.json")
        per_model = {model: [] for model in MODELS}
        elapsed = []
        for repeat in [0, 1]:
            rows = unique(a.read(f"{folder}/replay-{repeat}.jsonl"), lambda r: r["index"])
            rows.sort(key=lambda r: r["index"])
            assert len(rows) == 12 and all(r["status"] == "completed" for r in rows)
            sig = [(r["index"], r["requested_model"], r["prompt_tokens"], r["generated_tokens"],
                    r["temperature"], r["top_p"], r["seed"]) for r in rows]
            if signatures is None:
                signatures = sig
            assert sig == signatures, "Quantized replays are not matched"
            elapsed.append(sum(r["end_to_end_ms"] for r in rows) / 1000)
            for model in MODELS:
                values = [r["tpot_ms"] for r in rows if r["requested_model"] == model]
                per_model[model].append(mean(values))
        entry = {"replay_seconds": elapsed, "models": {}}
        for model in MODELS:
            foot = footprints[model]
            q = completed[model]["expanded_evaluation"]
            quality_rows = [r for r in a.read(f"{folder}/{model.split('/')[-1]}/expanded/evaluation-quality.jsonl")
                            if r.get("kind") == "quality"]
            quality_rows = unique(quality_rows, lambda r: r["index"])
            assert len(quality_rows) == 32
            successes = sum(r["success"] for r in quality_rows)
            assert abs(q["success_rate"] - successes / 32) < 1e-8
            entry["models"][model] = {"weight_gib": foot["weight_bytes"] / GIB,
                "cpu_weight_layers": sum(l["weight_device"] == "cpu" for l in foot["offload"]["layers"]),
                "tpot_ms": per_model[model], "quality_successes": successes, "quality_n": 32,
                "quality_latency_ms": q["mean_latency_ms"]}
        workflows = unique([r for r in a.read(f"{folder}/workflows.jsonl") if r["kind"] == "workflow"],
                           lambda r: r["index"])
        subset = sorted([r for r in workflows if 1 <= r["index"] <= 12], key=lambda r: r["index"])
        assert len(subset) == 12
        sig = [(r["index"], r["category"], r["expected"], r["expected_route"], r["seed"], r["temperature"])
               for r in subset]
        if workflow_signature is None:
            workflow_signature = sig
        assert sig == workflow_signature
        entry["workflow"] = {"n": len(subset), "completed": sum(r["status"] == "completed" for r in subset),
            "successes": sum(r["success"] for r in subset),
            "median_latency_ms": median(r["workflow_latency_ms"] for r in subset)}
        d["quantization"][mode] = entry
    cuda = a.read("cuda-step4/validated/measurements.jsonl")
    for stage in ["sync", "pinned", "async", "double", "packed", "adaptive", "deep"]:
        rows = [r for r in cuda if r["stage"] == stage and r["policy"] == "lru"]
        assert len(rows) == 1
        r = rows[0]
        d["cuda"][stage] = {k: r[k] for k in ["elapsed_seconds", "exposed_copy_wait_ms", "effective_h2d_gb_s"]}
    # Actual kernel overlap comes from profiler intervals, not compute spans.
    d["cuda_timelines"] = {}
    for stage in ["sync", "packed", "adaptive"]:
        file = root / f"cuda-step4/validated/{stage}/1/timeline-metrics.json"
        if file.exists():
            x = a.read(file.relative_to(root).as_posix())
            d["cuda_timelines"][stage] = {k: x[k] for k in ["h2d_copy_ms", "actual_h2d_kernel_overlap_ms"]}
    for policy in POLICIES:
        d["graph"][policy] = {}
        for case in ["chain", "branch", "repeat", "wrong"]:
            summaries = []
            for repeat in [1, 2]:
                rows = a.read(f"graph-step5-matched/{policy}/{case}-{repeat}.jsonl")
                r = [x for x in rows if x["kind"] == "graph_summary"][-1]
                assert r["requests"] == {"chain":12, "branch":12, "repeat":11, "wrong":6}[case]
                assert r["gpu_budget_bytes"] == 8 * GIB
                summaries.append({k: r[k] for k in ["elapsed_seconds", "demand_switch_h2d_bytes",
                    "speculative_h2d_bytes", "useful_prefetch_bytes", "switch_ms"]})
            d["graph"][policy][case] = summaries
    for context in [2048, 8192, 16384, 32768]:
        item = {}
        for mode in ["baseline", "joint"]:
            rows = a.read(f"kv-step6-capacity-async/capacity/{mode}/model-1-{context}.jsonl")
            assert rows[-1]["kind"] == "capacity_complete"
            requests = [r for r in rows if r["kind"] == "kv_request"]
            r = next(r for r in requests if r["index"] == 1)  # Same second request in each mode.
            assert r["attention_kernel"] == "cudnn" and r["cuda_allocator"] == "cudaMallocAsync"
            item[mode] = {"ttft_ms": r["ttft_ms"], "prompt_tokens": r["prompt_tokens"],
                "reused_tokens": r.get("kv_cache", {}).get("reused_tokens", 0),
                "placement_bytes": r["placement"]["admitted_gpu_bytes"]}
        assert item["baseline"]["prompt_tokens"] == item["joint"]["prompt_tokens"]
        assert item["baseline"]["placement_bytes"] == item["joint"]["placement_bytes"]
        d["kv"][str(context)] = item
    for name in ["pytorch-3b", "pytorch-7b", "vllm-3b-bf16"]:
        d["engines"][name] = a.read(f"step8/{name}.json")
    for name in ["vllm-7b-bf16-offload", "vllm-3b-bf16-cudagraphs", "trtllm-3b-bf16"]:
        if (root / f"step8/{name}.json").is_file():
            d["engines"][name] = a.read(f"step8/{name}.json")
    d["engine_limitations"] = {}
    for path in sorted((root / "step8").glob("vllm-*-limitation.json")):
        d["engine_limitations"][path.stem] = a.read(path.relative_to(root).as_posix())
    if (root / "step8/trtllm-application-check.json").is_file():
        d["integration_checks"] = {"trtllm": a.read("step8/trtllm-application-check.json")}
    d["residency_step3"] = {}
    for policy in ["on-demand", "lru", "lfu", "cost"]:
        rows = a.read(f"multi-step3-final/{policy}-access.jsonl")
        d["residency_step3"][policy] = next(r for r in rows if r["kind"] == "policy_summary")
    d["offload_step2"] = {}
    previous = None
    for mode in ["gpu", "transfer"]:
        rows = a.read(f"offload-final/3b-{mode}.jsonl")
        req = [r for r in rows if r["kind"] == "request" and r.get("run_id")]
        sig = [(r["run_id"], r["agent_id"], r["prompt_tokens"], r["generated_tokens"]) for r in req]
        if previous is not None:
            assert previous == sig
        previous = sig
        d["offload_step2"][mode] = {"generation_ms": sum(r["generation_ms"] for r in req),
            "peak_allocated_gib": max(r["peak_allocated_bytes"] for r in req) / GIB, "requests": len(req)}
    d["provenance"] = {"root": "data/inference", "sha256": a.sources,
        "selection": "Last record per request index for resumed traces. No new executions. See plotting script.",
        "scope": "Steps 1–7: Windows RTX 5070. Step 8 compares Windows PyTorch with WSL2 vLLM and TensorRT-LLM PyTorch executor; not an engine-only causal comparison. Individual optimization contributions are not isolated."}
    return d


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
        "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "grid.color": "#DDE3EA", "grid.alpha": .7,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "svg.fonttype": "none", "pdf.fonttype": 42, "legend.frameon": False})


def canvas(title, note, columns=1, width=11.5, height=5.6):
    fig, axes = plt.subplots(1, columns, figsize=(width, height), squeeze=False)
    fig.suptitle(title, fontsize=16, fontweight="bold", x=.075, ha="left", y=.97)
    fig.text(.075, .025, note, fontsize=8, color="#475569", va="bottom")
    fig.subplots_adjust(left=.09, right=.97, bottom=.22, top=.80, wspace=.30)
    return fig, axes[0]


def save(fig, name, output):
    for suffix in ["png", "svg"]:
        fig.savefig(output / f"{name}.{suffix}", dpi=300)
    plt.close(fig)


def bars(ax, values, labels=LABELS, colors=COLORS, fmt=".2f"):
    rects = ax.bar(range(len(values)), values, color=colors, width=.68)
    ax.set_xticks(range(len(values)), labels)
    ax.bar_label(rects, labels=[format(x, fmt) for x in values], padding=4, fontsize=9)
    ax.set_ylim(0, max(values) * 1.24)
    ax.grid(axis="y")


def wilson(successes, n):
    p, z = successes / n, 1.96
    center = (p + z*z/(2*n)) / (1+z*z/n)
    half = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1+z*z/n)
    return center-half, center+half


def plot(d, output, selected=None):
    def export(fig, name, output):
        if selected is None or int(name[:2]) in selected:
            save(fig, name, output)
        else:
            plt.close(fig)
    q = d["quantization"]
    fig, axes = canvas("Packed weight memory", "Step 7 • Same source checkpoints; BF16 activations/KV; actual tensor payload incl. scales/metadata.\n"
        "Embeddings/norms remain BF16. Weight footprint is not peak VRAM. 7B placement budget: 5 GiB; shared GPU: 8 GiB.", 2)
    for ax, model in zip(axes, MODELS):
        vals = [q[m]["models"][model]["weight_gib"] for m in MODES]
        bars(ax, vals)
        ax.set_title(model.split("/")[-1]); ax.set_ylabel("Weight payload (GiB)")
    axes[1].text(.97, .95, "NF4: all weights GPU-resident\nINT4 / mixed: 4 streamed layers",
                 transform=axes[1].transAxes, ha="right", va="top", fontsize=9)
    export(fig, "01_quantization_memory", output)

    fig, axes = canvas("Quantization and decode latency", "Step 7 • Matched 12-request replay × 2; 8 generated tokens/request; warm CPU weights.\n"
        "Bars: mean TPOT within each model, then mean across runs. Dots: run means. Log scale; lower is better.", 2)
    for ax, model in zip(axes, MODELS):
        vals = [mean(q[m]["models"][model]["tpot_ms"]) for m in MODES]
        bars(ax, vals, fmt=".1f"); ax.set_yscale("log"); ax.set_ylim(min(vals)*.65, max(vals)*2)
        for i, m in enumerate(MODES):
            ax.scatter([i-.04, i+.04], q[m]["models"][model]["tpot_ms"], color="black", s=16, zorder=3)
        ax.set_title(model.split("/")[-1]); ax.set_ylabel("Time per output token (ms, log scale)")
    export(fig, "02_quantization_decode", output)

    fig, (ax,) = canvas("Quantization and multi-agent workflow latency", "Step 7 • Same first 12 seeded workflow fixtures; 3B triage/writing, 7B specialists; temperature 0.2.\n"
        "BF16 excluded: infrastructure failures invalidate its baseline. Labels show functional successes, not completion status.")
    modes = MODES[1:]
    assert all(q[m]["workflow"]["completed"] == 12 for m in modes)
    values = [q[m]["workflow"]["median_latency_ms"] / 1000 for m in modes]
    bars(ax, values, LABELS[1:], COLORS[1:])
    ax.set_ylabel("Median workflow latency (s)")
    for i,m in enumerate(modes):
        ax.text(i, values[i]*.5, f'{q[m]["workflow"]["successes"]}/12 correct', ha="center", fontsize=10,
                bbox={"facecolor":"white", "alpha":.9, "edgecolor":"none", "pad":3})
    export(fig, "03_quantization_workflow", output)

    stages = list(d["cuda"])
    names = ["Sync", "Pinned", "Async", "Double", "Packed", "Adaptive", "Deeper"]
    fig, axes = canvas("CUDA transfer optimization: ablation", "Step 4 • Validated BF16 replay, LRU, same 8 GiB GPU / 32 GiB host budgets; one warm run per stage.\n"
        "Exposed wait: CUDA Events. Bandwidth is per-layer effective H2D bandwidth; compute-span overlap is not kernel overlap.", 2, width=12)
    for ax, key, ylabel in [(axes[0], "exposed_copy_wait_ms", "Exposed layer-transfer wait (s)"),
                            (axes[1], "effective_h2d_gb_s", "Effective H2D bandwidth (GB/s)")]:
        vals = [d["cuda"][s][key] / (1000 if key.endswith("ms") else 1) for s in stages]
        bars(ax, vals, names, [COLORS[i%5] for i in range(7)])
        ax.tick_params(axis="x", rotation=30); ax.set_ylabel(ylabel)
    export(fig, "04_cuda_transfers", output)

    fig, axes = canvas("Persistent KV reuse across context lengths", "Step 6 capacity experiment • Qwen2.5-3B BF16, second request in each run; 8 GiB shared GPU.\n"
        "Separate capacity setup: cuDNN SDPA, cudaMallocAsync, 2 GiB host KV sublimit; one paired sample/context.\n"
        "Prompt length = context capacity − 8 tokens; all but the final prompt token reused (percentages rounded).", 2)
    contexts = list(map(int, d["kv"]))
    for mode, label, color, marker in [("baseline", "DynamicCache", COLORS[0], "o"), ("joint", "Joint prefix cache", COLORS[4], "s")]:
        axes[0].plot(contexts, [d["kv"][str(c)][mode]["ttft_ms"] for c in contexts], label=label,
                     color=color, marker=marker, linewidth=2)
    axes[0].set_xscale("log", base=2); axes[0].set_yscale("log"); axes[0].set_xticks(contexts, ["2K", "8K", "16K", "32K"])
    axes[0].set_xlabel("Context capacity (tokens)"); axes[0].set_ylabel("Warm-request TTFT (ms, log scale)"); axes[0].legend(); axes[0].grid()
    vals = [100*d["kv"][str(c)]["joint"]["reused_tokens"]/d["kv"][str(c)]["joint"]["prompt_tokens"] for c in contexts]
    bars(axes[1], vals, ["2K", "8K", "16K", "32K"], [COLORS[4]]*4, ".2f")
    axes[1].set_ylim(0, 112); axes[1].set_ylabel("Prompt tokens reused (%)"); axes[1].set_xlabel("Context capacity (tokens)")
    export(fig, "05_kv_reuse", output)

    cases = ["chain", "branch", "repeat", "wrong"]
    fig, axes = canvas("Model residency and graph-aware scheduling", "Step 5 • Matched BF16 traces: 12 / 12 / 11 / 6 requests, respectively × 2 runs; 8 GiB GPU / 32 GiB host; lower is better.\n"
        "Wrong-route trace tests speculation. Oracle is an offline switch-byte reference; its runtime is not a latency bound.", 2, width=13)
    fig.subplots_adjust(left=.16, right=.96, wspace=.65)
    matrices = [np.array([[mean(x["elapsed_seconds"] for x in d["graph"][p][c]) for c in cases] for p in POLICIES]),
                np.array([[mean(x["demand_switch_h2d_bytes"]+x["speculative_h2d_bytes"] for x in d["graph"][p][c])/GIB
                           for c in cases] for p in POLICIES])]
    for ax, matrix, title in zip(axes, matrices, ["Replay latency (s)", "Model-switch H2D incl. speculation (GiB)"]):
        image = ax.imshow(matrix, cmap="cividis", aspect="auto")
        ax.set_xticks(range(4), ["Chain", "Branch", "Repeated", "Wrong route"])
        ax.set_yticks(range(7), [p.upper() if p in ["lru","lfu"] else p.title() for p in POLICIES])
        ax.set_title(title)
        for (i,j), v in np.ndenumerate(matrix):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", color="white" if v < (matrix.min()+matrix.max())/2 else "black", fontsize=9)
        fig.colorbar(image, ax=ax, fraction=.04, pad=.03)
    export(fig, "06_residency_graph", output)

    fig, axes = canvas("Quality–performance trade-off: held-out pilot", "Step 7 • 32 held-out direct tasks/model across routing, reasoning, coding and final-answer formatting.\n"
        "Descriptive Wilson 95% intervals; strict validators, small sample. Not application workflow quality or evidence of non-inferiority.", 2)
    for ax, model in zip(axes, MODELS):
        for i,m in enumerate(MODES):
            row = q[m]["models"][model]; rate = row["quality_successes"] / row["quality_n"]
            lo, hi = wilson(row["quality_successes"], row["quality_n"])
            ax.errorbar(row["quality_latency_ms"], rate*100, yerr=[[100*(rate-lo)], [100*(hi-rate)]],
                        fmt=["o","s","^","D","P"][i], color=COLORS[i], capsize=3, label=LABELS[i], markersize=7)
        ax.set_title(model.split("/")[-1]); ax.set_xscale("log"); ax.set_ylim(20,85); ax.grid()
        ax.set_xlabel("Mean task latency (ms, log scale)"); ax.set_ylabel("Functional success (%)")
    axes[1].legend(ncol=3, loc="upper right", fontsize=8)
    export(fig, "07_quality_performance", output)

    groups = [("3B", [d["engines"]["pytorch-3b"], d["engines"]["vllm-3b-bf16"]],
               ["PyTorch\nWindows", "vLLM eager\nWSL2"])]
    if "vllm-3b-bf16-cudagraphs" in d["engines"]:
        groups[0][1].append(d["engines"]["vllm-3b-bf16-cudagraphs"])
        groups[0][2].append("vLLM graphs\nWSL2")
    if "trtllm-3b-bf16" in d["engines"]:
        groups[0][1].append(d["engines"]["trtllm-3b-bf16"])
        groups[0][2].append("TRT-LLM PT\nWSL2")
    if "vllm-7b-bf16-offload" in d["engines"]:
        groups.append(("7B · CPU weight offload", [d["engines"]["pytorch-7b"], d["engines"]["vllm-7b-bf16-offload"]],
                       ["PyTorch\nWindows", "vLLM eager\nWSL2"]))
    fig, panels = plt.subplots(len(groups), 4, figsize=(16, 5.6 if len(groups)==1 else 9), squeeze=False)
    fig.suptitle("Qwen2.5 BF16: native backend configurations", x=.075, ha="left", fontsize=16, fontweight="bold", y=.97)
    fig.subplots_adjust(left=.075,right=.97,bottom=.20 if len(groups)==1 else .15,top=.81 if len(groups)==1 else .86,wspace=.5,hspace=.6)
    fig.text(.075,.025,"Step 8 • RTX 5070; context 2048; two warm serial 32-token requests/configuration; engines run separately.\n"
        "TRT-LLM PT = TensorRT-LLM PyTorch executor, not a compiled TensorRT engine. OS/runtime, placement and kernel settings differ.\n"
        "Client-stream timing, not CUDA-event timing. Peak device usage includes display; summed RSS can double-count shared pages.", fontsize=8,color="#475569")
    for (title, engines, labels), axes in zip(groups,panels):
        x=np.arange(len(engines)); width=.33; colors=[COLORS[1],COLORS[4],COLORS[2],COLORS[3]][:len(engines)]
        for offset,key,label,color in [(-width/2,"ttft_ms","TTFT",COLORS[1]),(width/2,"tpot_ms","TPOT",COLORS[4])]:
            b=axes[0].bar(x+offset,[r[key] for r in engines],width,label=label,color=color)
            axes[0].bar_label(b,fmt="%.1f",padding=3,fontsize=8)
        axes[0].set_xticks(x,labels);axes[0].set_ylim(0,max(r[k] for r in engines for k in ["ttft_ms","tpot_ms"])*1.4)
        axes[0].set_ylabel("Latency (ms)");axes[0].legend(fontsize=8);axes[0].grid(axis="y");axes[0].set_title(title)
        bars(axes[1],[r["end_to_end_seconds"] for r in engines],labels,colors);axes[1].set_ylabel("End-to-end request latency (s)")
        bars(axes[2],[r["tokens_per_second"] for r in engines],labels,colors);axes[2].set_ylabel("Serial generation throughput (tokens/s)")
        for offset,key,label,color in [(-width/2,"peak_device_used_bytes","Device VRAM",COLORS[1]),(width/2,"peak_process_tree_rss_bytes","Process-tree RAM",COLORS[4])]:
            b=axes[3].bar(x+offset,[r[key]/GIB for r in engines],width,label=label,color=color)
            axes[3].bar_label(b,fmt="%.2f",padding=3,fontsize=8)
        axes[3].set_xticks(x,labels);axes[3].set_ylim(0,max(r[k]/GIB for r in engines for k in ["peak_device_used_bytes","peak_process_tree_rss_bytes"])*1.4)
        axes[3].set_ylabel("Warm workload peak (GiB)");axes[3].legend(fontsize=8);axes[3].grid(axis="y")
    export(fig, "08_pytorch_vllm", output)

    step2=d["offload_step2"]; residency=d["residency_step3"]
    normalized = [
        ("Step 1→2 · 3B weight offload vs GPU-only\n11 matched agent calls; generation time", step2["gpu"]["generation_ms"]/step2["transfer"]["generation_ms"]),
        ("Step 3 · LRU vs on-demand\n12-request replay elapsed", residency["on-demand"]["elapsed_seconds"]/residency["lru"]["elapsed_seconds"]),
        ("Step 4 · packed vs synchronous (LRU)\n12-request replay elapsed", d["cuda"]["sync"]["elapsed_seconds"]/d["cuda"]["packed"]["elapsed_seconds"]),
        ("Step 5 · graph prefetch vs cost (chain)\nMean of two replay elapsed times", mean(x["elapsed_seconds"] for x in d["graph"]["cost"]["chain"])/mean(x["elapsed_seconds"] for x in d["graph"]["graph-prefetch"]["chain"])),
        ("Step 6 · joint KV vs DynamicCache (8K)\nSecond-request TTFT; capacity configuration", d["kv"]["8192"]["baseline"]["ttft_ms"]/d["kv"]["8192"]["joint"]["ttft_ms"]),
        ("Step 7 · NF4 vs BF16\nTwo replay means; precision/quality change", mean(q["bf16"]["replay_seconds"])/mean(q["nf4"]["replay_seconds"]))]
    fig, (ax,) = canvas("Normalized speedups within individual experiments", "Each row has its own baseline and timing scope. Ratios are not cumulative and must not be multiplied.\n"
        "Offload trades speed for memory; quantization changes quality. Cross-OS Step 8 is deliberately excluded.", height=7.4)
    fig.subplots_adjust(left=.43, bottom=.17, top=.85)
    values=[v for _,v in normalized]
    b=ax.barh(range(len(values)),values,color=[COLORS[0] if v<1 else COLORS[1] for v in values],height=.6)
    ax.set_yticks(range(len(values)),[s for s,_ in normalized],fontsize=9); ax.invert_yaxis()
    ax.bar_label(b,labels=[f"{v:.2f}×" for v in values],padding=5); ax.axvline(1,color="#D55E00",linestyle="--",linewidth=1.3)
    ax.set_xlim(0,max(values)*1.18); ax.set_xlabel("Baseline latency / variant latency (×; higher is faster)"); ax.grid(axis="x")
    export(fig, "09_normalized_speedups", output)

    fig, panels=plt.subplots(len(groups),2,figsize=(12,5.6 if len(groups)==1 else 9),squeeze=False)
    fig.suptitle("Concurrent inference throughput",x=.09,ha="left",fontsize=16,fontweight="bold",y=.97)
    fig.subplots_adjust(left=.09,right=.97,bottom=.20 if len(groups)==1 else .15,top=.80 if len(groups)==1 else .86,wspace=.3,hspace=.6)
    fig.text(.09,.025,"Step 8 • BF16; 32 output tokens/request; serial n=2 and concurrency=3 (one batch); engines run separately.\n"
        "TRT-LLM PT = TensorRT-LLM PyTorch executor; native backends use their own batching. OS/runtime and optimization settings differ.\n"
        "Small descriptive sample; saved artifacts only. Individual optimization contributions have not been isolated.",fontsize=8,color="#475569")
    for (title,engines,labels),axes in zip(groups,panels):
        x=np.arange(len(engines));width=.33
        for offset,key,label,color in [(-width/2,"tokens_per_second","Serial",COLORS[1]),(width/2,"concurrent_tokens_per_second","Concurrency 3",COLORS[4])]:
            b=axes[0].bar(x+offset,[r[key] for r in engines],width,label=label,color=color)
            axes[0].bar_label(b,fmt="%.2f",padding=3,fontsize=9)
        axes[0].set_xticks(x,labels);axes[0].set_ylim(0,max(r[k] for r in engines for k in ["tokens_per_second","concurrent_tokens_per_second"])*1.4)
        axes[0].set_title(title);axes[0].set_ylabel("Aggregate throughput (tokens/s)");axes[0].legend();axes[0].grid(axis="y")
        for i,r in enumerate(engines):
            axes[1].scatter([i-.07,i,i+.07],[v["ttft_ms"] for v in r["concurrent_requests"]],color=[COLORS[1],COLORS[4],COLORS[2],COLORS[3]][i],s=45)
        axes[1].set_xticks(x,labels);axes[1].set_ylabel("Concurrent request TTFT (ms; each dot = request)");axes[1].set_yscale("log");axes[1].grid(axis="y")
    export(fig, "10_concurrent_throughput", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, default=Path("data/inference"))
    parser.add_argument("--output", type=Path, default=Path("docs/figures"))
    parser.add_argument("--snapshot", type=Path, help="Render committed derived values without raw artifacts")
    parser.add_argument("--figures", type=int, nargs="+", choices=range(1,11), help="Only replace selected figure numbers")
    args = parser.parse_args()
    data = json.loads(args.snapshot.read_text(encoding="utf-8")) if args.snapshot else extract(args.artifact_root)
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.snapshot:
        (args.output / "measurements.json").write_text(json.dumps(data, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    style()
    plot(data, args.output, set(args.figures) if args.figures else None)
    print(f"Rendered {len(set(args.figures)) if args.figures else 10} figures as 300-DPI PNG + SVG in {args.output}")


if __name__ == "__main__":
    main()
