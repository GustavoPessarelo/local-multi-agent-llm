"""Compare fixed-length BF16 replay and isolated Django workflows under matched placements."""
import argparse
import sys
import subprocess
import threading
from dataclasses import asdict
from pathlib import Path
from threading import Event
from time import perf_counter, sleep

import torch
import uvicorn
from safetensors.torch import load_file, save_file
from torch.utils._python_dispatch import TorchDispatchMode

from experiments.pytorch_baseline import PROMPTS, timed_loop
from inference.backend import GenerationOptions
from inference.offload import CopyStats
from inference.server import baseline_args, baseline_backend, create_app
from inference.telemetry import record_metrics


@torch.inference_mode()
def trace(backend, prompt, tokens):
    return [(token, logits.float().cpu()) for token, logits, _, _ in
            backend.tokens(prompt, GenerationOptions(tokens), Event())]


def compare(actual, reference):
    peak = squared = values = agreement = 0
    equal_prefix = True
    for (token, logits), (expected, ref_logits) in zip(actual, reference, strict=True):
        if equal_prefix:
            delta = logits - ref_logits
            peak = max(peak, delta.abs().max().item())
            squared += delta.square().sum().item()
            values += delta.numel()
        agreement += token == expected
        equal_prefix &= token == expected
    return {"greedy_matches": agreement, "tokens": len(actual), "matched_prefix_logits": values,
            "max_abs": peak, "rmse": (squared / values) ** 0.5}


class ReferenceCopies(TorchDispatchMode):
    """Observe Accelerate's CPU-to-CUDA Tensor.to calls in a separate replay."""
    def __init__(self):
        super().__init__()
        self.bytes = 0
        self.ms = 0.0
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        target = kwargs.get("device")
        if (func not in (torch.ops.aten._to_copy.default, torch.ops.aten.to.dtype_layout)
                or target is None or target.type != "cuda"
                or args[0].device.type != "cpu"):
            return func(*args, **kwargs)
        torch.cuda.synchronize(target)
        started = perf_counter()
        output = func(*args, **kwargs)
        torch.cuda.synchronize(target)
        self.ms += (perf_counter() - started) * 1000
        self.bytes += args[0].nbytes
        self.count += 1
        return output


def workflows(backend, args, name):
    server = uvicorn.Server(uvicorn.Config(create_app(backend), host="127.0.0.1", port=args.port, access_log=False))
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        while not server.started:
            if not thread.is_alive():
                raise RuntimeError("Benchmark service failed to start")
            sleep(0.05)
        subprocess.run([args.django_python, "-m", "experiments.workflows", "--model", backend.model_id,
                        "--base-url", f"http://127.0.0.1:{args.port}/v1", "--limit", str(args.workflow_tasks),
                        "--metrics", str(args.output / f"{name}-workflows.jsonl")], check=True)
    finally:
        server.should_exit = True
        thread.join()


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.cpu_threads)
    configs = {
        "3b-gpu": (None, []), "3b-transfer": (0.25, []), "3b-cpu": (0.25, list(range(27, 36))),
        "7b-accelerate": (0.6, []), "7b-transfer": (0.6, []),
    }
    if args.variant is None:
        for variant in configs:
            if args.size == "both" or variant.startswith(args.size):
                subprocess.run([sys.executable, "-m", "experiments.offload", *sys.argv[1:],
                                "--variant", variant], check=True)
        return
    size, strategy = args.variant.split("-")
    ratio, cpu = configs[args.variant]
    name = f"{size}-{strategy}"
    parser = argparse.ArgumentParser()
    baseline_args(parser)
    cfg = parser.parse_args([])
    cfg.model_size = size
    cfg.checkpoint_dir = str(args.small if size == "3b" else args.large)
    cfg.offload_ratio, cfg.cpu_layers = ratio, cpu
    cfg.accelerate_reference = strategy == "accelerate"
    cfg.gpu_budget_mib = 8192
    cfg.host_budget_mib = None if strategy == "gpu" else 16384
    cfg.metrics = args.output / f"{name}.jsonl"
    backend = baseline_backend(cfg)
    backend.load()
    try:
        for label, text in PROMPTS.items():
            prompt = backend.encode([{"role": "user", "content": text}])
            observed = trace(backend, prompt, args.tokens)
            reference_file = args.output / f"{size}-{label}-reference.safetensors"
            if strategy in {"gpu", "accelerate"}:
                save_file({"tokens": torch.tensor([t for t, _ in observed]),
                           "logits": torch.stack([v for _, v in observed])}, reference_file)
            reference = load_file(reference_file)
            parity = compare(observed, list(zip(reference["tokens"].tolist(), reference["logits"])))
            print(name, label, parity, flush=True)
            record_metrics("parity", {"prompt": label, **parity}, cfg.metrics)
            if strategy == "transfer" and (parity["greedy_matches"] != args.tokens or parity["max_abs"] != 0):
                raise RuntimeError(f"GPU-executed transfer changed logits for {label}: {parity}")
            if cfg.accelerate_reference:
                with ReferenceCopies() as copies:
                    timed_loop(backend, prompt, args.tokens)
                if not copies.count:
                    raise RuntimeError("No Accelerate host-to-device copies were observed.")
                record_metrics("reference_copies", {"prompt": label, "tokens": args.tokens,
                               "h2d_bytes": copies.bytes, "h2d_ms": copies.ms,
                               "copy_count": copies.count}, cfg.metrics)
            for repeat in range(args.repeats):
                if backend.offload_state:
                    backend.offload_state.copies = CopyStats()
                row = timed_loop(backend, prompt, args.tokens)
                if backend.offload_state and not cfg.accelerate_reference:
                    row.update(asdict(backend.offload_state.copies))
                record_metrics("replay", {"prompt": label, "repeat": repeat + 1, **row}, cfg.metrics)
        if args.workflow_tasks:
            workflows(backend, args, name)
    finally:
        backend.unload()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small", type=Path, required=True)
    parser.add_argument("--large", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--django-python", required=True)
    parser.add_argument("--variant", choices=["3b-gpu", "3b-transfer", "3b-cpu", "7b-accelerate", "7b-transfer"])
    parser.add_argument("--size", choices=["both", "3b", "7b"], default="both")
    parser.add_argument("--port", type=int, default=1236)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--workflow-tasks", type=int, default=6)
    args = parser.parse_args()
    if min(args.tokens, args.repeats, args.cpu_threads) <= 0 or args.workflow_tasks < 0:
        parser.error("Expected positive replay sizes and nonnegative workflow task count.")
    run(args)
