"""Launch one native Linux engine from its isolated environment.

Example: /opt/local-agent-vllm/bin/python -m inference.native vllm --size 3b
Pass engine-specific quantization/cache flags after `--`. These are native
representations, not the custom PyTorch packed artifacts.
"""
import argparse
import os
from pathlib import Path
import platform
import shutil
import sys


def command(args, extra):
    checkpoint = args.checkpoint or Path("data/checkpoints") / (
        "qwen2.5-3b-aa8e725" if args.size == "3b" else "qwen2.5-7b-a09a354")
    if not (checkpoint / "config.json").is_file():
        raise ValueError("Checkpoint directory must contain config.json.")
    model = f"Qwen2.5-{args.size.upper()}-Instruct"
    if args.backend == "vllm":
        return [str(Path(sys.executable).with_name("vllm")), "serve", str(checkpoint),
            "--served-model-name", model, "--host", "127.0.0.1", "--port", str(args.port or 1238),
            "--dtype", "bfloat16", "--max-model-len", "2048", "--max-num-seqs", "3",
            "--gpu-memory-utilization", str(args.gpu_memory_utilization), "--enforce-eager",
            *(["--cpu-offload-gb", "10"] if args.size == "7b" else []), *extra]
    return [str(Path(sys.executable).with_name("trtllm-serve")), str(checkpoint),
        "--backend", "pytorch", "--host", "127.0.0.1", "--port", str(args.port or 1239),
        "--max_seq_len", "2048", "--max_batch_size", "3", "--max_num_tokens", "2048",
        "--kv_cache_free_gpu_memory_fraction", "0.3", "--tp_size", "1",
        "--extra_llm_api_options", "inference/trtllm-guided.yaml", *extra]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("vllm", "trtllm"))
    parser.add_argument("--size", choices=("3b", "7b"), default="3b")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--port", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float, default=.67)
    args, extra = parser.parse_known_args()
    if platform.system() != "Linux":
        parser.error("Native engines require the isolated Linux/WSL environment.")
    if not 0 < args.gpu_memory_utilization < 1:
        parser.error("GPU memory utilization must be between zero and one.")
    argv = command(args, extra[1:] if extra[:1] == ["--"] else extra)
    if not shutil.which(argv[0]):
        parser.error(f"Missing engine executable: {argv[0]}")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.execv(argv[0], argv)


if __name__ == "__main__":
    main()
