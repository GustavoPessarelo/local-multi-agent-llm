"""Small warm HTTP comparison: two serial requests and three concurrent requests.

Run next to the measured server (same OS) to sample its process tree RSS.
TTFT and average TPOT are client-observed streaming times, not CUDA events.
"""
import argparse
import asyncio
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import httpx
import psutil
import pynvml


async def run(args):
    pynvml.nvmlInit()
    device = pynvml.nvmlDeviceGetHandleByIndex(0)
    process = psutil.Process(args.pid)
    peak_ram = peak_vram = 0
    sampling = True

    async def sample():
        nonlocal peak_ram, peak_vram
        while sampling:
            processes = [process, *process.children(recursive=True)]
            rss = 0
            for item in processes:
                try:
                    rss += item.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            peak_ram = max(peak_ram, rss)
            peak_vram = max(peak_vram, pynvml.nvmlDeviceGetMemoryInfo(device).used)
            await asyncio.sleep(.02)

    async with httpx.AsyncClient(timeout=600, trust_env=False) as client:
        async def request(index, length=32):
            started = perf_counter()
            first = last = None
            count = None
            body = {"model": args.model, "messages": [{"role": "user", "content":
                "Count from 1 to 200, separated by commas. Output only the numbers."}],
                "temperature": 0, "top_p": 1, "seed": 42, "max_tokens": length,
                "stream": True, "stream_options": {"include_usage": True}}
            async with client.stream("POST", args.url.rstrip("/") + "/chat/completions", json=body) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    payload = json.loads(line[6:])
                    if "error" in payload:
                        raise RuntimeError(payload["error"])
                    if payload.get("usage"):
                        count = payload["usage"]["completion_tokens"]
                    for choice in payload.get("choices", []):
                        if choice.get("delta", {}).get("content"):
                            last = perf_counter()
                            if first is None:
                                first = last
            elapsed = perf_counter() - started
            if not count or first is None:
                raise RuntimeError("Engine must return actual token usage and streamed text.")
            return {"index": index, "tokens": count, "ttft_ms": (first-started)*1000,
                "tpot_ms": (last-first)*1000/(count-1) if count > 1 else None,
                "tokens_per_second": count/elapsed, "elapsed_seconds": elapsed}

        await request(-1, 2)  # Exclude checkpoint load and kernel initialization.
        task = asyncio.create_task(sample())
        try:
            serial = [await request(i) for i in range(2)]
            start = perf_counter()
            concurrent = await asyncio.gather(*(request(i) for i in range(3)))
            concurrent_seconds = perf_counter() - start
        finally:
            sampling = False
            await task
            pynvml.nvmlShutdown()
    result = {"backend": args.backend, "model": args.model, "configuration": args.configuration,
        "requests": serial, "concurrent_requests": concurrent,
        "ttft_ms": mean(r["ttft_ms"] for r in serial),
        "tpot_ms": mean(r["tpot_ms"] for r in serial if r["tpot_ms"] is not None),
        "tokens_per_second": mean(r["tokens_per_second"] for r in serial),
        "end_to_end_seconds": mean(r["elapsed_seconds"] for r in serial),
        "concurrent_tokens_per_second": sum(r["tokens"] for r in concurrent)/concurrent_seconds,
        "peak_process_tree_rss_bytes": peak_ram, "peak_device_used_bytes": peak_vram,
        "memory_sampling_ms": 20, "memory_scope": "warm workload; RSS sum includes shared pages; VRAM includes display",
        "timing_scope": "HTTP text streaming; TPOT uses actual token usage, text can be buffered"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:1235/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--configuration", required=True)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    asyncio.run(run(parser.parse_args()))
