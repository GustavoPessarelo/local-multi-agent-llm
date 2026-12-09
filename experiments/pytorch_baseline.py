"""Matched fixed-prompt replay and logit comparison on the pinned GPU baseline."""
import argparse
import logging
from statistics import median
from threading import Event
from time import perf_counter

import torch
from transformers import GenerationConfig

from inference.backend import GenerationOptions
from inference.server import baseline_args, baseline_backend
from inference.telemetry import MemorySampler, elapsed_ms, record_metrics


PROMPTS = {
    "math": "What is 17 multiplied by 19? Answer with the integer.",
    "code": "Explain why Python's list.sort() returns None. Include a short example of using sorted().",
    "data": (
        "Each row is a separate transaction. Compute total revenue for SKU A by summing units times price.\n"
        + "\n".join(f"SKU {sku}, units {i + 1}, price {i % 7 + 3}" for i, sku in enumerate("ABAC" * 32))
    ),
}


def reference(backend, prompt, count, **kwargs):
    inputs = torch.tensor([prompt], device=backend.device)
    config = GenerationConfig(
        max_new_tokens=count, do_sample=False, use_cache=True, eos_token_id=[],
        pad_token_id=backend.model.generation_config.pad_token_id,
    )
    return backend.model.generate(
        inputs, attention_mask=torch.ones_like(inputs), generation_config=config, use_model_defaults=False, **kwargs,
    )


@torch.inference_mode()
def numerical(backend, prompt, count):
    expected = reference(backend, prompt, count, output_logits=True, return_dict_in_generate=True)
    expected_tokens = expected.sequences[0, len(prompt):].tolist()
    if len(expected_tokens) != count:
        raise RuntimeError(f"Expected {count} reference tokens, received {len(expected_tokens)}.")
    tokens = []
    max_abs = squared_error = values = 0
    matched_prefix = True
    for token, logits, _, _ in backend.tokens(prompt, GenerationOptions(count), Event()):
        index = len(tokens)
        if matched_prefix:
            delta = logits.float() - expected.logits[index].float()
            max_abs = max(max_abs, delta.abs().max().item())
            squared_error += delta.square().sum().item()
            values += delta.numel()
        matched_prefix = matched_prefix and token == expected_tokens[index]
        tokens.append(token)
    return {
        "prompt_tokens": len(prompt), "generated_tokens": len(tokens),
        "greedy_agreement": sum(actual == expected for actual, expected in zip(tokens, expected_tokens)) / count,
        "matched_prefix_logit_values": values, "logits_max_abs_error": max_abs,
        "logits_rmse": (squared_error / values) ** 0.5,
    }


class TokenClock:
    def __init__(self):
        self.timestamps = []
        self.prompt_seen = False

    def put(self, value):
        if self.prompt_seen:
            self.timestamps.append(perf_counter())
        self.prompt_seen = True

    def end(self):
        pass


@torch.inference_mode()
def timed_reference(backend, prompt, count):
    memory = MemorySampler(backend._device_used)
    torch.cuda.reset_peak_memory_stats(backend.device)
    clock = TokenClock()
    started = perf_counter()
    with memory:
        output = reference(backend, prompt, count, streamer=clock)
        torch.cuda.synchronize(backend.device)
        duration = elapsed_ms(started, clock.timestamps[-1])
    generated = output.shape[-1] - len(prompt)
    return {
        "prompt_tokens": len(prompt), "generated_tokens": generated,
        "ttft_ms": elapsed_ms(started, clock.timestamps[0]),
        "tpot_ms": elapsed_ms(clock.timestamps[0], clock.timestamps[-1]) / (generated - 1) if generated > 1 else None,
        "generation_ms": duration, "output_tokens_per_second": 1000 * generated / duration,
        **memory.peaks_dict(), **backend._allocator_stats(),
    }


@torch.inference_mode()
def timed_loop(backend, prompt, count):
    # Keep fixed replay lengths even if the model generates EOS.
    memory = MemorySampler(backend._device_used)
    torch.cuda.reset_peak_memory_stats(backend.device)
    timestamps = []
    started = perf_counter()
    with memory:
        for _, _, step_started, ended in backend.tokens(prompt, GenerationOptions(count), Event()):
            timestamps.append(ended)
            if len(timestamps) == 1:
                prefill_ms = elapsed_ms(step_started, ended)
    duration = elapsed_ms(started, timestamps[-1])
    return {
        "prompt_tokens": len(prompt), "generated_tokens": len(timestamps),
        "prefill_ms": prefill_ms, "decode_ms": elapsed_ms(timestamps[0], timestamps[-1]),
        "ttft_ms": elapsed_ms(started, timestamps[0]),
        "tpot_ms": elapsed_ms(timestamps[0], timestamps[-1]) / (count - 1) if count > 1 else None,
        "generation_ms": duration, "output_tokens_per_second": 1000 * count / duration,
        **memory.peaks_dict(), **backend._allocator_stats(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    baseline_args(parser)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.tokens, args.repeats) < 1:
        parser.error("--tokens and --repeats must be positive")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    backend = baseline_backend(args)
    backend.load()
    try:
        prompts = {name: backend.encode([{"role": "user", "content": text}]) for name, text in PROMPTS.items()}
        if any(len(prompt) + args.tokens > backend.context_limit for prompt in prompts.values()):
            parser.error("Replay prompts and generated tokens must fit the context limit")
        cold = timed_loop(backend, next(iter(prompts.values())), args.tokens)
        record_metrics("replay", {"prompt": "math", "engine": "loop", "condition": "first_after_load", **cold}, args.metrics)
        for name, prompt in prompts.items():
            timed_loop(backend, prompt, args.tokens)
            timed_reference(backend, prompt, args.tokens)
            stats = {"loop": [], "generate": []}
            for repeat in range(args.repeats):
                engines = [("loop", timed_loop), ("generate", timed_reference)]
                for engine, run in engines if repeat % 2 == 0 else reversed(engines):
                    row = run(backend, prompt, args.tokens)
                    stats[engine].append(row["output_tokens_per_second"])
                    record_metrics("replay", {"prompt": name, "engine": engine, "condition": "warm",
                                              "repeat": repeat + 1, **row}, args.metrics)
            print(f"{name}: median loop {median(stats['loop']):.2f} tok/s, generate {median(stats['generate']):.2f} tok/s")
            parity = numerical(backend, prompt, args.tokens)
            record_metrics("numerical", {"prompt": name, **parity}, args.metrics)
            if parity["greedy_agreement"] != 1.0 or parity["logits_max_abs_error"] > 0.25 or parity["logits_rmse"] > 0.025:
                raise SystemExit(f"{name}: BF16 numerical comparison exceeded tolerance")
    finally:
        backend.unload()


if __name__ == "__main__":
    main()
