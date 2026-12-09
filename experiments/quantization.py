"""Packed-kernel probes, split calibration/evaluation and matched precision replays."""
import argparse
import ast
from dataclasses import asdict, replace
import gc
import json
from pathlib import Path
import platform
import subprocess
import sys
from threading import Event
from time import perf_counter

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import DynamicCache

from experiments.residency import ACCESS, start
from experiments.kv_caching import padded
from inference.backend import GenerationOptions, RequestTrace
from inference.kv_cache import KVOptions
from inference.kv_cache import KVCacheManager
from inference.quantization import PackedLinear, QuantizationConfig, quantize_weight, select_mixed_precision
from inference.registry import ModelRegistry, ModelSpec
from inference.telemetry import record_metrics
from inference.transfers import TransferOptions


def tasks(split):
    # Disjoint values and word lists; selection never reads evaluation results.
    offset = 3 if split == "calibration" else 37
    count = 3 if split == "calibration" else 12
    for i in range(count):
        n = offset + i
        yield {"role": "reasoning", "prompt": f"A box holds {n} red and {n+5} blue balls. How many balls in 3 boxes? Return only the integer.", "answer": str((2*n+5)*3)}
        yield {"role": "routing", "prompt": f"Route the request to math, code, data, or writing. Reply with exactly DELEGATE and the category. Request: What does Python print(sum([{n}, 4, 9])) output?", "answer": "DELEGATE code"}
        yield {"role": "coding", "prompt": f"Write only Python code, no fences. Define solve(x) returning x + {n}. No explanation.", "argument": n+7, "answer": 2*n+7}
        yield {"role": "final", "prompt": f"Return only uppercase: {'amber' if split == 'calibration' else 'violet'}{n}", "answer": f"{'AMBER' if split == 'calibration' else 'VIOLET'}{n}"}


def valid(task, text):
    if task["role"] != "coding":
        return text.strip() == str(task["answer"])
    code = text.strip()
    if code.startswith("```"):
        code = "\n".join(code.splitlines()[1:-1])
    try:
        tree = ast.parse(code)
        allowed = (ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.BinOp,
                   ast.Add, ast.Sub, ast.Mult, ast.Constant, ast.Name, ast.Load)
        if any(not isinstance(node, allowed) for node in ast.walk(tree)):
            return False
        if len(tree.body) != 1 or tree.body[0].name != "solve" or tree.body[0].decorator_list:
            return False
        namespace = {"__builtins__": {}}
        exec(compile(tree, "<restricted-quality-fixture>", "exec"), namespace)
        return namespace["solve"](task["argument"]) == task["answer"]
    except (SyntaxError, ValueError, TypeError, NameError, KeyError):
        return False


def expanded_tasks(split):
    offset, count = (5, 4) if split == "calibration" else (101, 8)
    for i in range(count):
        n = offset + i
        yield {"role": "reasoning", "prompt": f"Each of 3 identical boxes contains exactly {n} red balls and {n+5} blue balls. Count ALL balls across ALL 3 boxes. Return only the total integer.", "answer": str((2*n+5)*3)}
        route, request = [("code", "Python print(len([2,3,4]))"), ("math", f"Compute {n} times 7"),
                          ("data", f"CSV rows sales={n},4,9"), ("writing", "Write a short invitation")][i % 4]
        yield {"role": "routing", "prompt": "Classify by request type: Python => code; arithmetic => math; CSV => data; prose => writing. Reply with exactly DELEGATE followed by one category, and do not solve. Request: " + request, "answer": "DELEGATE " + route}
        factor = 2 + i % 3
        yield {"role": "coding", "prompt": f"Write only Python code, no fences or explanations. Define solve(x) returning (x * {factor}) - {n}.", "argument": n+7, "answer": (n+7)*factor-n}
        yield {"role": "final", "prompt": f"Return only uppercase: {'copper' if split == 'calibration' else 'indigo'}{n}", "answer": f"{'COPPER' if split == 'calibration' else 'INDIGO'}{n}"}


def base_specs(path):
    return [ModelSpec(**{**row, "cpu_layers": tuple(row.get("cpu_layers", []))})
            for row in json.loads(path.read_text())["models"]]


def specs_for(args, mode):
    specs = base_specs(args.registry)
    if mode == "hybrid":
        mixed, nf4 = specs_for(args, "mixed"), specs_for(args, "nf4")
        return [specs[0], mixed[1], nf4[2]]
    if mode == "bf16":
        return specs
    result = [specs[0]]
    for index, spec in enumerate(specs[1:], 1):
        if mode == "mixed":
            config = json.loads((args.output / f"calibration-{index}.json").read_text())["config"]
            precision = "mixed"
        else:
            config = asdict(QuantizationConfig("bitsandbytes" if mode == "nf4" else "torchao", mode))
            precision = mode
        result.append(replace(spec, precision=precision, quantization=config))
    return result


def registry(args, specs, output, adaptive=None):
    return ModelRegistry(specs, args.gpu_budget_mib * 1024**2, 32768 * 1024**2, "graph-prefetch", output,
        TransferOptions("packed", 12288 * 1024**2, 64 * 1024**2, 1, True),
        kv_options=KVOptions(True, gpu_bytes=args.kv_gpu_budget_mib * 1024**2,
                             residency="auto", policy="cost", pack_restores=True), adaptive=adaptive)


def execute(backend, model, messages, file, case, index, max_tokens=16, role=None, successors=()):
    handle = backend.resolve(model)
    prompt = handle.encode(messages) if isinstance(messages[0], dict) else messages
    started = perf_counter()
    result = handle.generate(prompt, GenerationOptions(max_tokens), RequestTrace(
        f"quant-{case}-{index}", started, f"run-{case}", role or f"agent-{index}", successors,
        "quantization", False, f"session-{index % 8}"), Event())
    row = {"case": case, "index": index, "requested_model": model, "output": result.text,
           "end_to_end_ms": (perf_counter() - started) * 1000, **result.metrics}
    record_metrics("quant_request", row, file)
    return result, row


@torch.inference_mode()
def logits(backend, entry, tokens):
    active = entry.backend
    pipeline = active.offload_state.pipeline
    if pipeline:
        pipeline.reset()
    output = active.model(input_ids=torch.tensor([tokens], device="cuda:0"),
                          past_key_values=DynamicCache(config=active.model.config), use_cache=True, logits_to_keep=0)
    values = output.logits.float().cpu()
    if pipeline:
        pipeline.collect()
    return values


def quality(backend, model, split, file, expanded=False):
    rows = []
    for i, task in enumerate(expanded_tasks(split) if expanded else tasks(split)):
        result, row = execute(backend, model, [{"role": "user", "content": task["prompt"]}],
                              file, split, i, 48 if task["role"] == "coding" else 16, task["role"])
        row = {"index": i, "role": task["role"], "task": task, "output": result.text,
               "success": valid(task, result.text), "end_to_end_ms": row["end_to_end_ms"],
               "ttft_ms": row["ttft_ms"], "tpot_ms": row["tpot_ms"],
               "prefill_ms": row["prefill_ms"], "generated_tokens": row["generated_tokens"]}
        record_metrics("quality", row, file.parent / f"{split}-quality.jsonl")
        rows.append(row)
    return quality_summary(rows)


def quality_summary(rows):
    return {"success_rate": sum(r["success"] for r in rows) / len(rows),
            "prefill_ms": sum(r["prefill_ms"] for r in rows) / len(rows),
            "decode_ms": sum((r["tpot_ms"] or 0) * max(0, r["generated_tokens"]-1) for r in rows) / len(rows),
            "mean_latency_ms": sum(r["end_to_end_ms"] for r in rows) / len(rows),
            "roles": {role: sum(r["success"] for r in rows if r["role"] == role) /
                      sum(r["role"] == role for r in rows) for role in {r["role"] for r in rows}},
            "elapsed_seconds": sum(r["end_to_end_ms"] for r in rows) / 1000,
            "correct_tasks_per_hour": sum(r["success"] for r in rows) * 3600000 /
                                      sum(r["end_to_end_ms"] for r in rows)}


def workflow_calibration(args, backend, specs, output, mapping):
    # Calibrate the application's actual Portuguese routing/FINAL protocol,
    # rather than treating English single-request accuracy as equivalent.
    with backend.lock:
        if backend.kv_cache:
            backend.kv_cache.close()
            backend.kv_cache = KVCacheManager(backend, backend.kv_options)
            for entry in backend.entries.values():
                if entry.backend:
                    entry.backend.kv_manager = backend.kv_cache
    subprocess.run([args.django_python, "-m", "experiments.workflows", "--split", "calibration",
        "--model", specs[1].id, "--agent-models", str(mapping), "--base-url", f"http://127.0.0.1:{args.port}/v1",
        "--metrics", str(output / "calibration-workflows.jsonl")], check=True)


def calibrate(args, index):
    path = args.output / f"calibration-{index}.json"
    if path.is_file():
        print("preserved", path, flush=True)
        return
    spec = base_specs(args.registry)[index]
    backend = registry(args, [spec], args.output / f"calibration-{index}-service.jsonl")
    captured = {}
    try:
        backend.load()
        execute(backend, spec.id, [{"role": "user", "content": "Return only OK."}], None, "warm", 0, 2)
        entry = backend.aliases[spec.id]
        hooks = []
        for name, module in entry.backend.model.named_modules():
            if isinstance(module, torch.nn.Linear):
                canonical = name.replace(".block.", ".")
                def capture(module, inputs, name=canonical):
                    if name not in captured and (inputs[0].shape[-2] > 1 or name == "lm_head"):
                        x = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
                        indices = torch.linspace(0, len(x)-1, min(len(x), 16), device=x.device).long()
                        captured[name] = x[indices].cpu()
                hooks.append(module.register_forward_pre_hook(capture))
        summary = quality(backend, spec.id, "calibration", args.output / f"calibration-{index}-requests.jsonl")
        for hook in hooks:
            hook.remove()
        # CPU masters remain intact, and only one quantizer/module is on the GPU.
        backend._drop_gpu(entry)
        modules = dict(entry.host_model.named_modules())
        measurements = {}
        for name, x in captured.items():
            if name == "lm_head" and entry.config.tie_word_embeddings:
                continue
            linear = modules[name]
            weight = linear.weight.cuda()
            bias = linear.bias.cuda() if linear.bias is not None else None
            x = x.cuda()
            reference = F.linear(x, weight, bias).float()
            row = {"bf16": {"bytes": linear.weight.nbytes, "relative_mse": 0.}}
            del weight
            for bits in ("int8", "int4"):
                packed = PackedLinear(linear, bits, 128, "torchao")
                for key, value in quantize_weight(linear.weight, packed).items():
                    setattr(packed, key, torch.nn.Parameter(value.cuda(), requires_grad=False))
                packed.bias = torch.nn.Parameter(bias, requires_grad=False) if bias is not None else None
                with torch.inference_mode():
                    actual = packed(x).float()
                row[bits] = {"bytes": sum(p.nbytes for n,p in packed.named_parameters() if n != "bias"),
                             "workspace_bytes": max(0, linear.weight.nbytes - 256 * 1024**2) if bits == "int8" else 0,
                             "relative_mse": ((actual-reference).square().mean() / reference.square().mean().clamp_min(1e-12)).item(),
                             "max_abs": (actual-reference).abs().max().item()}
                del packed, actual
            measurements[name] = row
        # Limit upgrades to a measured 12% of the uniform INT4 linear footprint.
        minimum = sum(row["int4"]["bytes"] for row in measurements.values())
        proxy = sum(row["int4"]["relative_mse"] for row in measurements.values())
        budget = args.mixed_linear_budget_mib * 1024**2 if args.mixed_linear_budget_mib else int(minimum * 1.12)
        try:
            selected, selected_metrics = select_mixed_precision(measurements, budget, proxy * args.activation_error_ratio)
        except ValueError:
            if args.mixed_linear_budget_mib or args.activation_error_ratio != .8:
                raise
            selected, selected_metrics = select_mixed_precision(measurements, budget, proxy * .95)
        config = QuantizationConfig(bits="int4", overrides=tuple((name, bits) for name,bits in selected.items() if bits != "int4"))
        path.write_text(json.dumps({"model": spec.id, "split": "calibration", "measurements": measurements,
            "layer_activation_error": {str(i): sum(row["int4"]["relative_mse"] for name,row in measurements.items()
                if name.startswith(f"model.layers.{i}.")) for i in range(entry.config.num_hidden_layers)},
            "bf16_quality": summary, "selection": selected_metrics, "config": asdict(config)}, indent=2))
        print("calibrated", spec.id, selected_metrics, flush=True)
    finally:
        backend.unload()


def numerical(args, backend, spec, mode, output):
    texts = ["The project uses local inference and persistent memory. The result of six times seven is forty two.",
             "A Python function can add two integers. Data are stored as rows and columns in a table.",
             "Routing selects the correct specialist. Reasoning should preserve the requested output format."]
    handle = backend.resolve(spec.id)
    metrics = []
    numerical_file = output / "numerical.jsonl"
    existing = {row["calibration_corpus"]: row for row in map(json.loads, numerical_file.read_text().splitlines())
                if row["model"] == spec.id and row["mode"] == mode} if numerical_file.is_file() else {}
    for index, text in enumerate(texts):
        if index in existing:
            metrics.append(existing[index])
            continue
        tokens = handle.entry.tokenizer.encode(text, add_special_tokens=False)
        values = logits(backend, handle.entry, tokens)
        refpath = args.output / f"reference-{spec.checkpoint.split('/')[-1]}-{index}.safetensors"
        if mode == "bf16":
            save_file({"logits": values}, refpath)
        reference = load_file(refpath)["logits"]
        labels = torch.tensor([tokens[1:]])
        loss = F.cross_entropy(values[:, :-1].reshape(-1, values.shape[-1]), labels.reshape(-1)).item()
        kl = F.kl_div(values.log_softmax(-1), reference.softmax(-1), reduction="sum").item() / len(tokens)
        row = {"model": spec.id, "mode": mode, "calibration_corpus": index,
               "negative_log_likelihood": loss, "perplexity": float(torch.tensor(loss).exp()),
               "mean_kl": kl, "rmse": (values-reference).square().mean().sqrt().item(),
               "max_abs": (values-reference).abs().max().item(),
               "greedy_agreement": (values.argmax(-1) == reference.argmax(-1)).float().mean().item()}
        record_metrics("quant_numerical", row, output / "numerical.jsonl")
        metrics.append(row)
    return metrics


def benchmark(args, mode):
    output = args.output / mode
    output.mkdir(exist_ok=True)
    if (output / "completed.json").is_file():
        print("preserved", mode, flush=True)
        return
    specs = specs_for(args, mode)
    backend = registry(args, specs, output / "service.jsonl")
    summaries = {}
    try:
        backend.load()
        for spec in specs:
            print(mode, "warming", spec.id, flush=True)
            execute(backend, spec.id, [{"role":"user","content":"Return only OK."}], output / "warmup.jsonl", "warm", 0, 4)
            entry = backend.aliases[spec.id]
            record_metrics("footprint", {"model": spec.id, "key": asdict(spec.key), "weight_bytes": entry.weight_bytes,
                "offload": entry.backend.offload_state.describe(), "quantization": entry.quantization_metrics,
                **backend.memory_stats()}, output / "footprint.jsonl")
            if spec is specs[0]:
                continue
            cached = {}
            folder = output / spec.checkpoint.split("/")[-1]
            for split, expected in (("calibration",12),("evaluation",48),("expanded_calibration",16),("expanded_evaluation",32)):
                expanded = split.startswith("expanded_")
                filename = (folder / "expanded" if expanded else folder) / f"{split.replace('expanded_', '')}-quality.jsonl"
                if filename.is_file():
                    rows = {row["index"]: row for row in map(json.loads, filename.read_text().splitlines())}
                    if set(rows) == set(range(expected)):
                        cached[split] = quality_summary(list(rows.values()))
            numerical_file = output / "numerical.jsonl"
            if len(cached) == 4 and numerical_file.is_file():
                values = [row for row in map(json.loads, numerical_file.read_text().splitlines()) if row["model"] == spec.id]
                if len(values) == 3:
                    summaries[spec.id] = {**cached, "numerical": values}
                    print(mode, spec.id, "preserved completed numerical and functional measurements", flush=True)
                    continue
            summaries[spec.id] = {"numerical": numerical(args, backend, spec, mode, output)}
            for split in ("calibration", "evaluation"):
                folder = output / spec.checkpoint.split("/")[-1]
                folder.mkdir(exist_ok=True)
                summaries[spec.id][split] = quality(backend, spec.id, split, folder / f"{split}-requests.jsonl")
            folder = output / spec.checkpoint.split("/")[-1] / "expanded"
            folder.mkdir(exist_ok=True)
            for split in ("calibration", "evaluation"):
                summaries[spec.id][f"expanded_{split}"] = quality(backend, spec.id, split,
                    folder / f"{split}-requests.jsonl", expanded=True)
            print(mode, spec.id, summaries[spec.id]["evaluation"], flush=True)
        for repeat in range(args.repeats):
            for entry in backend.entries.values():
                backend._drop_gpu(entry)
            for index, selected in enumerate(ACCESS):
                hints = ({"agent_id": f"agent-{index+1}", "model": specs[ACCESS[index+1]].id},) if index+1 < len(ACCESS) else ()
                execute(backend, specs[selected].id, [{"role":"user","content":"Count from 1 to 100, separated by commas."}],
                    output / f"replay-{repeat}.jsonl", "matched", index, 8, successors=hints)
            for index, spec in enumerate(specs[1:]):
                handle = backend.resolve(spec.id)
                prompt = padded(handle, 1536)
                for request, ids in enumerate([prompt, prompt, prompt[:1203]+prompt[1210:], prompt]):
                    execute(backend, spec.id, ids, output / f"reuse-{repeat}.jsonl", "reuse", request, 4)
        if args.workflows:
            server, thread = start(backend, args.port, manage_backend=False)
            try:
                assignments = {"triage": specs[1].id, "math": specs[2].id, "code": specs[2].id,
                               "data": specs[2].id, "writing": specs[1].id}
                mapping = output / "agent-models.json"
                mapping.write_text(json.dumps(assignments))
                subprocess.run([args.django_python, "-m", "experiments.workflows", "--model", specs[1].id,
                    "--agent-models", str(mapping), "--base-url", f"http://127.0.0.1:{args.port}/v1",
                    "--limit", str(args.workflow_tasks),
                    "--metrics", str(output / "workflows.jsonl")], check=True)
                workflow_calibration(args, backend, specs, output, mapping)
            finally:
                server.should_exit = True
                thread.join()
        (output / "completed.json").write_text(json.dumps(summaries, indent=2))
    finally:
        backend.unload()


def adaptive(args):
    output = args.output / "adaptive"
    output.mkdir(exist_ok=True)
    if (output / "completed.json").is_file():
        return
    for mode in ("bf16", "int8", "int4", "mixed", "nf4"):
        file = args.output / mode / "calibration-workflows.jsonl"
        rows = list(map(json.loads, file.read_text().splitlines())) if file.is_file() else []
        if not any(row["kind"] == "workflow_summary" and row["attempted"] == 8 for row in rows):
            subprocess.run([sys.executable, "-u", "-m", "experiments.quantization", "--phase", "workflows",
                "--calibration-workflows-only", "--modes", mode, "--registry", str(args.registry),
                "--output", str(args.output), "--port", str(args.port), "--gpu-budget-mib", str(args.gpu_budget_mib),
                "--django-python", args.django_python], check=True)
    original = base_specs(args.registry)
    specs, policies, aliases = [original[0]], {}, []
    for index, base in enumerate(original[1:], 1):
        candidates = []
        modes = ["bf16", "int8", "int4", "mixed"]
        if (args.output / "nf4" / "completed.json").is_file():
            modes.append("nf4")
        for mode in modes:
            completed = json.loads((args.output / mode / "completed.json").read_text())[base.id]
            bf16_numerical = json.loads((args.output / "bf16" / "completed.json").read_text())[base.id]["numerical"]
            summary = completed.get("expanded_calibration", completed["calibration"])
            spec = specs_for(args, mode)[index]
            spec = replace(spec, id=f"{base.id}/{mode}")
            specs.append(spec)
            candidates.append({"model": spec.id, "quality": summary["success_rate"],
                "mean_kl": max(row["mean_kl"] for row in completed["numerical"]),
                "perplexity_ratio": max(row["perplexity"] / ref["perplexity"]
                                        for row,ref in zip(completed["numerical"], bf16_numerical)),
                "roles": {**summary["roles"], "triage": summary["roles"]["routing"],
                          "math": summary["roles"]["reasoning"], "code": summary["roles"]["coding"],
                          "data": summary["roles"]["reasoning"], "writing": summary["roles"]["final"]},
                "calibrated": True, "latency_ms": summary["mean_latency_ms"],
                "decode_ms": summary["decode_ms"], "prefill_ms": summary["prefill_ms"], "prompt_tokens": 60})
            warm_file = args.output / mode / "warmup.jsonl"
            if warm_file.is_file():
                warm = [row for row in map(json.loads, warm_file.read_text().splitlines()) if row["requested_model"] == base.id]
                if warm:
                    timing = warm[-1]["residency"]
                    build = (timing.get("quantization") or {}).get("quantization_ms", 0)
                    candidates[-1]["host_load_ms"] = max(0, timing.get("host_model_load_ms", 0) or
                        timing["model_switch_ms"] - timing.get("activation_build_ms", 0) - build)
            calibration_file = args.output / mode / "calibration-workflows.jsonl"
            if calibration_file.is_file():
                rows = list({row["index"]: row for row in map(json.loads, calibration_file.read_text().splitlines())
                             if row["kind"] == "workflow"}.values())
                if index == 1:
                    routed = sum(row.get("route") == row["expected_route"] for row in rows) / len(rows)
                    candidates[-1]["roles"]["triage"] = routed
                    candidates[-1]["roles"]["routing"] = min(routed, candidates[-1]["roles"]["routing"])
                    writing = [row for row in rows if row["category"] == "instruction"]
                    candidates[-1]["roles"]["writing"] = sum(row["success"] for row in writing) / len(writing)
                    candidates[-1]["protocol_roles"] = {"triage": routed,
                        "writing": candidates[-1]["roles"]["writing"]}
                else:
                    candidates[-1]["protocol_roles"] = {}
                    for category in ("math", "code", "data"):
                        used = [row for row in rows if row["category"] == category and row.get("route") == row["expected_route"]]
                        candidates[-1]["roles"][category] = sum(row["success"] for row in used) / len(used) if used else 0.
                        candidates[-1]["protocol_roles"][category] = candidates[-1]["roles"][category]
        alias = f"{base.id}/adaptive"
        aliases.append(alias)
        policies[alias] = {"fallback": f"{base.id}/bf16", "quality_floor": .9, "variants": candidates}
        # Preserve the application's existing conversation-level model IDs.
        specs.append(base)
    config = {"models": [asdict(spec) for spec in specs], "adaptive": policies}
    (output / "registry.json").write_text(json.dumps(config, indent=2))
    backend = registry(args, specs, output / "service.jsonl", policies)
    try:
        backend.load()
        # Warm demanded candidates, not every possible variant: doing so would
        # cause avoidable HDD reloads and host evictions under the fixed RAM cap.
        warm_ids = {original[0].id}
        for alias in aliases:
            warm_ids.add(policies[alias]["fallback"])
            for role in ("reasoning", "routing", "coding", "final", "triage", "math", "code", "data", "writing"):
                warm_ids.add(backend.precision_policy.choose(alias, 60, role).model)
                warm_ids.add(backend.precision_policy.choose(alias, 60, role, protocol=True).model)
        for model in sorted(warm_ids):
            execute(backend, model, [{"role":"user","content":"Return only OK."}], output / "warmup.jsonl", "warm", 0, 2)
        summaries = {}
        for alias in aliases:
            folder = output / alias.split("/")[-2]
            folder.mkdir(exist_ok=True)
            summaries[alias] = quality(backend, alias, "evaluation", folder / "evaluation-requests.jsonl", expanded=True)
        ids = [original[0].id, *aliases]
        for repeat in range(args.repeats):
            for index, selected in enumerate(ACCESS):
                hints = ({"agent_id": "reasoning", "model": ids[ACCESS[index+1]]},) if index+1<len(ACCESS) else ()
                execute(backend, ids[selected], [{"role":"user","content":"Count from 1 to 100, separated by commas."}],
                    output / f"replay-{repeat}.jsonl", "matched", index, 8, "reasoning", hints)
        if args.workflows:
            server, thread = start(backend, args.port, manage_backend=False)
            try:
                mapping = output / "agent-models.json"
                mapping.write_text(json.dumps({"triage": aliases[0], "math": aliases[1], "code": aliases[1],
                                               "data": aliases[1], "writing": aliases[0]}))
                subprocess.run([args.django_python, "-m", "experiments.workflows", "--model", aliases[0],
                    "--agent-models", str(mapping), "--base-url", f"http://127.0.0.1:{args.port}/v1",
                    "--limit", str(args.workflow_tasks),
                    "--metrics", str(output / "workflows.jsonl")], check=True)
            finally:
                server.should_exit = True
                thread.join()
        (output / "completed.json").write_text(json.dumps(summaries, indent=2))
    finally:
        backend.unload()


def coexist(args):
    specs = specs_for(args, args.modes[0])[1:]
    suffix = f"-kv{args.kv_gpu_budget_mib}-sessions{args.sessions}" if args.sessions != 3 or args.kv_gpu_budget_mib != 512 else ""
    output = args.output / f"coexist-{args.modes[0]}-{args.gpu_budget_mib}{suffix}"
    output.mkdir(exist_ok=True)
    backend = registry(args, specs, output / "service.jsonl")
    try:
        backend.load()
        for repeat in range(args.sessions):
            for index, spec in enumerate(specs):
                handle = backend.resolve(spec.id)
                prompt = padded(handle, 1536)
                if args.sessions != 3:
                    prompt[20] = handle.entry.tokenizer.encode(str(100+repeat), add_special_tokens=False)[0]
                hints = ({"agent_id": f"agent-{repeat*2+index+1}", "model": specs[1-index].id},)
                result, row = execute(backend, spec.id, prompt, output / "requests.jsonl", "coexist", repeat*2+index, 8,
                                      successors=hints)
                record_metrics("coexist_residency", {"repeat": repeat, "selected": spec.id,
                    "functional_success": result.text.strip() == "42",
                    "gpu_models": [e.spec.id for e in backend.entries.values() if e.backend],
                    **backend.memory_stats()}, output / "residency.jsonl")
        (output / "completed.json").write_text(json.dumps(backend.memory_stats()))
    finally:
        backend.unload()


def kernels(args):
    output = args.output / "kernels"
    output.mkdir(exist_ok=True)
    import bitsandbytes
    import importlib.metadata
    record_metrics("compatibility", {"platform": platform.platform(), "python": platform.python_version(),
        "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "compute_capability": list(torch.cuda.get_device_capability()),
        "torchao": importlib.metadata.version("torchao"), "bitsandbytes": bitsandbytes.__version__,
        "torchao_int4_format": "TILE_PACKED_TO_4D-v2", "bf16_activations": True,
        "int8_execution": "eager-weight-expansion-plus-BF16-GEMM"}, output / "timings.jsonl")
    torch.manual_seed(42)
    weight = torch.randn(2048, 2048, dtype=torch.bfloat16, device="cuda") * .02
    linear = torch.nn.Linear(2048, 2048, bias=False, device="cuda", dtype=torch.bfloat16)
    linear.weight = torch.nn.Parameter(weight, requires_grad=False)
    modules = {"bf16": linear}
    for bits in ("int8", "int4", "nf4"):
        packed = PackedLinear(linear, bits, 128, "bitsandbytes" if bits == "nf4" else "torchao")
        for name, value in quantize_weight(weight, packed).items():
            setattr(packed, name, torch.nn.Parameter(value.cuda(), requires_grad=False))
        modules[bits] = packed
    for length in (1, 128):
        x = torch.randn(length, 2048, device="cuda", dtype=torch.bfloat16)
        for bits, module in modules.items():
            with torch.inference_mode():
                for _ in range(10):
                    module(x)
                begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                begin.record()
                for _ in range(100):
                    module(x)
                end.record()
                end.synchronize()
                record_metrics("packed_kernel", {"precision": bits, "tokens": length,
                    "weight_bytes": sum(p.nbytes for p in module.parameters()),
                    "device_ms_per_call": begin.elapsed_time(end)/100}, output / "timings.jsonl")
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                       torch.profiler.ProfilerActivity.CUDA]) as profile:
                    for _ in range(3):
                        module(x)
                profile.export_chrome_trace(str(output / f"{bits}-{length}.json"))
                (output / f"{bits}-{length}.txt").write_text(profile.key_averages().table(sort_by="self_device_time_total"))


def expanded(args):
    mode = args.modes[0]
    output = args.output / mode
    complete = output / "completed.json"
    summaries = json.loads(complete.read_text())
    specs = specs_for(args, mode)
    backend = registry(args, specs, output / "expanded-service.jsonl")
    try:
        backend.load()
        for spec in specs[1:]:
            if "expanded_evaluation" in summaries[spec.id]:
                continue
            execute(backend, spec.id, [{"role":"user","content":"Return only OK."}], None, "warm", 0, 2)
            folder = output / spec.checkpoint.split("/")[-1] / "expanded"
            folder.mkdir(exist_ok=True)
            for split in ("calibration", "evaluation"):
                summaries[spec.id][f"expanded_{split}"] = quality(backend, spec.id, split,
                    folder / f"{split}-requests.jsonl", expanded=True)
            complete.write_text(json.dumps(summaries, indent=2))
    finally:
        backend.unload()


def workflow_only(args):
    mode = args.modes[0]
    output = args.output / mode
    specs = specs_for(args, mode)
    backend = registry(args, specs, output / "workflow-service.jsonl")
    try:
        backend.load()
        for spec in specs:
            execute(backend, spec.id, [{"role":"user","content":"Return only OK."}], None, "warm", 0, 2)
        # Identical KV pressure before each policy's final workflow comparison.
        handle = backend.resolve(specs[1].id)
        prompt = padded(handle, 1536)
        for index in range(0 if args.calibration_workflows_only else 12):
            current = list(prompt)
            current[20] = handle.entry.tokenizer.encode(str(100+index), add_special_tokens=False)[0]
            execute(backend, specs[1].id, current, output / "workflow-pressure.jsonl", "pressure", index, 2)
        server, thread = start(backend, args.port, manage_backend=False)
        try:
            mapping = output / "agent-models.json"
            mapping.write_text(json.dumps({"triage": specs[1].id, "math": specs[2].id, "code": specs[2].id,
                                           "data": specs[2].id, "writing": specs[1].id}))
            if not args.calibration_workflows_only:
                subprocess.run([args.django_python, "-m", "experiments.workflows", "--model", specs[1].id,
                    "--agent-models", str(mapping), "--base-url", f"http://127.0.0.1:{args.port}/v1",
                    "--limit", str(args.workflow_tasks),
                    "--metrics", str(output / "workflows-verified.jsonl")], check=True)
            workflow_calibration(args, backend, specs, output, mapping)
        finally:
            server.should_exit = True
            thread.join()
    finally:
        backend.unload()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=Path("data/inference/multi-models.json"))
    parser.add_argument("--output", type=Path, default=Path("data/inference/quant-step7"))
    parser.add_argument("--phase", choices=("calibrate", "benchmark", "adaptive", "coexist", "kernels", "expanded", "workflows"), required=True)
    parser.add_argument("--models", nargs="+", type=int, default=[1,2])
    parser.add_argument("--mixed-linear-budget-mib", type=int)
    parser.add_argument("--activation-error-ratio", type=float, default=.8)
    parser.add_argument("--modes", nargs="+", default=["bf16","int8","int4","mixed"])
    parser.add_argument("--gpu-budget-mib", type=int, default=8192)
    parser.add_argument("--kv-gpu-budget-mib", type=int, default=512)
    parser.add_argument("--sessions", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--workflows", action="store_true")
    parser.add_argument("--workflow-tasks", type=int, default=12, help="Matched Step 6 workflow subset; use 33 for the full suite")
    parser.add_argument("--calibration-workflows-only", action="store_true")
    parser.add_argument("--port", type=int, default=1236)
    parser.add_argument("--django-python", default=".venv314/Scripts/python.exe")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    if args.phase == "calibrate":
        for index in args.models:
            calibrate(args, index)
    elif args.phase == "benchmark":
        for mode in args.modes:
            benchmark(args, mode)
    elif args.phase == "adaptive":
        adaptive(args)
    elif args.phase == "coexist":
        coexist(args)
    elif args.phase == "expanded":
        expanded(args)
    elif args.phase == "workflows":
        workflow_only(args)
    else:
        kernels(args)


if __name__ == "__main__":
    main()
