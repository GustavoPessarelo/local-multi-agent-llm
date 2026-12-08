"""Weight-only representations; activations, normalization and KV stay BF16.

Packed payloads are ordinary immutable parameters, so placement, functional_call,
pinning and speculative copies retain their existing ownership rules.
"""
from dataclasses import asdict, dataclass
from fnmatch import fnmatchcase
from functools import lru_cache
from hashlib import sha256
import importlib.metadata
import json
import os
from math import ceil, isfinite
from pathlib import Path
import shutil
from time import perf_counter

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class QuantizationConfig:
    method: str = "torchao"
    bits: str = "int4"
    group_size: int = 128
    overrides: tuple[tuple[str, str], ...] = ()
    format_version: int = 1

    def __post_init__(self):
        object.__setattr__(self, "overrides", tuple(tuple(pair) for pair in self.overrides))
        if self.method not in {"torchao", "bitsandbytes"} or self.bits not in {"bf16", "int8", "int4", "nf4"}:
            raise ValueError("Unsupported weight-only quantization configuration.")
        if type(self.group_size) is not int or self.group_size not in {32, 64, 128, 256} or self.format_version != 1:
            raise ValueError("Unsupported group size or packed representation version.")
        if self.method == "bitsandbytes" and (self.bits in {"int4", "int8"} or any(bits == "int4" for _, bits in self.overrides)):
            raise ValueError("Use torchao for INT4/W8A16 or bitsandbytes for NF4; LLM.int8 activation quantization is excluded.")
        for pattern, bits in self.overrides:
            if not isinstance(pattern, str) or not 0 < len(pattern) <= 256 or bits not in {"bf16", "int8", "int4", "nf4"}:
                raise ValueError("Invalid module precision override.")
        if (self.bits == "nf4" or any(b == "nf4" for _, b in self.overrides)) and self.method != "bitsandbytes":
            raise ValueError("NF4 requires bitsandbytes.")

    def precision(self, name):
        result = self.bits
        # Ordered patterns: later, more specific rules can override a layer rule.
        for pattern, bits in self.overrides:
            if fnmatchcase(name, pattern):
                result = bits
        return result

    @lru_cache(maxsize=256)
    def identity(self):
        package = "bitsandbytes" if self.method == "bitsandbytes" else "torchao"
        versions = {package: importlib.metadata.version(package)}
        if self.bits == "int8" or any(bits == "int8" for _, bits in self.overrides):
            versions["torchao"] = importlib.metadata.version("torchao")
        return json.dumps({**asdict(self), "package_version": importlib.metadata.version(package),
                           "kernel_versions": versions,
                           "activation": "bfloat16", "kv": "bfloat16",
                           "int8_layout": "symmetric-per-row", "int4_layout": "tinygemm-tile4d"},
                          sort_keys=True, separators=(",", ":"))


def config_from_dict(value):
    if value is None or isinstance(value, QuantizationConfig):
        return value
    value = dict(value)
    overrides = value.get("overrides", ())
    value["overrides"] = tuple(overrides.items()) if isinstance(overrides, dict) else tuple(map(tuple, overrides))
    return QuantizationConfig(**value)


class PackedLinear(torch.nn.Module):
    max_dequant_bytes = 256 * 1024**2
    def __init__(self, linear, bits, group_size, method):
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.bits, self.group_size, self.method = bits, group_size, method
        self.bias = linear.bias
        n, k = self.out_features, self.in_features
        if bits == "int8":
            shapes = {"qweight": ((n, k), torch.int8), "scales": ((n,), torch.bfloat16)}
        elif method == "torchao":
            kp, np = ceil(k / 1024) * 1024, ceil(n / 8) * 8
            shapes = {"qweight": ((np // 8, kp // 128, 32, 4), torch.int32),
                      "scales": ((kp // group_size, np, 2), torch.bfloat16)}
        else:
            shapes = {"qweight": ((ceil(n * k / 2), 1), torch.uint8),
                      "scales": ((ceil(n * k / group_size),), torch.float32),
                      "code": ((16,), torch.float32)}
        for name, (shape, dtype) in shapes.items():
            self.register_parameter(name, torch.nn.Parameter(torch.empty(shape, dtype=dtype, device="meta"),
                                                             requires_grad=False))

    def forward(self, x):
        if x.dtype != torch.bfloat16:
            raise ValueError("Weight-only execution requires BF16 activations.")
        if self.bits == "int8":
            # TorchAO's eager W8A16 path: optimized BF16 GEMM and per-row scales.
            # No activation quantization or persistent expanded weight copy.
            out = F.linear(x, self.qweight.to(x.dtype)) * self.scales
            return out + self.bias if self.bias is not None else out
        if self.method == "torchao":
            shape = x.shape
            x = F.pad(x.reshape(-1, shape[-1]), (0, ceil(self.in_features / 1024) * 1024 - self.in_features))
            out = torch.ops.aten._weight_int4pack_mm(x.contiguous(), self.qweight, self.group_size, self.scales)
            out = out[:, :self.out_features].reshape(*shape[:-1], self.out_features)
            return out + self.bias if self.bias is not None else out
        import bitsandbytes as bnb
        state = bnb.functional.QuantState(absmax=self.scales, shape=torch.Size((self.out_features, self.in_features)),
            code=self.code, blocksize=self.group_size, quant_type=self.bits.replace("int4", "fp4"), dtype=x.dtype)
        if x.numel() > self.in_features and self.in_features * self.out_features * 2 > self.max_dequant_bytes:
            # Full-logit diagnostics must not materialize a >1 GiB BF16 head.
            # Reuse bitsandbytes' fused W4A16 GEMV, with bounded live outputs.
            shape = x.shape
            rows = x.reshape(-1, self.in_features)
            output = torch.empty((len(rows), self.out_features), device=x.device, dtype=x.dtype)
            for index in range(len(rows)):
                output[index:index+1] = bnb.matmul_4bit(rows[index:index+1], self.qweight.t(),
                                                      quant_state=state, bias=self.bias)
            return output.reshape(*shape[:-1], self.out_features)
        return bnb.matmul_4bit(x, self.qweight.t(), quant_state=state, bias=self.bias)


def prepare_model(model, config):
    if config is None:
        return model
    # Quantizing one side of a tied embedding/output weight would break its semantics.
    tied_head = getattr(model.config, "tie_word_embeddings", False)
    for name, module in list(model.named_modules()):
        if not isinstance(module, torch.nn.Linear) or (name == "lm_head" and tied_head):
            continue
        bits = config.precision(name)
        if bits == "bf16":
            continue
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent) if parent else model, child,
                PackedLinear(module, bits, config.group_size, config.method))
    return model


@torch.no_grad()
def quantize_weight(weight, module, device="cuda:0"):
    pieces = {}
    # Keep transient quantizer INT32 intermediates bounded even for the output head.
    for start in range(0, weight.shape[0], 256):
        with torch.cuda.device(device):
            values = _quantize_rows(weight[start:start + 256], module, device)
        for key, value in values.items():
            if key == "code":
                pieces[key] = [value]
            else:
                pieces.setdefault(key, []).append(value)
    return {key: torch.cat(values, dim=1 if key == "scales" and module.method == "torchao"
                           and module.bits != "int8" else 0) if len(values) > 1 else values[0]
            for key, values in pieces.items()}


def _quantize_rows(weight, module, device):
    """Quantize once at variant construction, never in the generation loop."""
    weight = weight.to(device=device, dtype=torch.bfloat16)
    if module.bits == "int8":
        from torchao.quantization import quantize_, Int8WeightOnlyConfig
        linear = torch.nn.Linear(module.in_features, weight.shape[0], bias=False,
                                 device="meta", dtype=torch.bfloat16)
        linear.weight = torch.nn.Parameter(weight, requires_grad=False)
        quantize_(linear, Int8WeightOnlyConfig(version=1, set_inductor_config=False))
        data, scales, _ = linear.weight.tensor_impl.get_plain()
        return {"qweight": data.cpu(), "scales": scales.reshape(-1).cpu()}
    if module.method == "torchao":
        from torchao.quantization import Int4TilePackedTo4dTensor
        packed = Int4TilePackedTo4dTensor.from_hp(weight, [1, module.group_size])
        return {"qweight": packed.qdata.cpu(), "scales": packed.scale_and_zero.cpu()}
    import bitsandbytes as bnb
    data, state = bnb.functional.quantize_4bit(weight, blocksize=module.group_size,
        quant_type=module.bits.replace("int4", "fp4"), compress_statistics=False)
    return {"qweight": data.cpu(), "scales": state.absmax.cpu(), "code": state.code.cpu()}


def variant_directory(source, revision, config, root=Path("data/quantized")):
    digest = sha256(json.dumps([str(Path(source).resolve()), revision, config.identity()]).encode()).hexdigest()
    return root / digest


def build_variant(source, revision, config, model, source_model=None, root=Path("data/quantized"), device="cuda:0"):
    """Safe tensor shards and an atomic completion marker; incomplete builds are ignored."""
    from .offload import checkpoint_directory, checkpoint_tensors
    from safetensors.torch import save_file
    directory = variant_directory(source, revision, config, root)
    manifest = directory / "manifest.json"
    if manifest.is_file():
        if json.loads(manifest.read_text())["identity"] != config.identity():
            raise ValueError("Packed artifact representation identity mismatch.")
        return directory, {"quantization_ms": 0., "variant_build_ms": 0., "packing_ms": 0., "variant_cache_hit": True}
    started = perf_counter()
    directory.mkdir(parents=True, exist_ok=True)
    modules = dict(model.named_modules())
    source_identity = sha256(json.dumps([str(Path(source).resolve()), revision]).encode()).hexdigest()
    expected = set(dict(model.named_parameters(remove_duplicate=False)))
    aliases = ["lm_head.weight"] if getattr(model.config, "tie_word_embeddings", False) else []
    groups = {}
    for name in expected - set(aliases):
        module_name, _, suffix = name.rpartition(".")
        original = f"{module_name}.weight" if isinstance(modules.get(module_name), PackedLinear) and suffix in {"qweight", "scales", "code"} else name
        groups.setdefault(original, set()).add(name)
    shards, seen = {}, set()
    packing_ms = write_ms = 0.
    reused_groups = set()
    # Compatible module payloads are independent of the surrounding layer rules.
    # Reuse immutable shards via hard links rather than rereading/requantizing
    # the source checkpoint when building a selective variant.
    for other_manifest in root.glob("*/manifest.json"):
        previous = json.loads(other_manifest.read_text())
        if previous.get("source_identity") != source_identity:
            continue
        old = json.loads(previous["identity"])
        old_config = QuantizationConfig(**{key: old[key] for key in
            ("method", "bits", "group_size", "overrides", "format_version")})
        for original, names in groups.items():
            if original in reused_groups or not names <= previous["weights"].keys():
                continue
            module_name = original.rpartition(".")[0]
            if isinstance(modules.get(module_name), PackedLinear) and original.endswith(".weight"):
                bits = config.precision(module_name)
                codec = "torchao" if bits == "int8" or config.method == "torchao" else "bitsandbytes"
                old_codec = "torchao" if old_config.precision(module_name) == "int8" or old_config.method == "torchao" else "bitsandbytes"
                if (old_config.precision(module_name), old_codec,
                    old_config.group_size if bits != "int8" else None,
                    old.get("kernel_versions", {}).get(codec)) != (bits, codec,
                    config.group_size if bits != "int8" else None,
                    json.loads(config.identity())["kernel_versions"][codec]):
                    continue
            elif original.endswith(".weight") and old_config.precision(module_name) != "bf16" and module_name in modules and isinstance(modules[module_name], torch.nn.Linear):
                continue
            filenames = {previous["weights"][name] for name in names}
            if len(filenames) != 1:
                continue
            old_filename = filenames.pop()
            if Path(old_filename).name != old_filename:
                raise ValueError("Invalid reusable shard path.")
            filename = f"reused-{sha256(original.encode()).hexdigest()[:24]}.safetensors"
            destination = directory / filename
            if not destination.exists():
                try:
                    os.link(other_manifest.parent / old_filename, destination)
                except OSError:
                    shutil.copyfile(other_manifest.parent / old_filename, destination)
            shards.update({name: filename for name in names})
            seen.update(names)
            reused_groups.add(original)
    needed = groups.keys() - reused_groups
    source_weights = (source_model.named_parameters(remove_duplicate=False) if source_model is not None else
                      checkpoint_tensors(checkpoint_directory(source, revision), materialize=True, include_names=needed))
    for index, (name, weight) in enumerate(source_weights):
        if name not in needed:
            continue
        module_name, _, suffix = name.rpartition(".")
        module = modules.get(module_name)
        if isinstance(module, PackedLinear) and suffix == "weight":
            packed_at = perf_counter()
            tensors = {f"{module_name}.{key}": value for key, value in quantize_weight(weight, module, device).items()}
            packing_ms += (perf_counter() - packed_at) * 1000
        else:
            tensors = {name: weight.detach().cpu().contiguous()}
        filename = f"weights-{index:05d}.safetensors"
        written_at = perf_counter()
        save_file(tensors, directory / filename)
        write_ms += (perf_counter() - written_at) * 1000
        shards.update({key: filename for key in tensors})
        seen.update(tensors)
    if seen != expected - set(aliases):
        raise ValueError(f"Incomplete packed variant: {expected - seen}; unexpected: {seen - expected}")
    payload = {"identity": config.identity(), "source_identity": source_identity, "weights": shards, "tied_aliases": aliases}
    temporary = directory / "manifest.tmp"
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    temporary.replace(manifest)
    build_ms = (perf_counter() - started) * 1000
    return directory, {"quantization_ms": build_ms, "variant_build_ms": build_ms,
                       "packing_ms": packing_ms, "artifact_write_ms": write_ms, "variant_cache_hit": False,
                       "source_cpu_cache_hit": source_model is not None, "reused_module_shards": len(reused_groups),
                       "constructed_module_shards": len(groups) - len(reused_groups)}


def load_variant(directory, model, targets=None, cancelled=None):
    from accelerate.utils import set_module_tensor_to_device
    from safetensors import safe_open
    manifest = json.loads((directory / "manifest.json").read_text())
    expected = dict(model.named_parameters(remove_duplicate=False))
    if set(manifest["weights"]) != set(expected) - set(manifest.get("tied_aliases", [])):
        raise ValueError("Packed variant parameter manifest mismatch.")
    for filename in sorted(set(manifest["weights"].values())):
        if cancelled is not None and cancelled.is_set():
            from concurrent.futures import CancelledError
            raise CancelledError()
        if Path(filename).name != filename:
            raise ValueError("Invalid packed shard path.")
        with safe_open(directory / filename, framework="pt", device="cpu") as archive:
            for name in archive.keys():
                tensor = archive.get_tensor(name)
                if tensor.shape != expected[name].shape or tensor.dtype != expected[name].dtype:
                    raise ValueError(f"Packed tensor metadata mismatch: {name}")
                target = (targets or {}).get(name)
                if target is not None:
                    target.copy_(tensor)
                    tensor = target
                else:
                    tensor = tensor.clone()
                set_module_tensor_to_device(model, name, "cpu", value=tensor)
    model.tie_weights()
    if any(p.is_meta for p in model.parameters()):
        raise ValueError("Packed variant has missing tensors.")
    return model.requires_grad_(False).eval()


def load_registered_variant(directory, model, spec, targets=None, cancelled=None):
    from transformers import GenerationConfig
    if json.loads((directory / "manifest.json").read_text())["identity"] != spec.quantization.identity():
        raise ValueError("Packed variant does not match the requested model precision identity.")
    model = load_variant(directory, model, targets, cancelled)
    model.weight_quantization = spec.quantization
    model.generation_config = GenerationConfig.from_pretrained(spec.source)
    return model


def select_mixed_precision(measurements, memory_budget_bytes, error_budget, base="int4"):
    """Greedy calibrated error reduction per byte; returns a measured proxy budget.

    Independent activation errors are a selection proxy, not a quality guarantee.
    The constructed model must subsequently pass whole-model/held-out evaluation.
    """
    if not measurements or memory_budget_bytes <= 0 or not isfinite(error_budget) or error_budget < 0:
        raise ValueError("Expected nonempty calibration and positive memory/nonnegative finite error budgets.")
    selected = {name: base for name in measurements}
    packed_bytes = sum(row[base]["bytes"] for row in measurements.values())
    workspace = max((row[base].get("workspace_bytes", 0) for row in measurements.values()), default=0)
    used = packed_bytes + workspace
    error = sum(row[base]["relative_mse"] for row in measurements.values())
    if used > memory_budget_bytes:
        raise ValueError("No configuration fits the weight budget.")
    while error > error_budget:
        upgrades = []
        for name, row in measurements.items():
            current = row[selected[name]]
            for bits in ("int8", "bf16"):
                extra_workspace = max(workspace, row[bits].get("workspace_bytes", 0)) - workspace
                delta = row[bits]["bytes"] - current["bytes"] + extra_workspace
                gain = current["relative_mse"] - row[bits]["relative_mse"]
                if gain > 0 and delta > 0 and used + delta <= memory_budget_bytes:
                    upgrades.append((gain / delta, name, bits, delta, gain))
        if not upgrades:
            raise ValueError("Calibrated error budget cannot fit the weight budget.")
        _, name, bits, delta, gain = max(upgrades)
        packed_bytes += measurements[name][bits]["bytes"] - measurements[name][selected[name]]["bytes"]
        workspace = max(workspace, measurements[name][bits].get("workspace_bytes", 0))
        selected[name] = bits
        used += delta
        error -= gain
    return selected, {"packed_linear_bytes": packed_bytes, "extra_workspace_bytes": workspace,
                      "selection_memory_bytes": used, "activation_error_proxy": error}
