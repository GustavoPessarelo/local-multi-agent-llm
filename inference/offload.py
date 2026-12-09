"""Synchronous BF16 decoder placement for the Qwen2 architecture."""
import json
from dataclasses import asdict, dataclass, field
from math import ceil
from pathlib import Path
from time import perf_counter

import psutil
import torch
from accelerate import dispatch_model, init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig

from .backend import CapacityError, DeviceBudget


@dataclass(frozen=True)
class OffloadOptions:
    ratio: float = 0
    cpu_layers: tuple[int, ...] = ()
    host_budget_bytes: int | None = None
    accelerate_reference: bool = False
    transfers: object = None


@dataclass(frozen=True)
class LayerPlacement:
    index: int
    weight_device: str
    execution_device: str
    weight_bytes: int


@dataclass
class CopyStats:
    placement_h2d_bytes: int = 0
    placement_h2d_ms: float = 0
    weight_h2d_bytes: int = 0
    weight_h2d_ms: float = 0
    activation_h2d_bytes: int = 0
    activation_h2d_ms: float = 0
    activation_d2h_bytes: int = 0
    activation_d2h_ms: float = 0


@dataclass
class OffloadState:
    host: DeviceBudget
    layers: list[LayerPlacement]
    resident_gpu_bytes: int
    resident_host_bytes: int
    staging_bytes: int
    reference: bool
    host_required_bytes: int
    gpu_required_bytes: int
    copies: CopyStats = field(default_factory=CopyStats)
    pipeline: object = field(default=None, repr=False)
    base_gpu_required_bytes: int = 0
    transfer_reserve_bytes: int = 256 * 1024**2
    dequant_workspace_bytes: int = 0
    execution_workspace_bytes: int = 256 * 1024**2

    def describe(self):
        return {"implementation": ("accelerate" if self.reference else
                                   self.pipeline.options.mode if self.pipeline else "synchronous"),
                "layers": [asdict(layer) for layer in self.layers],
                "gpu_weight_bytes": self.resident_gpu_bytes, "host_weight_bytes": self.resident_host_bytes,
                "staging_weight_bytes": self.staging_bytes,
                "admitted_host_bytes": self.host_required_bytes, "admitted_gpu_bytes": self.gpu_required_bytes}


def request_workspace_bytes(config, prompt_tokens, dequant_bytes=0, attention_kernel="auto", gpu_attention=True):
    workspace = max(256 * 1024**2, 8 * prompt_tokens * config.intermediate_size if gpu_attention else 0, dequant_bytes)
    if attention_kernel == "auto" and gpu_attention:
        # Measured Windows GQA SDPA peaks at 671 MiB for Q=1536 and
        # 1144 MiB for Q=2048 (28 heads). Account for upcast/repeated QKV,
        # not just the two FP32 attention matrices.
        workspace = max(workspace, 8 * config.num_attention_heads * prompt_tokens**2
                        + 32 * prompt_tokens * config.hidden_size + 64 * 1024**2)
    return workspace


def plan(model, config, options, gpu, context, host_available_bytes=None):
    from .transfers import ParameterLayout
    layers = model.model.layers
    sizes = [sum(p.nbytes for p in layer.parameters()) for layer in layers]
    total = sum(p.nbytes for p in model.parameters())
    largest_tensor = max(p.nbytes for p in model.parameters())
    cpu = set(options.cpu_layers)
    if not 0 <= options.ratio <= 1 or any(i < 0 or i >= len(layers) for i in cpu):
        raise ValueError("Expected a ratio in [0, 1] and valid zero-based CPU layer indices.")
    if cpu and options.accelerate_reference:
        raise ValueError("The Accelerate reference executes every layer on CUDA.")
    memory = psutil.virtual_memory()
    host_budget = options.host_budget_bytes if options.host_budget_bytes is not None else memory.available
    available = memory.available if host_available_bytes is None else host_available_bytes
    if not 0 < host_budget <= available:
        raise CapacityError("Host memory budget must be positive and fit currently available RAM.")
    host = DeviceBudget("cpu", memory.total, host_budget)
    kv = 2 * 2 * config.num_key_value_heads * (config.hidden_size // config.num_attention_heads) * context
    reserve = 256 * 1024**2
    dequant_workspace = max((m.in_features * m.out_features * 2 for m in model.modules()
                            if getattr(m, "bits", None) == "int8"), default=0)
    # Allow a full CPU prefill, including the unfused SDPA fallback. Only
    # one decoder layer's transient activations are live at a time.
    mlp = 4 * context * config.intermediate_size * 2
    cpu_workspace = 0
    if cpu:
        attention = 2 * config.num_attention_heads * context**2 * 4
        cpu_workspace = max(mlp, attention)
    offloaded = set(cpu)
    for count in range(len(layers) + 1):
        if count:
            offloaded.add(len(layers) - count)
        host_weights = sum(sizes[i] for i in offloaded)
        resident = ParameterLayout(model, ((name, p) for name, p in model.named_parameters(remove_duplicate=False)
            if not name.startswith("model.layers.") or int(name.split(".")[2]) not in offloaded),
            independent=True).nbytes
        staging = max((sizes[i] for i in offloaded - cpu), default=0)
        if len(offloaded) < ceil(options.ratio * len(layers)):
            continue
        gpu_workspace = max(reserve, mlp, dequant_workspace) if len(cpu) < len(layers) else reserve
        gpu_required = resident + staging + kv * (len(layers) - len(cpu)) + gpu_workspace
        if gpu_required > gpu.budget_bytes:
            continue
        host_required = host_weights + max(largest_tensor, kv * len(cpu) + cpu_workspace) + reserve
        if host_required > host_budget:
            raise CapacityError("Host budget cannot hold the admitted CPU weights, KV and workspace reserve.")
        placement = [LayerPlacement(i, "cpu" if i in offloaded else gpu.device_id,
                                    "cpu" if i in cpu else gpu.device_id, size) for i, size in enumerate(sizes)]
        state = OffloadState(host, placement, resident, host_weights, staging, options.accelerate_reference,
                             host_required, gpu_required)
        state.dequant_workspace_bytes = dequant_workspace
        state.execution_workspace_bytes = gpu_workspace
        if dequant_workspace > reserve:
            state.transfer_reserve_bytes = gpu_workspace + kv * (len(layers) - len(cpu))
        state.base_gpu_required_bytes = gpu_required
        if options.transfers is not None:
            from .transfers import staging_configuration
            size, slots, _ = staging_configuration(model, state, gpu, options.transfers)
            state.gpu_required_bytes = max(gpu_required, resident + size * slots + state.transfer_reserve_bytes)
            state.staging_bytes = size * slots
        return state
    raise CapacityError("GPU budget cannot hold embeddings, output head, staging layer, KV and workspace reserve.")


class PlacedLayer(torch.nn.Module):
    def __init__(self, block, placement, gpu, output_device, staging, state):
        super().__init__()
        self.block = block
        self.placement = placement
        self.gpu = gpu
        self.output_device = output_device
        self.staging = staging
        self.state = state
        self.attention_type = getattr(block, "attention_type", "full_attention")

    def move(self, value, device):
        if isinstance(value, tuple):
            return tuple(self.move(item, device) for item in value)
        if not isinstance(value, torch.Tensor) or value.device == device:
            return value
        if self.state.pipeline is None:
            torch.cuda.synchronize(self.gpu)
        started = perf_counter()
        result = value.to(device)
        ms = (perf_counter() - started) * 1000
        size = value.numel() * value.element_size()
        stats = self.state.copies
        if device.type == "cpu":
            stats.activation_d2h_ms += ms
            stats.activation_d2h_bytes += size
        else:
            stats.activation_h2d_ms += ms
            stats.activation_h2d_bytes += size
        return result

    def forward(self, hidden_states, **kwargs):
        if self.placement.execution_device == "cpu":
            cpu = torch.device("cpu")
            kwargs = {key: self.move(value, cpu) for key, value in kwargs.items()}
            hidden = self.block(self.move(hidden_states, cpu), **kwargs)
            return self.move(hidden, self.output_device)
        if self.state.pipeline is not None:
            return self.state.pipeline.execute(self.placement.index, self.block, hidden_states, kwargs)
        # The slot is shared by all streamed layers. Finish its previous use
        # before timing the blocking copies and rebinding this layer's weights.
        torch.cuda.synchronize(self.gpu)
        started = perf_counter()
        for name, weight in self.block.named_parameters():
            self.staging[name].copy_(weight)
            self.state.copies.weight_h2d_bytes += weight.nbytes
        self.state.copies.weight_h2d_ms += (perf_counter() - started) * 1000
        return torch.func.functional_call(self.block, self.staging, (hidden_states,), kwargs)


def checkpoint_directory(source, revision):
    directory = Path(source)
    if not directory.is_dir():
        directory = Path(snapshot_download(source, revision=revision, allow_patterns=[
            "generation_config.json", "model*.safetensors", "model.safetensors.index.json",
        ]))
    return directory


def checkpoint_tensors(directory, parameter_targets=None, materialize=False, cancelled=None, include_names=None):
    index = directory / "model.safetensors.index.json"
    shards = (sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
              if index.is_file() else ["model.safetensors"])
    for filename in shards:
        if Path(filename).name != filename:
            raise ValueError("Expected checkpoint shards in the checkpoint directory.")
        with safe_open(directory / filename, framework="pt", device="cpu") as archive, (directory / filename).open("rb") as reader:
            header_size = int.from_bytes(reader.read(8), "little")
            header = json.loads(reader.read(header_size))
            for name in archive.keys():
                if include_names is not None and name not in include_names:
                    continue
                target = (parameter_targets or {}).get(name)
                if materialize and target is None:
                    if header[name]["dtype"] != "BF16":
                        raise ValueError(f"Expected BF16 weight {name}")
                    target = torch.empty(header[name]["shape"], dtype=torch.bfloat16)
                if target is not None and target.is_contiguous():
                    # Buffered reads avoid serial page faults when copying a
                    # cold memory-mapped shard into a large locked host pool.
                    metadata = header[name]
                    begin, end = metadata["data_offsets"]
                    if metadata["dtype"] != "BF16" or tuple(metadata["shape"]) != tuple(target.shape) or end - begin != target.nbytes:
                        raise ValueError(f"Checkpoint target mismatch for {name}")
                    reader.seek(8 + header_size + begin)
                    data = memoryview(target.reshape(-1).view(torch.uint8).numpy()).cast("B")
                    while data:
                        if cancelled is not None and cancelled.is_set():
                            from concurrent.futures import CancelledError
                            raise CancelledError()
                        count = reader.readinto(data[:64 * 1024**2])
                        if not count:
                            raise ValueError(f"Incomplete checkpoint tensor {name}")
                        data = data[count:]
                    tensor = target
                else:
                    tensor = archive.get_tensor(name)
                if tensor.dtype != torch.bfloat16:
                    raise ValueError(f"Expected BF16 weight {name}")
                yield name, tensor


def load_cpu_model(source, revision, config, parameter_targets=None, model=None, cancelled=None):
    directory = checkpoint_directory(source, revision)
    if model is None:
        with init_empty_weights(include_buffers=False):
            model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.tie_weights()
    for name, tensor in checkpoint_tensors(directory, parameter_targets, materialize=True, cancelled=cancelled):
        if cancelled is not None and cancelled.is_set():
            from concurrent.futures import CancelledError
            raise CancelledError()
        target = (parameter_targets or {}).get(name)
        if target is not None and tensor is not target:
            target.copy_(tensor)
        elif target is None:
            target = tensor
        set_module_tensor_to_device(model, name, "cpu", value=target)
    model.tie_weights()
    if any(p.is_meta for p in model.parameters()):
        raise ValueError("Incomplete checkpoint: some weights were not loaded.")
    model.generation_config = GenerationConfig.from_pretrained(directory)
    return model.requires_grad_(False).eval()


def load_offloaded(source, revision, gpu, context, options, host_model=None, resources=None, host_layers=None,
                   prefetched=None):
    directory = Path(source)
    config = host_model.config if host_model is not None else AutoConfig.from_pretrained(
        source, revision=revision, trust_remote_code=False)
    if config.model_type not in {"qwen2", "llama"}:
        raise ValueError("Layer offloading supports Qwen2 and Llama decoder architectures.")
    quantization = getattr(host_model, "weight_quantization", None)
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.tie_weights()
    if quantization is not None:
        from .quantization import prepare_model
        prepare_model(model, quantization)
        model.weight_quantization = quantization
    state = plan(model, config, options, gpu, min(context, config.max_position_embeddings),
                 host_available_bytes=options.host_budget_bytes if host_model is not None else None)
    if host_model is None:
        directory = checkpoint_directory(source, revision)
    device = torch.device(gpu.device_id)
    device_map = {"model.embed_tokens": gpu.device_id, "model.norm": gpu.device_id,
                  "model.rotary_emb": gpu.device_id, "lm_head": gpu.device_id}
    for layer in state.layers:
        device_map[f"model.layers.{layer.index}"] = layer.weight_device

    def target_for(name):
        module = ".".join(name.split(".")[:3]) if name.startswith("model.layers.") else name.rsplit(".", 1)[0]
        return device_map[module]

    # A model's immutable resident weights occupy one allocation on the copy
    # stream. Eviction releases the entire segment, independently of the small
    # retained KV allocations on the compute stream.
    from .transfers import ParameterLayout
    resident_layout = ParameterLayout(model, ((name, p) for name, p in model.named_parameters(remove_duplicate=False)
        if target_for(name) != "cpu"), independent=True)
    allocation_stream = resources.copy_stream if resources else torch.cuda.Stream(device=device)
    with torch.cuda.stream(allocation_stream):
        resident_storage = torch.empty(resident_layout.elements, dtype=torch.bfloat16, device=device)
    model._resident_weight_storage = resident_storage
    model._resident_weight_stream = allocation_stream
    resident_views = resident_layout.views(resident_storage)

    def place_weight(name, tensor, cached=None):
        output = resident_views[name]
        with torch.cuda.stream(allocation_stream):
            count = cached.elements if cached else 0
            if cached is not None:
                cached.wait_start = torch.cuda.Event(enable_timing=True)
                cached.wait_end = torch.cuda.Event(enable_timing=True)
                cached.wait_start.record()
                allocation_stream.wait_event(cached.ready)
                cached.wait_end.record()
                output.reshape(-1)[:count].copy_(cached.tensor.reshape(-1)[:count], non_blocking=True)
            source = tensor.reshape(-1)[count:]
            destination = output.reshape(-1)[count:]
            if resources and resources.options.pinned:
                resources.copy(source, destination)
                resources.switch_bytes += source.nbytes
            else:
                destination.copy_(source)
        state.copies.placement_h2d_bytes += source.nbytes
        return output

    if host_model is not None:
        copied = {}
        for name, tensor in host_model.named_parameters(remove_duplicate=False):
            target = target_for(name)
            identity = (tensor.data_ptr(), target)
            if identity not in copied:
                if target != "cpu":
                    started = perf_counter()
                    cached = (prefetched or {}).get(tensor.data_ptr())
                    copied[identity] = place_weight(name, tensor, cached)
                    state.copies.placement_h2d_ms += (perf_counter() - started) * 1000
                else:
                    copied[identity] = tensor
            set_module_tensor_to_device(model, name, target, value=copied[identity])
    else:
        # Materialize one checkpoint tensor at a time.
        for name, tensor in checkpoint_tensors(directory):
            target = target_for(name)
            if target == "cpu":
                tensor = tensor.clone()
            else:
                tensor = place_weight(name, tensor)
            set_module_tensor_to_device(model, name, target, value=tensor)
    torch.cuda.current_stream(device).wait_stream(allocation_stream)
    model.tie_weights()
    if any(p.is_meta for p in model.parameters()):
        raise ValueError("Incomplete checkpoint: some weights were not loaded.")
    model.model.rotary_emb.to(device)
    model.generation_config = (host_model.generation_config if host_model is not None
                               else GenerationConfig.from_pretrained(directory))
    if options.accelerate_reference:
        model = dispatch_model(model, device_map, main_device=gpu.device_id, skip_keys=["past_key_values"])
    else:
        staging = None
        if resources is not None and any(p.weight_device == "cpu" and p.execution_device != "cpu" for p in state.layers):
            from .transfers import LayerPipeline
            state.pipeline = LayerPipeline(model, state, resources, host_layers, gpu)
        for placement in state.layers:
            if placement.weight_device != "cpu":
                continue
            index = placement.index
            block = model.model.layers[index]
            if placement.execution_device != "cpu" and staging is None and state.pipeline is None:
                from .transfers import ParameterLayout
                staging = torch.empty(max(ParameterLayout(model.model.layers[p.index]).elements for p in state.layers
                    if p.weight_device == "cpu" and p.execution_device != "cpu"), dtype=torch.bfloat16, device=device)
            if placement.execution_device != "cpu" and state.pipeline is None:
                from .transfers import ParameterLayout
                staged_views = ParameterLayout(block).views(staging)
            else:
                staged_views = {}
            next_cpu = index + 1 < len(state.layers) and state.layers[index + 1].execution_device == "cpu"
            output_device = torch.device("cpu") if next_cpu else device
            model.model.layers[index] = PlacedLayer(block, placement, device, output_device, staged_views, state)
        if state.pipeline is not None:
            state.pipeline.install(model)
    return model.requires_grad_(False).eval(), state
