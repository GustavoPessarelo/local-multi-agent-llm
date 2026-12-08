"""Model registry and synchronous shared CPU/CUDA residency."""
import gc
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import RLock
from time import perf_counter

import psutil
import torch
import transformers
from accelerate import init_empty_weights
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from .backend import CapacityError, DeviceBudget, GenerationResult, ModelKey, ModelPlacement
from .offload import OffloadOptions, load_cpu_model, load_offloaded, plan
from .pytorch_backend import PyTorchBackend
from .telemetry import MemorySampler, elapsed_ms, record_metrics
from .transfers import TransferOptions, TransferResources


@dataclass(frozen=True)
class ModelSpec:
    id: str
    checkpoint: str
    revision: str
    source: str
    precision: str = "bfloat16"
    context_limit: int = 4096
    default_max_tokens: int = 512
    offload_ratio: float = 0
    cpu_layers: tuple[int, ...] = ()
    gpu_budget_bytes: int | None = None

    @property
    def key(self):
        return ModelKey(self.checkpoint, self.revision, self.precision)


@dataclass
class ModelEntry:
    spec: ModelSpec
    config: object
    tokenizer: object
    weight_bytes: int
    largest_tensor_bytes: int
    host_model: object = None
    backend: object = None
    gpu_charge: int = 0
    gpu_restore_bytes: int = 0
    host_last_used: int = 0
    gpu_last_used: int = 0
    hits: int = 0
    disk_loads: int = 0
    host_layers: object = None


def victim(entries, policy, tier):
    """Choose from idle entries. The caller excludes the model in use."""
    if policy == "lfu":
        return min(entries, key=lambda e: (e.hits, getattr(e, f"{tier}_last_used"), e.spec.id))
    if policy == "cost":
        return min(entries, key=lambda e: (
            e.hits * (e.gpu_restore_bytes if tier == "gpu" else e.weight_bytes),
            getattr(e, f"{tier}_last_used"), e.spec.id,
        ))
    return min(entries, key=lambda e: (getattr(e, f"{tier}_last_used"), e.spec.id))


class RegistryModel:
    def __init__(self, registry, entry, alias):
        self.registry, self.entry = registry, entry
        self.model_id = alias
        self.context_limit = min(entry.spec.context_limit, entry.config.max_position_embeddings)
        self.default_max_tokens = entry.spec.default_max_tokens

    def encode(self, messages):
        return self.entry.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)

    def generate(self, prompt, options, trace, cancelled, emit=None):
        return self.registry.generate(self.entry, prompt, options, trace, cancelled, emit)


class ModelRegistry:
    def __init__(self, specs, gpu_budget_bytes, host_budget_bytes, policy="lru", metrics_path=None, transfers=None):
        if policy not in {"on-demand", "lru", "lfu", "cost"}:
            raise ValueError("Expected on-demand, lru, lfu or cost residency policy.")
        if not specs or len({s.id for s in specs}) != len(specs):
            raise ValueError("Model IDs must be nonempty and unique.")
        self.specs = specs
        self.gpu_budget_bytes, self.host_budget_bytes = gpu_budget_bytes, host_budget_bytes
        self.policy, self.metrics_path = policy, metrics_path
        self.transfer_options = transfers
        self.resources = None
        self.lock = RLock()
        self.entries, self.aliases = {}, {}
        self.clock = 0
        self.counters = {"gpu_hits": 0, "gpu_misses": 0, "host_hits": 0, "host_misses": 0,
                         "gpu_evictions": 0, "host_evictions": 0, "disk_loads": 0}
        self.monitor = PyTorchBackend(specs[0].key, specs[0].source, 4096, 512,
                                      gpu_budget_bytes, metrics_path)

    def load(self):
        with self.lock:
            if self.aliases:
                return
            self.monitor.initialize_device()
            available = psutil.virtual_memory().available
            if not 0 < self.host_budget_bytes <= available:
                self.monitor.unload()
                raise CapacityError("Shared host budget must fit available RAM.")
            self.host = DeviceBudget("cpu", psutil.virtual_memory().total, self.host_budget_bytes)
            try:
                if self.transfer_options is not None:
                    if self.transfer_options.pinned and self.transfer_options.pinned_bytes > self.host_budget_bytes:
                        raise CapacityError("Pinned pool must fit the shared host budget.")
                    self.resources = TransferResources(self.transfer_options, self.monitor.device)
                for spec in self.specs:
                    if not spec.id or not spec.revision or spec.precision != "bfloat16":
                        raise ValueError("Each model needs an ID, pinned revision and bfloat16 precision.")
                    if min(spec.context_limit, spec.default_max_tokens) < 1:
                        raise ValueError("Context and generation limits must be positive.")
                    if spec.key in self.entries:
                        entry = self.entries[spec.key]
                        left, right = asdict(spec), asdict(entry.spec)
                        left.pop("id")
                        right.pop("id")
                        if left != right:
                            raise ValueError("Aliases sharing a model key must use the same configuration.")
                    else:
                        config = AutoConfig.from_pretrained(spec.source, revision=spec.revision, trust_remote_code=False)
                        if config.model_type not in {"qwen2", "llama"}:
                            raise ValueError(f"Unsupported decoder adapter {config.model_type!r}.")
                        tokenizer = AutoTokenizer.from_pretrained(spec.source, revision=spec.revision, trust_remote_code=False)
                        with init_empty_weights(include_buffers=False):
                            skeleton = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16, attn_implementation="sdpa")
                        skeleton.tie_weights()
                        weight_bytes = sum(p.nbytes for p in skeleton.parameters())
                        largest = max(p.nbytes for p in skeleton.parameters())
                        entry = ModelEntry(spec, config, tokenizer, weight_bytes, largest)
                        # Reject impossible configurations before admitting any weights.
                        self._placement(entry, skeleton)
                        self.entries[spec.key] = entry
                        del skeleton
                    self.aliases[spec.id] = entry
                record_metrics("registry_load", self.capabilities(), self.metrics_path)
            except BaseException:
                self.unload()
                raise

    def model_ids(self):
        return list(self.aliases)

    def resolve(self, model_id):
        return RegistryModel(self, self.aliases[model_id], model_id)

    def _placement(self, entry, model):
        spec = entry.spec
        budget = spec.gpu_budget_bytes if spec.gpu_budget_bytes is not None else self.gpu_budget_bytes
        if not 0 < budget <= self.gpu_budget_bytes:
            raise CapacityError("Per-model GPU budget must fit the shared GPU budget.")
        gpu = DeviceBudget(str(self.monitor.device), self.monitor.placement.devices[0].total_bytes, budget)
        options = OffloadOptions(spec.offload_ratio, spec.cpu_layers, self.host_budget_bytes,
                                 transfers=self.transfer_options)
        state = plan(model, entry.config, options, gpu, min(spec.context_limit, entry.config.max_position_embeddings),
                     host_available_bytes=self.host_budget_bytes)
        # CPU master weights replace the planner's RAM-only weight subtotal.
        host_charge = entry.weight_bytes + state.host_required_bytes - state.resident_host_bytes
        if host_charge > self.host_budget_bytes:
            raise CapacityError(f"Shared RAM budget cannot admit {spec.id}.")
        return gpu, options, state, host_charge

    def _drop_gpu(self, entry):
        if entry.backend is None:
            return
        if entry.backend.offload_state.pipeline:
            entry.backend.offload_state.pipeline.close()
        elif self.resources is not None and self.resources.options.asynchronous:
            torch.cuda.current_stream(self.monitor.device).synchronize()
        else:
            torch.cuda.synchronize(self.monitor.device)
        entry.backend = None
        entry.gpu_charge = 0
        gc.collect()
        if self.resources is None or not self.resources.options.packed:
            torch.cuda.empty_cache()
        self.counters["gpu_evictions"] += 1
        record_metrics("gpu_eviction", {"model": asdict(entry.spec.key),
                                       "allocated_after_bytes": torch.cuda.memory_allocated(self.monitor.device)},
                       self.metrics_path)

    def _drop_host(self, entry):
        self._drop_gpu(entry)
        entry.host_model = None
        if entry.host_layers is not None:
            entry.host_layers.close()
            entry.host_layers = None
        gc.collect()
        self.counters["host_evictions"] += 1

    def _make_host_room(self, entry, required):
        while (sum(e.weight_bytes for e in self.entries.values() if e.host_model is not None)
               + required + self._pool_host_overhead() > self.host_budget_bytes):
            candidates = [e for e in self.entries.values() if e is not entry and e.host_model is not None]
            if not candidates:
                raise CapacityError("Host memory cannot admit the requested model and workspace.")
            self._drop_host(victim(candidates, self.policy, "host"))

    def _pool_host_overhead(self):
        if self.resources is None:
            return 0
        owned = sum(e.host_layers.pinned_weight_bytes for e in self.entries.values() if e.host_layers is not None)
        return self.resources.host_overhead_bytes - owned

    def _activate(self, entry, cancelled):
        started = perf_counter()
        before = dict(self.counters)
        gpu_hit = entry.backend is not None
        host_hit = entry.host_model is not None
        self.counters["gpu_hits" if gpu_hit else "gpu_misses"] += 1
        self.counters["host_hits" if host_hit else "host_misses"] += 1
        if self.policy == "on-demand":
            for other in self.entries.values():
                if other is not entry:
                    self._drop_gpu(other)
        h2d_bytes = 0
        activation_copy_ms = 0.0
        if not host_hit:
            # Include transient loading room and CPU request workspace.
            with init_empty_weights(include_buffers=False):
                skeleton = AutoModelForCausalLM.from_config(entry.config, dtype=torch.bfloat16, attn_implementation="sdpa")
            skeleton.tie_weights()
            _, _, placement, required = self._placement(entry, skeleton)
            targets = None
            if self.resources:
                entry.host_layers, targets = self.resources.prepare_host(skeleton, placement)
            del skeleton
            try:
                self._make_host_room(entry, required)
                if entry.host_layers is not None:
                    targets.update(entry.host_layers.materialize_pageable())
                model = load_cpu_model(entry.spec.source, entry.spec.revision, entry.config, targets)
            except BaseException:
                if entry.host_layers is not None:
                    entry.host_layers.close()
                    entry.host_layers = None
                raise
            if entry.host_layers is not None:
                entry.host_layers.bind(model)
            entry.host_model = model
            entry.disk_loads += 1
            self.counters["disk_loads"] += 1
        if cancelled.is_set():
            return None
        if entry.backend is None:
            gpu, options, state, host_required = self._placement(entry, entry.host_model)
            # Retained master weights plus this request's CPU workspace must fit.
            extra = host_required - entry.weight_bytes
            self._make_host_room(entry, extra)
            while sum(e.gpu_charge for e in self.entries.values()) + state.gpu_required_bytes > self.gpu_budget_bytes:
                candidates = [e for e in self.entries.values() if e is not entry and e.backend is not None]
                self._drop_gpu(victim(candidates, self.policy, "gpu"))
            if self.resources:
                from .transfers import staging_configuration
                size, slots, _ = staging_configuration(entry.host_model, state, gpu, self.transfer_options)
                free_budget = self.gpu_budget_bytes - sum(e.gpu_charge for e in self.entries.values()) - state.gpu_required_bytes
                self.resources.device_pool.trim(free_budget, size // 2, slots if self.transfer_options.packed else 0)
                self.resources.begin_switch()
            copy_started = perf_counter()
            backend = PyTorchBackend(entry.spec.key, entry.spec.source, entry.spec.context_limit,
                                      entry.spec.default_max_tokens, gpu.budget_bytes, self.metrics_path, options)
            try:
                backend.model, backend.offload_state = load_offloaded(
                    entry.spec.source, entry.spec.revision, gpu, entry.spec.context_limit, options, entry.host_model,
                    self.resources, entry.host_layers,
                )
                if self.resources and self.transfer_options.pinned:
                    switch_timing = self.resources.finish_switch()
                else:
                    switch_timing = None
                    torch.cuda.synchronize()
            except BaseException:
                backend.model = backend.offload_state = None
                gc.collect()
                torch.cuda.empty_cache()
                raise
            activation_copy_ms = (switch_timing["device_h2d_ms"] if switch_timing
                                  else backend.offload_state.copies.placement_h2d_ms)
            activation_build_ms = elapsed_ms(copy_started)
            backend.tokenizer = entry.tokenizer
            backend.context_limit = min(entry.spec.context_limit, entry.config.max_position_embeddings)
            backend.placement = ModelPlacement(entry.spec.key, (gpu, self.host))
            backend.gpu_name = self.monitor.gpu_name
            backend.compute_capability = self.monitor.compute_capability
            backend.nvml_device = self.monitor.nvml_device
            eos = backend.model.generation_config.eos_token_id
            backend.eos_ids = set(eos if isinstance(eos, list) else [eos])
            entry.backend = backend
            entry.gpu_charge = state.gpu_required_bytes
            h2d_bytes = backend.offload_state.copies.placement_h2d_bytes
            entry.gpu_restore_bytes = h2d_bytes
        else:
            state = entry.backend.offload_state
            self._make_host_room(entry, state.host_required_bytes - state.resident_host_bytes)
        self.clock += 1
        entry.hits += 1
        entry.gpu_last_used = entry.host_last_used = self.clock
        return {"model_switch_ms": elapsed_ms(started), "gpu_cache_hit": gpu_hit, "host_cache_hit": host_hit,
                "activation_h2d_weight_bytes": h2d_bytes, "activation_h2d_ms": activation_copy_ms,
                "activation_build_ms": activation_build_ms if not gpu_hit else 0.0,
                **({"switch_transfer": switch_timing} if not gpu_hit and switch_timing else {}),
                "policy": self.policy, "disk_loads_for_model": entry.disk_loads,
                **{key: self.counters[key] - before[key] for key in self.counters}}

    def generate(self, entry, prompt, options, trace, cancelled, emit):
        # Hold a lease through generation and cleanup. Every API caller uses this
        # lock, so an entry's tensors cannot be evicted while a kernel uses them.
        memory = MemorySampler(self.monitor._device_used)
        with self.lock:
            switch = None
            try:
                with memory:
                    if cancelled.is_set():
                        return GenerationResult("", "cancelled", {"prompt_tokens": len(prompt), "generated_tokens": 0}, [])
                    ready_started = perf_counter()
                    switch = self._activate(entry, cancelled)
                    if switch is None:
                        return GenerationResult("", "cancelled", {"prompt_tokens": len(prompt), "generated_tokens": 0}, [])
                    pipeline = entry.backend.offload_state.pipeline
                    if pipeline:
                        evictions = self.counters["gpu_evictions"]
                        slots, required = pipeline.request_budget(len(prompt), options.max_tokens)
                        while sum(e.gpu_charge for e in self.entries.values() if e is not entry) + required > self.gpu_budget_bytes:
                            candidates = [e for e in self.entries.values() if e is not entry and e.backend is not None]
                            self._drop_gpu(victim(candidates, self.policy, "gpu"))
                        free_budget = self.gpu_budget_bytes - sum(e.gpu_charge for e in self.entries.values() if e is not entry) - required
                        self.resources.device_pool.trim(free_budget, pipeline.stage_size // 2,
                                                        max(0, slots - len(pipeline.slots)) if pipeline.options.packed else 0)
                        pipeline.resize(slots)
                        entry.gpu_charge = required
                        switch["gpu_evictions"] += self.counters["gpu_evictions"] - evictions
                        switch["model_switch_ms"] = elapsed_ms(ready_started)
                    activation_peaks = self.monitor._allocator_stats()
                    result = entry.backend.generate(prompt, options, trace, cancelled, emit)
                    if self.resources and pipeline is None:
                        result.metrics["transfers"] = {
                            "copy_device_ms": 0.0, "exposed_copy_wait_ms": 0.0, "layer_compute_span_ms": 0.0,
                            "copy_compute_span_overlap_ms": 0.0, "wire_h2d_bytes": 0, "payload_h2d_bytes": 0,
                            "copy_operations": 0, "stage_allocation_ms": 0.0, "stage_allocations": 0,
                            "prefetch_requested": self.transfer_options.depth, "prefetch_capacity": 0,
                            "stage_buffer_count": 0, "steps": result.metrics["generated_tokens"],
                        }
                    for name, value in activation_peaks.items():
                        result.metrics[name] = max(result.metrics[name], value)
            except BaseException as exc:
                record_metrics("registry_cancelled" if cancelled.is_set() else "registry_failure", {
                    "request_id": trace.request_id, "model": asdict(entry.spec.key),
                    "run_id": trace.run_id, "agent_id": trace.agent_id, "residency": switch,
                    "status": "cancelled" if cancelled.is_set() else "failed", "error": str(exc),
                    "counters": dict(self.counters), **memory.peaks_dict(),
                }, self.metrics_path)
                if isinstance(exc, torch.OutOfMemoryError):
                    raise CapacityError("Shared CUDA memory budget exhausted during model activation.") from exc
                raise
            finally:
                gc.collect()
        result.metrics.update(memory.peaks_dict())
        result.metrics["residency"] = switch
        if self.resources:
            result.metrics["transfer_resources"] = self.resources.metrics()
        record_metrics("registry_request", result.metrics, self.metrics_path)
        return result

    def capabilities(self):
        return {"backend": "pytorch-registry", "policy": self.policy, "models": [
            {"id": alias, "key": asdict(e.spec.key), "architecture": e.config.model_type,
             "host_resident": e.host_model is not None, "gpu_resident": e.backend is not None}
            for alias, e in self.aliases.items()],
            "devices": [asdict(self.monitor.placement.devices[0]), asdict(self.host)],
            "runtime": {"torch": torch.__version__, "cuda": torch.version.cuda,
                        "transformers": transformers.__version__, "gpu": self.monitor.gpu_name,
                        "compute_capability": self.monitor.compute_capability},
            **({"transfer_options": asdict(self.transfer_options)} if self.transfer_options else {}),
            "counters": dict(self.counters)}

    def memory_stats(self):
        with self.lock:
            return {**self.monitor.memory_stats(),
                    **(self.resources.metrics() if self.resources else {}),
                    "host_weight_bytes": sum(e.weight_bytes for e in self.entries.values() if e.host_model is not None),
                    "admitted_gpu_bytes": sum(e.gpu_charge for e in self.entries.values())}

    def unload(self):
        with self.lock:
            for entry in self.entries.values():
                if entry.backend and entry.backend.offload_state.pipeline:
                    entry.backend.offload_state.pipeline.close()
                entry.backend = entry.host_model = None
                if entry.host_layers:
                    entry.host_layers.close()
                    entry.host_layers = None
            self.entries.clear()
            self.aliases.clear()
            gc.collect()
            if self.resources:
                self.resources.close()
                self.resources = None
            self.monitor.unload()


def registry_from_file(path, gpu_budget_bytes, host_budget_bytes, policy, metrics_path, transfers=None):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    specs = []
    for row in data["models"]:
        row = dict(row)
        row["cpu_layers"] = tuple(row.get("cpu_layers", []))
        row.setdefault("source", row["checkpoint"])
        specs.append(ModelSpec(**row))
    return ModelRegistry(specs, gpu_budget_bytes, host_budget_bytes, policy, metrics_path, transfers)
