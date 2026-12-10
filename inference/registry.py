"""Model registry with shared CPU/CUDA residency and speculative preparation."""
import gc
import json
from concurrent.futures import CancelledError, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Event, Lock, RLock, Timer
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
from .scheduling import GraphScheduler, SchedulerOptions
from .kv_cache import KVCacheManager, KVOptions
from .quantization import config_from_dict, prepare_model, build_variant, load_registered_variant, variant_directory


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
    quantization: object = None

    def __post_init__(self):
        object.__setattr__(self, "cpu_layers", tuple(self.cpu_layers))
        object.__setattr__(self, "quantization", config_from_dict(self.quantization))
        if self.quantization and self.cpu_layers:
            from dataclasses import replace
            object.__setattr__(self, "quantization", replace(self.quantization, overrides=(
                *self.quantization.overrides, *((f"model.layers.{i}.*", "bf16") for i in self.cpu_layers
                    if (f"model.layers.{i}.*", "bf16") not in self.quantization.overrides))))
        if self.precision not in {"bfloat16", "int8", "int4", "nf4", "mixed"}:
            raise ValueError("Unsupported weight precision.")
        if (self.precision != "bfloat16") != (self.quantization is not None):
            raise ValueError("Quantized precision requires explicit representation metadata.")
        if self.quantization and self.precision != "mixed" and self.quantization.bits != self.precision:
            raise ValueError("Declared precision must match the packed base representation.")

    @property
    def key(self):
        return ModelKey(self.checkpoint, self.revision, self.precision,
                        self.quantization.identity() if self.quantization else "")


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
    gpu_restore_ms: float = 0
    host_last_used: int = 0
    gpu_last_used: int = 0
    hits: int = 0
    disk_loads: int = 0
    host_layers: object = None
    template: object = None
    loading: object = None
    load_cancel: object = None
    quantization_metrics: object = None
    bf16_weight_bytes: int = 0
    host_load_ms: float = 0
    lifecycle: str = 'unloaded'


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

    def generate(self, prompt, options, trace, cancelled, emit=None, on_status=None):
        if self.registry.precision_policy and self.model_id in self.registry.precision_policy.config:
            with self.registry.lock:
                selected_at = perf_counter()
                entry, selection = self.registry.precision_policy.select(self.model_id, prompt, trace)
                selection["selection_overhead_ms"] = elapsed_ms(selected_at)
                selection.update(request_id=trace.request_id, run_id=trace.run_id, agent_id=trace.agent_id,
                                 agent_role=trace.agent_role, session_id=trace.session_id,
                                 invocation_id=trace.invocation_id, parent_invocation_id=trace.parent_invocation_id)
                record_metrics("precision_decision", selection, self.registry.metrics_path)
                result = self.registry.generate(entry, prompt, options, trace, cancelled, emit, on_status)
                if result.metrics.get("residency") is not None:
                    self.registry.precision_policy.record(self.model_id, trace, selection["selected_variant"])
                result.metrics["precision_selection"] = {**selection,
                    "variant_activation_ms": result.metrics.get("residency", {}).get("model_switch_ms", 0),
                    "precision_switch_ms": result.metrics.get("residency", {}).get("model_switch_ms", 0)
                    if selection["variant_changed"] else 0}
                record_metrics("precision_selection", result.metrics["precision_selection"], self.registry.metrics_path)
                return result
        return self.registry.generate(self.entry, prompt, options, trace, cancelled, emit, on_status)


class ModelRegistry:
    def __init__(self, specs, gpu_budget_bytes, host_budget_bytes, policy="lru", metrics_path=None, transfers=None,
                 scheduler_options=None, oracle=None, kv_options=None, attention_kernel="auto", adaptive=None):
        if policy not in {"on-demand", "lru", "lfu", "cost", "capacity", "graph", "graph-prefetch", "oracle"}:
            raise ValueError("Unsupported residency policy.")
        if policy == "oracle" and oracle is None:
            raise ValueError("The offline oracle requires an explicit controlled trace.")
        if not specs or len({s.id for s in specs}) != len(specs):
            raise ValueError("Model IDs must be nonempty and unique.")
        self.specs = specs
        self.gpu_budget_bytes, self.host_budget_bytes = gpu_budget_bytes, host_budget_bytes
        self.policy, self.metrics_path = policy, metrics_path
        self.transfer_options = transfers
        self.resources = None
        self.scheduler = GraphScheduler(self, scheduler_options or SchedulerOptions()) if policy.startswith("graph") else None
        self.oracle = oracle
        self.host_executor = None
        self.active_entry = None
        self.maintenance_timer = None
        self.timer_guard = Lock()
        self.closed = False
        self.kv_options = kv_options or KVOptions()
        if attention_kernel not in {"auto", "cudnn"}:
            raise ValueError("Unsupported SDPA kernel preference.")
        self.attention_kernel = attention_kernel
        self.adaptive_config, self.precision_policy = adaptive or {}, None
        self.kv_cache = None
        # Reservation hook for future jointly managed resources. No persistent KV state exists here.
        self.external_gpu_reserve_bytes = 0
        self.lock = RLock()
        self.entries, self.aliases = {}, {}
        self.clock = 0
        self.lifecycle_callback = None
        self.counters = {"gpu_hits": 0, "gpu_misses": 0, "host_hits": 0, "host_misses": 0,
                         "gpu_evictions": 0, "host_evictions": 0, "disk_loads": 0}
        self.monitor = PyTorchBackend(specs[0].key, specs[0].source, 4096, 512,
                                      gpu_budget_bytes, metrics_path)

    @property
    def external_gpu_reserve_bytes(self):
        return self._other_gpu_reserve_bytes + (self.kv_cache.gpu_bytes - self.kv_cache.reusable_admission_bytes
                                                if self.kv_cache else 0)

    @external_gpu_reserve_bytes.setter
    def external_gpu_reserve_bytes(self, value):
        self._other_gpu_reserve_bytes = value

    def load(self):
        with self.lock:
            if self.aliases:
                return
            self.closed = False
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
                if self.kv_options.enabled:
                    self.kv_cache = KVCacheManager(self, self.kv_options)
                tokenizers = {}
                for spec in self.specs:
                    if not spec.id or not spec.revision:
                        raise ValueError("Each model needs an ID and pinned revision.")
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
                        tokenizer_key = (spec.source, spec.revision)
                        if tokenizer_key not in tokenizers:
                            tokenizers[tokenizer_key] = AutoTokenizer.from_pretrained(
                                spec.source, revision=spec.revision, trust_remote_code=False)
                        tokenizer = tokenizers[tokenizer_key]
                        with init_empty_weights(include_buffers=False):
                            skeleton = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16, attn_implementation="sdpa")
                        skeleton.tie_weights()
                        bf16_weight_bytes = sum(p.nbytes for p in skeleton.parameters())
                        prepare_model(skeleton, spec.quantization)
                        weight_bytes = sum(p.nbytes for p in skeleton.parameters())
                        largest = max(p.nbytes for p in skeleton.parameters())
                        entry = ModelEntry(spec, config, tokenizer, weight_bytes, largest)
                        entry.bf16_weight_bytes = bf16_weight_bytes
                        # Reject impossible configurations before admitting any weights.
                        self._placement(entry, skeleton)
                        self.entries[spec.key] = entry
                        entry.template = skeleton
                        del skeleton
                    self.aliases[spec.id] = entry
                if self.adaptive_config:
                    from .precision import AdaptivePrecision
                    self.precision_policy = AdaptivePrecision(self, self.adaptive_config)
                record_metrics("registry_load", self.capabilities(), self.metrics_path)
            except BaseException:
                self.unload()
                raise

    def model_ids(self):
        return list(self.aliases)

    def lifecycle(self, entry, state):
        entry.lifecycle = state
        path = Path('.logs/model-lifecycle.json')
        path.parent.mkdir(exist_ok=True)
        data = {'models': [{'id': e.spec.id, 'state': e.lifecycle, 'disk_loads': e.disk_loads,
                           'host_resident': e.host_model is not None, 'gpu_resident': e.backend is not None}
                          for e in self.entries.values()], 'counters': dict(self.counters)}
        temporary = path.with_suffix('.tmp')
        try:
            temporary.write_text(json.dumps(data), encoding='utf-8')
            temporary.replace(path)
        except OSError:
            # A Windows reader may briefly hold the snapshot open. Lifecycle
            # telemetry must not turn a successful allocation into a failure.
            pass
        if self.lifecycle_callback:
            self.lifecycle_callback(state, f'{entry.spec.id}: {state.replace("_", " ")} ({entry.spec.precision})', entry.spec.id)

    def preload(self):
        """Prepare CPU masters once, without activating every model on CUDA."""
        with self.lock:
            for entry in self.entries.values():
                occupied = sum(e.weight_bytes for e in self.entries.values() if self._host_present(e))
                if occupied + entry.weight_bytes + self._pool_host_overhead() > self.host_budget_bytes:
                    self.lifecycle(entry, 'unloaded')
                    continue
                self._load_host(entry)
            record_metrics('host_preload', self.capabilities(), self.metrics_path)

    def resolve(self, model_id):
        return RegistryModel(self, self.aliases[model_id], model_id)

    def _victim(self, entries, tier, required=0):
        if tier == "gpu" and required and (self.scheduler or self.policy == "capacity"):
            incompatible = [e for e in entries if e.gpu_charge + required + self.external_gpu_reserve_bytes > self.gpu_budget_bytes]
            if incompatible:
                entries = incompatible
        if self.scheduler:
            return min(entries, key=lambda e: (self.scheduler.retention(e, tier),
                                               getattr(e, f"{tier}_last_used"), e.spec.id))
        return victim(entries, self.policy, tier)

    def _host_present(self, entry):
        return entry.host_model is not None or entry.loading is not None

    def _finish_host(self, entry, wait=False):
        future = entry.loading
        if future is None:
            return entry.host_model is not None
        if not wait and not future.done():
            return False
        try:
            model = future.result()
            if entry.load_cancel.is_set():
                raise CancelledError()
            entry.host_model = model
            if entry.host_layers:
                entry.host_layers.bind(model)
            entry.disk_loads += 1
            self.counters["disk_loads"] += 1
            self.lifecycle(entry, 'resident_in_ram')
            if self.scheduler:
                self.scheduler.totals["host_prefetch_completed"] += 1
            return True
        except Exception as exc:
            if entry.host_layers:
                entry.host_layers.close()
                entry.host_layers = None
            if self.scheduler:
                self.scheduler.totals["host_prefetch_cancelled" if isinstance(exc, CancelledError) else "host_prefetch_failed"] += 1
            return False
        finally:
            entry.loading = entry.load_cancel = None

    def _load_host(self, entry, speculative=False):
        if entry.host_model is not None:
            return True
        if entry.loading is not None:
            return self._finish_host(entry, wait=not speculative)
        self.lifecycle(entry, 'loading_from_disk')
        if speculative and entry.spec.quantization is not None and not (variant_directory(
                entry.spec.source, entry.spec.revision, entry.spec.quantization) / "manifest.json").is_file():
            # Variant construction needs CUDA scratch and must run under normal
            # admission, never in a concurrent disk-loader thread.
            self.scheduler.totals["skip_uncalibrated_variant_load"] += 1
            return False
        if speculative and not Path(entry.spec.source).is_dir():
            self.scheduler.totals["skip_uncached_checkpoint"] += 1
            return False
        if entry.template is not None:
            skeleton = deepcopy(entry.template)
        else:
            with init_empty_weights(include_buffers=False):
                skeleton = AutoModelForCausalLM.from_config(entry.config, dtype=torch.bfloat16, attn_implementation="sdpa")
            skeleton.tie_weights()
            prepare_model(skeleton, entry.spec.quantization)
        _, _, placement, required = self._placement(entry, skeleton)
        targets = None
        if self.resources:
            entry.host_layers, targets = self.resources.prepare_host(skeleton, placement)
        try:
            self._make_host_room(entry, required, speculative)
            if entry.host_layers:
                targets.update(entry.host_layers.materialize_pageable())
            if speculative:
                if self.host_executor is None:
                    self.host_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-host-loader")
                entry.load_cancel = Event()
                if entry.spec.quantization is None:
                    entry.loading = self.host_executor.submit(load_cpu_model, entry.spec.source, entry.spec.revision,
                                                             entry.config, targets, skeleton, entry.load_cancel)
                else:
                    directory = variant_directory(entry.spec.source, entry.spec.revision, entry.spec.quantization)
                    entry.quantization_metrics = {"quantization_ms": 0., "variant_cache_hit": True}
                    entry.loading = self.host_executor.submit(load_registered_variant, directory, skeleton,
                                                             entry.spec, targets, entry.load_cancel)
                self._ensure_maintenance()
                self.scheduler.totals["host_prefetch_started"] += 1
                return False
            if entry.spec.quantization is None:
                loaded_at = perf_counter()
                model = load_cpu_model(entry.spec.source, entry.spec.revision, entry.config, targets, skeleton)
                entry.host_load_ms = elapsed_ms(loaded_at)
            else:
                directory = variant_directory(entry.spec.source, entry.spec.revision, entry.spec.quantization)
                source_model = next((e.host_model for e in self.entries.values() if e.host_model is not None
                    and e.spec.checkpoint == entry.spec.checkpoint and e.spec.revision == entry.spec.revision
                    and e.spec.quantization is None), None)
                if not (directory / "manifest.json").is_file():
                    # Quantize bounded row tiles, admitting scratch jointly with
                    # existing GPU models and persistent KV state.
                    scratch = 64 * 1024**2 + max((min(m.out_features, 256) *
                        ((m.in_features + 1023) // 1024 * 1024) * 40 for m in skeleton.modules()
                        if hasattr(m, "bits")), default=0)
                    self._make_gpu_room(entry, scratch)
                    if self.resources:
                        self.resources.device_pool.trim(max(0, self.gpu_budget_bytes - scratch -
                            sum(e.gpu_charge for e in self.entries.values()) - self.external_gpu_reserve_bytes))
                directory, entry.quantization_metrics = build_variant(entry.spec.source, entry.spec.revision,
                    entry.spec.quantization, skeleton, source_model, device=self.monitor.device)
                loaded_at = perf_counter()
                model = load_registered_variant(directory, skeleton, entry.spec, targets)
                entry.host_load_ms = elapsed_ms(loaded_at)
        except BaseException:
            if entry.host_layers:
                entry.host_layers.close()
                entry.host_layers = None
            raise
        if entry.host_layers:
            entry.host_layers.bind(model)
        entry.host_model = model
        entry.disk_loads += 1
        self.counters["disk_loads"] += 1
        self.lifecycle(entry, 'resident_in_ram')
        return True

    def prepare_host_speculative(self, entry):
        try:
            return self._load_host(entry, speculative=True)
        except CapacityError:
            self.scheduler.totals["skip_host_capacity"] += 1
            return False

    def _cancel_host_prefetches(self, except_key=None, wait=False):
        for entry in self.entries.values():
            if entry.loading is not None and entry.spec.key != except_key:
                entry.load_cancel.set()
                if wait:
                    self._finish_host(entry, wait=True)

    def _poll_host_prefetches(self):
        for entry in self.entries.values():
            if entry.loading is not None:
                self._finish_host(entry)

    def _ensure_maintenance(self):
        with self.timer_guard:
            if self.maintenance_timer is None and not self.closed:
                timer = Timer(1, self._maintain)
                timer.daemon = True
                self.maintenance_timer = timer
                timer.start()

    def _maintain(self):
        with self.timer_guard:
            self.maintenance_timer = None
        if self.closed:
            return
        if self.lock.acquire(blocking=False):
            try:
                self._poll_host_prefetches()
                if self.scheduler:
                    self.scheduler.expire()
                pending = any(e.loading for e in self.entries.values()) or (self.scheduler and self.scheduler.partial)
            finally:
                self.lock.release()
        else:
            pending = True
        if not self.closed and pending:
            self._ensure_maintenance()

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
        self.lifecycle(entry, 'resident_in_ram' if entry.host_model is not None else 'unloaded')
        gc.collect()
        if self.resources is None or not self.resources.options.packed:
            torch.cuda.empty_cache()
        self.counters["gpu_evictions"] += 1
        record_metrics("gpu_eviction", {"model": asdict(entry.spec.key),
                                       "allocated_after_bytes": torch.cuda.memory_allocated(self.monitor.device)},
                       self.metrics_path)

    def _drop_host(self, entry):
        if self.scheduler:
            self.scheduler.candidates.pop(entry.spec.key, None)
        if self.scheduler and self.scheduler.partial and self.scheduler.partial.key == entry.spec.key:
            self.scheduler.discard("host_eviction")
        if entry.loading is not None:
            entry.load_cancel.set()
            self._finish_host(entry, wait=True)
        self._drop_gpu(entry)
        entry.host_model = None
        self.lifecycle(entry, 'unloaded')
        if entry.host_layers is not None:
            entry.host_layers.close()
            entry.host_layers = None
        gc.collect()
        self.counters["host_evictions"] += 1

    def _make_host_room(self, entry, required, speculative=False):
        while (sum(e.weight_bytes for e in self.entries.values() if self._host_present(e))
               + required + self._pool_host_overhead()
               + (self.kv_cache.pageable_host_bytes if self.kv_cache else 0) > self.host_budget_bytes):
            if self.kv_cache and self.kv_cache.pageable_host_bytes and self.kv_cache.entries:
                self.kv_cache.evict(self.kv_cache.victim())
                self.kv_cache.pool.trim(0, 0, wait=True)
                continue
            candidates = [e for e in self.entries.values() if e is not entry and e is not self.active_entry and self._host_present(e)]
            if not candidates or speculative:
                raise CapacityError("Host memory cannot admit the requested model and workspace.")
            self._drop_host(self._victim(candidates, "host"))

    def _pool_host_overhead(self):
        kv_pool = (self.kv_cache.local_pinned_pool.reserved_bytes
                   if self.kv_cache and self.kv_cache.local_pinned_pool else 0)
        if self.resources is None:
            return kv_pool
        owned = sum(e.host_layers.pinned_weight_bytes for e in self.entries.values() if e.host_layers is not None)
        return self.resources.host_overhead_bytes - owned + kv_pool

    def _make_gpu_room(self, entry, required):
        """Admit weights, active KV/workspace, retained KV and graph staging jointly."""
        while (sum(e.gpu_charge for e in self.entries.values() if e is not entry) + required
               + self.external_gpu_reserve_bytes > self.gpu_budget_bytes):
            candidates = [e for e in self.entries.values() if e is not entry and e.backend is not None]
            mandatory = [e for e in candidates if e.gpu_charge + required + self._other_gpu_reserve_bytes > self.gpu_budget_bytes]
            if mandatory:
                self._drop_gpu(self._victim(mandatory, "gpu", required))
                continue
            if self.kv_cache and self.kv_cache.gpu_bytes:
                kv = self.kv_cache
                kv.pool.trim(0, kv.options.pool_bytes, wait=True)
                if (sum(e.gpu_charge for e in self.entries.values() if e is not entry) + required
                        + self.external_gpu_reserve_bytes <= self.gpu_budget_bytes):
                    break
                victim_entry = self._victim(candidates, "gpu", required) if candidates else None
                if kv.options.joint and victim_entry and any(b.tensor.is_cuda for b in kv.blocks.values()):
                    prefix = kv.entries[kv.victim("gpu")]
                    kv_bytes = kv.prefix_bytes(prefix, len(prefix.tokens))
                    kv_penalty = min(kv.prefill_rate.get(prefix.signature, .05) * len(prefix.tokens),
                                     2 * kv_bytes / kv.bandwidth)
                    weight_penalty = victim_entry.gpu_restore_ms or victim_entry.gpu_restore_bytes / kv.bandwidth
                    if weight_penalty / max(1, victim_entry.gpu_charge) < kv_penalty / max(1, kv_bytes):
                        self._drop_gpu(victim_entry)
                        kv.totals["joint_weight_evictions"] += 1
                        continue
                kv.make_gpu_room(sum(e.gpu_charge for e in self.entries.values() if e is not entry) + required)
                continue
            if not candidates:
                raise CapacityError("GPU reservations cannot admit weights, KV and workspace.")
            self._drop_gpu(self._victim(candidates, "gpu", required))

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
        if entry.loading is not None:
            self._finish_host(entry, wait=True)
        if entry.host_model is None:
            self._load_host(entry)
        if cancelled.is_set():
            return None
        if entry.backend is None:
            # A packed weight slab needs contiguous allocator segments. Idle
            # transfer/KV pools are live allocations, not merely cached bytes.
            # Release only idle pools here; prepared host masters stay intact.
            if self.resources:
                self.resources.device_pool.trim(0)
            if self.kv_cache:
                self.kv_cache.collect()
                self.kv_cache.pool.trim(0, 0, wait=True)
            torch.cuda.synchronize(self.monitor.device)
            gc.collect()
            torch.cuda.empty_cache()
            gpu, options, state, host_required = self._placement(entry, entry.host_model)
            # Retained master weights plus this request's CPU workspace must fit.
            extra = host_required - entry.weight_bytes
            self._make_host_room(entry, extra)
            # Native allocator segments containing thousands of retained KV
            # blocks can strand enough free bytes to prevent a large embedding
            # allocation. Reserve an activation-only allocation margin, release
            # idle stages, and gather fewer scattered KV blocks before switching.
            allocation_margin = (min(entry.largest_tensor_bytes, 512 * 1024**2)
                                 if self.kv_cache and torch.cuda.memory.get_allocator_backend() == "native" else 0)
            admitted = min(self.gpu_budget_bytes, state.gpu_required_bytes + allocation_margin)
            pending = (self.scheduler.partial if self.scheduler and self.scheduler.partial
                       and self.scheduler.partial.key == entry.spec.key else None)
            # Promotion copies the speculative tensors into the resident slab;
            # both allocations remain live until the switch event completes.
            if pending:
                admitted += pending.bytes
            self._make_gpu_room(entry, admitted)
            partial = self.scheduler.take(entry) if self.scheduler else None
            if self.resources:
                from .transfers import staging_configuration
                size, slots, _ = staging_configuration(entry.host_model, state, gpu, self.transfer_options)
                free_budget = (self.gpu_budget_bytes - sum(e.gpu_charge for e in self.entries.values())
                               - admitted - self.external_gpu_reserve_bytes)
                self.resources.device_pool.trim(free_budget, size // 2, slots if self.transfer_options.packed else 0)
                self.resources.begin_switch()
            # Eviction can return additional slabs to the allocator.
            torch.cuda.empty_cache()
            self.lifecycle(entry, 'transferring_to_gpu')
            copy_started = perf_counter()
            backend = PyTorchBackend(entry.spec.key, entry.spec.source, entry.spec.context_limit,
                                      entry.spec.default_max_tokens, gpu.budget_bytes, self.metrics_path, options)
            try:
                backend.model, backend.offload_state = load_offloaded(
                    entry.spec.source, entry.spec.revision, gpu, entry.spec.context_limit, options, entry.host_model,
                    self.resources, entry.host_layers, partial.weights if partial else None,
                )
                if self.resources and self.transfer_options.pinned:
                    switch_timing = self.resources.finish_switch()
                else:
                    switch_timing = None
                    torch.cuda.synchronize()
            except BaseException:
                if partial:
                    self.resources.copy_stream.synchronize()
                    if self.scheduler.stream:
                        self.scheduler.stream.synchronize()
                    self.scheduler.discard("activation_failure", partial)
                backend.model = backend.offload_state = None
                gc.collect()
                torch.cuda.empty_cache()
                raise
            activation_copy_ms = (switch_timing["device_h2d_ms"] if switch_timing
                                  else backend.offload_state.copies.placement_h2d_ms)
            activation_build_ms = elapsed_ms(copy_started)
            prefetched_bytes, prefetch_wait_ms = self.scheduler.consumed(partial) if self.scheduler else (0, 0.)
            backend.tokenizer = entry.tokenizer
            backend.context_limit = min(entry.spec.context_limit, entry.config.max_position_embeddings)
            backend.placement = ModelPlacement(entry.spec.key, (gpu, self.host))
            backend.gpu_name = self.monitor.gpu_name
            backend.compute_capability = self.monitor.compute_capability
            backend.nvml_device = self.monitor.nvml_device
            backend.attention_kernel = self.attention_kernel
            backend.kv_manager = self.kv_cache
            eos = backend.model.generation_config.eos_token_id
            backend.eos_ids = set(eos if isinstance(eos, list) else [eos])
            entry.backend = backend
            entry.gpu_charge = state.gpu_required_bytes
            self.lifecycle(entry, 'resident_in_gpu')
            h2d_bytes = backend.offload_state.copies.placement_h2d_bytes
            entry.gpu_restore_bytes = h2d_bytes + prefetched_bytes
            restore_ms = activation_build_ms + (prefetched_bytes / self.scheduler.bandwidth if self.scheduler else 0.)
            entry.gpu_restore_ms = .8 * entry.gpu_restore_ms + .2 * restore_ms if entry.gpu_restore_ms else restore_ms
        else:
            state = entry.backend.offload_state
            self._make_host_room(entry, state.host_required_bytes - state.resident_host_bytes)
        self.clock += 1
        entry.hits += 1
        entry.gpu_last_used = entry.host_last_used = self.clock
        return {"model_switch_ms": elapsed_ms(started), "gpu_cache_hit": gpu_hit, "host_cache_hit": host_hit,
                "weight_bytes": entry.weight_bytes, "quantization": entry.quantization_metrics,
                "host_model_load_ms": entry.host_load_ms if not host_hit else 0.,
                "bf16_weight_bytes": entry.bf16_weight_bytes,
                "compression_ratio": entry.bf16_weight_bytes / entry.weight_bytes,
                "activation_h2d_weight_bytes": h2d_bytes, "activation_h2d_ms": activation_copy_ms,
                "activation_build_ms": activation_build_ms if not gpu_hit else 0.0,
                "prefetched_weight_bytes": prefetched_bytes if not gpu_hit else 0,
                "prefetch_wait_ms": prefetch_wait_ms if not gpu_hit else 0.,
                **({"switch_transfer": switch_timing} if not gpu_hit and switch_timing else {}),
                "policy": self.policy, "disk_loads_for_model": entry.disk_loads,
                **{key: self.counters[key] - before[key] for key in self.counters}}

    def generate(self, entry, prompt, options, trace, cancelled, emit, on_status=None):
        # Hold a lease through generation and cleanup. Every API caller uses this
        # lock, so an entry's tensors cannot be evicted while a kernel uses them.
        memory = MemorySampler(self.monitor._device_used)
        with self.lock:
            self.lifecycle_callback = on_status
            switch = None
            result = None
            graph_metrics = None
            self.active_entry = entry
            try:
                with memory:
                    if cancelled.is_set():
                        if self.scheduler:
                            self.scheduler.discard("cancelled")
                            self._cancel_host_prefetches(wait=True)
                        return GenerationResult("", "cancelled", {"prompt_tokens": len(prompt), "generated_tokens": 0}, [])
                    if self.scheduler:
                        if self.precision_policy:
                            self.precision_policy.successors(trace)
                        self._poll_host_prefetches()
                        self._cancel_host_prefetches(except_key=entry.spec.key)
                        self.scheduler.begin(trace, entry)
                    if self.oracle is not None:
                        desired = self.oracle.select(entry.spec.id, {e.spec.id for e in self.entries.values() if e.backend})
                        for other in self.entries.values():
                            if other.backend and other.spec.id not in desired:
                                self._drop_gpu(other)
                    ready_started = perf_counter()
                    if self.kv_cache:
                        self.kv_cache.admit_request(entry, prompt, options)
                    self.lifecycle(entry, 'resident_in_gpu' if entry.backend else 'resident_in_ram' if entry.host_model else 'unloaded')
                    switch = self._activate(entry, cancelled)
                    if switch is None:
                        return GenerationResult("", "cancelled", {"prompt_tokens": len(prompt), "generated_tokens": 0}, [])
                    if on_status:
                        on_status('generating', f'Model ready: {entry.spec.id}. Generating answer…')
                    evictions = self.counters["gpu_evictions"]
                    pipeline = entry.backend.offload_state.pipeline
                    state = entry.backend.offload_state
                    workspace = entry.backend.request_workspace_bytes(len(prompt))
                    guard = (min(entry.largest_tensor_bytes, 256 * 1024**2)
                             if entry.largest_tensor_bytes >= 16 * 1024**2
                             and torch.cuda.memory.get_allocator_backend() == "native" else 0)
                    query_tokens = len(prompt)
                    padded = (min(entry.backend.context_limit, self.kv_cache.capacity(len(prompt) + options.max_tokens)) - options.max_tokens
                              if self.kv_cache else len(prompt))
                    reusable = self.kv_cache.gpu_prefix_tokens(entry.backend, prompt) if self.kv_cache else 0
                    if reusable:
                        queries = len(prompt) - reusable
                        smaller_workspace = entry.backend.request_workspace_bytes(queries)
                        smaller_required = (pipeline.request_budget(padded, options.max_tokens, smaller_workspace, queries)[1]
                            if pipeline else state.gpu_required_bytes + max(0, smaller_workspace - state.execution_workspace_bytes))
                        occupied = sum(e.gpu_charge for e in self.entries.values() if e is not entry)
                        # No eviction may invalidate this prediction. Otherwise
                        # reserve a full prefill, which remains safe after eviction.
                        if occupied + smaller_required + guard + self.external_gpu_reserve_bytes <= self.gpu_budget_bytes:
                            workspace, query_tokens = smaller_workspace, queries
                    if pipeline:
                        slots, required = pipeline.request_budget(padded, options.max_tokens, workspace, query_tokens)
                        self._make_gpu_room(entry, required + guard)
                        free_budget = (self.gpu_budget_bytes - sum(e.gpu_charge for e in self.entries.values() if e is not entry)
                                       - required - guard - self.external_gpu_reserve_bytes)
                        self.resources.device_pool.trim(free_budget, pipeline.stage_size // 2,
                                                        max(0, slots - len(pipeline.slots)) if pipeline.options.packed else 0)
                        pipeline.resize(slots)
                        entry.gpu_charge = required + guard
                    else:
                        required = state.gpu_required_bytes + max(0, workspace - state.execution_workspace_bytes)
                        self._make_gpu_room(entry, required + guard)
                        entry.gpu_charge = required + guard
                    switch["execution_workspace_bytes"] = workspace
                    switch["extra_shared_workspace_bytes"] = max(0, workspace - state.execution_workspace_bytes)
                    switch["allocator_guard_bytes"] = guard
                    switch["admitted_prefill_query_tokens"] = query_tokens
                    if self.resources:
                        # resize() can return slots to the free pool. They are
                        # no longer in the model's charge and must not consume
                        # request workspace or the allocator's rounding margin.
                        idle_budget = (self.gpu_budget_bytes - sum(e.gpu_charge for e in self.entries.values())
                                       - self.external_gpu_reserve_bytes - 256 * 1024**2)
                        self.resources.device_pool.trim(max(0, idle_budget))
                    switch["gpu_evictions"] += self.counters["gpu_evictions"] - evictions
                    switch["model_switch_ms"] = elapsed_ms(ready_started)
                    activation_peaks = self.monitor._allocator_stats()
                    observer = (lambda tokens, ms, done: self.scheduler.observe(entry, options, tokens, ms, done)) if self.scheduler and trace.successors else None
                    result = entry.backend.generate(prompt, options, trace, cancelled, emit, on_token=observer)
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
                if self.scheduler and self.scheduler.trace is trace:
                    graph_metrics = self.scheduler.finish(entry, result, cancelled.is_set() or result is None)
                if self.kv_cache:
                    self.kv_cache.admission_layout = None
                    if self.kv_options.joint and result is not None and entry.backend:
                        state = entry.backend.offload_state
                        pipeline = state.pipeline
                        # Idle models retain weights and live staging slots. KV,
                        # request workspace and free KV buffers have separate owners.
                        entry.gpu_charge = state.resident_gpu_bytes + (
                            pipeline.stage_size * len(pipeline.slots) if pipeline else state.staging_bytes)
                self.active_entry = None
                self.lifecycle_callback = None
                if result is None or cancelled.is_set():
                    # Failed/cancelled invocations own no reusable active GPU
                    # state. Preserve CPU masters, reclaim their device view.
                    self._drop_gpu(entry)
                    self.lifecycle(entry, 'resident_in_ram' if entry.host_model else 'unloaded')
                    if self.resources:
                        self.resources.device_pool.trim(0)
                    if self.kv_cache:
                        self.kv_cache.collect()
                        self.kv_cache.pool.trim(0, 0, wait=True)
                    gc.collect()
                    torch.cuda.empty_cache()
                gc.collect()
        result.metrics.update(memory.peaks_dict())
        result.metrics["residency"] = switch
        if self.resources:
            result.metrics["transfer_resources"] = self.resources.metrics()
        if graph_metrics is not None:
            result.metrics["graph_scheduler"] = graph_metrics
        record_metrics("registry_request", result.metrics, self.metrics_path)
        return result

    def capabilities(self):
        return {"backend": "pytorch-registry", "policy": self.policy, "attention_kernel": self.attention_kernel, "models": [
            {"id": alias, "key": asdict(e.spec.key), "architecture": e.config.model_type, "weight_bytes": e.weight_bytes,
             "bf16_weight_bytes": e.bf16_weight_bytes, "compression_ratio": e.bf16_weight_bytes / e.weight_bytes,
             "host_resident": e.host_model is not None, "gpu_resident": e.backend is not None,
             "lifecycle": e.lifecycle, "disk_loads": e.disk_loads, "context_limit": e.spec.context_limit}
            for alias, e in self.aliases.items()],
            "devices": [asdict(self.monitor.placement.devices[0]), asdict(self.host)],
            "runtime": {"torch": torch.__version__, "cuda": torch.version.cuda,
                        "transformers": transformers.__version__, "gpu": self.monitor.gpu_name,
                        "cuda_allocator": torch.cuda.memory.get_allocator_backend(),
                        "compute_capability": self.monitor.compute_capability},
            **({"transfer_options": asdict(self.transfer_options)} if self.transfer_options else {}),
            **({"scheduler_options": asdict(self.scheduler.options)} if self.scheduler else {}),
            "kv_options": asdict(self.kv_options),
            "adaptive_precision": self.adaptive_config,
            "counters": dict(self.counters)}

    def memory_stats(self):
        with self.lock:
            self._poll_host_prefetches()
            return {**self.monitor.memory_stats(),
                    **(self.resources.metrics() if self.resources else {}),
                    "host_weight_bytes": sum(e.weight_bytes for e in self.entries.values() if self._host_present(e)),
                    "admitted_gpu_bytes": sum(e.gpu_charge for e in self.entries.values()),
                    "active_invocations": sum(e.backend.kv_request is not None for e in self.entries.values() if e.backend),
                    **({"kv_cache": {**self.kv_cache.metrics(include_entries=True), "totals": dict(self.kv_cache.totals)}} if self.kv_cache else {}),
                    **({"speculative_gpu_bytes": self.scheduler.allocated_bytes,
                        "graph_scheduler": dict(self.scheduler.totals)} if self.scheduler else {})}

    def release_invocation(self, invocation_id, session_id, status):
        with self.lock:
            if self.precision_policy:
                for key in list(self.precision_policy.previous):
                    if key[0] == invocation_id:
                        del self.precision_policy.previous[key]
            if self.kv_cache:
                for key, prefix in list(self.kv_cache.entries.items()):
                    if session_id and prefix.session == session_id:
                        if status == 'completed':
                            prefix.session = None  # reusable immutable cache, no invocation owner
                        else:
                            self.kv_cache.evict(key)
                self.kv_cache.collect()
                self.kv_cache.pool.trim(0, self.kv_options.pool_bytes, wait=True)
            if status != 'completed':
                if self.scheduler and self.scheduler.trace and self.scheduler.trace.invocation_id == invocation_id:
                    self.scheduler.discard('invocation_failed')
                if self.resources:
                    self.resources.device_pool.trim(0)
                torch.cuda.synchronize(self.monitor.device)
                gc.collect()
                torch.cuda.empty_cache()
            return {'released': True, 'invocation_id': invocation_id}

    def unload(self):
        with self.lock:
            self.closed = True
            with self.timer_guard:
                if self.maintenance_timer:
                    self.maintenance_timer.cancel()
                    self.maintenance_timer = None
            if self.scheduler:
                self.scheduler.discard("unload")
            if self.kv_cache:
                self.kv_cache.close()
                self.kv_cache = None
            self._cancel_host_prefetches(wait=True)
            if self.host_executor:
                self.host_executor.shutdown(wait=True, cancel_futures=True)
                self.host_executor = None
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


def registry_from_file(path, gpu_budget_bytes, host_budget_bytes, policy, metrics_path, transfers=None,
                       scheduler_options=None, oracle=None, kv_options=None, attention_kernel="auto", context_limits=None):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    specs = []
    for row in data["models"]:
        row = dict(row)
        if context_limits and row['id'] in context_limits:
            row['context_limit'] = int(context_limits[row['id']])
        row["cpu_layers"] = tuple(row.get("cpu_layers", []))
        row.setdefault("source", row["checkpoint"])
        specs.append(ModelSpec(**row))
    return ModelRegistry(specs, gpu_budget_bytes, host_budget_bytes, policy, metrics_path, transfers, scheduler_options, oracle,
                         kv_options, attention_kernel, data.get("adaptive"))
