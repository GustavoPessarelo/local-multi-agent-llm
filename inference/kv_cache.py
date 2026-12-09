"""Immutable prefix blocks and writable, pooled Transformers attention caches.

SDPA consumes contiguous attention tensors, so retained blocks are gathered into
a private request buffer. This is block storage, not a paged attention kernel.
Only batch-one, full causal attention starting at position zero is admitted.
"""
from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass
import hashlib
import json
import struct
from time import perf_counter

import torch
import transformers
from transformers import Cache, DynamicCache
from transformers.cache_utils import DynamicLayer
from .transfers import PinnedPool


@dataclass(frozen=True)
class KVOptions:
    enabled: bool = False
    gpu_bytes: int = 512 * 1024**2
    host_bytes: int = 1024 * 1024**2
    residency: str = "auto"
    policy: str = "cost"
    pooled: bool = True
    block_tokens: int = 128
    max_entries: int = 128
    pool_bytes: int = 256 * 1024**2
    joint: bool = True
    minimum_prefix_tokens: int = 64
    pack_restores: bool = False

    def __post_init__(self):
        if (min(self.gpu_bytes, self.host_bytes, self.pool_bytes) < 0 or min(self.block_tokens, self.minimum_prefix_tokens) < 1
                or not 1 <= self.max_entries <= 4096 or self.residency not in {"gpu", "cpu", "auto"}
                or self.policy not in {"lru", "cost"}):
            raise ValueError("Invalid KV cache budgets or policy.")


def identity(backend):
    config = backend.model.config
    if (config.model_type not in {"qwen2", "llama"} or getattr(config, "use_sliding_window", False)
            or any(t != "full_attention" for t in getattr(config, "layer_types", None) or [])
            or (getattr(config, "rope_scaling", None) or {}).get("rope_type") in {"dynamic", "longrope"}):
        return None
    semantics = {name: getattr(config, name, None) for name in (
        "model_type", "num_hidden_layers", "num_key_value_heads", "num_attention_heads", "hidden_size",
        "head_dim", "rope_theta", "rope_scaling", "max_position_embeddings", "sliding_window")}
    semantics.update(model=asdict(backend.key), attention=backend.attention, kernel=backend.attention_kernel,
                     positions="absolute-zero-contiguous",
                     mask="full-causal-batch-one", dtype="bfloat16", cache_format=1,
                     execution=[p.execution_device for p in backend.offload_state.layers] if backend.offload_state else
                     [str(backend.device)] * config.num_hidden_layers,
                     torch=torch.__version__, transformers=transformers.__version__,
                     matmul_precision=torch.get_float32_matmul_precision(),
                     tf32=torch.backends.cuda.matmul.allow_tf32)
    return hashlib.sha256(json.dumps(semantics, sort_keys=True).encode()).digest()


class BufferPool:
    def __init__(self, limit):
        self.limit, self.free = limit, []
        self.stats = Counter()

    @property
    def gpu_bytes(self):
        return sum(t.nbytes for t, _ in self.free if t.is_cuda)

    @property
    def host_bytes(self):
        return sum(t.nbytes for t, _ in self.free if not t.is_cuda)

    def trim(self, gpu_limit=0, host_limit=0, wait=False):
        kept, used = [], Counter()
        for tensor, ready in self.free:
            device = "gpu" if tensor.is_cuda else "cpu"
            limit = gpu_limit if tensor.is_cuda else host_limit
            if ready is not None and not ready.query():
                if wait:
                    ready.synchronize()
                else:
                    kept.append((tensor, ready))
                    used[device] += tensor.nbytes
                    continue
            if used[device] + tensor.nbytes <= limit:
                kept.append((tensor, None))
                used[device] += tensor.nbytes
        self.free = kept

    def acquire(self, elements, device):
        device = torch.device(device)
        for index, (tensor, ready) in enumerate(self.free):
            if tensor.numel() == elements and tensor.device == device and (ready is None or ready.query()):
                self.stats["buffer_reuses"] += 1
                return self.free.pop(index)[0]
        started = perf_counter()
        tensor = torch.empty(elements, dtype=torch.bfloat16, device=device)
        self.stats["buffer_allocations"] += 1
        self.stats["allocation_ms"] += (perf_counter() - started) * 1000
        return tensor

    def release(self, tensor, ready=None):
        self.free.append((tensor, ready))
        self.trim(self.limit, self.limit)


class BufferedLayer(DynamicLayer):
    """Append into a request-private buffer; expose only initialized positions."""
    def __init__(self, pool, heads, head_dim, capacity, device):
        super().__init__()
        self.flat = pool.acquire(2 * heads * capacity * head_dim, device)
        self.storage = self.flat.view(2, 1, heads, capacity, head_dim)
        self.length = 0
        self.keys, self.values = self.storage[0, :, :, :0], self.storage[1, :, :, :0]
        self.is_initialized = True

    def set_length(self, length):
        self.length = length
        self.keys = self.storage[0, :, :, :length]
        self.values = self.storage[1, :, :, :length]

    def update(self, key_states, value_states, cache_kwargs=None):
        end = self.length + key_states.shape[-2]
        if end > self.storage.shape[-2]:
            raise ValueError("KV buffer exceeded its admitted request capacity.")
        self.storage[0, :, :, self.length:end].copy_(key_states)
        self.storage[1, :, :, self.length:end].copy_(value_states)
        self.set_length(end)
        return self.keys, self.values

    def get_seq_length(self):
        return self.length


@dataclass
class Block:
    tensor: object
    lease: object = None
    ready: object = None
    references: int = 0


@dataclass
class Prefix:
    signature: bytes
    model_key: object
    tokens: tuple
    blocks: tuple
    session: str | None
    touched: int
    compute_ms: float
    hits: int = 0


class KVRequest:
    def __init__(self, manager, backend, prompt, options, trace):
        self.manager, self.backend = manager, backend
        self.signature = identity(backend)
        self.trace, self.tokens = trace, []
        self.metrics = Counter(requests=1, prompt_tokens=len(prompt))
        self.events = []
        self.reused = 0
        started = perf_counter()
        match, length = manager.lookup(self.signature, prompt)
        self.metrics["matched_tokens"] = length
        if length < manager.options.minimum_prefix_tokens:
            match, length = None, 0
            self.metrics["skip_short_prefix"] += 1
        if match and length:
            cpu_bytes = manager.prefix_bytes(match, length, cpu_only=True)
            copies = manager.restore_operations(match, length, backend, len(prompt) + options.max_tokens)
            restore_ms = cpu_bytes / manager.bandwidth + manager.restore_operation_ms * copies
            recompute_ms = manager.prefill_rate.get(self.signature, .05) * length
            self.metrics["predicted_restore_ms"] = restore_ms
            self.metrics["predicted_recompute_ms"] = recompute_ms
            if manager.options.policy == "cost" and cpu_bytes and restore_ms >= recompute_ms:
                self.metrics["recompute_decisions"] += 1
                match, length = None, 0
            else:
                self.reused = length
                match.hits += 1
                manager.clock += 1
                match.touched = manager.clock
                self.metrics["hits"] += 1
        self.metrics["reused_tokens"] = self.reused
        self.metrics["misses"] = int(not self.reused)
        self.metrics["estimated_avoided_prefill_ms"] = manager.prefill_rate.get(self.signature, .05) * self.reused
        config = backend.model.config
        devices = ([p.execution_device for p in backend.offload_state.layers] if backend.offload_state else
                   [str(backend.device)] * config.num_hidden_layers)
        if manager.options.pooled:
            capacity = min(backend.context_limit, manager.capacity(len(prompt) + options.max_tokens))
            self.cache = Cache(layers=[BufferedLayer(manager.pool, config.num_key_value_heads,
                getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads,
                capacity, device) for device in devices])
        else:
            self.cache = DynamicCache(config=config)
        if self.reused:
            self.restore(match, devices)
        self.tokens = list(prompt[:self.reused])
        self.metrics["prepare_ms"] = (perf_counter() - started) * 1000

    def restore(self, prefix, devices):
        manager = self.manager
        started = perf_counter()
        for layer_index, layer in enumerate(self.cache.layers):
            if self.restore_packed_layer(prefix, layer_index, layer):
                continue
            parts = []
            for block_index, keys in enumerate(prefix.blocks):
                begin = block_index * manager.options.block_tokens
                count = min(self.reused - begin, len(prefix.tokens) - begin, manager.options.block_tokens)
                if count <= 0:
                    break
                block = manager.blocks[keys[layer_index]]
                if isinstance(layer, BufferedLayer):
                    destination = layer.storage[:, 0, :, begin:begin + count]
                else:
                    shape = list(block.tensor.shape)
                    shape[-2] = count
                    destination = torch.empty(shape, dtype=torch.bfloat16, device=devices[layer_index])
                    parts.append(destination)
                used = manager.copy(block.tensor[..., :count, :], destination, self.events, block.ready, restore=True)
                if used is not None:
                    block.ready = used  # Protect host leases through their last read too.
            if isinstance(layer, BufferedLayer):
                layer.set_length(self.reused)
            else:
                packed = torch.cat(parts, dim=-2)
                layer.keys, layer.values = packed[0:1], packed[1:2]
                layer.is_initialized = True
                layer.dtype, layer.device = packed.dtype, packed.device
        self.metrics["restore_submit_ms"] = (perf_counter() - started) * 1000
        operations = sum(direction != "restore_wait" for _, _, direction, _ in self.events)
        if operations:
            measured = self.metrics["restore_submit_ms"] / operations
            manager.restore_operation_ms = .7 * manager.restore_operation_ms + .3 * measured

    def restore_packed_layer(self, prefix, index, layer):
        manager = self.manager
        resources = manager.registry.resources
        if (not manager.options.pack_restores or not isinstance(layer, BufferedLayer) or not layer.flat.is_cuda
                or resources is None or not resources.host_stages
                or layer.flat.nbytes > resources.options.chunk_bytes):
            return False
        chunks, cpu_bytes, total = [], 0, 0
        for offset, keys in enumerate(prefix.blocks):
            begin = offset * manager.options.block_tokens
            count = min(self.reused - begin, manager.options.block_tokens)
            if count <= 0:
                break
            block = manager.blocks[keys[index]]
            size = block.tensor[..., :count, :].numel() * 2
            cpu_bytes += size if not block.tensor.is_cuda else 0
            total += size
            chunks.append((begin, count, block))
        # Avoid sending a largely GPU-resident prefix over PCIe again.
        if not cpu_bytes or cpu_bytes * 2 < total:
            return False
        slot = resources.stage_index % len(resources.host_stages)
        resources.stage_index += 1
        started = perf_counter()
        if resources.host_done[slot] is not None:
            resources.host_done[slot].synchronize()  # Buffer reuse boundary.
        self.metrics["packed_stage_wait_ms"] += (perf_counter() - started) * 1000
        flat = resources.host_stages[slot].tensor[:layer.flat.numel()]
        staging = flat.view(layer.storage.shape)[:, 0]
        staging.zero_()  # Padding and GPU overlays must never contain stale weights.
        for begin, count, block in chunks:
            if not block.tensor.is_cuda:
                if block.ready is not None and not block.ready.query():
                    block.ready.synchronize()
                staging[..., begin:begin + count, :].copy_(block.tensor[..., :count, :])
        manager.copy(flat, layer.flat, self.events, restore=True)
        done = resources.host_done[slot]
        if done is None:
            done = torch.cuda.Event()
            resources.host_done[slot] = done
        # Keep timing events separate: weight copies re-record host_done events.
        done.record(manager.stream)
        for begin, count, block in chunks:
            if block.tensor.is_cuda:
                block.ready = manager.copy(block.tensor[..., :count, :],
                    layer.storage[:, 0, :, begin:begin + count], self.events, block.ready, restore=True)
        layer.set_length(self.reused)
        self.metrics["packed_restore_layers"] += 1
        self.metrics["packed_restore_payload_bytes"] += cpu_bytes
        self.metrics["packed_restore_extra_wire_bytes"] += layer.flat.nbytes - cpu_bytes
        return True

    def close(self, publish, prefill_ms):
        started = perf_counter()
        if self.manager.options.pooled:
            allocated = sum(layer.flat.nbytes for layer in self.cache.layers)
            payload = sum(layer.keys.nbytes + layer.values.nbytes for layer in self.cache.layers)
            self.metrics["active_buffer_bytes"] = allocated
            self.metrics["active_buffer_padding_bytes"] = allocated - payload
        if prefill_ms and not self.reused:
            evaluated = self.metrics["prompt_tokens"] - self.reused
            rate = prefill_ms / max(1, evaluated)
            previous = self.manager.prefill_rate.get(self.signature, rate)
            self.manager.prefill_rate[self.signature] = .7 * previous + .3 * rate
        try:
            if publish and self.signature is not None and self.tokens:
                self.manager.store(self, prefill_ms)
        finally:
            # A failed forward may not have reached the pipeline's output hook
            # or tokens.item(). Order recycling after every possible producer.
            streams = [torch.cuda.current_stream(self.backend.device)]
            pipeline = self.backend.offload_state.pipeline if self.backend.offload_state else None
            if pipeline:
                streams.append(pipeline.compute_stream)
            for stream in streams:
                produced = torch.cuda.Event()
                produced.record(stream)
                self.manager.stream.wait_event(produced)
            ready = self.manager.fence()
            if self.manager.options.pooled:
                for layer in self.cache.layers:
                    self.manager.pool.release(layer.flat, ready)
            elif ready is not None:
                # DynamicCache tensors can be released while offload is still in
                # flight; record stream ownership with PyTorch's allocator.
                for layer in self.cache.layers:
                    for tensor in (layer.keys, layer.values):
                        if tensor is not None and tensor.is_cuda:
                            tensor.record_stream(self.manager.stream)
            self.manager.collect_events(self.events, self.metrics)
            self.manager.totals.update(self.metrics)
            self.metrics["commit_ms"] = (perf_counter() - started) * 1000
            self.metrics.update(self.manager.metrics())
        return dict(self.metrics)


class KVCacheManager:
    def __init__(self, registry, options):
        self.registry, self.options = registry, options
        self.entries, self.blocks = OrderedDict(), {}
        self.pool = BufferPool(options.pool_bytes if options.pooled else 0)
        self.clock = 0
        self.totals = Counter()
        self.prefill_rate = {}
        self.bandwidth = 8e6  # bytes/ms; updated from completed CUDA events
        self.restore_operation_ms = .01
        self.stream = torch.cuda.Stream(device=registry.monitor.device)
        self.pending_events = []
        self.retired = []
        self.admission_layout = None
        resources = registry.resources
        self.local_pinned_pool = None
        if options.residency != "gpu" and options.host_bytes and not (resources and resources.pinned_pool):
            self.local_pinned_pool = PinnedPool(min(options.host_bytes, registry.host_budget_bytes) // 2 * 2)

    def capacity(self, tokens):
        block = self.options.block_tokens
        return ((tokens + block - 1) // block) * block if self.options.pooled else tokens

    @property
    def gpu_bytes(self):
        return (sum(b.tensor.nbytes for b in self.blocks.values() if b.tensor.is_cuda)
                + self.pool.gpu_bytes + sum(t.nbytes for t, _ in self.retired))

    @property
    def reusable_admission_bytes(self):
        if self.admission_layout is None:
            return 0
        elements, layers = self.admission_layout
        reusable = sum(t.is_cuda and t.numel() == elements and (ready is None or ready.query())
                       for t, ready in self.pool.free)
        return min(layers, reusable) * elements * 2

    def admit_request(self, entry, prompt, options):
        self.admission_layout = None
        if self.options.pooled and self.options.joint:
            config = entry.config
            capacity = min(entry.spec.context_limit, config.max_position_embeddings,
                           self.capacity(len(prompt) + options.max_tokens))
            dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
            self.admission_layout = (2 * config.num_key_value_heads * capacity * dim,
                                     config.num_hidden_layers - len(entry.spec.cpu_layers))

    @property
    def host_bytes(self):
        return sum(b.tensor.nbytes for b in self.blocks.values() if not b.tensor.is_cuda) + self.pool.host_bytes

    @property
    def pageable_host_bytes(self):
        return sum(b.tensor.nbytes for b in self.blocks.values() if not b.tensor.is_cuda and b.lease is None) + self.pool.host_bytes

    def lookup(self, signature, prompt):
        if signature is None:
            return None, 0
        best, length = None, 0
        prompt = tuple(prompt[:-1])
        for entry in self.entries.values():
            if entry.signature != signature:
                continue
            low, high = 0, min(len(entry.tokens), len(prompt))
            while low < high:
                middle = (low + high + 1) // 2
                if entry.tokens[:middle] == prompt[:middle]:
                    low = middle
                else:
                    high = middle - 1
            match = low
            if match > length:
                best, length = entry, match
        return best, length

    def prefix_bytes(self, entry, length, cpu_only=False):
        size = 0
        for index, keys in enumerate(entry.blocks):
            count = min(length - index * self.options.block_tokens, self.options.block_tokens)
            if count <= 0:
                break
            for key in keys:
                block = self.blocks[key]
                if not cpu_only or not block.tensor.is_cuda:
                    size += block.tensor[..., :count, :].numel() * 2
        return size

    def gpu_prefix_tokens(self, backend, prompt):
        """Nonmutating admission hint; caller must retain the prefix until begin().

        CPU prefixes remain conservative because restoration/recomputation costs
        may change when pending event measurements are collected.
        """
        match, length = self.lookup(identity(backend), prompt)
        if match and length >= self.options.minimum_prefix_tokens and not self.prefix_bytes(match, length, cpu_only=True):
            return length
        return 0

    def restore_operations(self, entry, length, backend, requested):
        groups = entry.blocks[:(length + self.options.block_tokens - 1) // self.options.block_tokens]
        if not groups:
            return 0
        resources = self.registry.resources
        config = backend.model.config
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        capacity = min(backend.context_limit, self.capacity(requested))
        if (not self.options.pack_restores or not self.options.pooled or not resources or not resources.host_stages
                or 4 * config.num_key_value_heads * capacity * dim > resources.options.chunk_bytes):
            return sum(len(keys) for keys in groups)
        operations = 0
        for layer in range(len(groups[0])):
            cpu, total, gpu = 0, 0, 0
            for index, keys in enumerate(groups):
                tensor = self.blocks[keys[layer]].tensor
                count = min(length - index * self.options.block_tokens, self.options.block_tokens)
                size = tensor[..., :count, :].numel() * 2
                total += size
                cpu += size if not tensor.is_cuda else 0
                gpu += int(tensor.is_cuda)
            operations += 1 + gpu if cpu and cpu * 2 >= total else len(groups)
        return operations

    def fence(self):
        event = torch.cuda.Event()
        event.record(self.stream)
        return event

    @torch.no_grad()
    def copy(self, source, destination, events, ready=None, restore=False):
        cuda = source.is_cuda or destination.is_cuda
        if not cuda:
            if ready is not None:
                ready.synchronize()
            destination.copy_(source)
            return
        # Producers run on the compute stream (including the layer pipeline).
        dependency = torch.cuda.Event()
        dependency.record(torch.cuda.current_stream(self.registry.monitor.device))
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(dependency)
            if ready is not None:
                self.stream.wait_event(ready)
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            direction = "d2d" if source.is_cuda and destination.is_cuda else "h2d" if destination.is_cuda else "d2h"
            resources = self.registry.resources
            if direction == "h2d" and resources and resources.options.pinned:
                resources.copy(source, destination, self.stream)
            else:
                destination.copy_(source, non_blocking=source.is_pinned() or destination.is_pinned() or direction == "d2d")
            end.record()
            events.append((start, end, direction, source.numel() * 2))
            if source.is_cuda:
                source.record_stream(self.stream)
            if destination.is_cuda:
                destination.record_stream(self.stream)
        if destination.is_cuda:
            current = torch.cuda.current_stream(destination.device)
            if restore:
                wait_start, wait_end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                wait_start.record(current)
                current.wait_event(end)
                wait_end.record(current)
                events.append((wait_start, wait_end, "restore_wait", 0))
            else:
                current.wait_event(end)
        else:
            # CPU execution needs a real host-readiness boundary.
            if not destination.is_pinned():
                end.synchronize()
        return end

    def collect_events(self, events, metrics):
        for start, end, direction, size in events:
            metrics[f"{direction}_bytes"] += size
            if end.query():
                duration = start.elapsed_time(end)
                metrics[f"{direction}_device_ms"] += duration
                if direction == "h2d" and duration > .01:
                    self.bandwidth = .9 * self.bandwidth + .1 * size / duration
            else:
                self.pending_events.append((start, end, direction, size))

    def collect(self):
        self.retired = [(tensor, ready) for tensor, ready in self.retired if not ready.query()]
        pending, self.pending_events = self.pending_events, []
        for start, end, direction, size in pending:
            if end.query():
                self.totals[f"{direction}_device_ms"] += start.elapsed_time(end)
            else:
                self.pending_events.append((start, end, direction, size))
        self.pool.trim(self.options.pool_bytes, self.options.pool_bytes)

    def victim(self, tier=None):
        def score(entry):
            if self.options.policy == "lru":
                return entry.touched,
            cost = self.prefill_rate.get(entry.signature, .05) * len(entry.tokens)
            size = self.prefix_bytes(entry, len(entry.tokens))
            prediction = (self.registry.scheduler.predictions.get(entry.model_key)
                          if self.registry.scheduler and self.options.joint else None)
            graph_weight = 1 + .25 * prediction.discounted_probability if prediction else 1
            return (cost * (1 + entry.hits) * graph_weight / max(1, size), entry.touched)
        candidates = [(key, entry) for key, entry in self.entries.items() if tier != "gpu" or any(
            self.blocks[k].tensor.is_cuda for keys in entry.blocks for k in keys)]
        return min(candidates, key=lambda pair: score(pair[1]))[0]

    def evict(self, key):
        entry = self.entries.pop(key)
        for keys in entry.blocks:
            for block_key in keys:
                block = self.blocks[block_key]
                block.references -= 1
                if not block.references:
                    if block.ready is not None:
                        block.ready.synchronize()
                    del self.blocks[block_key]
                    if block.lease is not None:
                        block.lease.release()
                    elif block.tensor.is_cuda and self.options.pooled:
                        self.pool.release(block.tensor.reshape(-1))
        self.totals["evictions"] += 1

    def make_gpu_room(self, model_required):
        limit = max(0, self.registry.gpu_budget_bytes - model_required - self.registry._other_gpu_reserve_bytes)
        if self.registry.scheduler:
            limit = max(0, limit - self.registry.scheduler.allocated_bytes)
        if self.gpu_bytes > limit:
            self.pool.trim(0, self.options.pool_bytes, wait=True)
        while self.gpu_bytes > limit:
            if self.retired:
                started = perf_counter()
                for _, ready in self.retired:
                    ready.synchronize()
                self.retired.clear()
                self.totals["capacity_wait_ms"] += (perf_counter() - started) * 1000
                if self.gpu_bytes <= limit:
                    break
            if not any(block.tensor.is_cuda for block in self.blocks.values()):
                break
            self.demote_or_evict(self.victim("gpu"))
            self.pool.trim(0, self.options.pool_bytes, wait=True)

    def demote_or_evict(self, key):
        entry = self.entries[key]
        needed = sum(self.blocks[k].tensor.nbytes for keys in entry.blocks for k in keys if self.blocks[k].tensor.is_cuda)
        if self.options.residency != "gpu" and self.host_bytes + needed <= self.options.host_bytes:
            events = []
            for keys in entry.blocks:
                for block_key in keys:
                    block = self.blocks[block_key]
                    if not block.tensor.is_cuda:
                        continue
                    lease = self.host_allocate(block.tensor.numel())
                    if lease is None:
                        self.evict(key)
                        return
                    tensor = lease.tensor.view(block.tensor.shape)
                    try:
                        ready = self.copy(block.tensor, tensor, events, block.ready)
                        # Source may remain in DMA use after its block changes tier.
                        block.tensor.record_stream(self.stream)
                    except BaseException as exc:
                        self.stream.synchronize()
                        lease.release()
                        if isinstance(exc, torch.OutOfMemoryError):
                            self.evict(key)
                            self.totals["demotion_allocation_failures"] += 1
                            return
                        raise
                    self.retired.append((block.tensor, ready))
                    block.tensor, block.lease, block.ready = tensor, lease, ready
                    self.totals["demoted_bytes"] += tensor.nbytes
            self.collect_events(events, self.totals)
        else:
            self.evict(key)

    def host_allocate(self, elements):
        resources = self.registry.resources
        pool = resources.pinned_pool if resources and resources.pinned_pool else self.local_pinned_pool
        return pool.acquire(elements) if pool else None

    def store(self, request, prefill_ms):
        tokens = tuple(request.tokens)
        if not request.signature:
            return
        entry_key = request.signature, tokens
        if entry_key in self.entries:
            return
        # Stage new blocks transactionally. Published prefixes are never mutated.
        pending, grouped = {}, []
        pending_gpu = pending_host = 0
        chain = request.signature
        gpu_limit = max(0, min(self.options.gpu_bytes, self.registry.gpu_budget_bytes
            - sum(e.gpu_charge for e in self.registry.entries.values()) - self.registry._other_gpu_reserve_bytes
            - (self.registry.scheduler.allocated_bytes if self.registry.scheduler else 0)))
        self.pool.trim(0, self.options.pool_bytes)
        # Admit a new snapshot before issuing DMA. Recompute shared-block credit
        # after each eviction, since removing an older prefix may remove blocks
        # that the new entry otherwise could share.
        def additional_bytes():
            digest, needed = request.signature, 0
            for begin in range(0, len(tokens), self.options.block_tokens):
                end = min(begin + self.options.block_tokens, len(tokens))
                digest = hashlib.sha256(digest + struct.pack(f"<{end-begin}I", *tokens[begin:end])).digest()
                for index, layer in enumerate(request.cache.layers):
                    if (digest, index) not in self.blocks:
                        needed += 4 * layer.keys.shape[1] * (end - begin) * layer.keys.shape[-1]
            return needed
        while self.entries:
            available = ((max(0, gpu_limit - self.gpu_bytes) if self.options.residency != "cpu" else 0)
                         + (max(0, self.options.host_bytes - self.host_bytes) if self.options.residency != "gpu" else 0))
            if additional_bytes() <= available and len(self.entries) < self.options.max_entries:
                break
            self.evict(self.victim())
            self.pool.trim(0, self.options.pool_bytes)
        try:
            for begin in range(0, len(tokens), self.options.block_tokens):
                end = min(begin + self.options.block_tokens, len(tokens))
                chain = hashlib.sha256(chain + struct.pack(f"<{end-begin}I", *tokens[begin:end])).digest()
                keys = []
                for index, layer in enumerate(request.cache.layers):
                    key = chain, index
                    keys.append(key)
                    if key in self.blocks or key in pending:
                        request.metrics["shared_blocks"] += 1
                        continue
                    shape = (2, layer.keys.shape[1], end - begin, layer.keys.shape[-1])
                    elements = 2 * shape[1] * shape[2] * shape[3]
                    size = elements * 2
                    use_gpu = (self.options.residency != "cpu" and self.gpu_bytes + pending_gpu + size <= gpu_limit)
                    lease = None
                    if use_gpu:
                        tensor = self.pool.acquire(elements, self.registry.monitor.device).view(shape)
                        pending_gpu += size
                    elif self.options.residency != "gpu" and self.host_bytes + pending_host + size <= self.options.host_bytes:
                        lease = self.host_allocate(elements)
                        if lease is None:
                            raise MemoryError("KV pinned pool capacity")
                        tensor = lease.tensor.view(shape)
                        pending_host += size
                    else:
                        raise MemoryError("KV residency capacity")
                    block = Block(tensor, lease)
                    pending[key] = block
                    for position, source in enumerate((layer.keys, layer.values)):
                        block.ready = self.copy(source[0, :, begin:end], tensor[position], request.events)
                grouped.append(tuple(keys))
        except (MemoryError, torch.OutOfMemoryError):
            # Drain only this cache's stream before recycling any submitted buffers.
            self.stream.synchronize()
            for block in pending.values():
                if block.lease:
                    block.lease.release()
            request.metrics["store_capacity_rejections"] += 1
            if self.entries:
                self.evict(self.victim())
                self.pool.trim(0, self.options.pool_bytes)
            return
        except BaseException:
            self.stream.synchronize()
            for block in pending.values():
                if block.lease:
                    block.lease.release()
            raise
        self.blocks.update(pending)
        for keys in grouped:
            for key in keys:
                self.blocks[key].references += 1
        self.clock += 1
        self.entries[entry_key] = Prefix(request.signature, request.backend.key, tokens, tuple(grouped),
                                        request.trace.session_id or request.trace.run_id,
                                        self.clock, prefill_ms)
        request.metrics["stored_tokens"] += len(tokens)
        while len(self.entries) > self.options.max_entries:
            self.evict(self.victim())

    def begin(self, backend, prompt, options, trace):
        self.collect()
        if identity(backend) is None:
            self.totals["unsupported_attention_requests"] += 1
            return None
        try:
            return KVRequest(self, backend, prompt, options, trace)
        except BaseException:
            self.stream.synchronize()
            raise
        finally:
            self.admission_layout = None

    def metrics(self, include_entries=False):
        payload = sum(b.tensor.nbytes for b in self.blocks.values())
        result = {"entries": len(self.entries), "blocks": len(self.blocks), "gpu_resident_bytes": self.gpu_bytes,
                "host_resident_bytes": self.host_bytes, "retained_payload_bytes": payload,
                "pool_free_gpu_bytes": self.pool.gpu_bytes, "pool_free_host_bytes": self.pool.host_bytes,
                "pool_free_buffers": len(self.pool.free),
                "largest_free_buffer_bytes": max((t.nbytes for t, _ in self.pool.free), default=0),
                "pending_transfer_events": len(self.pending_events),
                "retired_gpu_bytes": sum(t.nbytes for t, _ in self.retired),
                "dedicated_pinned_reserved_bytes": self.local_pinned_pool.reserved_bytes if self.local_pinned_pool else 0,
                "block_tokens": self.options.block_tokens, "block_tail_waste_bytes": 0,
                "estimated_h2d_bandwidth_gb_s": self.bandwidth / 1e6,
                **dict(self.pool.stats)}
        if include_entries:
            result["prefixes"] = [{"model": asdict(entry.model_key), "session_id": entry.session,
                "tokens": len(entry.tokens), "logical_kv_bytes": self.prefix_bytes(entry, len(entry.tokens)),
                "logical_cpu_bytes": self.prefix_bytes(entry, len(entry.tokens), cpu_only=True)}
                for entry in self.entries.values()]
        return result

    def close(self):
        self.stream.synchronize()
        self.retired.clear()
        for key in list(self.entries):
            self.evict(key)
        self.pool.trim(0, 0, wait=True)
        self.collect()
