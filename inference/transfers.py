"""Bounded host/device pools and event-managed CUDA layer staging."""
from dataclasses import dataclass
from functools import wraps
from math import ceil
from time import perf_counter

import torch

from .backend import CapacityError


@dataclass(frozen=True)
class TransferOptions:
    mode: str = "sync"
    pinned_bytes: int = 12 * 1024**3
    chunk_bytes: int = 64 * 1024**2
    prefetch_depth: int = 1
    measure: bool = False
    pin_scope: str = "offload"

    def __post_init__(self):
        if self.mode not in {"sync", "pinned", "async", "double", "packed", "adaptive"}:
            raise ValueError("Unsupported transfer mode.")
        if self.pin_scope not in {"offload", "model"}:
            raise ValueError("Expected offload or model pin scope.")
        if self.pinned_bytes < 0 or self.chunk_bytes < 2 or self.chunk_bytes % 2 or self.prefetch_depth < 0:
            raise ValueError("Invalid transfer pool size or prefetch depth.")

    @property
    def pinned(self):
        return self.mode != "sync"

    @property
    def asynchronous(self):
        return self.mode in {"async", "double", "packed", "adaptive"}

    @property
    def packed(self):
        return self.mode in {"packed", "adaptive"}

    @property
    def depth(self):
        return self.prefetch_depth if self.mode in {"double", "packed", "adaptive"} else 0


class PinnedLease:
    def __init__(self, pool, offset, size):
        self.pool, self.offset, self.size = pool, offset, size
        self.tensor = pool.view(offset, size)
        self.released = False

    def release(self):
        if not self.released:
            self.released = True
            self.tensor = None
            self.pool.release(self.offset, self.size)


class PinnedPool:
    """Power-of-two backing blocks avoid host allocator budget rounding."""
    def __init__(self, byte_budget):
        if byte_budget <= 0 or byte_budget % 2:
            raise ValueError("Pinned pool size must be a positive even byte count.")
        started = perf_counter()
        self.blocks = []
        self.free = []
        remaining, offset = byte_budget, 0
        while remaining:
            size = 1 << (remaining.bit_length() - 1)
            tensor = torch.empty(size // 2, dtype=torch.bfloat16, pin_memory=True)
            self.blocks.append((offset, tensor))
            self.free.append((offset, tensor.numel()))
            offset += tensor.numel()
            remaining -= size
        self.boundaries = {offset for offset, _ in self.blocks}
        self.allocation_ms = (perf_counter() - started) * 1000
        self.reserved_bytes = byte_budget
        self.active_bytes = self.peak_active_bytes = 0
        self.allocations = len(self.blocks)

    def view(self, offset, size):
        for begin, tensor in self.blocks:
            if begin <= offset and offset + size <= begin + tensor.numel():
                return tensor.narrow(0, offset - begin, size)
        raise ValueError("Pinned lease crosses a backing allocation.")

    def acquire(self, elements, alignment=1):
        for index in sorted(range(len(self.free)), key=lambda i: self.free[i][1]):
            offset, size = self.free[index]
            start = ceil(offset / alignment) * alignment
            padding = start - offset
            if size >= elements + padding:
                self.free.pop(index)
                if padding:
                    self.free.append((offset, padding))
                if size > elements + padding:
                    self.free.append((start + elements, size - elements - padding))
                self.active_bytes += elements * 2
                self.peak_active_bytes = max(self.peak_active_bytes, self.active_bytes)
                return PinnedLease(self, start, elements)
        return None

    def release(self, offset, size):
        self.active_bytes -= size * 2
        ranges = sorted([*self.free, (offset, size)])
        self.free = []
        for start, length in ranges:
            if self.free and sum(self.free[-1]) == start and start not in self.boundaries:
                previous, previous_size = self.free[-1]
                self.free[-1] = (previous, previous_size + length)
            else:
                self.free.append((start, length))


class DevicePool:
    def __init__(self, device):
        self.device = device
        self.free = []
        self.allocated_bytes = 0
        self.allocations = self.reuses = 0
        self.allocation_ms = 0.0

    @property
    def free_bytes(self):
        return sum(t.nbytes for t in self.free)

    def acquire(self, elements):
        for index, tensor in enumerate(self.free):
            if tensor.numel() == elements:
                self.reuses += 1
                return self.free.pop(index)
        started = perf_counter()
        tensor = torch.empty(elements, dtype=torch.bfloat16, device=self.device)
        self.allocation_ms += (perf_counter() - started) * 1000
        self.allocated_bytes += tensor.nbytes
        self.allocations += 1
        return tensor

    def release(self, tensor):
        self.free.append(tensor)

    def trim(self, free_budget, preserve_elements=0, preserve_count=0):
        kept = []
        # Buffers that the next placement will borrow are already charged to it.
        for tensor in list(self.free):
            if tensor.numel() == preserve_elements and len(kept) < preserve_count:
                kept.append(tensor)
        others = [t for t in self.free if all(t is not item for item in kept)]
        remaining = max(0, free_budget)
        for tensor in others:
            if tensor.nbytes <= remaining:
                remaining -= tensor.nbytes
                kept.append(tensor)
            else:
                self.allocated_bytes -= tensor.nbytes
        self.free = kept


class ParameterLayout:
    """Byte-aligned mixed dtype storage, retaining strides, offsets and ties.

    Backing pools remain BF16 slabs; views reinterpret bytes without converting
    packed integer weights or floating point scales.
    """
    def __init__(self, block, parameters=None, independent=False):
        self.parameters = []
        groups = {}
        parameters = list(block.named_parameters(remove_duplicate=False) if parameters is None else parameters)
        for name, parameter in parameters:
            identity = id(parameter) if independent else parameter.untyped_storage()._cdata
            begin = parameter.storage_offset() * parameter.element_size()
            end = begin + (sum((size - 1) * stride for size, stride in zip(parameter.shape, parameter.stride())) + 1) * parameter.element_size()
            previous = groups.get(identity, (begin, end))
            groups[identity] = (min(begin, previous[0]), max(end, previous[1]))
        offsets = {}
        byte_offset = 0
        for identity, (begin, end) in groups.items():
            byte_offset = ceil(byte_offset / 256) * 256
            offsets[identity] = byte_offset - begin
            byte_offset += end - begin
        self.elements = ceil(byte_offset / 256) * 128
        for name, parameter in parameters:
            identity = id(parameter) if independent else parameter.untyped_storage()._cdata
            self.parameters.append((name, tuple(parameter.shape), tuple(parameter.stride()),
                                    offsets[identity] + parameter.storage_offset() * parameter.element_size(),
                                    id(parameter), parameter.dtype, parameter.element_size()))
        self.payload_bytes = sum(p.nbytes for p in {id(p): p for _, p in parameters}.values())

    @property
    def nbytes(self):
        return self.elements * 2

    def views(self, flat):
        aliases, result = {}, {}
        raw = flat.view(torch.uint8)
        for name, shape, stride, offset, identity, dtype, itemsize in self.parameters:
            if identity not in aliases:
                span = (sum((size - 1) * step for size, step in zip(shape, stride)) + 1) * itemsize
                typed = raw.narrow(0, offset, span).view(dtype)
                aliases[identity] = typed.as_strided(shape, stride)
            result[name] = aliases[identity]
        return result


class HostLayers:
    def __init__(self):
        self.layers = {}
        self.leases = []
        self.pageable = {}
        self.model_payload_bytes = 0

    @property
    def pinned_bytes(self):
        return sum(lease.size * 2 for lease in self.leases)

    @property
    def pinned_weight_bytes(self):
        if self.model_payload_bytes:
            return self.model_payload_bytes
        return sum(layout.payload_bytes for layout, flat, _ in self.layers.values()
                   if flat is not None and flat.is_pinned())

    def bind(self, model):
        for index, (layout, flat, views) in list(self.layers.items()):
            if flat is None:
                self.layers[index] = (layout, flat, dict(model.model.layers[index].named_parameters()))

    def materialize_pageable(self):
        targets = {}
        for index, layout in self.pageable.items():
            flat = torch.empty(layout.elements, dtype=torch.bfloat16)
            views = layout.views(flat)
            self.layers[index] = (layout, flat, views)
            targets.update({f"model.layers.{index}.{name}": value for name, value in views.items()})
        self.pageable.clear()
        return targets

    def close(self):
        self.layers.clear()
        self.pageable.clear()
        for lease in self.leases:
            lease.release()
        self.leases.clear()
        self.model_payload_bytes = 0


class TransferResources:
    """Owned by the shared memory manager for one explicit CUDA device."""
    def __init__(self, options, device):
        self.options, self.device = options, torch.device(device)
        self.pinned_pool = PinnedPool(options.pinned_bytes) if options.pinned else None
        self.device_pool = DevicePool(self.device)
        self.copy_stream = torch.cuda.Stream(device=self.device)
        self.compute_stream = torch.cuda.Stream(device=self.device)
        self.host_stages = []
        self.host_done = []
        self.stage_index = 0
        if self.pinned_pool:
            for _ in range(2):
                lease = self.pinned_pool.acquire(options.chunk_bytes // 2)
                if lease is None:
                    raise CapacityError("Pinned pool must fit two transfer chunks.")
                self.host_stages.append(lease)
                self.host_done.append(None)
        self.switch_start = torch.cuda.Event(enable_timing=True)
        self.switch_end = torch.cuda.Event(enable_timing=True)
        self.switch_bytes = 0
        self.host_stage_ms = 0.0
        self.layout_fallback_copies = 0

    @property
    def host_overhead_bytes(self):
        return self.pinned_pool.reserved_bytes if self.pinned_pool else 0

    def prepare_host(self, model, placement):
        host = HostLayers()
        try:
            return self._prepare_host(model, placement, host)
        except BaseException:
            host.close()
            raise

    def _prepare_host(self, model, placement, host):
        targets = {}
        if self.options.pinned and self.options.pin_scope == "model":
            full_layout = ParameterLayout(model)
            lease = self.pinned_pool.acquire(full_layout.elements, alignment=128)
            if lease is not None:
                host.leases.append(lease)
                host.model_payload_bytes = full_layout.payload_bytes
                targets = full_layout.views(lease.tensor)
                for layer in placement.layers:
                    if layer.weight_device != "cpu" or layer.execution_device == "cpu":
                        continue
                    layout = ParameterLayout(model.model.layers[layer.index])
                    prefix = f"model.layers.{layer.index}."
                    views = {name[len(prefix):]: value for name, value in targets.items() if name.startswith(prefix)}
                    offset = min(value.storage_offset() * value.element_size() // 2 for value in views.values())
                    flat = lease.tensor.as_strided((layout.elements,), (1,), offset)
                    host.layers[layer.index] = (layout, flat, views)
                return host, targets
        for layer in placement.layers:
            if layer.weight_device != "cpu" or layer.execution_device == "cpu":
                continue
            layout = ParameterLayout(model.model.layers[layer.index])
            if not self.options.pinned:
                host.layers[layer.index] = (layout, None, {})
                continue
            lease = self.pinned_pool.acquire(layout.elements, alignment=128)
            if lease is None:
                host.pageable[layer.index] = layout
                continue
            flat = lease.tensor
            host.leases.append(lease)
            views = layout.views(flat)
            host.layers[layer.index] = (layout, flat, views)
            targets.update({f"model.layers.{layer.index}.{name}": value for name, value in views.items()})
        return host, targets

    def begin_switch(self):
        self.switch_bytes = 0
        self.host_stage_ms = 0.0
        self.switch_start.record(self.copy_stream)

    @torch.no_grad()
    def copy(self, source, destination, stream=None):
        """CPU source stays immutable until copy completion. GPU callers hold a lease."""
        if source.is_pinned():
            destination.copy_(source, non_blocking=True)
            return
        if not source.is_contiguous() or not destination.is_contiguous():
            destination.copy_(source, non_blocking=False)
            self.layout_fallback_copies += 1
            return
        source_flat = source.reshape(-1).view(torch.uint8)
        destination_flat = destination.reshape(-1).view(torch.uint8)
        for offset in range(0, source_flat.numel(), self.options.chunk_bytes):
            index = self.stage_index % len(self.host_stages)
            self.stage_index += 1
            if self.host_done[index] is not None:
                self.host_done[index].synchronize()
            count = min(source_flat.numel() - offset, self.options.chunk_bytes)
            host = self.host_stages[index].tensor.view(torch.uint8)[:count]
            started = perf_counter()
            host.copy_(source_flat[offset:offset + count])
            self.host_stage_ms += (perf_counter() - started) * 1000
            destination_flat[offset:offset + count].copy_(host, non_blocking=True)
            done = self.host_done[index]
            if done is None:
                done = torch.cuda.Event()
                self.host_done[index] = done
            done.record(stream or self.copy_stream)

    def switch_copy(self, tensor, target):
        with torch.cuda.stream(self.copy_stream):
            output = torch.empty_like(tensor, device=target)
            self.copy(tensor, output)
            self.switch_bytes += tensor.nbytes
            return output

    def finish_switch(self):
        self.switch_end.record(self.copy_stream)
        # Model readiness is a required lifecycle boundary.
        self.switch_end.synchronize()
        return {"device_h2d_ms": self.switch_start.elapsed_time(self.switch_end),
                "h2d_bytes": self.switch_bytes, "host_staging_ms": self.host_stage_ms}

    def metrics(self):
        host = torch.cuda.memory.host_memory_stats()
        return {"pinned_allocator_allocated_bytes": host.get("allocated_bytes.current", 0),
                "pinned_allocator_peak_bytes": host.get("allocated_bytes.peak", 0),
                "pinned_reserved_bytes": self.pinned_pool.reserved_bytes if self.pinned_pool else 0,
                "pinned_active_bytes": self.pinned_pool.active_bytes if self.pinned_pool else 0,
                "pinned_peak_active_bytes": self.pinned_pool.peak_active_bytes if self.pinned_pool else 0,
                "pinned_allocations": self.pinned_pool.allocations if self.pinned_pool else 0,
                "pinned_allocation_ms": self.pinned_pool.allocation_ms if self.pinned_pool else 0,
                "staging_allocations": self.device_pool.allocations,
                "staging_pool_reuses": self.device_pool.reuses,
                "staging_allocation_ms": self.device_pool.allocation_ms,
                "staging_pool_allocated_bytes": self.device_pool.allocated_bytes,
                "staging_pool_free_bytes": self.device_pool.free_bytes,
                "layout_fallback_copies": self.layout_fallback_copies}

    def close(self):
        self.copy_stream.synchronize()
        self.compute_stream.synchronize()
        self.device_pool.trim(0)
        for stage in self.host_stages:
            stage.release()
        self.host_stages.clear()
        self.pinned_pool = None


def staging_configuration(model, state, gpu, options):
    streamed = [layer for layer in state.layers if layer.weight_device == "cpu" and layer.execution_device != "cpu"]
    if not streamed:
        return 0, 0, 0
    largest = max(ParameterLayout(model.model.layers[layer.index]).nbytes for layer in streamed)
    capacity = (gpu.budget_bytes - state.resident_gpu_bytes - state.transfer_reserve_bytes) // largest
    slots = min(options.depth + 1, capacity)
    if slots < 1:
        raise CapacityError("Transfer staging cannot fit the configured GPU budget.")
    return largest, slots, slots - 1


def intersections(copies, compute):
    total = 0.0
    for begin, end in copies:
        for other_begin, other_end in compute:
            total += max(0, min(end, other_end) - max(begin, other_begin))
    return total


class LayerPipeline:
    def __init__(self, model, state, resources, host_layers, gpu):
        self.state, self.resources, self.host_layers = state, resources, host_layers
        self.options = resources.options
        self.device = resources.device
        self.copy_stream = resources.copy_stream
        self.compute_stream = resources.compute_stream if self.options.asynchronous else torch.cuda.current_stream(self.device)
        self.streamed = [p.index for p in state.layers if p.weight_device == "cpu" and p.execution_device != "cpu"]
        self.order = {index: order for order, index in enumerate(self.streamed)}
        size, slots, self.max_depth = staging_configuration(model, state, gpu, self.options)
        self.stage_size, self.reserved_slots = size, slots
        self.gpu_budget = gpu.budget_bytes
        self.config = model.config
        self.depth = self.max_depth
        self.slots = []
        self.allocated_ms = 0.0
        self.allocations = 0
        self.reported_allocation_ms = 0.0
        self.reported_allocations = 0
        self.host_stage_start_ms = 0.0
        self.resize(slots)
        self.events = {
            layer.index: {name: torch.cuda.Event(enable_timing=True) for name in
                          ("copy_start", "copy_end", "wait", "compute_start", "compute_end")}
            for layer in state.layers
        }
        self.origin = torch.cuda.Event(enable_timing=True)
        self.complete = torch.cuda.Event(enable_timing=True)
        self.hooks = []
        self.totals = {}
        self.depth_history = []
        self.step = 0
        self.scheduled = {}
        self.installed = False
        self.reset()

    def request_budget(self, prompt_tokens, completion_tokens, workspace_bytes=0, query_tokens=None):
        if not self.streamed:
            return 0, self.state.base_gpu_required_bytes
        config = self.config
        gpu_layers = sum(layer.execution_device != "cpu" for layer in self.state.layers)
        kv = (4 * config.num_key_value_heads * (config.hidden_size // config.num_attention_heads)
              * (prompt_tokens + completion_tokens) * gpu_layers)
        workspace = max(256 * 1024**2, 8 * (prompt_tokens if query_tokens is None else query_tokens) * config.intermediate_size,
                        self.state.dequant_workspace_bytes, workspace_bytes)
        base = self.state.resident_gpu_bytes + kv + workspace
        # Placement remains bounded by the model budget; extra request workspace
        # is leased separately from the shared GPU budget by the registry.
        budget = self.gpu_budget + max(0, workspace - self.state.execution_workspace_bytes)
        slots = min(self.reserved_slots, (budget - base) // self.stage_size)
        if slots < 1:
            raise CapacityError("Request cannot fit KV, workspace and one weight staging buffer.")
        return slots, max(self.state.base_gpu_required_bytes, base + slots * self.stage_size)

    def resize(self, slots):
        while len(self.slots) > slots:
            slot = self.slots.pop()
            if slot["flat"] is not None:
                self.resources.device_pool.release(slot["flat"])
        added = []
        try:
            for _ in range(slots - len(self.slots)):
                added.append(self.allocate_slot())
        except BaseException:
            for slot in added:
                if slot["flat"] is not None:
                    self.resources.device_pool.release(slot["flat"])
            raise
        self.slots.extend(added)
        self.max_depth = max(0, slots - 1)
        self.depth = self.max_depth

    def allocate_slot(self):
        before_ms = self.resources.device_pool.allocation_ms
        before_count = self.resources.device_pool.allocations
        flat = self.resources.device_pool.acquire(self.stage_size // 2)
        self.allocated_ms += self.resources.device_pool.allocation_ms - before_ms
        self.allocations += self.resources.device_pool.allocations - before_count
        try:
            buffers = {}
            for index in self.streamed:
                layout, _, source_views = self.host_layers.layers[index]
                buffers[index] = layout.views(flat)
            return {"flat": flat, "views": buffers, "free": None}
        except BaseException:
            if flat is not None:
                self.resources.device_pool.release(flat)
            raise

    def install(self, model):
        original = model.forward
        self.model, self.original = model, original

        @wraps(original)
        def forward(*args, **kwargs):
            caller = torch.cuda.current_stream(self.device)
            try:
                with torch.cuda.stream(self.compute_stream):
                    if caller != self.compute_stream:
                        self.compute_stream.wait_stream(caller)
                    self.begin()
                    output = original(*args, **kwargs)
                    self.complete.record(self.compute_stream)
                if caller != self.compute_stream:
                    caller.wait_event(self.complete)
                    logits = output.logits if hasattr(output, "logits") else output[0]
                    logits.record_stream(caller)
                return output
            except BaseException:
                self.drain()
                raise

        model.forward = forward
        for layer, placement in zip(model.model.layers, self.state.layers):
            if placement.execution_device == "cpu" or placement.index in self.order:
                continue
            index = placement.index
            self.hooks.append(layer.register_forward_pre_hook(
                lambda module, args, index=index: self.events[index]["compute_start"].record(self.compute_stream)))
            self.hooks.append(layer.register_forward_hook(
                lambda module, args, output, index=index: self.events[index]["compute_end"].record(self.compute_stream)))
        self.installed = True

    def reset(self):
        self.totals = {"copy_device_ms": 0.0, "exposed_copy_wait_ms": 0.0, "layer_compute_span_ms": 0.0,
                       "copy_compute_span_overlap_ms": 0.0, "wire_h2d_bytes": 0, "payload_h2d_bytes": 0,
                       "copy_operations": 0, "steps": 0, "host_staging_ms": 0.0}
        self.depth_history = []
        self.step_metrics = []

    def begin(self):
        self.scheduled = {}
        self.origin.record(self.compute_stream)
        self.host_stage_start_ms = self.resources.host_stage_ms
        if self.options.asynchronous:
            self.copy_stream.wait_event(self.origin)
            for order in range(min(self.depth + 1, len(self.streamed))):
                self.schedule(order)

    def schedule(self, order):
        if order in self.scheduled or order >= len(self.streamed):
            return
        index = self.streamed[order]
        slot = self.slots[order % (self.depth + 1)]
        events = self.events[index]
        with torch.cuda.stream(self.copy_stream):
            if slot["free"] is not None:
                self.copy_stream.wait_event(slot["free"])
            events["copy_start"].record(self.copy_stream)
            self.copy_weights(index, slot)
            events["copy_end"].record(self.copy_stream)
        self.scheduled[order] = slot

    def copy_weights(self, index, slot):
        layout, source, views = self.host_layers.layers[index]
        if self.options.packed:
            self.resources.copy(source, slot["flat"][:layout.elements])
            operations = 1 if source.is_pinned() else ceil(source.nbytes / self.options.chunk_bytes)
            wire = source.nbytes
        else:
            for name, destination in slot["views"][index].items():
                if self.options.asynchronous:
                    self.resources.copy(views[name], destination)
                else:
                    destination.copy_(views[name], non_blocking=False)
            operations = len(slot["views"][index])
            wire = sum(value.nbytes for value in slot["views"][index].values())
        self.totals["wire_h2d_bytes"] += wire
        self.totals["payload_h2d_bytes"] += layout.payload_bytes
        self.totals["copy_operations"] += operations
        self.state.copies.weight_h2d_bytes += wire

    def execute(self, index, block, hidden_states, kwargs):
        order = self.order[index]
        events = self.events[index]
        if self.options.asynchronous:
            slot = self.scheduled[order]
            events["wait"].record(self.compute_stream)
            self.compute_stream.wait_event(events["copy_end"])
        else:
            slot = self.slots[0]
            torch.cuda.synchronize(self.device)
            events["wait"].record(self.compute_stream)
            events["copy_start"].record(self.compute_stream)
            self.copy_weights(index, slot)
            events["copy_end"].record(self.compute_stream)
        events["compute_start"].record(self.compute_stream)
        output = torch.func.functional_call(block, slot["views"][index], (hidden_states,), kwargs)
        events["compute_end"].record(self.compute_stream)
        slot["free"] = events["compute_end"]
        if self.options.asynchronous:
            self.schedule(order + self.depth + 1)
        return output

    def collect(self):
        # tokens.item() already completed the model's required compute dependency.
        if not self.complete.query():
            raise RuntimeError("Collect transfer events only after token completion.")
        copy_ranges, compute_ranges = [], []
        waits = []
        for layer in self.state.layers:
            events = self.events[layer.index]
            if layer.execution_device != "cpu":
                compute_ranges.append((self.origin.elapsed_time(events["compute_start"]),
                                       self.origin.elapsed_time(events["compute_end"])))
            if layer.index in self.order:
                copy_ranges.append((self.origin.elapsed_time(events["copy_start"]),
                                    self.origin.elapsed_time(events["copy_end"])))
                waits.append(events["wait"].elapsed_time(events["compute_start"]))
        copy_ms = sum(end - start for start, end in copy_ranges)
        compute_ms = sum(end - start for start, end in compute_ranges)
        self.totals["copy_device_ms"] += copy_ms
        self.totals["exposed_copy_wait_ms"] += sum(waits)
        self.totals["layer_compute_span_ms"] += compute_ms
        self.totals["copy_compute_span_overlap_ms"] += intersections(copy_ranges, compute_ranges)
        self.totals["steps"] += 1
        self.totals["host_staging_ms"] += self.resources.host_stage_ms - self.host_stage_start_ms
        self.depth_history.append(self.depth)
        if self.options.measure:
            self.step_metrics.append({"copy_device_ms": copy_ms, "exposed_copy_wait_ms": sum(waits),
                                      "compute_span_ms": compute_ms, "prefetch_depth": self.depth})
        if self.options.mode == "adaptive" and self.streamed:
            requested = ceil(copy_ms / max(compute_ms, .001))
            self.depth = min(self.max_depth, max(1, requested))
        self.state.copies.weight_h2d_ms = self.totals["copy_device_ms"]

    def metrics(self):
        total = self.totals
        allocation_ms = self.allocated_ms - self.reported_allocation_ms
        allocations = self.allocations - self.reported_allocations
        self.reported_allocation_ms = self.allocated_ms
        self.reported_allocations = self.allocations
        return {**total, "prefetch_requested": self.options.depth, "prefetch_capacity": self.max_depth,
                "prefetch_depths": self.depth_history, "stage_buffer_count": len(self.slots),
                **({"step_timings": self.step_metrics} if self.options.measure else {}),
                "stage_allocation_ms": allocation_ms, "stage_allocations": allocations,
                "effective_h2d_gb_s": (total["wire_h2d_bytes"] / total["copy_device_ms"] / 1e6
                                      if total.get("copy_device_ms", 0) else None)}

    def drain(self):
        self.copy_stream.synchronize()
        self.compute_stream.synchronize()

    def close(self):
        if not self.complete.query():
            self.drain()
        for hook in self.hooks:
            hook.remove()
        for slot in self.slots:
            if slot["flat"] is not None:
                self.resources.device_pool.release(slot["flat"])
        self.slots.clear()
        self.scheduled.clear()
        self.hooks.clear()
        self.host_layers = None
        if self.installed:
            if getattr(self.original, "__func__", None) is getattr(type(self.model), "forward", None):
                del self.model.forward
            else:
                self.model.forward = self.original
            self.model = self.original = None
            self.installed = False
        self.state.pipeline = None
