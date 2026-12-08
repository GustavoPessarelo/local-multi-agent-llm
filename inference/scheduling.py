"""Graph prediction and bounded, event-owned speculative weight residency."""
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations
import math
import re
import weakref
from time import perf_counter

import torch


@dataclass(frozen=True)
class SchedulerOptions:
    max_prefetch_bytes: int = 1024 * 1024**2
    chunk_bytes: int = 64 * 1024**2
    minimum_probability: float = .6
    max_copy_ms: float = 12
    bandwidth_gb_s: float = 8
    horizon_tokens: int = 64
    contention_ratio: float = 1.3
    prefetch_ttl_seconds: float = 30

    def __post_init__(self):
        if (not all(math.isfinite(v) for v in (self.minimum_probability, self.max_copy_ms, self.bandwidth_gb_s,
                                               self.contention_ratio, self.prefetch_ttl_seconds))
                or self.max_prefetch_bytes < 0 or min(self.chunk_bytes, self.horizon_tokens) < 1
                or self.chunk_bytes % 2 or not 0 <= self.minimum_probability <= 1
                or min(self.max_copy_ms, self.bandwidth_gb_s, self.prefetch_ttl_seconds) <= 0 or self.contention_ratio <= 1):
            raise ValueError("Invalid graph scheduler limits.")


def validate_successors(hints):
    if not isinstance(hints, list) or len(hints) > 128:
        raise ValueError("Provide at most 128 reachable successor hints.")
    for hint in hints:
        if not isinstance(hint, dict):
            raise ValueError("Successor hints must be objects.")
        for name in ("agent_id", "model"):
            if not isinstance(hint.get(name), str) or not 0 < len(hint[name]) <= 256:
                raise ValueError(f"Successor {name} must be a nonempty string of at most 256 characters.")
        depth = hint.get("depth", 1)
        if type(depth) is not int or not 1 <= depth <= 8:
            raise ValueError("Successor depth must be an integer between 1 and 8.")
        probability = hint.get("probability")
        if probability is not None and (isinstance(probability, bool) or not isinstance(probability, (int, float))
                                        or not math.isfinite(probability) or not 0 <= probability <= 1):
            raise ValueError("Successor probability must be finite and between zero and one.")
        if "parent_agent_id" in hint and (not isinstance(hint["parent_agent_id"], str)
                                          or not 0 < len(hint["parent_agent_id"]) <= 256):
            raise ValueError("Invalid successor parent agent.")
        if depth > 1 and not hint.get("parent_agent_id"):
            raise ValueError("Reachable successors beyond one hop must identify their parent agent.")
        if "role" in hint and (not isinstance(hint["role"], str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", hint["role"])):
            raise ValueError("Invalid successor precision role.")
    return hints


@dataclass
class Prediction:
    probability: float = 0
    discounted_probability: float = 0
    distance: int = 99


class GraphPredictor:
    def __init__(self):
        self.histories = OrderedDict()

    def context(self, trace):
        # Old clients have no graph ID. Separate their topology/model signatures.
        return trace.graph_id or tuple(sorted((h.get("parent_agent_id", trace.agent_id) or "",
                                               h["agent_id"], h["model"]) for h in trace.successors))

    def transitions(self, context, parent, children):
        counts = self.histories.get(context, {}).get(parent, Counter())
        denominator = sum(counts.values()) + len(children)
        explicit = any(h.get("probability") is not None for h in children)
        if explicit:
            weights = [h.get("probability", 0) for h in children]
            total = sum(weights)
            # Explicit mass below one permits terminal outcomes.
            prior = [p / max(1, total) for p in weights]
            strength = 2
            return [(strength * p + counts[h["agent_id"]]) / (strength + sum(counts.values()))
                    for p, h in zip(prior, children)]
        return [(counts[h["agent_id"]] + 1) / max(1, denominator) for h in children]

    def predict(self, trace, aliases, selected=None):
        children = defaultdict(list)
        for hint in trace.successors:
            parent = hint.get("parent_agent_id", trace.agent_id)
            children[parent].append(hint)
        predictions = defaultdict(Prediction)
        context = self.context(trace)
        frontier = [(trace.agent_id, 1., 0, frozenset(), frozenset())]
        visits = 0
        while frontier and visits < 512:
            parent, mass, distance, path, seen_models = frontier.pop(0)
            if distance >= 4 or parent in path:
                continue
            next_hints = children[parent]
            probabilities = self.transitions(context, parent, next_hints)
            for hint, probability in zip(next_hints, probabilities):
                if distance == 0 and selected is not None:
                    probability = float(hint["agent_id"] == selected)
                probability *= mass
                if probability <= 0 or hint["model"] not in aliases:
                    continue
                model = aliases[hint["model"]].spec.key
                if model not in seen_models:
                    result = predictions[model]
                    result.probability = min(1., result.probability + probability)
                    result.discounted_probability += probability * .45**distance
                    result.distance = min(result.distance, distance + 1)
                frontier.append((hint["agent_id"], probability, distance + 1, path | {parent}, seen_models | {model}))
                visits += 1
        return dict(predictions)

    def observe(self, trace, target):
        if not trace.agent_id or not trace.successors:
            return
        context = self.context(trace)
        history = self.histories.setdefault(context, {})
        self.histories.move_to_end(context)
        counts = history.setdefault(trace.agent_id, Counter())
        counts[target] += 1
        if sum(counts.values()) > 1024:
            for key in counts:
                counts[key] = max(1, counts[key] // 2)
        while len(self.histories) > 256:
            self.histories.popitem(last=False)


class RouteDetector:
    def __init__(self, trace):
        self.allowed = {h["agent_id"] for h in trace.successors if h.get("depth", 1) == 1}
        self.target = None

    def observe(self, text, complete=False):
        # A partial token ending at an agent ID is not yet a complete protocol line.
        match = re.match(r"\s*DELEGATE\s*:?\s*([A-Za-z0-9_-]+)[ \t]*(?:\r?\n|$)", text, re.I)
        if match and (complete or match.group(0).endswith("\n")) and match[1] in self.allowed:
            self.target = match[1]
        return self.target


class OfflineOracle:
    """Exact minimum-transfer residency for a known, small, variable-size trace.

    This is an experiment-only lower bound on required H2D bytes. It predicts
    neither runtime latency nor KV costs and is never exposed by the server.
    """
    def __init__(self, sequence, charges, restore_bytes, budget):
        self.sequence = tuple(sequence)
        self.charges, self.restore_bytes, self.budget = charges, restore_bytes, budget
        self.position = 0

    def choices(self, resident, requested):
        others = sorted(set(resident) - {requested})
        for size in range(len(others) + 1):
            for retained in combinations(others, size):
                choice = tuple(sorted((*retained, requested)))
                if sum(self.charges[m] for m in choice) <= self.budget:
                    yield choice

    @lru_cache(None)
    def cost(self, position, resident):
        if position == len(self.sequence):
            return 0
        requested = self.sequence[position]
        miss = 0 if requested in resident else self.restore_bytes[requested]
        return miss + min(self.cost(position + 1, choice) for choice in self.choices(resident, requested))

    def select(self, requested, resident):
        if self.position >= len(self.sequence) or self.sequence[self.position] != requested:
            raise ValueError("Oracle trace does not match the executed model sequence.")
        choice = min(self.choices(resident, requested),
                     key=lambda c: (self.cost(self.position + 1, c), -len(c), c))
        self.position += 1
        return set(choice)


@dataclass
class PrefetchedWeight:
    tensor: object
    elements: int = 0
    ready: object = None
    wait_start: object = None
    wait_end: object = None


@dataclass
class PartialModel:
    key: object
    run_id: str
    weights: dict = field(default_factory=dict)
    timings: list = field(default_factory=list)
    expires_at: float = float("inf")

    @property
    def bytes(self):
        return sum(w.tensor.nbytes for w in self.weights.values())

    @property
    def transferred(self):
        return sum(w.elements * w.tensor.element_size() for w in self.weights.values())


class GraphScheduler:
    def __init__(self, registry, options):
        self.registry, self.options = registry, options
        self.predictor = GraphPredictor()
        self.predictions = {}
        self.partial = None
        self.stream = None
        self.bandwidth = options.bandwidth_gb_s * 1e6  # bytes/ms
        self.step_ms = {}
        self.lengths = {}
        self.totals = Counter()
        self.trace = None
        self.detector = None
        self.candidates = {}
        self.observed_transition = True
        self.host_copy_bytes_per_ms = None

    @property
    def allocated_bytes(self):
        return self.partial.bytes if self.partial else 0

    def retention(self, entry, tier):
        prediction = self.predictions.get(entry.spec.key)
        if prediction is None:
            return 0
        size = entry.gpu_charge if tier == "gpu" else entry.weight_bytes
        restore = entry.gpu_restore_bytes or entry.weight_bytes
        cost_ms = entry.gpu_restore_ms if tier == "gpu" and entry.gpu_restore_ms else restore / self.bandwidth
        return prediction.discounted_probability * cost_ms / max(1, size)

    def begin(self, trace, entry):
        self.request_before = dict(self.totals)
        if self.trace and not self.observed_transition and self.trace.run_id == trace.run_id:
            allowed = {h["agent_id"] for h in self.trace.successors if h.get("depth", 1) == 1}
            if trace.agent_id in allowed:
                self.predictor.observe(self.trace, trace.agent_id)
        if self.partial and self.partial.key != entry.spec.key:
            self.discard("wrong_next_model")
        self.trace = trace
        self.detector = RouteDetector(trace)
        self.predictions = self.predictor.predict(trace, self.registry.aliases)
        self.contended = False
        self.last_copy = False
        self.route_at_token = None
        self.last_text = ""
        self.request_spec_peak = self.allocated_bytes
        self.observed_transition = False
        self.last_token_at = None

    def discard(self, reason, partial=None):
        partial = partial or self.partial
        if partial is None:
            return
        started = perf_counter()
        for weight in partial.weights.values():
            if weight.ready is not None:
                weight.ready.synchronize()  # Required lifetime boundary, never abandon DMA.
        self.collect(partial)
        self.totals["wasted_prefetch_bytes"] += partial.transferred
        self.totals["unused_prefetch_models"] += 1
        self.totals["cleanup_wait_ms"] += (perf_counter() - started) * 1000
        self.totals[f"cancel_{reason}"] += 1
        if partial is self.partial:
            self.partial = None

    def collect(self, partial):
        remaining = []
        for start, end in partial.timings:
            if end.query():
                self.totals["prefetch_device_ms"] += start.elapsed_time(end)
            else:
                remaining.append((start, end))
        partial.timings = remaining

    def take(self, entry):
        if self.partial is None or self.partial.key != entry.spec.key:
            return None
        partial, self.partial = self.partial, None
        return partial

    def expire(self):
        if self.partial and perf_counter() >= self.partial.expires_at:
            self.discard("expired")

    def consumed(self, partial):
        if partial is None:
            return 0, 0.
        self.collect(partial)
        useful = partial.transferred
        self.totals["useful_prefetch_bytes"] += useful
        self.totals["useful_prefetch_models"] += 1
        wait = sum(w.wait_start.elapsed_time(w.wait_end) for w in partial.weights.values()
                   if w.wait_start is not None)
        self.totals["exposed_prefetch_wait_ms"] += wait
        return useful, wait

    def observe(self, entry, options, tokens, step_ms, complete):
        now = perf_counter()
        interval_ms = (now - self.last_token_at) * 1000 if self.last_token_at else step_ms
        self.last_token_at = now
        if self.partial:
            self.collect(self.partial)
        # Decode only a bounded first line. Generation and RNG remain untouched.
        if self.detector.target is None and len(self.last_text) < 512:
            self.last_text = entry.tokenizer.decode(tokens[:128], skip_special_tokens=True,
                                                     clean_up_tokenization_spaces=False)
            previous = self.detector.target
            selected = self.detector.observe(self.last_text, complete)
            if selected and previous is None:
                self.route_at_token = len(tokens)
                self.totals["early_routes"] += int(not complete)
                self.predictions = self.predictor.predict(self.trace, self.registry.aliases, selected)
                chosen = next(h["model"] for h in self.trace.successors if h["agent_id"] == selected
                              and h.get("depth", 1) == 1)
                if self.partial and self.partial.key != self.registry.aliases.get(chosen, entry).spec.key:
                    self.discard("route_changed")
                self.registry._cancel_host_prefetches(except_key=self.registry.aliases.get(chosen, entry).spec.key)
        baseline = self.step_ms.get(entry.spec.key, step_ms)
        if self.last_copy and len(tokens) > 2 and interval_ms > max(baseline + 2, baseline * self.options.contention_ratio):
            self.contended = True
            self.totals["skip_observed_contention"] += 1
        if len(tokens) > 1 and not self.last_copy:
            self.step_ms[entry.spec.key] = .8 * baseline + .2 * step_ms
        self.last_copy = False
        if complete or self.contended or self.registry.policy != "graph-prefetch" or not self.trace.run_id:
            return
        expected = self.lengths.get((self.predictor.context(self.trace), self.trace.agent_id), self.options.horizon_tokens)
        window = max(0, min(options.max_tokens, expected) - len(tokens)) * baseline
        self.prefetch(entry, window)

    def prefetch(self, active, window_ms):
        ranked = sorted(self.predictions.items(), key=lambda item: (
            -item[1].discounted_probability, item[1].distance, item[0].checkpoint))
        if not ranked or window_ms <= 0:
            return
        key, prediction = ranked[0]
        if key == active.spec.key or prediction.probability < self.options.minimum_probability:
            return
        target = self.registry.entries[key]
        if target.backend is not None:
            self.totals["skip_resident"] += 1
            return
        if not self.registry.prepare_host_speculative(target):
            return
        if self.options.max_prefetch_bytes == 0:
            self.totals["skip_gpu_prefetch_disabled"] += 1
            return
        pipeline = active.backend.offload_state.pipeline
        if pipeline is not None and pipeline.streamed:
            self.totals["skip_layer_transfer_contention"] += 1
            return
        if pipeline is None and any(p.execution_device == "cpu" for p in active.backend.offload_state.layers):
            self.totals["skip_cpu_execution_sync"] += 1
            return
        if self.registry.resources is None or not self.registry.resources.options.asynchronous:
            self.totals["skip_synchronous_backend"] += 1
            return
        if self.partial and self.partial.key != key:
            self.discard("prediction_changed")
        if self.stream is None:
            self.stream = torch.cuda.Stream(device=self.registry.monitor.device, priority=0)
        partial = self.partial or PartialModel(key, self.trace.run_id,
                                               expires_at=perf_counter() + self.options.prefetch_ttl_seconds)
        if key not in self.candidates:
            _, _, state, _ = self.registry._placement(target, target.host_model)
            resident = {f"model.layers.{p.index}" for p in state.layers if p.weight_device != "cpu"}
            seen, values = set(), []
            for name, tensor in target.host_model.named_parameters(remove_duplicate=False):
                module = ".".join(name.split(".")[:3]) if name.startswith("model.layers.") else None
                if (module is None or module in resident) and tensor.is_contiguous() and tensor.data_ptr() not in seen:
                    seen.add(tensor.data_ptr())
                    values.append((name, tensor))
            # Plans must not retain CPU master weights across host eviction.
            candidates = [(name, weakref.ref(tensor), tensor.is_pinned())
                          for name, tensor in sorted(values, key=lambda pair: (-pair[1].nbytes, pair[0]))]
            self.candidates[key] = (candidates, any(pinned for _, _, pinned in candidates))
        candidates, any_pinned = self.candidates[key]
        if (self.host_copy_bytes_per_ms and not any_pinned
                and (2 * prediction.probability - 1.05) / self.bandwidth <= 1 / self.host_copy_bytes_per_ms):
            self.totals["skip_cost"] += 1
            return
        spare = (self.registry.gpu_budget_bytes - sum(e.gpu_charge for e in self.registry.entries.values())
                 - self.allocated_bytes - self.registry.external_gpu_reserve_bytes)
        resource = self.registry.resources
        for name, reference, pinned in candidates:
            source = reference()
            if source is None:
                self.candidates.pop(key, None)
                return
            weight = partial.weights.get(source.data_ptr())
            if weight is not None and weight.elements == source.numel():
                continue
            if weight is None and (source.nbytes > spare or partial.bytes + source.nbytes > self.options.max_prefetch_bytes):
                continue
            itemsize = source.element_size()
            count = min(source.numel() - (weight.elements if weight else 0), self.options.chunk_bytes // itemsize)
            duration = count * itemsize / self.bandwidth
            host_cost = (count * itemsize / self.host_copy_bytes_per_ms
                         if self.host_copy_bytes_per_ms and not pinned else 0.)
            utility = (prediction.probability * min(duration, window_ms)
                       - (1 - prediction.probability) * duration - .05 * duration - host_cost)
            if utility <= 0 or duration > min(window_ms, self.options.max_copy_ms):
                self.totals["skip_cost"] += 1
                continue
            try:
                if weight is None:
                    resource.device_pool.trim(max(0, spare - source.nbytes))
                    # The observer runs in inference_mode, but these persistent
                    # weights must remain normal tensors when rebound at activation.
                    with torch.inference_mode(False), torch.no_grad():
                        destination = torch.empty_like(source, device=self.registry.monitor.device)
                    weight = PrefetchedWeight(destination)
                    partial.weights[source.data_ptr()] = weight
                    if self.partial is None:
                        self.partial = partial
                        self.totals["prefetch_models_started"] += 1
                        self.registry._ensure_maintenance()
                with torch.cuda.stream(self.stream):
                    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    start.record()
                    before = resource.host_stage_ms
                    self.totals["attempted_prefetch_h2d_bytes"] += count * itemsize
                    resource.copy(source.reshape(-1)[weight.elements:weight.elements + count],
                                  weight.tensor.reshape(-1)[weight.elements:weight.elements + count], self.stream)
                    host_ms = resource.host_stage_ms - before
                    self.totals["prefetch_host_staging_ms"] += host_ms
                    if host_ms > .001 and count * itemsize >= self.options.chunk_bytes // 2:
                        self.host_copy_bytes_per_ms = count * itemsize / host_ms
                    end.record()
                weight.elements += count
                weight.ready = end
                partial.timings.append((start, end))
                self.totals["speculative_h2d_bytes"] += count * itemsize
                self.totals["prefetch_chunks"] += 1
                self.totals["peak_speculative_allocated_bytes"] = max(
                    self.totals["peak_speculative_allocated_bytes"], self.allocated_bytes)
                self.request_spec_peak = max(self.request_spec_peak, self.allocated_bytes)
                self.last_copy = True
            except torch.OutOfMemoryError:
                # A copy or event allocation may fail after DMA was submitted.
                # Drain this stream before releasing any staging ownership.
                self.stream.synchronize()
                self.totals["skip_allocator_pressure"] += 1
                self.contended = True
                self.discard("allocator_pressure")
            except BaseException:
                self.stream.synchronize()
                self.discard("copy_failure")
                raise
            return
        self.totals["skip_capacity_or_complete"] += 1

    def finish(self, entry, result, cancelled=False):
        target = self.detector.target if self.detector else None
        if result is not None:
            final_target = RouteDetector(self.trace).observe(result.text, complete=True)
            if target and final_target != target:
                self.discard("route_invalidated")
                self.registry._cancel_host_prefetches(wait=True)
            target = final_target
            count = result.metrics["generated_tokens"]
            slot = (self.predictor.context(self.trace), self.trace.agent_id)
            self.lengths[slot] = .8 * self.lengths.get(slot, count) + .2 * count
            bandwidth = result.metrics.get("transfers", {}).get("effective_h2d_gb_s")
            if bandwidth:
                self.bandwidth = .7 * self.bandwidth + .3 * bandwidth * 1e6
            if not self.totals["prefetch_chunks"] - self.request_before.get("prefetch_chunks", 0):
                measured = result.metrics.get("tpot_ms")
                if measured:
                    self.step_ms[entry.spec.key] = measured
            while len(self.lengths) > 2048:
                self.lengths.pop(next(iter(self.lengths)))
        if target or self.trace.route_protocol:
            self.predictor.observe(self.trace, target)
            self.observed_transition = True
        terminal = result is not None and (self.trace.route_protocol or re.match(r"\s*FINAL\b", result.text, re.I)) and not target
        if cancelled or terminal:
            self.discard("cancelled" if cancelled else "terminal")
            self.registry._cancel_host_prefetches(wait=True)
        elif self.partial:
            self.partial.expires_at = perf_counter() + self.options.prefetch_ttl_seconds
        return {key: value - self.request_before.get(key, 0) for key, value in self.totals.items()} | {
            "predictions": [{"model": key.checkpoint, "probability": p.probability, "distance": p.distance}
                            for key, p in self.predictions.items()],
            "early_route_token": self.route_at_token, "speculative_allocated_bytes": self.allocated_bytes,
            "peak_speculative_allocated_bytes": self.request_spec_peak,
            "estimated_bandwidth_gb_s": self.bandwidth / 1e6}
