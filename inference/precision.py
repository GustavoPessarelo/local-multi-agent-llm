"""Calibrated request-boundary precision selection, independent of CUDA kernels."""
from dataclasses import dataclass
from math import isfinite
from .offload import request_workspace_bytes


@dataclass(frozen=True)
class PrecisionChoice:
    model: str
    score_ms: float
    quality: float | None
    reason: str


class AdaptivePrecision:
    def __init__(self, registry, aliases):
        self.registry, self.config = registry, aliases
        self.previous = {}
        self.placement_bytes = {}
        for alias, row in aliases.items():
            if alias in registry.aliases or not 0 <= row.get("quality_floor", .95) <= 1:
                raise ValueError("Adaptive alias must be unique and its quality floor must be in [0, 1].")
            fallback = registry.aliases[row["fallback"]]
            for candidate in row["variants"]:
                entry = registry.aliases[candidate["model"]]
                if (entry.spec.checkpoint, entry.spec.revision, entry.spec.context_limit) != (
                    fallback.spec.checkpoint, fallback.spec.revision, fallback.spec.context_limit):
                    raise ValueError("Adaptive variants must share checkpoint, revision and context semantics.")
                if entry.tokenizer is not fallback.tokenizer and (
                    entry.tokenizer.get_vocab(), entry.tokenizer.chat_template, entry.tokenizer.special_tokens_map) != (
                    fallback.tokenizer.get_vocab(), fallback.tokenizer.chat_template, fallback.tokenizer.special_tokens_map):
                    raise ValueError("Adaptive variants must share tokenization and chat-template semantics.")
                if not 0 <= candidate.get("quality", 0) <= 1 or not isfinite(candidate.get("latency_ms", 0)) or candidate.get("latency_ms", 0) < 0:
                    raise ValueError("Invalid calibrated quality or latency.")
                if any(not 0 <= value <= 1 for value in candidate.get("roles", {}).values()):
                    raise ValueError("Role quality scores must be in [0, 1].")
            registry.aliases[alias] = fallback

    @staticmethod
    def quality(candidate, role, protocol):
        if protocol and "protocol_roles" in candidate:
            role = {"routing": "triage", "coding": "code", "reasoning": "math", "final": "writing"}.get(role, role)
            return candidate["protocol_roles"].get(role, 0)
        return candidate.get("roles", {}).get(role, candidate.get("quality", 0))

    def choose(self, alias, tokens, role=None, protocol=False):
        row, registry = self.config[alias], self.registry
        floor = row.get("quality_floor", .95)
        role = role or "default"
        choices = []
        for candidate in row["variants"]:
            if not candidate.get("calibrated", False):
                continue
            quality = self.quality(candidate, role, protocol)
            if quality < floor:
                continue
            if (candidate.get("mean_kl", 0) > row.get("max_mean_kl", float("inf")) or
                    candidate.get("perplexity_ratio", 1) > row.get("max_perplexity_ratio", float("inf"))):
                continue
            entry = registry.aliases[candidate["model"]]
            spec = entry.spec
            cache_key = (spec.key, spec.context_limit, spec.gpu_budget_bytes, spec.cpu_layers,
                         spec.offload_ratio, registry.gpu_budget_bytes)
            if cache_key not in self.placement_bytes:
                state = registry._placement(entry, entry.host_model or entry.template)[2]
                self.placement_bytes[cache_key] = (state.gpu_required_bytes, state.execution_workspace_bytes,
                                                  state.dequant_workspace_bytes)
            required, base_workspace, dequant = self.placement_bytes[cache_key]
            workspace = request_workspace_bytes(entry.config, tokens, dequant, registry.attention_kernel,
                len(spec.cpu_layers) < entry.config.num_hidden_layers)
            required += max(0, workspace - base_workspace)
            occupied = sum(e.gpu_charge for e in registry.entries.values() if e is not entry)
            pressure = max(0, occupied + required + registry.external_gpu_reserve_bytes - registry.gpu_budget_bytes)
            bandwidth = registry.scheduler.bandwidth if registry.scheduler else row.get("bandwidth_bytes_per_ms", 10e6)
            transfer_bytes = entry.gpu_restore_bytes or min(entry.weight_bytes, required)
            partial = registry.scheduler.partial if registry.scheduler else None
            if partial is not None and partial.key == entry.spec.key:
                transfer_bytes = max(0, transfer_bytes - partial.transferred)
            transfer_ms = 0 if entry.backend is not None else (
                entry.gpu_restore_ms * transfer_bytes / max(1, entry.gpu_restore_bytes)
                if entry.gpu_restore_ms and entry.gpu_restore_bytes else transfer_bytes / bandwidth)
            if entry.host_model is None:
                transfer_ms += getattr(entry, "host_load_ms", 0) or candidate.get("host_load_ms", 0)
            # The profile records measured prefill/decode latency at a known prompt length.
            compute = candidate.get("decode_ms", candidate["latency_ms"]) + candidate.get("prefill_ms", 0) * tokens / max(1, candidate.get("prompt_tokens", tokens))
            score = compute + transfer_ms + pressure / bandwidth
            choices.append(PrecisionChoice(candidate["model"], score, quality,
                                           "calibrated_quality_residency_transfer_and_kv_pressure"))
        if not choices:
            fallback = next((candidate for candidate in row["variants"] if candidate["model"] == row["fallback"]), {})
            quality = self.quality(fallback, role, protocol) if fallback else None
            return PrecisionChoice(row["fallback"], 0, quality, "configured_fallback_no_eligible_calibration")
        return min(choices, key=lambda choice: (choice.score_ms, choice.model))

    def successors(self, trace):
        # Keep next-use aggregation keyed by the precision variant actually predicted.
        for hint in trace.successors:
            alias = hint.get("model")
            if alias in self.config:
                pinned = hint.get("precision_variant")
                if pinned in {candidate["model"] for candidate in self.config[alias]["variants"]}:
                    selected = PrecisionChoice(pinned, 0, None, "return_to_pinned_invocation")
                else:
                    selected = self.choose(alias, 256, hint.get("role") or hint.get("agent_id"), trace.route_protocol)
                self.registry.aliases[alias] = self.registry.aliases[selected.model]

    def select(self, alias, prompt, trace):
        key = (trace.invocation_id or trace.session_id or trace.run_id, trace.agent_id, alias)
        previous = self.previous.get(key)
        if trace.invocation_id and previous is not None:
            choice = PrecisionChoice(previous, 0, None, "pinned_for_invocation")
        else:
            choice = self.choose(alias, len(prompt), trace.agent_role or trace.agent_id, trace.route_protocol)
        return self.registry.aliases[choice.model], {
            "requested_alias": alias, "selected_variant": choice.model, "previous_variant": previous,
            "variant_changed": previous is not None and previous != choice.model,
            "estimated_selection_cost_ms": choice.score_ms, "calibrated_quality": choice.quality,
            "quality_domain": "delegate-v1" if trace.route_protocol else "chat",
            "reason": choice.reason,
        }

    def record(self, alias, trace, model):
        self.previous[(trace.invocation_id or trace.session_id or trace.run_id, trace.agent_id, alias)] = model
        if len(self.previous) > 4096:
            self.previous.pop(next(iter(self.previous)))
