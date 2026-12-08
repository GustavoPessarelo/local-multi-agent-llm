from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter
from time import sleep
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM

from .backend import GenerationOptions, ModelKey, RequestTrace
from .registry import ModelRegistry, ModelSpec
from .scheduling import GraphPredictor, OfflineOracle, Prediction, RouteDetector, SchedulerOptions, validate_successors
from .test_registry import Tokenizer
from .transfers import TransferOptions


class PredictionTests(TestCase):
    def setUp(self):
        self.aliases = {name: SimpleNamespace(spec=SimpleNamespace(key=ModelKey(model, "rev", "bfloat16")))
                        for name, model in (("a", "large"), ("alias", "large"), ("b", "small"))}

    def trace(self, hints):
        return RequestTrace("request", perf_counter(), "run", "root", tuple(hints), "graph")

    def test_aggregate_alias_probabilities_and_reachable_next_use(self):
        trace = self.trace([
            {"agent_id": "x", "model": "a", "probability": .4},
            {"agent_id": "y", "model": "alias", "probability": .6},
            {"agent_id": "z", "model": "b", "parent_agent_id": "x", "depth": 2},
            {"agent_id": "root", "model": "a", "parent_agent_id": "z", "depth": 3},
        ])
        predictions = GraphPredictor().predict(trace, self.aliases)
        self.assertEqual(predictions[self.aliases["a"].spec.key].probability, 1)
        self.assertEqual(predictions[self.aliases["a"].spec.key].distance, 1)
        self.assertEqual(predictions[self.aliases["b"].spec.key].probability, .4)
        self.assertEqual(predictions[self.aliases["b"].spec.key].distance, 2)

    def test_learned_transitions_include_terminal_outcomes_and_selected_branch(self):
        trace = self.trace([{"agent_id": "x", "model": "a"}, {"agent_id": "y", "model": "b"}])
        predictor = GraphPredictor()
        for _ in range(8):
            predictor.observe(trace, "x")
        predictor.observe(trace, None)
        probabilities = predictor.predict(trace, self.aliases)
        self.assertAlmostEqual(probabilities[self.aliases["a"].spec.key].probability, 9 / 11)
        selected = predictor.predict(trace, self.aliases, selected="y")
        self.assertEqual(set(selected), {self.aliases["b"].spec.key})
        self.assertEqual(selected[self.aliases["b"].spec.key].probability, 1)
        other = replace(trace, graph_id="other")
        self.assertEqual(predictor.predict(other, self.aliases)[self.aliases["a"].spec.key].probability, .5)

    def test_route_requires_complete_first_line_and_valid_direct_target(self):
        detector = RouteDetector(self.trace([{"agent_id": "worker", "model": "a"},
                                             {"agent_id": "deep", "model": "b", "depth": 2}]))
        self.assertIsNone(detector.observe("DELEGATE worker"))
        self.assertIsNone(detector.observe("DELEGATE\nworker"))
        self.assertIsNone(detector.observe("DELEGATE workers\n"))
        self.assertIsNone(detector.observe("FINAL\nDELEGATE worker\n"))
        self.assertIsNone(detector.observe("DELEGATE deep\n"))
        self.assertEqual(detector.observe("  DELEGATE: worker\r\ntask"), "worker")
        self.assertEqual(RouteDetector(self.trace([{"agent_id": "worker", "model": "a"}])).observe(
            "DELEGATE worker", complete=True), "worker")

    def test_bad_probabilities_and_unbounded_hints_are_rejected(self):
        for probability in (-1, 2, float("nan"), float("inf"), True, "1"):
            with self.assertRaises(ValueError):
                validate_successors([{"agent_id": "x", "model": "a", "probability": probability}])
        with self.assertRaises(ValueError):
            validate_successors([{"agent_id": "x", "model": "a"}] * 129)
        with self.assertRaises(ValueError):
            SchedulerOptions(chunk_bytes=3)

    def test_wrong_probability_prior_is_corrected_by_actual_transitions(self):
        trace = self.trace([{"agent_id": "x", "model": "a", "probability": .9},
                            {"agent_id": "y", "model": "b", "probability": .1}])
        predictor = GraphPredictor()
        for _ in range(4):
            predictor.observe(trace, "y")
        predicted = predictor.predict(trace, self.aliases)
        self.assertLess(predicted[self.aliases["a"].spec.key].probability, .6)

    def test_offline_oracle_handles_variable_sizes_not_just_farthest_next_use(self):
        sequence = ("large", "small", "other", "large", "small")
        charges = {"large": 6, "small": 1, "other": 5}
        costs = {"large": 60, "small": 10, "other": 50}
        oracle = OfflineOracle(sequence, charges, costs, 7)
        self.assertEqual(oracle.cost(0, ()), 180)
        resident, transferred = set(), 0
        for requested in sequence:
            transferred += costs[requested] if requested not in resident else 0
            resident = oracle.select(requested, resident)
            self.assertLessEqual(sum(charges[m] for m in resident), 7)
        self.assertEqual(transferred, oracle.cost(0, ()))
        with self.assertRaises(ValueError):
            oracle.select("large", resident)

    def test_graph_eviction_removes_incompatible_model_before_useful_small_model(self):
        spec = ModelSpec("fixture", "fixture", "rev", "fixture")
        large = SimpleNamespace(spec=SimpleNamespace(id="large", key=self.aliases["a"].spec.key),
                                gpu_charge=6, gpu_restore_bytes=6, gpu_restore_ms=10, gpu_last_used=2)
        small = SimpleNamespace(spec=SimpleNamespace(id="small", key=self.aliases["b"].spec.key),
                                gpu_charge=1, gpu_restore_bytes=1, gpu_restore_ms=2, gpu_last_used=1)
        registry = ModelRegistry([spec], 7, 100, "graph")
        registry.scheduler.predictions[large.spec.key] = Prediction(1, 1, 1)
        self.assertIs(registry._victim([small, large], "gpu", required=5), large)
        control = ModelRegistry([spec], 7, 100, "capacity")
        self.assertIs(control._victim([small, large], "gpu", required=5), large)
        baseline = ModelRegistry([spec], 7, 100, "lru")
        self.assertIs(baseline._victim([small, large], "gpu", required=5), small)

    def test_graph_eviction_preserves_predicted_reuse_when_both_victims_are_feasible(self):
        spec = ModelSpec("fixture", "fixture", "rev", "fixture")
        expensive = SimpleNamespace(spec=SimpleNamespace(id="expensive", key=self.aliases["a"].spec.key),
                                    gpu_charge=4, gpu_restore_bytes=4, gpu_restore_ms=40, gpu_last_used=1,
                                    weight_bytes=4, host_last_used=1)
        cheap = SimpleNamespace(spec=SimpleNamespace(id="cheap", key=self.aliases["b"].spec.key),
                                gpu_charge=2, gpu_restore_bytes=2, gpu_restore_ms=2, gpu_last_used=2,
                                weight_bytes=2, host_last_used=2)
        registry = ModelRegistry([spec], 7, 100, "graph")
        registry.scheduler.predictions = {expensive.spec.key: Prediction(.9, .9, 1),
                                          cheap.spec.key: Prediction(.1, .1, 1)}
        self.assertIs(registry._victim([expensive, cheap], "gpu", required=3), cheap)
        self.assertIs(registry._victim([expensive, cheap], "host"), cheap)
        registry.scheduler.predictions = {cheap.spec.key: Prediction(1, 1, 1)}
        self.assertIs(registry._victim([expensive, cheap], "gpu", required=3), expensive)


@skipUnless(torch.cuda.is_available(), "requires CUDA")
class GraphCudaTests(TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(47)
        self.temp = TemporaryDirectory()
        self.specs = []
        for index in range(3):
            config = Qwen2Config(hidden_size=64, intermediate_size=128, num_attention_heads=4,
                                 num_key_value_heads=2, num_hidden_layers=2, vocab_size=256)
            directory = str(Path(self.temp.name) / str(index))
            Qwen2ForCausalLM(config).to(torch.bfloat16).save_pretrained(directory)
            self.specs.append(ModelSpec(str(index), directory, "local", directory, context_limit=64))
        self.patch = patch("inference.registry.AutoTokenizer.from_pretrained", return_value=Tokenizer())
        self.patch.start()
        self.registry = None

    def tearDown(self):
        if self.registry:
            self.registry.unload()
        self.patch.stop()
        self.temp.cleanup()

    def load(self, offload=False, pin_scope="offload"):
        specs = [replace(s, offload_ratio=1 if offload and s.id == "0" else 0) for s in self.specs]
        self.registry = ModelRegistry(specs, 600 * 1024**2, 512 * 1024**2, "graph-prefetch",
                                      transfers=TransferOptions("packed", 8 * 1024**2, 65536, pin_scope=pin_scope),
                                      scheduler_options=SchedulerOptions(2 * 1024**2, 16384, .6, 12))
        self.registry.load()
        expected = {}
        for name in ("0", "1", "2"):
            expected[name] = self.generate(name).token_ids
        for entry in self.registry.entries.values():
            self.registry._drop_gpu(entry)
        return expected

    def generate(self, name, hint=None, cancel=None, emit=None):
        successors = ({"agent_id": "next", "model": hint},) if hint else ()
        trace = RequestTrace("request", perf_counter(), "run", "current", successors, "graph")
        return self.registry.resolve(name).generate([1, 3, 4], GenerationOptions(8), trace, cancel or Event(), emit)

    @torch.inference_mode()
    def test_partial_prefetch_is_consumed_without_recopy_and_preserves_logits(self):
        expected = self.load()
        self.assertEqual(self.generate("0", "1").token_ids, expected["0"])
        partial = self.registry.scheduler.partial
        self.assertIsNotNone(partial)
        transferred = partial.transferred
        self.assertGreater(transferred, 0)
        self.assertTrue(all(not torch.is_inference(w.tensor) for w in partial.weights.values()))
        self.assertLessEqual(self.registry.memory_stats()["admitted_gpu_bytes"] + partial.bytes, 600 * 1024**2)
        result = self.generate("1")
        self.assertEqual(result.token_ids, expected["1"])
        self.assertEqual(result.metrics["residency"]["prefetched_weight_bytes"], transferred)
        entry = self.registry.aliases["1"]
        self.assertEqual(result.metrics["residency"]["activation_h2d_weight_bytes"] + transferred, entry.gpu_restore_bytes)
        reference = AutoModelForCausalLM.from_pretrained(self.specs[1].source, dtype=torch.bfloat16,
                                                        attn_implementation="sdpa").to("cuda:0").eval()
        ids = torch.tensor([[1, 3, 4]], device="cuda:0")
        torch.testing.assert_close(entry.backend.model(ids, logits_to_keep=1).logits,
                                   reference(ids, logits_to_keep=1).logits, rtol=0, atol=0)

    def test_wrong_predictions_and_stream_cancellation_release_gpu_ownership(self):
        expected = self.load()
        self.generate("0", "1")
        wasted = self.registry.scheduler.partial.transferred
        result = self.generate("2")
        self.assertEqual(result.token_ids, expected["2"])
        self.assertEqual(result.metrics["graph_scheduler"]["wasted_prefetch_bytes"], wasted)
        self.assertIsNone(self.registry.scheduler.partial)
        cancelled = Event()
        result = self.generate("0", "1", cancelled, lambda text: cancelled.set())
        self.assertEqual(result.finish_reason, "cancelled")
        self.assertIsNone(self.registry.scheduler.partial)
        self.assertEqual(self.generate("1").token_ids, expected["1"])

    def test_capacity_and_layer_transfer_contention_do_not_force_prefetch(self):
        self.load(offload=True)
        result = self.generate("0", "1")
        self.assertGreater(result.metrics["graph_scheduler"]["skip_layer_transfer_contention"], 0)
        self.assertEqual(self.registry.scheduler.totals["speculative_h2d_bytes"], 0)
        self.assertIsNone(self.registry.scheduler.partial)
        entry = self.registry.aliases["1"]
        self.generate("1")
        for other in self.registry.entries.values():
            if other is not entry:
                self.registry._drop_gpu(other)
        self.registry.external_gpu_reserve_bytes = self.registry.gpu_budget_bytes - entry.gpu_charge
        self.generate("1", "2")
        self.assertIsNone(self.registry.scheduler.partial)
        self.assertEqual(self.registry.scheduler.totals["speculative_h2d_bytes"], 0)

    def test_cold_host_preparation_is_joined_and_cancelled_safely(self):
        self.registry = ModelRegistry(self.specs, 600 * 1024**2, 512 * 1024**2, "graph-prefetch",
                                      transfers=TransferOptions("packed", 8 * 1024**2, 65536))
        self.registry.load()
        entry = self.registry.aliases["1"]
        self.assertFalse(self.registry.prepare_host_speculative(entry))
        result = self.generate("1")
        self.assertEqual(result.metrics["residency"]["disk_loads_for_model"], 1)
        self.assertIsNone(entry.loading)
        other = self.registry.aliases["2"]
        self.registry.prepare_host_speculative(other)
        self.registry._cancel_host_prefetches(wait=True)
        self.assertIsNone(other.loading)
        self.assertIsNone(other.host_model)

    def test_unused_prefetch_expires_while_service_is_idle(self):
        self.load()
        self.generate("0", "1")
        partial = self.registry.scheduler.partial
        self.assertIsNotNone(partial)
        transferred = partial.transferred
        partial.expires_at = perf_counter() - 1
        deadline = perf_counter() + 3
        while self.registry.scheduler.partial is not None and perf_counter() < deadline:
            sleep(.05)
        self.assertIsNone(self.registry.scheduler.partial)
        self.assertEqual(self.registry.scheduler.totals["cancel_expired"], 1)
        self.assertEqual(self.registry.scheduler.totals["wasted_prefetch_bytes"], transferred)

    def test_candidate_plans_do_not_keep_evicted_host_weights_alive(self):
        expected = self.load()
        self.generate("0", "1")
        entry = self.registry.aliases["1"]
        candidates, _ = self.registry.scheduler.candidates[entry.spec.key]
        references = [reference for _, reference, _ in candidates]
        self.registry._drop_host(entry)
        self.assertNotIn(entry.spec.key, self.registry.scheduler.candidates)
        self.assertTrue(all(reference() is None for reference in references))
        self.assertEqual(self.generate("1").token_ids, expected["1"])
        self.assertEqual(entry.disk_loads, 2)

    def test_complete_delegate_line_replaces_wrong_speculation_before_generation_ends(self):
        expected = self.load(pin_scope="model")
        self.registry.scheduler.options = replace(self.registry.scheduler.options, contention_ratio=1000)
        trace = RequestTrace("route", perf_counter(), "run", "router", (
            {"agent_id": "next1", "model": "1", "probability": .9},
            {"agent_id": "next2", "model": "2", "probability": .1}), "route-graph", True)

        def decode(tokens, **kwargs):
            if len(tokens) == 1:
                return "DE"
            if len(tokens) == 2:
                return "DELEGATE next2"
            return "DELEGATE next2\nCount to ten."

        with patch.object(self.registry.aliases["0"].tokenizer, "decode", side_effect=decode):
            result = self.registry.resolve("0").generate([1, 3, 4], GenerationOptions(8), trace, Event())
        metrics = result.metrics["graph_scheduler"]
        self.assertEqual(metrics["early_route_token"], 3)
        self.assertEqual(metrics["cancel_route_changed"], 1)
        self.assertGreater(metrics["wasted_prefetch_bytes"], 0)
        self.assertEqual(self.registry.scheduler.partial.key, self.registry.aliases["2"].spec.key)
        self.assertEqual(self.generate("2").token_ids, expected["2"])
