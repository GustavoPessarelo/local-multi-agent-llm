from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter
from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

from .backend import CapacityError, GenerationOptions, RequestTrace
from .registry import ModelRegistry, ModelSpec


class Tokenizer:
    def decode(self, tokens, **kwargs):
        return " ".join(str(t) for t in tokens)


@skipUnless(torch.cuda.is_available(), "requires CUDA")
class RegistryTests(TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.specs = []
        for index, (config_cls, model_cls) in enumerate([
            (Qwen2Config, Qwen2ForCausalLM), (LlamaConfig, LlamaForCausalLM), (Qwen2Config, Qwen2ForCausalLM),
        ]):
            config = config_cls(vocab_size=256, hidden_size=64, intermediate_size=128,
                                num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
            model = model_cls(config).to(torch.bfloat16).eval()
            path = self.root / str(index)
            model.save_pretrained(path)
            self.specs.append(ModelSpec(str(index), str(path), "local", str(path), context_limit=64))
        self.tokenizers = patch("inference.registry.AutoTokenizer.from_pretrained", return_value=Tokenizer())
        self.tokenizers.start()
        self.registry = None

    def tearDown(self):
        if self.registry:
            self.registry.unload()
        self.tokenizers.stop()
        self.temp.cleanup()

    def load(self, policy="lru", host=512 * 1024**2):
        self.registry = ModelRegistry(self.specs, 600 * 1024**2, host, policy)
        self.registry.load()
        return self.registry

    def generate(self, model_id):
        return self.registry.resolve(model_id).generate(
            [1, 3, 4], GenerationOptions(4), RequestTrace("test", perf_counter()), Event(),
        )

    def test_lru_lfu_and_host_reuse_across_architectures(self):
        for policy, survivor in [("lru", "1"), ("lfu", "0")]:
            registry = self.load(policy)
            first = self.generate("0")
            self.generate("0")
            self.generate("1")
            self.generate("2")
            self.assertIsNotNone(registry.aliases[survivor].backend)
            again = self.generate("0")
            self.assertEqual(again.token_ids, first.token_ids)
            self.assertEqual(registry.aliases["0"].disk_loads, 1)
            self.assertTrue(again.metrics["residency"]["host_cache_hit"])
            registry.unload()

    def test_aliases_share_weights_and_gpu_hits_transfer_nothing(self):
        self.specs.append(replace(self.specs[0], id="alias"))
        registry = self.load()
        first = self.generate("0")
        second = self.generate("alias")
        self.assertEqual(first.token_ids, second.token_ids)
        self.assertIs(registry.aliases["alias"], registry.aliases["0"])
        self.assertTrue(second.metrics["residency"]["gpu_cache_hit"])
        self.assertEqual(second.metrics["residency"]["activation_h2d_weight_bytes"], 0)

    def test_host_pressure_evicts_gpu_references_and_reload_is_counted(self):
        registry = self.load()
        entry = registry.aliases["0"]
        registry.host_budget_bytes = entry.weight_bytes + entry.largest_tensor_bytes + 256 * 1024**2
        self.generate("0")
        self.generate("1")
        self.assertIsNone(entry.host_model)
        self.assertIsNone(entry.backend)
        self.generate("0")
        self.assertEqual(entry.disk_loads, 2)

    def test_cancelled_request_does_not_load_a_model(self):
        registry = self.load()
        cancel = Event()
        cancel.set()
        result = registry.resolve("0").generate([1], GenerationOptions(2), RequestTrace("test", perf_counter()), cancel)
        self.assertEqual(result.finish_reason, "cancelled")
        self.assertEqual(registry.counters["disk_loads"], 0)

    def test_disconnected_stream_keeps_request_identity_in_cancellation_metrics(self):
        registry = self.load()
        registry.metrics_path = self.root / "metrics.jsonl"
        cancel = Event()

        def disconnected(text):
            cancel.set()
            raise RuntimeError("Stream closed")

        with self.assertRaisesRegex(RuntimeError, "Stream closed"):
            registry.resolve("0").generate(
                [1, 3], GenerationOptions(4),
                RequestTrace("disconnect", perf_counter(), run_id="run", agent_id="agent"),
                cancel, disconnected,
            )
        row = json.loads(registry.metrics_path.read_text(encoding="utf-8").splitlines()[-1])
        self.assertEqual(row["kind"], "registry_cancelled")
        self.assertEqual((row["run_id"], row["agent_id"]), ("run", "agent"))
        self.assertIsNotNone(row["residency"])

    def test_failed_activation_retries_from_retained_host_weights(self):
        registry = self.load()
        with patch("inference.registry.load_offloaded", side_effect=CapacityError("fixture allocation failure")):
            with self.assertRaises(CapacityError):
                self.generate("0")
        self.assertIsNone(registry.aliases["0"].backend)
        self.generate("0")
        self.assertEqual(registry.counters["disk_loads"], 1)

    @torch.inference_mode()
    def test_llama_offloading_matches_checkpoint_logits(self):
        self.specs = [replace(self.specs[1], offload_ratio=.5)]
        registry = self.load()
        self.generate("1")
        backend = registry.aliases["1"].backend
        reference = AutoModelForCausalLM.from_pretrained(
            self.specs[0].source, dtype=torch.bfloat16, attn_implementation="sdpa",
        ).to("cuda:0").eval()
        ids = torch.tensor([[1, 3, 4]], device="cuda:0")
        actual = backend.model(ids, logits_to_keep=1).logits
        expected = reference(ids, logits_to_keep=1).logits
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        self.assertGreater(backend.offload_state.copies.weight_h2d_bytes, 0)

    def test_generation_lease_blocks_eviction_until_output_is_released(self):
        registry = self.load("on-demand")
        self.generate("0")
        entered, release, completed = Event(), Event(), Event()
        errors = []

        def emit(text):
            entered.set()
            release.wait(3)

        def first():
            try:
                registry.resolve("0").generate([1, 3], GenerationOptions(2),
                                               RequestTrace("lease", perf_counter()), Event(), emit)
            except BaseException as exc:
                errors.append(exc)

        def second():
            try:
                self.generate("1")
            except BaseException as exc:
                errors.append(exc)
            finally:
                completed.set()

        a = Thread(target=first)
        b = Thread(target=second)
        a.start()
        try:
            self.assertTrue(entered.wait(3))
            b.start()
            self.assertFalse(completed.wait(.05))
            self.assertIsNotNone(registry.aliases["0"].backend)
        finally:
            release.set()
            a.join(3)
            if b.ident:
                b.join(3)
        self.assertFalse(errors)
        self.assertTrue(completed.is_set())
        self.assertIsNone(registry.aliases["0"].backend)
