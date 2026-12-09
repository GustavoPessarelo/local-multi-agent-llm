from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from .backend import CapacityError, DeviceBudget
from .offload import OffloadOptions, load_offloaded, plan


class PlacementTests(TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.config = Qwen2Config(hidden_size=64, intermediate_size=128, num_attention_heads=4,
                                  num_key_value_heads=2, num_hidden_layers=4, vocab_size=256)
        self.model = Qwen2ForCausalLM(self.config).to(torch.bfloat16).eval()
        self.gpu = DeviceBudget("cuda:0", 2**30, 2**30)

    def test_budgets_and_layer_indices_are_checked_before_loading(self):
        for opts in [OffloadOptions(1.1), OffloadOptions(cpu_layers=(-1,)), OffloadOptions(cpu_layers=(4,))]:
            with self.assertRaises(ValueError):
                plan(self.model, self.config, opts, self.gpu, 128)
        with self.assertRaises(CapacityError):
            plan(self.model, self.config, OffloadOptions(1, host_budget_bytes=1024), self.gpu, 128)
        with self.assertRaises(CapacityError):
            plan(self.model, self.config, OffloadOptions(), DeviceBudget("cuda:0", 2**30, 1024), 128)

    def test_budget_can_force_more_layers_into_ram_than_ratio(self):
        resident = plan(self.model, self.config, OffloadOptions(), self.gpu, 128)
        limit = resident.gpu_required_bytes - resident.layers[0].weight_bytes
        constrained = DeviceBudget("cuda:0", self.gpu.total_bytes, limit)
        state = plan(self.model, self.config, OffloadOptions(), constrained, 128)
        self.assertLessEqual(state.gpu_required_bytes, limit)
        self.assertEqual([p.weight_device for p in state.layers], ["cuda:0", "cuda:0", "cpu", "cpu"])
        self.assertEqual(state.staging_bytes, state.layers[-1].weight_bytes)

    @skipUnless(torch.cuda.is_available(), "requires CUDA")
    @torch.inference_mode()
    def test_mixed_layer_boundaries_and_cache(self):
        with TemporaryDirectory() as temp:
            self.model.save_pretrained(temp)
            model, state = load_offloaded(Path(temp), "local", self.gpu, 128, OffloadOptions(.75, (0, 2)))
            self.assertEqual([p.execution_device for p in state.layers], ["cpu", "cuda:0", "cpu", "cuda:0"])
            self.model.to("cuda:0")
            past = reference_past = None
            for ids in [[1, 2, 3], [4]]:
                inputs = torch.tensor([ids], device="cuda:0")
                out = model(inputs, past_key_values=past, use_cache=True)
                ref = self.model(inputs, past_key_values=reference_past, use_cache=True)
                torch.testing.assert_close(out.logits, ref.logits, rtol=.05, atol=.025)
                past, reference_past = out.past_key_values, ref.past_key_values
            self.assertEqual(state.copies.weight_h2d_bytes, 2 * state.layers[3].weight_bytes)
            self.assertGreater(state.copies.activation_d2h_bytes, 0)
            self.assertGreater(state.copies.activation_h2d_bytes, 0)
            self.assertTrue(all(p.device.type == "cpu" for p in model.model.layers[3].parameters()))
