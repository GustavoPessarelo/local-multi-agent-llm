from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter
from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

from .backend import GenerationOptions, RequestTrace
from .registry import ModelRegistry, ModelSpec
from .test_registry import Tokenizer
from .transfers import ParameterLayout, PinnedPool, TransferOptions, TransferResources


class LayoutTests(TestCase):
    def test_pack_views_keep_offsets_strides_and_shared_parameters(self):
        block = torch.nn.Module()
        shared = torch.arange(24, dtype=torch.bfloat16).reshape(4, 6)
        block.register_parameter("weight", torch.nn.Parameter(shared))
        block.register_parameter("transpose", torch.nn.Parameter(shared.T))
        block.register_parameter("slice", torch.nn.Parameter(shared[1:, 1:]))
        block.register_parameter("tied", block.weight)
        layout = ParameterLayout(block)
        allocation = torch.zeros(layout.elements + 13, dtype=torch.bfloat16)
        flat = allocation[13:]
        views = layout.views(flat)
        views["weight"].copy_(block.weight)
        self.assertIs(views["weight"], views["tied"])
        self.assertEqual(views["transpose"].stride(), block.transpose.stride())
        torch.testing.assert_close(views["transpose"], block.transpose)
        torch.testing.assert_close(views["slice"], block.slice)
        self.assertEqual(allocation[:13].count_nonzero().item(), 0)
        # A layer already backed by a large pool must pack only its own span.
        packed_block = torch.nn.Module()
        for name, tensor in views.items():
            packed_block.register_parameter(name, torch.nn.Parameter(tensor))
        self.assertLessEqual(ParameterLayout(packed_block).elements, layout.elements)


@skipUnless(torch.cuda.is_available(), "requires CUDA")
class TransferTests(TestCase):
    def test_reused_host_stages_do_not_accumulate_autograd_history(self):
        resources = TransferResources(TransferOptions("packed", 1024**2, 4096), "cuda:0")
        source = torch.nn.Parameter(torch.ones(5000, dtype=torch.bfloat16))
        try:
            resources.begin_switch()
            for _ in range(20):
                copied = resources.switch_copy(source, "cuda:0")
                self.assertFalse(copied.requires_grad)
                self.assertIsNone(copied.grad_fn)
            resources.finish_switch()
            self.assertTrue(source.requires_grad)
            for _, block in resources.pinned_pool.blocks:
                self.assertFalse(block.requires_grad)
                self.assertIsNone(block.grad_fn)
        finally:
            resources.close()
    def test_failed_host_preparation_returns_pool_leases(self):
        resources = TransferResources(TransferOptions("packed", 1024**2, 4096), "cuda:0")
        config = Qwen2Config(hidden_size=64, intermediate_size=128, num_attention_heads=4,
                             num_key_value_heads=2, num_hidden_layers=2, vocab_size=256)
        model = Qwen2ForCausalLM(config).to(torch.bfloat16)
        from .offload import LayerPlacement
        from types import SimpleNamespace
        placement = SimpleNamespace(layers=[LayerPlacement(0, "cpu", "cuda:0", 0)])
        before = resources.pinned_pool.active_bytes
        try:
            with patch.object(ParameterLayout, "views", side_effect=RuntimeError("injected")):
                with self.assertRaisesRegex(RuntimeError, "injected"):
                    resources.prepare_host(model, placement)
            self.assertEqual(resources.pinned_pool.active_bytes, before)
        finally:
            resources.close()

    def test_pinned_pool_is_bounded_reuses_and_coalesces(self):
        pool = PinnedPool(4096)
        a = pool.acquire(100)
        b = pool.acquire(1900)
        self.assertTrue(a.tensor.is_pinned())
        self.assertIsNone(pool.acquire(100))
        offset = a.tensor.data_ptr()
        a.release()
        c = pool.acquire(100)
        self.assertEqual(c.tensor.data_ptr(), offset)
        b.release()
        c.release()
        self.assertEqual(pool.active_bytes, 0)
        self.assertEqual(pool.free, [(0, 2048)])
        before = torch.cuda.memory.host_memory_stats()["allocated_bytes.current"]
        split = PinnedPool(12288)
        after = torch.cuda.memory.host_memory_stats()["allocated_bytes.current"]
        self.assertEqual(after - before, 12288)
        self.assertEqual([block.nbytes for _, block in split.blocks], [8192, 4096])
        a = split.acquire(1500)
        b = split.acquire(3000)
        self.assertEqual(a.offset, 4096)
        a.release()
        b.release()
        self.assertEqual(split.free, [(0, 4096), (4096, 2048)])
        self.assertIsNone(split.acquire(5000))

    @torch.inference_mode()
    def test_all_modes_match_logits_and_reuse_memory_across_tokens(self):
        torch.manual_seed(31)
        torch.set_num_threads(2)
        config = Qwen2Config(hidden_size=64, intermediate_size=128, num_attention_heads=4,
                             num_key_value_heads=2, num_hidden_layers=4, vocab_size=256)
        with TemporaryDirectory() as temp:
            reference = Qwen2ForCausalLM(config).to(torch.bfloat16).eval()
            reference.save_pretrained(temp)
            reference.to("cuda:0")
            ids = torch.tensor([[1, 3, 4]], device="cuda:0")
            expected = reference(ids, logits_to_keep=1).logits
            spec = ModelSpec("model", str(temp), "local", str(temp), context_limit=64, offload_ratio=1)
            variants = [(mode, "offload") for mode in ("sync", "pinned", "async", "double", "packed", "adaptive")]
            variants.append(("packed", "model"))
            for mode, scope in variants:
                with self.subTest(mode=mode, scope=scope):
                    options = TransferOptions(mode, 16 * 1024**2, 1024**2, 2, True, scope)
                    registry = ModelRegistry([spec], 600 * 1024**2, 512 * 1024**2, transfers=options)
                    with patch("inference.registry.AutoTokenizer.from_pretrained", return_value=Tokenizer()):
                        registry.load()
                    try:
                        handle = registry.resolve("model")
                        first = handle.generate([1, 3, 4], GenerationOptions(4), RequestTrace("test", perf_counter()), Event())
                        backend = registry.aliases["model"].backend
                        actual = backend.model(ids, logits_to_keep=1).logits
                        torch.cuda.current_stream().synchronize()
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                        before = registry.resources.metrics()
                        second = handle.generate([1, 3, 4], GenerationOptions(4), RequestTrace("again", perf_counter()), Event())
                        self.assertEqual(first.token_ids, second.token_ids)
                        self.assertEqual(before["pinned_allocations"], registry.resources.metrics()["pinned_allocations"])
                        self.assertEqual(before["staging_allocations"], registry.resources.metrics()["staging_allocations"])
                        self.assertEqual(second.metrics["transfers"]["steps"], 4)
                        self.assertGreater(second.metrics["transfers"]["copy_device_ms"], 0)
                        if mode in {"double", "packed", "adaptive"}:
                            self.assertEqual(second.metrics["transfers"]["stage_buffer_count"], 3)
                        if mode == "packed":
                            pipeline = backend.offload_state.pipeline
                            initial = len(pipeline.slots)
                            pipeline.resize(1)
                            free_before = registry.resources.device_pool.free_bytes
                            allocate = pipeline.allocate_slot
                            attempts = 0

                            def fail_second_allocation():
                                nonlocal attempts
                                attempts += 1
                                if attempts == 2:
                                    raise torch.OutOfMemoryError("injected allocation failure")
                                return allocate()

                            with patch.object(pipeline, "allocate_slot", side_effect=fail_second_allocation):
                                with self.assertRaisesRegex(torch.OutOfMemoryError, "injected allocation failure"):
                                    pipeline.resize(initial)
                            self.assertEqual(len(pipeline.slots), 1)
                            self.assertEqual(registry.resources.device_pool.free_bytes, free_before)
                            pipeline.resize(initial)
                            self.assertEqual(before["staging_allocations"], registry.resources.metrics()["staging_allocations"])
                            tuple_logits = backend.model(ids, logits_to_keep=1, return_dict=False)[0]
                            torch.cuda.current_stream().synchronize()
                            torch.testing.assert_close(tuple_logits, expected, rtol=0, atol=0)
                    finally:
                        registry.unload()

    @torch.inference_mode()
    def test_full_model_pin_reuses_weights_on_switch_and_after_cancellation(self):
        with TemporaryDirectory() as temp:
            specs = []
            for index, (cfg_type, model_type) in enumerate(((Qwen2Config, Qwen2ForCausalLM),
                                                           (LlamaConfig, LlamaForCausalLM))):
                config = cfg_type(hidden_size=64, intermediate_size=128, num_attention_heads=4,
                                  num_key_value_heads=2, num_hidden_layers=3, vocab_size=256)
                source = str(Path(temp) / str(index))
                model_type(config).to(torch.bfloat16).save_pretrained(source)
                specs.append(ModelSpec(str(index), source, "local", source, context_limit=64, offload_ratio=1))
            options = TransferOptions("adaptive", 8 * 1024**2, 4096, 2, True, "model")
            registry = ModelRegistry(specs, 600 * 1024**2, 512 * 1024**2, "on-demand", transfers=options)
            with patch("inference.registry.AutoTokenizer.from_pretrained", return_value=Tokenizer()):
                registry.load()
            try:
                def generate(name, cancelled=None, emit=None):
                    return registry.resolve(name).generate([1, 3, 4], GenerationOptions(4),
                                                           RequestTrace("test", perf_counter()), cancelled or Event(), emit)
                first = generate("0")
                interrupted = Event()
                partial = generate("0", interrupted, lambda text: interrupted.set())
                self.assertEqual(partial.finish_reason, "cancelled")
                self.assertLess(len(partial.token_ids), 4)
                self.assertEqual(generate("0").token_ids, first.token_ids)
                stopped = Event()
                stopped.set()
                self.assertEqual(generate("1", stopped).finish_reason, "cancelled")
                self.assertIsNone(registry.aliases["1"].host_model)
                generate("1")
                pinned = registry.resources.pinned_pool.active_bytes
                restored = generate("0")
                self.assertEqual(first.token_ids, restored.token_ids)
                self.assertEqual(registry.resources.pinned_pool.active_bytes, pinned)
                self.assertEqual(registry.aliases["0"].disk_loads, 1)
                self.assertGreater(registry.resources.device_pool.reuses, 0)
                self.assertTrue(all(p.is_pinned() for e in registry.entries.values() for p in e.host_model.parameters()))
                backend = registry.aliases["0"].backend
                with patch("torch.func.functional_call", side_effect=RuntimeError("injected kernel failure")):
                    with self.assertRaisesRegex(RuntimeError, "injected kernel failure"):
                        generate("0")
                self.assertEqual(generate("0").token_ids, first.token_ids)
                pipeline = backend.offload_state.pipeline
                pipeline.gpu_budget = (pipeline.state.resident_gpu_bytes + 256 * 1024**2
                                       + 4 * 2 * 16 * 7 * 3 + pipeline.stage_size)
                slots, _ = pipeline.request_budget(3, 4)
                self.assertEqual(slots, 1)
                self.assertEqual(generate("0").token_ids, first.token_ids)
            finally:
                registry.unload()

    @torch.inference_mode()
    def test_small_pinned_pool_falls_back_to_reusable_chunks_and_preserves_cpu_layers(self):
        with TemporaryDirectory() as temp:
            config = Qwen2Config(hidden_size=64, intermediate_size=128, num_attention_heads=4,
                                 num_key_value_heads=2, num_hidden_layers=4, vocab_size=256)
            Qwen2ForCausalLM(config).to(torch.bfloat16).save_pretrained(temp)
            spec = ModelSpec("model", str(temp), "local", str(temp), context_limit=64,
                             offload_ratio=1, cpu_layers=(1,))
            options = TransferOptions("packed", 8192, 4096, 1, True)
            registry = ModelRegistry([spec], 600 * 1024**2, 512 * 1024**2, transfers=options)
            with patch("inference.registry.AutoTokenizer.from_pretrained", return_value=Tokenizer()):
                registry.load()
            try:
                handle = registry.resolve("model")
                result = handle.generate([1, 3], GenerationOptions(4), RequestTrace("test", perf_counter()), Event())
                again = handle.generate([1, 3], GenerationOptions(4), RequestTrace("test", perf_counter()), Event())
                self.assertEqual(result.token_ids, again.token_ids)
                self.assertGreater(result.metrics["transfers"]["host_staging_ms"], 0)
                self.assertEqual(registry.resources.pinned_pool.allocations, 1)
            finally:
                registry.unload()
