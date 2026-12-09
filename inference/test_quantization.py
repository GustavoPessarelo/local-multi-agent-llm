from dataclasses import replace
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter
from unittest import TestCase, skipUnless
from unittest.mock import patch
from types import SimpleNamespace

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from .backend import GenerationOptions, RequestTrace, ModelKey
from .kv_cache import KVOptions, identity
from .quantization import PackedLinear, QuantizationConfig, quantize_weight, select_mixed_precision
from .quantization import build_variant, load_variant, prepare_model
from .registry import ModelRegistry, ModelSpec
from .test_registry import Tokenizer
from .transfers import ParameterLayout, TransferOptions, PinnedPool


class PrecisionTests(TestCase):
    def test_invocation_keeps_variant_across_child_return(self):
        from .precision import AdaptivePrecision, PrecisionChoice
        from unittest.mock import Mock
        policy = AdaptivePrecision.__new__(AdaptivePrecision)
        policy.registry = SimpleNamespace(aliases={"int4": object(), "bf16": object()})
        policy.previous = {}
        policy.choose = Mock(return_value=PrecisionChoice("int4", 1, 1, "fixture"))
        parent = RequestTrace("request", 0, agent_id="root", invocation_id="parent")
        _, first = policy.select("auto", [1], parent)
        policy.record("auto", parent, first["selected_variant"])
        policy.choose.return_value = PrecisionChoice("bf16", 1, 1, "changed pressure")
        child = replace(parent, agent_id="child", invocation_id="child", parent_invocation_id="parent")
        _, selected_child = policy.select("auto", [1], child)
        _, resumed = policy.select("auto", [1, 2], parent)
        self.assertEqual(selected_child["selected_variant"], "bf16")
        self.assertEqual(resumed["selected_variant"], "int4")
        self.assertEqual(resumed["reason"], "pinned_for_invocation")
        self.assertEqual(policy.choose.call_count, 2)

    def test_dense_sdpa_workspace_is_reserved_for_long_prefill(self):
        from .pytorch_backend import PyTorchBackend
        backend = PyTorchBackend(ModelKey("fixture", "local", "bfloat16"), "", 2048, 16)
        backend.model = SimpleNamespace(config=SimpleNamespace(num_attention_heads=28, hidden_size=3584, intermediate_size=18944))
        backend.offload_state = SimpleNamespace(dequant_workspace_bytes=0,
            layers=[SimpleNamespace(execution_device="cuda:0")])
        short = backend.request_workspace_bytes(128)
        long = backend.request_workspace_bytes(1536)
        self.assertGreater(long, 512 * 1024**2)
        self.assertGreater(long, short)
        backend.attention_kernel = "cudnn"
        self.assertLess(backend.request_workspace_bytes(1536), long)

    def test_adaptive_quality_fallback_residency_and_kv_pressure(self):
        from .precision import AdaptivePrecision
        a = ModelSpec("bf16", "checkpoint", "revision", "source", context_limit=64)
        b = replace(a, id="int4", precision="int4", quantization=QuantizationConfig())
        tokenizer = Tokenizer()
        entries = {s.id: SimpleNamespace(spec=s, backend=None, host_model=None, template=object(),
            tokenizer=tokenizer,
            weight_bytes=1000, gpu_restore_bytes=1000, gpu_restore_ms=0, gpu_charge=0,
            config=SimpleNamespace(num_attention_heads=4, hidden_size=128, intermediate_size=256,
                                   num_hidden_layers=2)) for s in (a,b)}
        registry = SimpleNamespace(aliases=entries.copy(), entries=entries, scheduler=None,
            gpu_budget_bytes=2000, external_gpu_reserve_bytes=0, attention_kernel="auto",
            _placement=lambda entry, model: (None,None,SimpleNamespace(gpu_required_bytes=1000,
                execution_workspace_bytes=256*1024**2, dequant_workspace_bytes=0),None))
        row = {"fallback": "bf16", "quality_floor": .9, "bandwidth_bytes_per_ms": 10,
               "variants": [{"model": "int4", "calibrated": True, "quality": .8, "latency_ms": 1},
                            {"model": "bf16", "calibrated": True, "quality": 1, "latency_ms": 10}]}
        policy = AdaptivePrecision(registry, {"auto": row})
        self.assertEqual(policy.choose("auto", 32).model, "bf16")
        row["variants"][0]["quality"] = 1
        entries["bf16"].backend = object()
        self.assertEqual(policy.choose("auto", 32).model, "bf16")
        entries["bf16"].backend = None
        self.assertEqual(policy.choose("auto", 32).model, "int4")
        row["variants"][0]["roles"] = {"coding": 1}
        row["variants"][0]["protocol_roles"] = {"code": .2}
        self.assertEqual(policy.choose("auto", 32, "coding").model, "int4")
        self.assertEqual(policy.choose("auto", 32, "coding", protocol=True).model, "bf16")
        row["variants"] = []
        self.assertIn("fallback", policy.choose("auto", 32).reason)

    def test_mixed_selection_obeys_both_budgets(self):
        rows = {"sensitive": {"int4": {"bytes": 10, "relative_mse": .2},
                             "int8": {"bytes": 20, "relative_mse": .01},
                             "bf16": {"bytes": 40, "relative_mse": 0}},
                "stable": {"int4": {"bytes": 10, "relative_mse": .001},
                           "int8": {"bytes": 20, "relative_mse": .0001},
                           "bf16": {"bytes": 40, "relative_mse": 0}}}
        selected, metrics = select_mixed_precision(rows, 30, .02)
        self.assertEqual(selected, {"sensitive": "int8", "stable": "int4"})
        self.assertLessEqual(metrics["packed_linear_bytes"], 30)
        with self.assertRaises(ValueError):
            select_mixed_precision(rows, 20, 0)

    def test_mixed_dtype_layout_retains_bits_shapes_and_aliases(self):
        module = torch.nn.Module()
        for name, value in {"packed": torch.arange(512, dtype=torch.int32).reshape(16, 32),
                            "scales": torch.randn(16, dtype=torch.float32),
                            "norm": torch.randn(32, dtype=torch.bfloat16),
                            "small": torch.arange(15, dtype=torch.uint8)}.items():
            module.register_parameter(name, torch.nn.Parameter(value, requires_grad=False))
        module.register_parameter("tied", module.packed)
        layout = ParameterLayout(module)
        flat = torch.empty(layout.elements, dtype=torch.bfloat16)
        views = layout.views(flat)
        for name, parameter in module.named_parameters():
            views[name].copy_(parameter)
            self.assertEqual(views[name].dtype, parameter.dtype)
            torch.testing.assert_close(views[name], parameter, rtol=0, atol=0)
        self.assertIs(views["packed"], views["tied"])

    def test_precision_identity_includes_overrides_method_and_groups(self):
        base = ModelSpec("x", "checkpoint", "revision", "source", precision="int4", quantization=QuantizationConfig())
        self.assertNotEqual(base.key, replace(base, quantization=QuantizationConfig(group_size=64)).key)
        self.assertNotEqual(base.key, replace(base, precision="mixed", quantization=QuantizationConfig(
            overrides=(("model.layers.0.*", "bf16"),))).key)
        self.assertNotEqual(base.key, replace(base, precision="nf4", quantization=QuantizationConfig(
            method="bitsandbytes", bits="nf4")).key)
        cpu = replace(base, cpu_layers=(0,))
        self.assertEqual(cpu.quantization.precision("model.layers.0.mlp.down_proj"), "bf16")
        self.assertEqual(cpu.key, replace(cpu, id="alias").key)


@skipUnless(torch.cuda.is_available(), "requires CUDA")
class QuantizationTests(TestCase):
    def test_packed_lease_alignment_after_odd_sized_kv_allocations(self):
        pool = PinnedPool(4096)
        odd = pool.acquire(3)
        aligned = pool.acquire(128, alignment=128)
        try:
            self.assertEqual(aligned.tensor.storage_offset() % 128, 0)
            view = aligned.tensor.view(torch.int32)
            view.fill_(123456)
            self.assertTrue(torch.all(view == 123456))
        finally:
            odd.release()
            aligned.release()
        self.assertEqual(pool.active_bytes, 0)
        self.assertEqual(pool.free, [(0, 2048)])

    def test_tied_head_and_compatible_module_artifact_reuse(self):
        from accelerate import init_empty_weights
        torch.manual_seed(7)
        config = Qwen2Config(vocab_size=256, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                             num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True)
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            original = Qwen2ForCausalLM(config).to(torch.bfloat16).eval()
            original.save_pretrained(root / "source")
            def skeleton(quant):
                with init_empty_weights(include_buffers=False):
                    model = Qwen2ForCausalLM(config).to(torch.bfloat16)
                model.tie_weights()
                return prepare_model(model, quant)
            first = QuantizationConfig()
            model = skeleton(first)
            path, metrics = build_variant(str(root / "source"), "local", first, model, root=root / "variants")
            load_variant(path, model)
            self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
            second = replace(first, overrides=(("model.layers.0.self_attn.q_proj", "int8"),))
            model = skeleton(second)
            path, metrics = build_variant(str(root / "source"), "local", second, model, root=root / "variants")
            self.assertGreater(metrics["reused_module_shards"], 0)
            self.assertEqual(metrics["constructed_module_shards"], 1)
            load_variant(path, model)
            self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
            self.assertEqual(model.model.layers[0].self_attn.q_proj.qweight.dtype, torch.int8)
            _, metrics = build_variant(str(root / "source"), "local", second, model, root=root / "variants")
            self.assertTrue(metrics["variant_cache_hit"])

    def test_packed_kernels_bf16_outputs_and_actual_storage(self):
        torch.manual_seed(42)
        linear = torch.nn.Linear(1024, 512, bias=True, dtype=torch.bfloat16, device="cuda").eval()
        x = torch.randn(1, 1024, dtype=torch.bfloat16, device="cuda")
        reference = linear(x)
        for method, bits in [("torchao", "int8"), ("torchao", "int4"), ("bitsandbytes", "nf4")]:
            module = PackedLinear(linear, bits, 128, method)
            for name, value in quantize_weight(linear.weight, module).items():
                setattr(module, name, torch.nn.Parameter(value.cuda(), requires_grad=False))
            with torch.inference_mode():
                actual = module(x)
            self.assertEqual(actual.dtype, torch.bfloat16)
            self.assertLess((actual.float() - reference.float()).square().mean().item(), .02)
            self.assertLess(sum(p.nbytes for p in module.parameters()), linear.weight.nbytes * .6)
            if bits == "nf4":
                batch = x.expand(3, -1).contiguous()
                with torch.inference_mode():
                    expected_batch = module(batch)
                    module.max_dequant_bytes = 1
                    bounded = module(batch)
                torch.testing.assert_close(bounded, expected_batch, atol=.02, rtol=.02)

    def test_variant_offload_kv_isolation_cancellation_and_reuse(self):
        with TemporaryDirectory() as temporary, patch("inference.registry.AutoTokenizer.from_pretrained", return_value=Tokenizer()):
            root = Path(temporary)
            config = Qwen2Config(vocab_size=256, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                                 num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
            Qwen2ForCausalLM(config).to(torch.bfloat16).save_pretrained(root)
            base = ModelSpec("bf16", str(root), "local", str(root), context_limit=128)
            quant = replace(base, id="int4", precision="mixed", quantization=QuantizationConfig(
                bits="int4", overrides=(("model.layers.1.*", "int8"),)), offload_ratio=1)
            # A unique temporary source makes the derived artifact unique; artifacts
            # remain under the ignored data/quantized cache, never in the checkpoint.
            cpu = replace(quant, id="cpu", cpu_layers=(0,))
            registry = ModelRegistry([base, quant, cpu], 700 * 1024**2, 1024 * 1024**2, "graph-prefetch",
                transfers=TransferOptions("packed", 16 * 1024**2, 1024**2),
                kv_options=KVOptions(True, minimum_prefix_tokens=2, block_tokens=8, gpu_bytes=8 * 1024**2),
                adaptive={"auto": {"fallback": "bf16", "quality_floor": .9, "variants": [
                    {"model": "int4", "quality": 1, "latency_ms": 1, "calibrated": True}]}})
            try:
                registry.load()
                trace = RequestTrace("test", perf_counter(), agent_id="math", session_id="test-session")
                first = registry.resolve("int4").generate([1, 3, 4, 5], GenerationOptions(2), trace, Event())
                resident = deepcopy(registry.aliases["int4"].host_model).cuda().eval()
                with torch.inference_mode():
                    expected = resident(input_ids=torch.tensor([[1, 3, 4, 5]], device="cuda"),
                                        use_cache=False, logits_to_keep=1).logits[:, -1].float().cpu()
                    actual = next(registry.aliases["int4"].backend.tokens([1, 3, 4, 5], GenerationOptions(1), Event()))[1].float().cpu()
                torch.testing.assert_close(actual, expected, atol=.02, rtol=.005)
                del resident
                second = registry.resolve("int4").generate([1, 3, 4, 5], GenerationOptions(2), trace, Event())
                self.assertEqual(first.token_ids, second.token_ids)
                self.assertGreater(second.metrics["kv_cache"]["reused_tokens"], 0)
                count = registry.counters["disk_loads"]
                registry._drop_gpu(registry.aliases["int4"])
                third = registry.resolve("int4").generate([1, 3, 4, 5], GenerationOptions(2), trace, Event())
                self.assertEqual(first.token_ids, third.token_ids)
                self.assertEqual(registry.counters["disk_loads"], count)
                registry.resolve("bf16").generate([1, 3, 4, 5], GenerationOptions(2), trace, Event())
                weights = list(registry.aliases["bf16"].backend.model.parameters())
                self.assertEqual(len({p.untyped_storage()._cdata for p in weights if p.is_cuda}), 1)
                self.assertNotEqual(identity(registry.aliases["bf16"].backend), identity(registry.aliases["int4"].backend))
                cancellation = Event()
                cancellation.set()
                stopped = registry.resolve("int4").generate([1, 3, 9], GenerationOptions(2), trace, cancellation)
                self.assertEqual(stopped.finish_reason, "cancelled")
                selected = registry.resolve("auto").generate([1, 3, 4, 5], GenerationOptions(2), trace, Event())
                self.assertEqual(selected.metrics["precision_selection"]["selected_variant"], "int4")
                cpu_result = registry.resolve("cpu").generate([1, 3, 4, 5], GenerationOptions(2), trace, Event())
                self.assertTrue(cpu_result.token_ids)
                self.assertEqual(registry.aliases["cpu"].backend.offload_state.layers[0].execution_device, "cpu")
                self.assertNotEqual(identity(registry.aliases["cpu"].backend), identity(registry.aliases["int4"].backend))
            finally:
                registry.unload()
