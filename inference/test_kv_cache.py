from dataclasses import replace
from threading import Event
from time import perf_counter
from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch

from .backend import GenerationOptions, RequestTrace
from .kv_cache import KVCacheManager, KVOptions, identity
from .registry import ModelRegistry
from . import test_registry as fixtures
from .transfers import TransferOptions


@skipUnless(torch.cuda.is_available(), "requires CUDA")
class KVCacheTests(TestCase):
    setUp = fixtures.RegistryTests.setUp
    tearDown = fixtures.RegistryTests.tearDown

    def load(self, residency="gpu", pooled=True, policy="lru", max_entries=8, cpu_layers=(), pack=False):
        specs = [replace(s, cpu_layers=cpu_layers) for s in self.specs]
        self.registry = ModelRegistry(specs, 600 * 1024**2, 512 * 1024**2, "graph-prefetch",
            transfers=TransferOptions("packed", 16 * 1024**2, 65536),
            kv_options=KVOptions(True, 1024**2, 4 * 1024**2, residency, policy, pooled, 8, max_entries, 1024**2,
                                 minimum_prefix_tokens=1, pack_restores=pack))
        self.registry.load()

    def run_prompt(self, prompt, model="0", baseline=False, cancelled=None, emit=None):
        entry = self.registry.aliases[model]
        self.registry._activate(entry, Event())
        backend = entry.backend
        manager = backend.kv_manager
        if baseline:
            backend.kv_manager = None
        original = backend.tokens
        logits = []

        def capture(*args):
            for token, scores, started, ended in original(*args):
                logits.append(scores.float().cpu())
                yield token, scores, started, ended

        backend.tokens = capture
        try:
            result = self.registry.resolve(model).generate(prompt, GenerationOptions(4),
                RequestTrace("kv-test", perf_counter(), "session", "agent"), cancelled or Event(), emit)
        finally:
            del backend.tokens
            backend.kv_manager = manager
        return result, torch.stack(logits) if logits else None

    def assert_equivalent(self, prompt, model="0"):
        expected, logits = self.run_prompt(prompt, model, baseline=True)
        actual, cached = self.run_prompt(prompt, model)
        self.assertEqual(actual.token_ids, expected.token_ids)
        torch.testing.assert_close(cached, logits, atol=.05, rtol=.02)
        return actual

    def test_exact_and_partial_prefixes_keep_branch_snapshots_immutable(self):
        self.load()
        prompt = [1] + list(range(20, 45))
        self.assert_equivalent(prompt)
        repeated = self.assert_equivalent(prompt)
        self.assertEqual(repeated.metrics["kv_cache"]["reused_tokens"], len(prompt) - 1)
        branch = prompt[:18] + [76, 77, 78]
        result = self.assert_equivalent(branch)
        self.assertEqual(result.metrics["kv_cache"]["reused_tokens"], 18)
        again = self.assert_equivalent(prompt)
        self.assertEqual(again.metrics["kv_cache"]["reused_tokens"], len(prompt) - 1)
        self.assertGreater(again.metrics["kv_cache"]["buffer_reuses"], 0)
        self.assertGreater(sum(b.references > 1 for b in self.registry.kv_cache.blocks.values()), 0)

    def test_dynamic_prefix_path_and_cpu_restore_preserve_logits(self):
        for pooled, pack in ((False, False), (True, False), (True, True)):
            with self.subTest(pooled=pooled, pack=pack):
                self.load("cpu", pooled, pack=pack)
                prompt = [1] + list(range(20, 47))
                self.assert_equivalent(prompt)
                result = self.assert_equivalent(prompt)
                self.assertGreater(result.metrics["kv_cache"]["h2d_bytes"], 0)
                self.assertEqual(result.metrics["kv_cache"]["reused_tokens"], len(prompt) - 1)
                self.assertTrue(all(not b.tensor.is_cuda for b in self.registry.kv_cache.blocks.values()))
                if pack:
                    self.assertGreater(result.metrics["kv_cache"]["packed_restore_layers"], 0)
                    branch = self.assert_equivalent(prompt[:17] + [97, 98, 99])
                    self.assertEqual(branch.metrics["kv_cache"]["reused_tokens"], 17)
                    self.assert_equivalent(prompt)
                self.registry.unload()

    def test_models_revisions_and_attention_semantics_are_isolated(self):
        self.load()
        prompt = [1] + list(range(20, 43))
        self.assert_equivalent(prompt)
        other = self.assert_equivalent(prompt, "1")
        self.assertEqual(other.metrics["kv_cache"]["reused_tokens"], 0)
        entry = self.registry.aliases["0"]
        self.registry._activate(entry, Event())
        signature = identity(entry.backend)
        original = entry.backend.key
        entry.backend.key = replace(original, revision="different")
        self.assertNotEqual(signature, identity(entry.backend))
        entry.backend.key = original
        entry.backend.attention = "eager"
        self.assertNotEqual(signature, identity(entry.backend))
        entry.backend.attention = "sdpa"
        self.assertGreater(self.assert_equivalent(prompt).metrics["kv_cache"]["reused_tokens"], 0)

    def test_eviction_cancellation_and_model_switching_preserve_retained_prefixes(self):
        self.load(max_entries=2)
        prompt = [1] + list(range(20, 43))
        self.assert_equivalent(prompt)
        keys = set(self.registry.kv_cache.entries)
        cancelled = Event()
        result, _ = self.run_prompt(prompt[:15] + [91], cancelled=cancelled, emit=lambda text: cancelled.set())
        self.assertEqual(result.finish_reason, "cancelled")
        self.assertEqual(set(self.registry.kv_cache.entries), keys)
        self.assert_equivalent([1, 90, 80, 70], "1")
        self.assert_equivalent([1, 70, 60, 50], "2")
        self.assertLessEqual(len(self.registry.kv_cache.entries), 2)
        self.assertGreater(self.registry.kv_cache.totals["evictions"], 0)
        self.assert_equivalent(prompt)

    def test_cost_policy_can_choose_recomputation_and_cpu_execution_still_works(self):
        self.load("cpu", policy="cost", cpu_layers=(0,))
        prompt = [1] + list(range(20, 43))
        self.assert_equivalent(prompt)
        kv = self.registry.kv_cache
        kv.bandwidth = 1
        result = self.assert_equivalent(prompt)
        self.assertEqual(result.metrics["kv_cache"]["reused_tokens"], 0)
        self.assertEqual(result.metrics["kv_cache"]["recompute_decisions"], 1)
        kv.bandwidth = 8e6
        result = self.assert_equivalent(prompt)
        self.assertGreater(result.metrics["kv_cache"]["reused_tokens"], 0)

    def test_joint_reservations_demote_kv_without_releasing_inflight_buffers(self):
        self.load("auto")
        prompt = [1] + list(range(20, 43))
        self.assert_equivalent(prompt)
        kv = self.registry.kv_cache
        self.assertGreater(kv.gpu_bytes, 0)
        kv.make_gpu_room(self.registry.gpu_budget_bytes)
        self.assertEqual(kv.gpu_bytes, 0)
        self.assertGreater(kv.host_bytes, 0)
        self.assertGreater(kv.totals["demoted_bytes"], 0)
        result = self.assert_equivalent(prompt)
        self.assertGreater(result.metrics["kv_cache"]["h2d_bytes"], 0)

    def test_failed_forward_and_failed_snapshot_do_not_publish_partial_states(self):
        self.load("cpu")
        prompt = [1] + list(range(20, 43))
        self.assert_equivalent(prompt)

        entry = self.registry.aliases["0"]
        before = set(self.registry.kv_cache.entries)
        layer = entry.backend.model.model.layers[1]
        original = layer.forward

        def fail_after_compute(*args, **kwargs):
            original(*args, **kwargs)
            raise RuntimeError("forward failure")

        with patch.object(layer, "forward", side_effect=fail_after_compute):
            with self.assertRaisesRegex(RuntimeError, "forward failure"):
                self.run_prompt(prompt[:16] + [99])
        self.assertEqual(set(self.registry.kv_cache.entries), before)
        self.assert_equivalent(prompt)
        resources = self.registry.resources
        active = resources.pinned_pool.active_bytes
        with patch.object(self.registry.kv_cache, "copy", side_effect=RuntimeError("snapshot failure")):
            with self.assertRaisesRegex(RuntimeError, "snapshot failure"):
                self.run_prompt([99, 98, 97, 96])
        self.assertEqual(resources.pinned_pool.active_bytes, active)
        self.assert_equivalent(prompt)

    def test_cpu_cache_with_synchronous_weights_has_a_bounded_pinned_pool(self):
        self.registry = ModelRegistry(self.specs, 600 * 1024**2, 512 * 1024**2,
            kv_options=KVOptions(True, gpu_bytes=0, host_bytes=4 * 1024**2, residency="cpu",
                                 block_tokens=8, minimum_prefix_tokens=1))
        self.registry.load()
        prompt = [1] + list(range(20, 43))
        self.assert_equivalent(prompt)
        result = self.assert_equivalent(prompt)
        self.assertEqual(self.registry.kv_cache.local_pinned_pool.reserved_bytes, 4 * 1024**2)
        self.assertGreater(result.metrics["kv_cache"]["h2d_bytes"], 0)

    def test_joint_admission_reuses_buffers_already_reserved_for_active_kv(self):
        self.load()
        prompt = [1] + list(range(20, 43))
        self.assert_equivalent(prompt)
        entry = self.registry.aliases["0"]
        kv = self.registry.kv_cache
        kv.pool.trim(kv.options.pool_bytes, kv.options.pool_bytes, wait=True)
        others = sum(e.gpu_charge for e in self.registry.entries.values() if e is not entry)
        snapshots = kv.gpu_bytes - kv.pool.gpu_bytes
        self.registry.external_gpu_reserve_bytes = self.registry.gpu_budget_bytes - entry.backend.offload_state.gpu_required_bytes - others - snapshots
        unused = self.registry.resources.device_pool.acquire(8 * 1024**2)
        self.registry.resources.device_pool.release(unused)
        del unused
        reused = kv.pool.stats["buffer_reuses"]
        result, _ = self.run_prompt(prompt)
        self.assertGreater(kv.pool.stats["buffer_reuses"], reused)
        self.assertGreater(result.metrics["kv_cache"]["reused_tokens"], 0)
        self.assertEqual(self.registry.resources.device_pool.free_bytes, 0)
        self.assertLessEqual(sum(e.gpu_charge for e in self.registry.entries.values()) + self.registry.external_gpu_reserve_bytes,
                             self.registry.gpu_budget_bytes)

    def test_cudnn_prefixes_are_isolated_from_default_attention(self):
        self.load()
        prompt = [1] + list(range(20, 43))
        self.assert_equivalent(prompt)
        self.registry.attention_kernel = "cudnn"
        for entry in self.registry.entries.values():
            if entry.backend:
                entry.backend.attention_kernel = "cudnn"
        result = self.assert_equivalent(prompt)
        self.assertEqual(result.metrics["kv_cache"]["reused_tokens"], 0)
        result = self.assert_equivalent(prompt)
        self.assertEqual(result.metrics["kv_cache"]["reused_tokens"], len(prompt) - 1)


class KVOptionTests(TestCase):
    def test_invalid_limits_are_rejected(self):
        for args in ({"gpu_bytes": -1}, {"block_tokens": 0}, {"residency": "disk"}, {"max_entries": 0}):
            with self.assertRaises(ValueError):
                KVOptions(**args)
