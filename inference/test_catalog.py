import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from .catalog import catalog, resolve_model


class CatalogTests(TestCase):
    def test_global_routes_preserve_precision_and_legacy_identity(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'data/inference').mkdir(parents=True)
            (root / 'inference').mkdir()
            (root / 'data/inference/multi-models-live.json').write_text(json.dumps({'models': [
                {'id': 'Qwen/3B', 'precision': 'bfloat16'}, {'id': 'Qwen/7B', 'precision': 'nf4'}]}))
            (root / 'inference/context-limits.json').write_text('{}')
            engines = {'pytorch': {'models': {'Qwen/3B': 'Qwen/3B', 'Qwen/7B': 'Qwen/7B'}},
                       'vllm': {'models': {'vllm/3B': '3B', 'vllm/7B': '7B'}}}
            with patch('inference.catalog.ROOT', root):
                rows = catalog(engines, 'pytorch')
                self.assertEqual(resolve_model('trtllm/3B', rows)['id'], 'Qwen/3B')
                self.assertEqual(resolve_model('pytorch/7B', rows)['precision'], 'nf4')
                with self.assertRaisesRegex(ValueError, 'BF16'):
                    resolve_model('vllm/7B', rows)
                native = catalog(engines, 'vllm')
                with self.assertRaisesRegex(ValueError, 'precision nf4'):
                    resolve_model('Qwen/7B', native)
