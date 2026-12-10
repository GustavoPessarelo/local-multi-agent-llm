"""Backend-independent model identities, preserving configured precision."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def launch_settings():
    path = ROOT / '.logs/inference-launch.json'
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.exists() else {'backend': 'pytorch'}


def catalog(engines, backend):
    rows = json.loads((ROOT / 'data/inference/multi-models-live.json').read_text())['models']
    limits = json.loads((ROOT / 'inference/context-limits.json').read_text())
    result = []
    for row in rows:
        name = row['id']
        short = name.split('/')[-1]
        precision = row.get('precision', 'bfloat16')
        native_alias = f'{backend}/{short}'
        native = engines[backend]['models'].get(name if backend == 'pytorch' else native_alias)
        supported = native is not None and (backend == 'pytorch' or precision == 'bfloat16')
        if backend == 'trtllm' and '7B' in name:
            supported = False
        aliases = [name, f'pytorch/{short}', f'vllm/{short}', f'trtllm/{short}']
        result.append({'id': name, 'aliases': aliases, 'native_model': native,
            'backend': backend, 'owned_by': backend, 'precision': precision,
            'context_limit': limits.get(name, row.get('context_limit', 2048)) if backend == 'pytorch' else engines[backend].get('context_limit', 2048),
            'supported': supported, 'unsupported_reason': '' if supported else
                f'{backend} has no configured deployment for {name} with precision {precision}. No model or precision substitution is permitted.'})
    return result


def resolve_model(model, rows):
    row = next((row for row in rows if model in row['aliases']), None)
    if row is None:
        raise ValueError(f'Unknown configured model: {model}')
    # Historical native qualified IDs explicitly selected native BF16, not our
    # custom packed NF4 representation. Never reinterpret those as NF4.
    if model.startswith(('vllm/', 'trtllm/')) and row['precision'] != 'bfloat16':
        raise ValueError(f'Legacy model {model} selected native BF16; configured catalog precision is {row["precision"]}. Select an explicit supported catalog model.')
    if not row['supported']:
        raise ValueError(row['unsupported_reason'])
    return row
