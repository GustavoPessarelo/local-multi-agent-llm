"""Wait for the selected gateway backend, printing real preload progress."""
import json
from pathlib import Path
import httpx


def main():
    progress, previous = Path('.logs/model-lifecycle.json'), None
    with httpx.stream('POST', 'http://127.0.0.1:1235/v1/backends/ensure',
                      json={'model': 'Qwen/Qwen2.5-3B-Instruct'}, timeout=660, trust_env=False) as response:
        response.raise_for_status()
        ready = False
        for line in response.iter_lines():
            if progress.exists():
                try:
                    current = json.loads(progress.read_text())
                    if current != previous:
                        print('Model residency: ' + ', '.join(f"{m['id']}: {m['state']} (disk loads {m['disk_loads']})" for m in current['models']), flush=True)
                        previous = current
                except (OSError, ValueError):
                    pass
            if line.startswith('data: '):
                status = json.loads(line[6:])
                print(status['message'], flush=True)
                if status['state'] == 'error':
                    raise RuntimeError(status['message'])
                ready |= status['state'] == 'ready'
        if not ready:
            raise RuntimeError('Backend startup ended without readiness.')


if __name__ == '__main__':
    main()
