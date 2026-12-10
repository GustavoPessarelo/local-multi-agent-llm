"""Project-owned engine processes, using the established Windows/WSL environments."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def processes(engine):
    if os.name == "nt":
        import psutil
        result = []
        for process in psutil.process_iter(["pid", "cmdline", "cwd"]):
            try:
                args = process.info["cmdline"] or []
                if "inference.server" in args and Path(process.cwd()).resolve() == ROOT:
                    result.append(process.pid)
            except (psutil.Error, OSError):
                pass
        return result
    result = []
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            args = (entry / 'cmdline').read_bytes().replace(b'\0', b' ').decode()
            if (entry / 'cwd').resolve() != ROOT:
                continue
            executable = str(Path.home() / 'venvs' / engine / 'bin') + '/'
            if executable in args and (f'/{engine if engine == "vllm" else "trtllm-serve"} ' in args
                                      or f'inference.native {engine}' in args
                                      or 'mpi4py.futures' in args or 'multiprocessing.spawn' in args
                                      or 'multiprocessing.resource_tracker' in args):
                result.append(int(entry.name))
        except (OSError, UnicodeError):
            pass
    return result


def stop(engine):
    roots = processes(engine)
    if os.name == 'nt':
        import psutil
        owned = {}
        for pid in roots:
            try:
                process = psutil.Process(pid)
                owned.update({p.pid: p for p in [*process.children(recursive=True), process]})
            except psutil.NoSuchProcess:
                pass
        for process in owned.values():
            try:
                process.terminate()
            except psutil.NoSuchProcess:
                pass
        _, alive = psutil.wait_procs(list(owned.values()), timeout=15)
        for process in alive:
            process.kill()
        _, alive = psutil.wait_procs(alive, timeout=15)
        if alive:
            raise RuntimeError('Managed engine processes did not exit.')
    else:
        # Include MPI/vLLM workers even when they use separate process groups.
        parents = {}
        for entry in Path('/proc').iterdir():
            try:
                if entry.name.isdigit():
                    stat = (entry / 'stat').read_text().rsplit(')', 1)[1].split()
                    parents[int(entry.name)] = int(stat[1])
            except OSError:
                pass
        owned = set(roots)
        while True:
            children = {pid for pid, parent in parents.items() if parent in owned}
            if children <= owned:
                break
            owned |= children
        def alive(pid):
            try:
                return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
            except FileNotFoundError:
                return False
        for sig in (signal.SIGTERM, signal.SIGKILL):
            for pid in owned:
                try:
                    if alive(pid):
                        os.kill(pid, sig)
                except ProcessLookupError:
                    pass
            deadline = time.monotonic() + 15
            while any(alive(pid) for pid in owned) and time.monotonic() < deadline:
                time.sleep(.1)
        if any(alive(pid) for pid in owned):
            raise RuntimeError('Managed native workers did not exit.')
    if engine == 'pytorch':
        (ROOT / '.logs/model-lifecycle.json').unlink(missing_ok=True)
    # CUDA allocations are released by process exit, including native workers.


def start(engine, size):
    if processes(engine):
        return
    if engine == 'pytorch':
        (ROOT / '.logs/model-lifecycle.json').unlink(missing_ok=True)
    if engine == 'pytorch':
        command = [str(ROOT / '.venv-inference/Scripts/python.exe'), '-m', 'inference.server',
            '--preload', '--context-limits', 'inference/context-limits.json',
            '--registry', 'data/inference/multi-models-live.json', '--port', '1237',
            '--gpu-budget-mib', '8192', '--host-budget-mib', '32768', '--transfer-mode', 'packed',
            '--pinned-budget-mib', '12288', '--prefetch-depth', '1', '--residency-policy', 'graph-prefetch',
            '--kv-cache', '--kv-residency', 'auto', '--kv-policy', 'cost']
    else:
        command = [str(Path.home() / 'venvs' / engine / 'bin/python'), '-m', 'inference.native', engine, '--size', size]
    env = os.environ.copy()
    if engine == 'trtllm':
        env['CUDA_HOME'] = '/usr/local/cuda-13.4'
        env['PATH'] = env['CUDA_HOME'] + '/bin:' + env.get('PATH', '')
        env['LD_LIBRARY_PATH'] = env['CUDA_HOME'] + '/lib64:' + env.get('LD_LIBRARY_PATH', '')
    logs = ROOT / '.logs'
    logs.mkdir(exist_ok=True)
    with (logs / f'managed-{engine}.log').open('ab') as output:
        subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=output,
            stderr=output, **({'creationflags': subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP}
                             if os.name == 'nt' else {'start_new_session': True}))


if __name__ == '__main__':
    action, engine, *remaining = sys.argv[1:]
    if engine not in {'pytorch', 'vllm', 'trtllm'}:
        raise ValueError('Unknown managed engine.')
    if action == 'stop':
        stop(engine)
    elif action == 'start':
        start(engine, remaining[0])
    elif action != 'status':
        raise ValueError('Unknown lifecycle action.')
    print(json.dumps(processes(engine)))
