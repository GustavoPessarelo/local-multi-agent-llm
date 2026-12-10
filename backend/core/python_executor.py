"""Application-side supervisor; never runs user code on the host interpreter."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]


def execute_python(code, timeout_seconds=5, should_cancel=None):
    job = ROOT / '.logs/tool-jobs' / (uuid4().hex + '.cancel')
    job.parent.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_name('python_sandbox.py')
    flags = {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}
    def linux_path(path):
        response = subprocess.run(['wsl', '-d', 'Ubuntu-24.04', '-e', 'wslpath', '-a', str(path)],
                                  capture_output=True, timeout=60, check=True, **flags)
        return response.stdout.decode().strip()
    try:
        command = ['wsl', '-d', 'Ubuntu-24.04', '-e', 'python3', linux_path(source)] if os.name == 'nt' else [sys.executable, str(source)]
        payload = {'code': code, 'timeout_seconds': timeout_seconds,
                   'cancel_file': linux_path(job) if os.name == 'nt' else str(job)}
        if should_cancel and should_cancel():
            return {'cancelled': True, 'error': 'Python execution cancelled.'}
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **flags)
        started, first = time.monotonic(), True
        while True:
            cancelled = should_cancel and should_cancel()
            if cancelled:
                job.touch()
            try:
                stdout, stderr = process.communicate(json.dumps(payload).encode() if first else None, timeout=.2)
                break
            except subprocess.TimeoutExpired:
                first = False
                if time.monotonic() - started > 90:
                    job.touch()  # retained so a delayed WSL supervisor cannot start code
                    process.kill()
                    process.communicate()
                    raise RuntimeError('Python isolation supervisor timed out; cancellation requested, no unrestricted fallback.')
        if process.returncode:
            raise RuntimeError('Python isolation unavailable: ' + stderr.decode(errors='replace')[-1500:])
        result = json.loads(stdout)
        if cancelled:
            result.update(cancelled=True, error='Python execution cancelled.')
        job.unlink(missing_ok=True)
        return result
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise RuntimeError('Python isolation unavailable; execution refused: ' + str(exc)) from exc
