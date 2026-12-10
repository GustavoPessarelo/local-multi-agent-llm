"""Trusted bootstrap, executed only inside the OS sandbox."""
import contextlib
import io
import json
import sys
import traceback
import resource


class Output(io.StringIO):
    def write(self, text):
        if self.tell() + len(text) > 32768:
            raise RuntimeError('Python output limit exceeded.')
        return super().write(text)


payload = json.load(sys.stdin)
resource.setrlimit(resource.RLIMIT_NPROC, (16, 16))
stdout, stderr = Output(), Output()
namespace = {'__name__': '__main__'}
error = None
try:
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        exec(compile(payload['code'], '<python-tool>', 'exec'), namespace)
except BaseException as exc:
    error = f'{type(exc).__name__}: {str(exc)[:1000]}'
    stderr.write(traceback.format_exc()[-8000:])
try:
    result = json.dumps(namespace.get('result'), default=lambda value: repr(value)[:4096])
    if len(result) > 32768:
        raise ValueError('Python result limit exceeded.')
    result = json.loads(result)
except BaseException as exc:
    error, result = str(exc), None
sys.__stdout__.write(json.dumps({'stdout': stdout.getvalue(), 'stderr': stderr.getvalue(), 'result': result, 'error': error}))
