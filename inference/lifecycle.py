"""One GPU engine lifecycle; request leases cover the complete response stream."""
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import sys

import anyio
import httpx

ROOT = Path(__file__).resolve().parents[1]


class BackendManager:
    def __init__(self, engines, client):
        self.engines, self.client = engines, client
        self.condition = anyio.Condition()
        self.active = 0
        self.states = {}

    def claim(self):
        # Same stable OS-owned lease pattern as the application worker. Engines
        # survive gateway restarts; two gateway managers must never race startup.
        path = ROOT / '.logs/inference-manager.lock'
        path.parent.mkdir(exist_ok=True)
        self.lease = path.open('a+b')
        if self.lease.seek(0, 2) == 0:
            self.lease.write(b'0')
            self.lease.flush()
        self.lease.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(self.lease.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(self.lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def close(self):
        self.lease.close()

    async def process(self, action, engine, size='3b'):
        if engine == 'pytorch':
            command = [sys.executable, '-m', 'inference.managed_process', action, engine, size]
        else:
            if action in {'status', 'stop'}:
                running = await anyio.run_process(['wsl', '--list', '--running', '--quiet'], check=False)
                if running.returncode:
                    raise RuntimeError('Unable to inspect running WSL distributions.')
                if b'Ubuntu-24.04' not in running.stdout.replace(b'\x00', b''):
                    return []  # Status/shutdown must never boot a stopped WSL VM.
            # wslpath handles the checkout location; no shell interpolation.
            with anyio.fail_after(60):
                path = await anyio.run_process(['wsl', '-d', 'Ubuntu-24.04', '-e', 'wslpath', '-a', str(ROOT)], check=False)
            if path.returncode:
                raise RuntimeError('WSL project path resolution failed: ' + path.stderr.decode(errors='replace')[-600:])
            command = ['wsl', '-d', 'Ubuntu-24.04', '--cd', path.stdout.decode().strip(),
                       '-e', 'python3', '-m', 'inference.managed_process', action, engine, size]
        with anyio.fail_after(60):
            result = await anyio.run_process(command, cwd=ROOT, check=False,
                **({'creationflags': 0x08000000} if os.name == 'nt' else {}))
        if result.returncode:
            raise RuntimeError(result.stderr.decode(errors='replace')[-1000:])
        return json.loads(result.stdout)

    async def ready(self, engine, native):
        try:
            response = await self.client.get(self.engines[engine]['url'].rstrip('/') + '/models', timeout=2)
            return response.is_success and native in {m['id'] for m in response.json().get('data', [])}
        except (httpx.HTTPError, ValueError, KeyError):
            return False

    async def status(self, engine, state, message, emit):
        payload = {'backend': engine, 'state': state, 'message': message}
        self.states[engine] = payload
        if emit:
            await emit(payload)

    @asynccontextmanager
    async def use(self, engine, native, emit=None):
        if emit:
            await emit({'backend': engine, 'state': 'waiting', 'message': f'Preparing {engine}…'})
        async with self.condition:
            while not await self.ready(engine, native) and self.active:
                await self.status(engine, 'waiting', 'Waiting for active inference to finish…', emit)
                await self.condition.wait()
            if not await self.ready(engine, native):
                if engine == 'trtllm' and '7b' in native.lower():
                    raise RuntimeError('TensorRT-LLM 7B has no validated launch configuration on this GPU.')
                for other in self.engines:
                    if await self.process('status', other):
                        await self.status(engine, 'stopping', f'Stopping {other} and releasing GPU memory…', emit)
                        await self.process('stop', other)
                await self.status(engine, 'starting', f'Starting {engine} service…' if engine == 'pytorch'
                    else f'Starting {engine} and loading its model weights…', emit)
                try:
                    await self.process('start', engine, '7b' if '7b' in native.lower() else '3b')
                    with anyio.fail_after(600):
                        while not await self.ready(engine, native):
                            if not await self.process('status', engine):
                                log = ROOT / '.logs' / f'managed-{engine}.log'
                                tail = log.read_text(errors='replace')[-1500:] if log.exists() else 'No engine log was created.'
                                raise RuntimeError(f'{engine} exited during startup. {tail}')
                            await anyio.sleep(1)
                except BaseException:
                    # Finish startup cleanup even after the requesting client disconnects.
                    with anyio.CancelScope(shield=True):
                        await self.process('stop', engine)
                    raise
            await self.status(engine, 'ready', f'{engine} backend ready; CPU preload complete. GPU activation is on demand.'
                if engine == 'pytorch' else f'{engine} backend and model are ready.', emit)
            self.active += 1
        try:
            yield
        finally:
            with anyio.CancelScope(shield=True):
                async with self.condition:
                    self.active -= 1
                    self.condition.notify_all()


class BackendLeaseMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or scope['path'] not in {'/v1/chat/tokenize', '/v1/chat/completions'}:
            return await self.app(scope, receive, send)
        from starlette.requests import Request
        from starlette.responses import JSONResponse
        request = Request(scope, receive)
        body = await request.body()
        try:
            model = json.loads(body).get('model')
            route = scope['app'].state.routes.get(model)
        except (ValueError, AttributeError, TypeError):
            route = None
        delivered = False
        async def replay():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {'type': 'http.request', 'body': body, 'more_body': False}
            return await receive()
        if route is None:
            return await self.app(scope, replay, send)
        started = False
        async def tracked_send(message):
            nonlocal started
            started |= message['type'] == 'http.response.start'
            await send(message)
        try:
            async with scope['app'].state.backends.use(*route):
                await self.app(scope, replay, tracked_send)
        except (RuntimeError, TimeoutError, OSError) as exc:
            if started:
                raise
            await JSONResponse({'error': {'code': 'backend_startup_failed', 'message': str(exc) or 'Backend startup timed out.'}},
                               status_code=503)(scope, replay, send)
