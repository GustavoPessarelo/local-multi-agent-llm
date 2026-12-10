"""Trusted Linux supervisor. User code runs only inside Bubblewrap + seccomp."""
import ctypes
import errno
import json
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]


def seccomp_filter(output):
    library = ctypes.CDLL('libseccomp.so.2', use_errno=True)
    library.seccomp_init.argtypes = [ctypes.c_uint32]
    library.seccomp_init.restype = ctypes.c_void_p
    library.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    library.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    library.seccomp_export_bpf.argtypes = [ctypes.c_void_p, ctypes.c_int]
    library.seccomp_release.argtypes = [ctypes.c_void_p]
    context = library.seccomp_init(0x7fff0000)  # allow, with explicit dangerous syscall denial
    if not context:
        raise RuntimeError('seccomp initialization unavailable')
    try:
        for name in ('socket', 'socketpair', 'connect', 'bind', 'listen', 'accept', 'accept4',
                     'sendto', 'sendmsg', 'recvmsg', 'fork', 'vfork', 'clone', 'clone3',
                     'unshare', 'setns', 'mount', 'umount2', 'pivot_root', 'ptrace',
                     'process_vm_readv', 'process_vm_writev', 'open_by_handle_at',
                     'bpf', 'keyctl', 'add_key', 'request_key', 'perf_event_open',
                     'userfaultfd', 'io_uring_setup', 'io_uring_enter', 'io_uring_register',
                     'mknod', 'mknodat'):
            number = library.seccomp_syscall_resolve_name(name.encode())
            if number >= 0 and library.seccomp_rule_add(context, 0x50000 | errno.EPERM, number, 0) != 0:
                raise RuntimeError('Cannot install required seccomp rule: ' + name)
        if library.seccomp_export_bpf(context, output.fileno()) != 0:
            raise RuntimeError('Cannot export seccomp filter')
        output.seek(0)
    finally:
        library.seccomp_release(context)


def ioctl_filter(output):
    # A separate classic BPF filter permits only CPython descriptor inheritance
    # flags and terminal queries. All other ioctls (including TIOCSTI) are denied.
    if os.uname().machine != 'x86_64':
        raise RuntimeError('Python sandbox requires the verified x86_64 filter.')
    instructions = [(0x20, 0, 0, 4), (0x15, 1, 0, 0xc000003e), (0x06, 0, 0, 0x80000000),
                    (0x20, 0, 0, 0), (0x15, 0, 5, 16), (0x20, 0, 0, 24),
                    (0x15, 3, 0, 0x5451), (0x15, 2, 0, 0x5450), (0x15, 1, 0, 0x5401),
                    (0x06, 0, 0, 0x50000 | errno.EPERM), (0x06, 0, 0, 0x7fff0000)]
    output.write(b''.join(struct.pack('<HBBI', *instruction) for instruction in instructions))
    output.seek(0)


def run(payload):
    binary = shutil.which('bwrap') or str(ROOT / 'data/tool-sandbox/runtime/usr/bin/bwrap')
    if not Path(binary).is_file() or not sys.platform.startswith('linux'):
        raise RuntimeError('Python isolation unavailable: Bubblewrap/Linux required; execution refused.')
    cancel = Path(payload['cancel_file'])
    timeout = min(30, max(1, int(payload.get('timeout_seconds', 5))))
    def limits():
        resource.setrlimit(resource.RLIMIT_AS, (256 * 1024**2,) * 2)
        resource.setrlimit(resource.RLIMIT_CPU, (math.ceil(timeout) + 1, math.ceil(timeout) + 2))
        resource.setrlimit(resource.RLIMIT_FSIZE, (256 * 1024,) * 2)
        resource.setrlimit(resource.RLIMIT_NOFILE, (64,) * 2)
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryFile() as policy, tempfile.TemporaryFile() as ioctl_policy, tempfile.TemporaryFile() as runner, tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        seccomp_filter(policy)
        ioctl_filter(ioctl_policy)
        runner.write(Path(__file__).with_name('sandbox_runner.py').read_bytes())
        runner.seek(0)
        command = [binary, '--unshare-all', '--unshare-user', '--disable-userns', '--assert-userns-disabled', '--die-with-parent',
            '--new-session', '--cap-drop', 'ALL', '--clearenv', '--setenv', 'PATH', '/usr/bin',
            '--setenv', 'HOME', '/work', '--ro-bind', '/usr/lib', '/usr/lib',
            '--ro-bind', str(Path('/usr/bin/python3').resolve()), '/usr/bin/python3',
            '--symlink', 'usr/lib', '/lib', '--ro-bind', '/usr/lib64', '/lib64',
            '--proc', '/proc', '--remount-ro', '/proc', '--dev', '/dev',
            '--size', str(32 * 1024**2), '--tmpfs', '/work', '--size', str(16 * 1024**2), '--tmpfs', '/tmp',
            '--ro-bind-data', str(runner.fileno()), '/runner.py',
            '--remount-ro', '/', '--chdir', '/work', '--add-seccomp-fd', str(policy.fileno()), '--add-seccomp-fd', str(ioctl_policy.fileno()),
            '--', '/usr/bin/python3', '-I', '-S', '-B', '/runner.py']
        if cancel.exists():
            return {'cancelled': True, 'error': 'Python execution cancelled before startup.'}
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr,
            pass_fds=(policy.fileno(), ioctl_policy.fileno(), runner.fileno()), start_new_session=True, preexec_fn=limits)
        process.stdin.write(json.dumps({'code': payload['code']}).encode())
        process.stdin.close()
        started = time.monotonic()
        timed_out = cancelled = False
        while process.poll() is None:
            cancelled = cancel.exists()
            timed_out = time.monotonic() - started > timeout
            if cancelled or timed_out:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
                break
            time.sleep(.05)
        stdout.seek(0)
        stderr.seek(0)
        raw, errors = stdout.read(65536).decode(errors='replace'), stderr.read(16384).decode(errors='replace')
        if timed_out or cancelled:
            return {'stdout': raw, 'stderr': errors, 'result': None, 'error': 'Python execution cancelled.' if cancelled else 'Python execution timed out.',
                    'timed_out': timed_out, 'cancelled': cancelled, 'exit_code': process.returncode}
        if process.returncode != 0:
            raise RuntimeError('Python sandbox failed closed: ' + (errors or raw)[-2000:])
        try:
            result = json.loads(raw)
        except ValueError:
            raise RuntimeError('Invalid sandbox response; execution result rejected.')
        return {**{key: result.get(key) for key in ('stdout', 'stderr', 'result', 'error')},
                'exit_code': process.returncode, 'isolated': True, 'network': 'denied', 'memory_limit_mib': 256,
                'timeout_seconds': timeout, 'timed_out': False, 'cancelled': False}


if __name__ == '__main__':
    try:
        print(json.dumps(run(json.load(sys.stdin))))
    except BaseException as exc:
        print(json.dumps({'stdout': '', 'stderr': '', 'result': None, 'error': str(exc), 'isolation_unavailable': True}))
