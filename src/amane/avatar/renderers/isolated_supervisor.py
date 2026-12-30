"""Linux child-renderer supervision over a private, bounded socket pair.

This module intentionally does not import Qt WebEngine. A supervisor never
restarts a failed child; a caller must explicitly create a new session.
"""
from __future__ import annotations

import json
import os
import secrets
import selectors
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Callable

MAX_MESSAGE = 65536
STARTUP_TIMEOUT = 15.0
HEARTBEAT_TIMEOUT = 5.0


class ProtocolError(ValueError):
    pass


def encode_message(session: str, kind: str, payload: dict | None = None) -> bytes:
    if not isinstance(session, str) or len(session) != 64 or not isinstance(kind, str):
        raise ProtocolError("Invalid session or message type")
    if payload is not None and not isinstance(payload, dict):
        raise ProtocolError("Payload must be an object")
    try:
        data = json.dumps({'session': session, 'type': kind, 'payload': payload or {}},
                          ensure_ascii=True, allow_nan=False, separators=(',', ':')).encode('utf-8')
    except (ValueError, TypeError, RecursionError) as exc:
        raise ProtocolError('Invalid payload') from exc
    if len(data) > MAX_MESSAGE:
        raise ProtocolError('Renderer message exceeds limit')
    return data


def decode_message(data: bytes, session: str) -> dict:
    if len(data) > MAX_MESSAGE or not data:
        raise ProtocolError('Invalid renderer message size')
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate JSON key')
            result[key] = value
        return result
    def reject_constant(value):
        raise ValueError('Non-finite JSON number')
    try:
        item = json.loads(data.decode('utf-8'), object_pairs_hook=unique_object,
                          parse_constant=reject_constant)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ProtocolError('Malformed renderer message') from exc
    if (not isinstance(item, dict) or set(item) != {'session', 'type', 'payload'}
            or not isinstance(item['session'], str)
            or not secrets.compare_digest(item['session'], session)
            or not isinstance(item['type'], str) or not isinstance(item['payload'], dict)):
        raise ProtocolError('Invalid renderer message or session')
    return item


class RendererSupervisor:
    """Own exactly one process group and report readiness/failure to the caller."""
    def __init__(self, callback: Callable[[str, dict], None], *, command=None,
                 startup_timeout=STARTUP_TIMEOUT, heartbeat_timeout=HEARTBEAT_TIMEOUT):
        self.callback = callback
        self.command = command
        self.startup_timeout = startup_timeout
        self.heartbeat_timeout = heartbeat_timeout
        self.session = secrets.token_hex(32)
        self.process = None
        self.socket = None
        self.thread = None
        self._stop = threading.Event()
        self._send_lock = threading.Lock()
        self._termination_lock = threading.Lock()
        self._started = False

    def start(self):
        if self._started:
            raise RuntimeError('A renderer session cannot be restarted')
        self._started = True
        parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        parent.setblocking(False)
        env = os.environ.copy()
        env['AMANE_RENDERER_FD'] = str(child.fileno())
        env['AMANE_RENDERER_SESSION'] = self.session
        env['AMANE_RENDERER_PARENT'] = str(os.getpid())
        command = self.command or [sys.executable, '-m', 'amane.avatar.renderers.isolated_worker']
        try:
            self.process = subprocess.Popen([sys.executable, "-m", "amane.avatar.renderers.isolated_guardian", *command], env=env, pass_fds=(child.fileno(),),
                                            start_new_session=True, stdin=subprocess.DEVNULL,
                                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        self.socket = parent
        self.thread = threading.Thread(target=self._watch, name='amane-renderer-watchdog', daemon=True)
        self.thread.start()

    def send(self, kind, payload=None, *, fd=None):
        if kind not in {'show', 'hide', 'state', 'animation', 'camera', 'gesture', 'speech', 'speech_end', 'load', 'ping', 'inspect', 'scene', 'clear', 'reset', 'reduced', 'theme', 'resize', 'window_title', 'capabilities', 'snapshot', 'shutdown'}:
            raise ProtocolError('Unknown renderer command')
        data = encode_message(self.session, kind, payload)
        if self.socket is None or self._stop.is_set():
            raise RuntimeError('Renderer session is unavailable')
        ancillary = []
        if fd is not None:
            if kind != 'load':
                raise ProtocolError('File descriptors are permitted only for model loads')
            import array
            ancillary = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array('i', [fd]))]
        with self._send_lock:
            try:
                sent = self.socket.sendmsg([data], ancillary)
            except (BlockingIOError, OSError) as exc:
                raise RuntimeError('Renderer IPC unavailable or backpressured') from exc
        if sent != len(data):
            raise RuntimeError('Incomplete renderer IPC message')

    def send_model(self, model):
        """Transfer verified model bytes in an immutable anonymous Linux file."""
        import fcntl
        from amane.avatar.vrm_model import MAX_FILE
        from amane.avatar.renderers.linux_memfd import create_sealable, F_ADD_SEALS, REQUIRED_SEALS, F_SEAL_SEAL
        if not isinstance(model.data, bytes) or not 0 < len(model.data) <= MAX_FILE:
            raise ProtocolError('Invalid model payload')
        fd = create_sealable('amane-vrm')
        try:
            view = memoryview(model.data)
            while view:
                size = os.write(fd, view)
                if size <= 0:
                    raise OSError('Could not write model transfer')
                view = view[size:]
            fcntl.fcntl(fd, F_ADD_SEALS, REQUIRED_SEALS | F_SEAL_SEAL)
            self.send('load', {'sha256': model.sha256, 'size': len(model.data)}, fd=fd)
        finally:
            os.close(fd)

    def _watch(self):
        ready = False
        deadline = time.monotonic() + self.startup_timeout
        reason = None
        next_memory_check = 0.0
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(self.socket, selectors.EVENT_READ)
                while not self._stop.is_set():
                    if time.monotonic() >= next_memory_check:
                        import psutil
                        next_memory_check = time.monotonic() + 2.0
                        if psutil.virtual_memory().available < 512 * 1024**2:
                            reason = 'Renderer stopped: system memory is critically low'
                            break
                    if self._child_exited():
                        reason = 'Renderer process exited'
                        break
                    if time.monotonic() > deadline:
                        reason = 'Renderer heartbeat timed out' if ready else 'Renderer startup timed out'
                        break
                    if not selector.select(timeout=0.1):
                        continue
                    data, _, flags, _ = self.socket.recvmsg(MAX_MESSAGE + 1)
                    if not data:
                        reason = 'Renderer connection closed'
                        break
                    if flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
                        raise ProtocolError('Truncated renderer packet or unexpected descriptor')
                    item = decode_message(data, self.session)
                    kind = item['type']
                    if kind == 'ready':
                        if ready:
                            raise ProtocolError('Duplicate readiness event')
                        ready = True
                        deadline = time.monotonic() + self.heartbeat_timeout
                        self.callback('ready', item['payload'])
                    elif kind == 'heartbeat' and ready:
                        deadline = time.monotonic() + self.heartbeat_timeout
                    elif kind in {'model_ready', 'model_failed', 'status', 'error', 'interaction'} and ready:
                        self.callback(kind, item['payload'])
                    else:
                        raise ProtocolError('Unexpected renderer event')
        except (OSError, ProtocolError) as exc:
            reason = f'Renderer IPC error: {exc}'
        except Exception as exc:
            reason = f'Renderer supervision callback failed: {type(exc).__name__}'
        finally:
            if reason and not self._stop.is_set():
                self._terminate_owned()
                self.callback('failed', {'reason': reason})
            self._stop.set()
            if self.socket is not None:
                self.socket.close()

    def _child_exited(self):
        # Keep an exited session leader as a zombie until the whole owned group
        # is handled, preventing its PID/process-group ID from being recycled.
        if self.process is None or self.process.returncode is not None:
            return True
        try:
            return os.waitid(os.P_PID, self.process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
        except ChildProcessError:
            return True

    def _terminate_owned(self):
        with self._termination_lock:
            proc = self.process
            if proc is None or proc.returncode is not None:
                return
            # start_new_session=True gives this worker an exclusive process group.
            # Signal that group before reaping its leader so the ID cannot be reused.
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            end = time.monotonic() + 0.5
            while not self._child_exited() and time.monotonic() < end:
                time.sleep(0.02)
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass

    def close(self):
        if not self._started:
            return
        if not self._stop.is_set():
            try:
                self.send('shutdown')
            except (RuntimeError, OSError):
                pass
            self._stop.set()
            deadline = time.monotonic() + 1.5
            while not self._child_exited() and time.monotonic() < deadline:
                time.sleep(0.02)
        self._terminate_owned()
        if self.thread is not None and threading.current_thread() is not self.thread:
            self.thread.join(timeout=3)
