import os
import sys
import threading
import time
import pytest
from amane.avatar.renderers.isolated_supervisor import RendererSupervisor, ProtocolError, decode_message, encode_message

pytestmark = pytest.mark.skipif(sys.platform != 'linux', reason='Linux process and memfd behavior')


def test_protocol_rejects_wrong_session_and_oversize():
    session = 'a' * 64
    assert decode_message(encode_message(session, 'ready'), session)['type'] == 'ready'
    with pytest.raises(ProtocolError): decode_message(encode_message(session, 'ready'), 'b' * 64)
    with pytest.raises(ProtocolError): encode_message(session, 'state', {'value': 'x' * 70000})
    with pytest.raises(ProtocolError): encode_message(session, 'state', {'n': float('nan')})


def test_supervisor_terminates_unresponsive_owned_child():
    events = []
    failed = threading.Event()
    def callback(kind, payload):
        events.append((kind, payload))
        if kind == 'failed': failed.set()
    script = '''import os,socket,json,time\ns=socket.socket(fileno=int(os.environ['AMANE_RENDERER_FD']))\nt=os.environ['AMANE_RENDERER_SESSION']\ns.send(json.dumps({'session':t,'type':'ready','payload':{}}).encode())\ntime.sleep(20)\n'''
    supervisor = RendererSupervisor(callback, command=[sys.executable, '-c', script], startup_timeout=3, heartbeat_timeout=.4)
    supervisor.start()
    try:
        assert failed.wait(5)
        assert events[0][0] == 'ready'
        assert 'heartbeat timed out' in events[-1][1]['reason']
        assert supervisor.process.poll() is not None
        with pytest.raises(RuntimeError): supervisor.start()
    finally:
        supervisor.close()


def test_supervisor_startup_timeout():
    event = threading.Event()
    supervisor = RendererSupervisor(lambda kind, data: event.set() if kind == 'failed' else None,
                                    command=[sys.executable, '-c', 'import time; time.sleep(20)'],
                                    startup_timeout=.3, heartbeat_timeout=.3)
    supervisor.start()
    try:
        assert event.wait(4)
        assert supervisor.process.poll() is not None
    finally:
        supervisor.close()


def test_linux_memfd_is_sealable():
    import fcntl
    from amane.avatar.renderers.linux_memfd import create_sealable, F_ADD_SEALS, F_GET_SEALS, REQUIRED_SEALS
    fd = create_sealable('amane-test')
    try:
        os.write(fd, b'protected')
        fcntl.fcntl(fd, F_ADD_SEALS, REQUIRED_SEALS)
        assert fcntl.fcntl(fd, F_GET_SEALS) & REQUIRED_SEALS == REQUIRED_SEALS
        with pytest.raises(OSError): os.write(fd, b'modify')
    finally:
        os.close(fd)


def test_model_transfer_uses_one_sealed_anonymous_descriptor():
    import hashlib
    import types
    accepted = threading.Event()
    events = []
    def callback(kind, data):
        events.append((kind, data))
        if kind == 'status': accepted.set()
    script = '''import array,fcntl,json,os,socket,time\ns=socket.socket(fileno=int(os.environ['AMANE_RENDERER_FD']))\nt=os.environ['AMANE_RENDERER_SESSION']\ndef send(kind,payload={}): s.send(json.dumps({'session':t,'type':kind,'payload':payload}).encode())\nsend('ready')\ndata,anc,flags,_=s.recvmsg(16384,socket.CMSG_SPACE(16))\nfds=array.array('i'); fds.frombytes(anc[0][2][:4]); fd=fds[0]\nmsg=json.loads(data); contents=os.pread(fd,100,0); seals=fcntl.fcntl(fd,1034);os.close(fd)\nsend('status',{'valid':msg['type']=='load' and contents==b'model' and (seals & 14)==14})\ntime.sleep(.1)\n'''
    supervisor = RendererSupervisor(callback, command=[sys.executable, '-c', script], startup_timeout=3, heartbeat_timeout=3)
    supervisor.start()
    try:
        deadline = time.monotonic() + 3
        while not events and time.monotonic() < deadline: time.sleep(.01)
        model = types.SimpleNamespace(data=b'model', sha256=hashlib.sha256(b'model').hexdigest())
        supervisor.send_model(model)
        assert accepted.wait(3)
        assert next(data for kind, data in events if kind == 'status')['valid'] is True
    finally:
        supervisor.close()


def test_supervisor_reports_child_termination():
    ready = threading.Event()
    failed = threading.Event()
    events = []
    def callback(kind, data):
        events.append(kind)
        if kind == 'ready': ready.set()
        if kind == 'failed': failed.set()
    script = '''import os,socket,json,time\ns=socket.socket(fileno=int(os.environ['AMANE_RENDERER_FD']))\nt=os.environ['AMANE_RENDERER_SESSION'];s.send(json.dumps({'session':t,'type':'ready','payload':{}}).encode())\ntime.sleep(20)\n'''
    supervisor = RendererSupervisor(callback, command=[sys.executable, '-c', script], startup_timeout=3, heartbeat_timeout=3)
    supervisor.start()
    try:
        assert ready.wait(3)
        supervisor.process.kill()
        assert failed.wait(4)
        assert events == ['ready', 'failed']
    finally:
        supervisor.close()


def test_worker_death_cleans_up_its_owned_descendant():
    import psutil
    ready, status, failed = threading.Event(), threading.Event(), threading.Event()
    events = []
    def callback(kind, data):
        events.append((kind, data))
        if kind == 'ready': ready.set()
        if kind == 'status': status.set()
        if kind == 'failed': failed.set()
    script = '''import os,socket,json,time,subprocess,sys\ns=socket.socket(fileno=int(os.environ['AMANE_RENDERER_FD']));t=os.environ['AMANE_RENDERER_SESSION']\nc=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'])\ndef send(k,p):s.send(json.dumps({'session':t,'type':k,'payload':p}).encode())\nsend('ready',{});send('status',{'pid':c.pid});time.sleep(30)\n'''
    supervisor = RendererSupervisor(callback, command=[sys.executable, '-c', script], startup_timeout=3, heartbeat_timeout=3)
    supervisor.start()
    try:
        assert ready.wait(3) and status.wait(3)
        descendant = next(data['pid'] for kind, data in events if kind == 'status')
        supervisor.process.kill()
        assert failed.wait(5)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            try:
                if psutil.Process(descendant).status() == psutil.STATUS_ZOMBIE: break
            except psutil.NoSuchProcess:
                break
            time.sleep(.02)
        else:
            pytest.fail('owned descendant survived worker termination')
    finally:
        supervisor.close()


def test_graceful_shutdown_is_delivered_to_owned_child():
    ready = threading.Event()
    events = []
    def callback(kind, data):
        events.append(kind)
        if kind == 'ready': ready.set()
    script = '''import os,socket,json\ns=socket.socket(fileno=int(os.environ['AMANE_RENDERER_FD']))\nt=os.environ['AMANE_RENDERER_SESSION'];s.send(json.dumps({'session':t,'type':'ready','payload':{}}).encode())\nm=json.loads(s.recv(65536));raise SystemExit(0 if m['type']=='shutdown' else 2)\n'''
    supervisor = RendererSupervisor(callback, command=[sys.executable, '-c', script], startup_timeout=3, heartbeat_timeout=3)
    supervisor.start()
    assert ready.wait(3)
    supervisor.close()
    assert supervisor.process.returncode == 0
    assert 'failed' not in events


def test_watchdog_stops_child_on_critical_memory(monkeypatch):
    import psutil
    from types import SimpleNamespace
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: SimpleNamespace(available=128 * 1024**2))
    events = []
    failed = threading.Event()
    def callback(kind, data):
        events.append((kind, data))
        if kind == 'failed': failed.set()
    supervisor = RendererSupervisor(callback, command=[sys.executable, '-c', 'import time; time.sleep(20)'])
    supervisor.start()
    try:
        assert failed.wait(4)
        assert 'memory is critically low' in events[-1][1]['reason']
        assert supervisor.process.poll() is not None
    finally:
        supervisor.close()


def test_watchdog_rejects_wrong_child_session():
    failed = threading.Event()
    events = []
    def callback(kind, data):
        events.append((kind, data))
        if kind == 'failed': failed.set()
    script = '''import os,socket,json,time\ns=socket.socket(fileno=int(os.environ['AMANE_RENDERER_FD']))\ns.send(json.dumps({'session':'0'*64,'type':'ready','payload':{}}).encode());time.sleep(20)\n'''
    supervisor = RendererSupervisor(callback, command=[sys.executable, '-c', script], startup_timeout=3)
    supervisor.start()
    try:
        assert failed.wait(4)
        assert 'session' in events[-1][1]['reason']
        assert supervisor.process.poll() is not None
    finally:
        supervisor.close()


def test_protocol_rejects_duplicate_keys_and_nonfinite_numbers():
    session = 'a' * 64
    duplicate = ('{"session":"' + session + '","type":"ready","type":"heartbeat","payload":{}}').encode()
    nonfinite = ('{"session":"' + session + '","type":"status","payload":{"value":NaN}}').encode()
    with pytest.raises(ProtocolError): decode_message(duplicate, session)
    with pytest.raises(ProtocolError): decode_message(nonfinite, session)


def test_guardian_cleans_frozen_worker_after_assistant_death(tmp_path):
    import subprocess
    import signal
    import psutil
    pidfile = tmp_path / 'owned-pids'
    worker = "import os,signal,time; from pathlib import Path; Path(%r).write_text(str(os.getppid())+' '+str(os.getpid())); os.kill(os.getpid(), signal.SIGSTOP); time.sleep(60)" % str(pidfile)
    parent_code = "from amane.avatar.renderers.isolated_supervisor import RendererSupervisor; import sys,time; s=RendererSupervisor(lambda *a:None,command=[sys.executable,'-c',%r],startup_timeout=60); s.start(); time.sleep(60)" % worker
    parent = subprocess.Popen([sys.executable, '-c', parent_code])
    ids = []
    try:
        end = time.monotonic() + 5
        while not pidfile.exists() and time.monotonic() < end:
            time.sleep(.02)
        assert pidfile.exists()
        ids = [int(n) for n in pidfile.read_text().split()]
        parent.kill(); parent.wait(timeout=3)
        def alive(pid):
            try: return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
            except psutil.NoSuchProcess: return False
        end = time.monotonic() + 5
        while any(alive(pid) for pid in ids) and time.monotonic() < end:
            time.sleep(.02)
        assert not any(alive(pid) for pid in ids)
    finally:
        if parent.poll() is None: parent.kill(); parent.wait()
        if ids:
            try: os.killpg(ids[0], signal.SIGKILL)
            except ProcessLookupError: pass
