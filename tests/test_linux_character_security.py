import concurrent.futures
import os
from pathlib import Path
import sys

import pytest

from amane.avatar import character_store

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux descriptor behavior")


def test_rejects_symlink_and_hard_link_reads(tmp_path):
    original = tmp_path / "original"
    original.write_bytes(b"safe")
    link = tmp_path / "link"
    link.symlink_to(original)
    with pytest.raises((OSError, ValueError)):
        character_store._read(link, 100)
    hard = tmp_path / "hard"
    os.link(original, hard)
    with pytest.raises((OSError, ValueError)):
        character_store._read(original, 100)


def test_publish_create_only_is_atomic_under_competition(tmp_path):
    target = tmp_path / "record"
    def publish(i):
        try:
            character_store._publish(target, bytes([i]) * 4096)
            return i
        except FileExistsError:
            return None
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        winners = [x for x in pool.map(publish, range(8)) if x is not None]
    assert len(winners) == 1
    assert target.read_bytes() == bytes([winners[0]]) * 4096
    assert target.stat().st_mode & 0o777 == 0o600
    assert list(tmp_path.glob('.amane-*.tmp')) == []


def test_publish_does_not_follow_redirected_parent(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    link = tmp_path / "link"
    link.symlink_to(outside, target_is_directory=True)
    with pytest.raises((OSError, ValueError)):
        character_store._publish(link / "asset", b"private")
    assert not (outside / "asset").exists()


def test_landmark_reader_uses_character_store_reader(tmp_path, monkeypatch):
    from amane.avatar import anime_landmarks
    import hashlib
    class FakeOrt:
        class SessionOptions:
            pass
        @staticmethod
        def InferenceSession(data, **kwargs):
            raise RuntimeError("model bytes reached runtime")
    payload = b"expected landmark bytes"
    model = tmp_path / "model.onnx"
    model.write_bytes(payload)
    monkeypatch.setattr(anime_landmarks, "MODEL_SIZE", len(payload))
    monkeypatch.setattr(anime_landmarks, "MODEL_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setitem(sys.modules, "onnxruntime", FakeOrt)
    import numpy as np
    with pytest.raises(RuntimeError, match="reached runtime"):
        anime_landmarks.estimate(np.zeros((64, 64, 3), dtype=np.uint8), (0, 0, 64, 64), model)
    linked = tmp_path / "linked.onnx"
    linked.symlink_to(model)
    with pytest.raises((OSError, ValueError)):
        anime_landmarks.estimate(None, None, linked)


def test_character_mutation_lock_serializes_threads(tmp_path):
    import threading
    import time
    entered, release = threading.Event(), threading.Event()
    second = threading.Event()
    store = character_store.CharacterStore(tmp_path / 'managed')
    @character_store._serialized_mutation
    def first(self):
        entered.set()
        assert release.wait(3)
    @character_store._serialized_mutation
    def another(self):
        second.set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(first, store)
        assert entered.wait(2)
        b = pool.submit(another, store)
        assert not second.wait(0.1)
        release.set()
        a.result(timeout=3)
        b.result(timeout=3)
    assert second.is_set()
    assert (store.root / '.amane-write.lock').stat().st_mode & 0o777 == 0o600


def test_character_mutation_lock_rejects_symlink(tmp_path):
    store = character_store.CharacterStore(tmp_path / 'managed')
    store.root.mkdir()
    outside = tmp_path / 'outside'
    outside.write_text('unchanged')
    (store.root / '.amane-write.lock').symlink_to(outside)
    @character_store._serialized_mutation
    def write(self):
        raise AssertionError('must not reach mutation')
    with pytest.raises((OSError, ValueError)):
        write(store)
    assert outside.read_text() == 'unchanged'


def test_directory_substitution_before_publication_fails_closed(tmp_path, monkeypatch):
    original = tmp_path / 'parent'
    displaced = tmp_path / 'displaced'
    outside = tmp_path / 'outside'
    original.mkdir()
    outside.mkdir()
    real_fsync = os.fsync
    def substitute(fd):
        real_fsync(fd)
        original.rename(displaced)
        original.symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(os, 'fsync', substitute)
    with pytest.raises((OSError, ValueError)):
        character_store._publish(original / 'record', b'content')
    assert not (outside / 'record').exists()
    assert not (displaced / 'record').exists()


def test_character_mutation_lock_serializes_processes(tmp_path):
    import subprocess
    import time
    store = character_store.CharacterStore(tmp_path / 'managed')
    script = '''import sys,time\nfrom pathlib import Path\nfrom amane.avatar.character_store import CharacterStore,_serialized_mutation\n@_serialized_mutation\ndef hold(self):\n print("locked", flush=True)\n time.sleep(.8)\nhold(CharacterStore(Path(sys.argv[1])))\n'''
    child = subprocess.Popen([sys.executable, '-B', '-c', script, str(store.root)],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    @character_store._serialized_mutation
    def acquire(self):
        return time.monotonic()
    try:
        assert child.stdout.readline().strip() == 'locked'
        before = time.monotonic()
        after = acquire(store)
        assert after - before >= .4
        assert child.wait(timeout=3) == 0
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


def test_character_mutation_rejects_other_writable_root(tmp_path):
    store = character_store.CharacterStore(tmp_path / 'managed')
    store.root.mkdir(mode=0o777)
    store.root.chmod(0o777)
    @character_store._serialized_mutation
    def write(self):
        raise AssertionError('unsafe root accepted')
    with pytest.raises(ValueError, match='not writable by other users'):
        write(store)
