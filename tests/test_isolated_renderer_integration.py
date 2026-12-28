"""Opt-in live Linux Wayland sidecar and original 2D fallback tests."""
import os
import signal
import sys
import threading
import time
from pathlib import Path
from unittest.mock import Mock
import psutil
import pytest
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest
from amane.avatar.character_store import SEED_ID, install_seed_character
from amane.config import Settings
from amane.desktop.backend_bridge import DesktopBackendBridge
from amane.desktop.settings import CompanionSettings
from amane.desktop.window_manager import WindowManager
from amane.storage.db import connect_db
from amane.storage.repository import ConversationRepository

pytestmark = pytest.mark.skipif(sys.platform != 'linux' or os.environ.get('AMANE_ISOLATED_LIVE') != '1', reason='explicit Linux Wayland integration only')


def wait(condition, seconds=20):
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        QTest.qWait(20)
    assert condition()


@pytest.fixture
def live_manager(tmp_path, monkeypatch):
    monkeypatch.setenv('XDG_DATA_HOME', str(tmp_path / 'data'))
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path / 'config'))
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'state'))
    install_seed_character(Path(os.environ['AMANE_TEST_SEED_VRM']))
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    conn = connect_db(':memory:', check_same_thread=False)
    provider = Mock(); provider.chat.return_value = 'ready'
    settings = CompanionSettings(custom_settings_path=tmp_path / 'settings.json')
    bridge = DesktopBackendBridge(settings=Settings(), companion_settings=settings, provider=provider,
                                  repository=ConversationRepository(conn), audio_output=Mock(is_playing=False),
                                  session_manager=Mock())
    manager = WindowManager(settings=settings, backend_bridge=bridge)
    manager.companion.show()
    yield manager
    manager._dispose_renderer_for_exit()
    bridge.shutdown()
    manager.shortcuts.unregister()
    manager.overlay.close()
    manager.companion.close()
    conn.close()
    app.processEvents()


def test_owned_webengine_crash_restores_2d_and_assistant_responsiveness(live_manager):
    manager = live_manager
    original = manager.companion.renderer
    assert not any(n.startswith('PySide6.QtWebEngine') for n in sys.modules)
    assert manager.activate_character(SEED_ID)
    wait(lambda: manager.active_character_id == SEED_ID)
    proxy = manager._test_renderer
    assert proxy and not any(n.startswith('PySide6.QtWebEngine') for n in sys.modules)
    from amane.avatar.renderers.base import CharacterState
    from amane.voice.speech_animation import SpeechPosition
    proxy.set_state(CharacterState.SPEAKING)
    proxy.set_character_view(.2, 1.1, face=True)
    assert proxy.present_speech(SpeechPosition(1, 2048, 48000, .5, 'latency'), .8)
    import json
    capabilities = []
    proxy.animation_capabilities(capabilities.append)
    wait(lambda: bool(capabilities), seconds=5)
    assert isinstance(capabilities[0], str) and 'supported' in json.loads(capabilities[0])
    gestures = []
    proxy.preview_animation('gesture', 'wave', gestures.append)
    wait(lambda: bool(gestures), seconds=5)
    assert gestures[0] is True
    images = []
    proxy.request_snapshot(images.append)
    wait(lambda: bool(images), seconds=5)
    assert not images[0].isNull()
    evidence = os.environ.get('AMANE_SNAPSHOT_DIR')
    if evidence:
        target = Path(evidence) / 'isolated-seed-wayland.png'
        assert not target.exists()
        assert images[0].save(str(target))
    descendants = psutil.Process(proxy._supervisor.process.pid).children(recursive=True)
    renderers = []
    for child in descendants:
        try:
            if '--type=renderer' in child.cmdline(): renderers.append(child)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    assert len(renderers) == 1, 'Expected exactly one owned WebEngine renderer'
    # Only this child of our own worker is killed, never a browser process.
    renderers[0].send_signal(signal.SIGKILL)
    wait(lambda: manager._test_renderer is None, seconds=15)
    assert manager.companion.renderer is original
    assert not any(n.startswith('PySide6.QtWebEngine') for n in sys.modules)
    # Main Qt event processing still runs after renderer death.
    fired = threading.Event()
    from PySide6.QtCore import QTimer
    QTimer.singleShot(0, fired.set)
    wait(fired.is_set, seconds=2)


def test_frozen_worker_does_not_interrupt_live_ai_or_automation(live_manager):
    from amane.agent.models import TaskIntent, TaskPlan, TaskStatus, TaskStep
    from amane.agent.orchestrator import AgentOrchestrator
    from amane.agent.tools import BaseTool, create_default_tool_registry
    from amane.providers.ollama import OllamaProvider
    started, release = threading.Event(), threading.Event()
    class LocalJob(BaseTool):
        name = 'isolated_test_job'
        parameters_schema = {'type': 'object', 'properties': {}}
        def execute(self, arguments):
            started.set()
            if not release.wait(20): raise RuntimeError('test job timed out')
            return {'result': 'completed'}
    registry = create_default_tool_registry()
    registry.register(LocalJob())
    agent = AgentOrchestrator(tool_registry=registry)
    plan = TaskPlan(id='r3-live-job', goal='isolated live test', intent=TaskIntent.CAREER_WORKFLOW,
                    steps=[TaskStep(id='wait', title='Wait for release', tool_name='isolated_test_job')])
    agent._active_plan = plan
    job_result = []
    job = threading.Thread(target=lambda: job_result.append(agent.executor.execute_plan(plan)), daemon=True)
    job.start()
    assert started.wait(3)
    manager = live_manager
    old = manager.companion.renderer
    answer = []
    def chat():
        try:
            answer.append(OllamaProvider(timeout=20, system_prompt='Answer briefly.').chat(
                [{'role':'user', 'content':'Reply with one word: READY'}]))
        except Exception as exc:
            answer.append(exc)
    try:
        assert manager.activate_character(SEED_ID)
        wait(lambda: manager.active_character_id == SEED_ID)
        guardian = psutil.Process(manager._test_renderer._supervisor.process.pid)
        workers = [p for p in guardian.children() if 'amane.avatar.renderers.isolated_worker' in p.cmdline()]
        assert len(workers) == 1
        workers[0].send_signal(signal.SIGSTOP)
        ai = threading.Thread(target=chat, daemon=True)
        ai.start()
        wait(lambda: manager._test_renderer is None, seconds=15)
        assert manager.companion.renderer is old
        assert plan.status == TaskStatus.RUNNING and agent.active_plan is plan
        assert agent.process_request('What is my CPU and RAM usage?')
        ai.join(timeout=25)
        assert not ai.is_alive() and answer and isinstance(answer[0], str) and answer[0].strip()
    finally:
        release.set()
        job.join(timeout=4)
    assert not job.is_alive() and job_result and job_result[0].status == TaskStatus.COMPLETED


def test_saved_default_starts_in_2d_without_importing_webengine(live_manager):
    manager = live_manager
    manager.settings.default_character_id = SEED_ID
    original = manager.companion.renderer
    manager.start()
    QTest.qWait(150)
    assert manager.companion.renderer is original
    assert manager._test_renderer is None
    assert manager.settings.default_character_id == SEED_ID
    assert not any(n.startswith('PySide6.QtWebEngine') for n in sys.modules)


def test_owned_webengine_freeze_restores_2d(live_manager):
    manager = live_manager
    original = manager.companion.renderer
    assert manager.activate_character(SEED_ID)
    wait(lambda: manager.active_character_id == SEED_ID)
    proxy = manager._test_renderer
    processes = psutil.Process(proxy._supervisor.process.pid).children(recursive=True)
    renderers = []
    for process in processes:
        try:
            if '--type=renderer' in process.cmdline(): renderers.append(process)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    assert len(renderers) == 1
    # The GUI worker keeps running, but JavaScript can no longer reply.
    renderers[0].send_signal(signal.SIGSTOP)
    wait(lambda: manager._test_renderer is None, seconds=15)
    assert manager.companion.renderer is original


def test_integrated_2d_3d_switching_reuses_owned_worker(live_manager):
    manager = live_manager
    original = manager.companion.renderer
    assert manager.activate_character(SEED_ID)
    wait(lambda: manager.active_character_id == SEED_ID)
    proxy = manager._test_renderer
    pid = proxy._supervisor.process.pid
    for _ in range(3):
        manager.set_character_renderer(False)
        wait(lambda: manager.companion.renderer is original)
        assert manager.active_character_id is None
        assert manager.activate_character(SEED_ID)
        wait(lambda: manager.active_character_id == SEED_ID)
        assert manager._test_renderer is proxy and proxy._supervisor.process.pid == pid
    assert not any(n.startswith('PySide6.QtWebEngine') for n in sys.modules)


def test_live_worker_rejects_unsealed_model_descriptor(live_manager):
    from amane.avatar.renderers.linux_memfd import create_sealable
    manager = live_manager
    original = manager.companion.renderer
    assert manager.activate_character(SEED_ID)
    wait(lambda: manager.active_character_id == SEED_ID)
    proxy = manager._test_renderer
    fd = create_sealable('amane-unsealed-test')
    try:
        os.write(fd, b'invalid')
        proxy._supervisor.send('load', {'sha256': '0' * 64, 'size': 7}, fd=fd)
        wait(lambda: manager._test_renderer is None, seconds=15)
        assert manager.companion.renderer is original
    finally:
        os.close(fd)


def test_live_playback_survives_renderer_failure(live_manager):
    from amane.voice.piper_runtime import PiperSpeechRuntime
    from amane.voice.audio_output import AudioOutput
    from amane.providers.ollama import OllamaProvider
    import numpy as np
    manager = live_manager
    synthesis = PiperSpeechRuntime(model_path=os.environ['AMANE_TEST_PIPER_MODEL']).synthesize('Amane voice remains available when the avatar stops.')
    assert synthesis.success
    output = AudioOutput()
    progress = []
    stop_job = threading.Event()
    def independent_work():
        while not stop_job.wait(.02): progress.append(time.monotonic())
    job = threading.Thread(target=independent_work, daemon=True)
    answers = []
    def chat():
        try: answers.append(OllamaProvider(timeout=20).chat([{'role':'user','content':'Reply with one word: ready'}]))
        except Exception as error: answers.append(error)
    ai = threading.Thread(target=chat, daemon=True)
    try:
        assert manager.activate_character(SEED_ID)
        wait(lambda: manager.active_character_id == SEED_ID)
        proxy = manager._test_renderer
        output.play_speech(np.tile(synthesis.audio_data, 10), synthesis.sample_rate)
        job.start(); ai.start()
        wait(lambda: output.speech_position is not None, seconds=5)
        for _ in range(15):
            position = output.speech_position
            assert position is not None
            assert proxy.present_speech(position, .8)
            QTest.qWait(30)
        children = psutil.Process(proxy._supervisor.process.pid).children(recursive=True)
        renderers = [p for p in children if '--type=renderer' in p.cmdline()]
        assert len(renderers) == 1
        renderers[0].kill()
        wait(lambda: manager._test_renderer is None, seconds=15)
        assert output.is_playing and output.speech_position is not None
        count = len(progress); QTest.qWait(200); assert len(progress) > count
        ai.join(timeout=22)
        assert not ai.is_alive() and answers and isinstance(answers[0], str) and answers[0].strip()
    finally:
        output.stop(); stop_job.set()
        if job.ident: job.join(timeout=2)


def test_recovered_vivi_portrait_creator_renders_persists_and_animates(live_manager):
    import json
    from PySide6.QtCore import QRectF
    from amane.avatar.anime_landmarks import install_landmark_model, load_portrait
    from amane.avatar.vivi_appearance import BODY_CONTROLS, CONTROLS
    from amane.desktop.portrait_alignment import PortraitAlignment
    from amane.desktop.vivi_creator import ViviCreator
    from amane.voice.speech_animation import SpeechPosition

    manager = live_manager
    store = manager.avatar_manager.characters
    source = Path(os.environ["AMANE_TEST_VIVI_VRM"])
    portrait = Path(os.environ["AMANE_TEST_VIVI_PORTRAIT"])
    install_landmark_model(Path(os.environ["AMANE_TEST_HRNET_ONNX"]))
    store.install_vivi_base(source)
    alignment = PortraitAlignment(load_portrait(portrait), manager.companion)
    alignment.set_box(QRectF(149.98, 148.32, 152.02, 142.54))
    alignment.analyse()
    assert len(alignment.points) == 28
    point = alignment.points[2]
    point.setPos(point.pos().x(), point.pos().y() + 1.1)
    assert alignment.review(), alignment.status.text()
    alignment.apply()
    assert alignment.parameters
    creator = ViviCreator(manager, store, store.read_vivi_base(), manager.companion,
                          estimates=alignment.parameters)
    assert set(CONTROLS) | set(BODY_CONTROLS) <= creator.sliders.keys()
    values = {**creator.values(), "leg_length": .35, "torso_length": -.25, "arm_length": .2,
              "shoulder_width": .2, "hair_style": "cropped_bob", "outfit": "flared_dress"}
    creator.apply(values)
    creator.move(-1)
    assert creator.values().get("hair_style") is None
    creator.move(1)
    assert creator.values()["hair_style"] == "cropped_bob"
    creator.set_camera(False)
    creator.adjust_camera(.3, 1.15)
    creator.preview()
    wait(lambda: manager.active_character_id == "creator-preview", seconds=25)
    creator.update_camera()
    proxy = manager._test_renderer

    def animation():
        results = []
        proxy.animation_capabilities(results.append)
        wait(lambda: bool(results), seconds=5)
        assert results[0]
        return json.loads(results[0])

    motion = animation()
    assert motion["wave"] and motion["mouth"] and "happy" in motion["supported"]
    expressions, gestures = [], []
    proxy.preview_animation("expression", "happy", expressions.append)
    wait(lambda: bool(expressions), seconds=5)
    assert expressions[0] is True
    proxy.preview_animation("gesture", "wave", gestures.append)
    wait(lambda: bool(gestures), seconds=5)
    assert gestures[0] is True
    assert proxy.present_speech(SpeechPosition(1, 2048, 48000, .5, "latency"), .8)
    wait(lambda: bool(animation()["mouthWeights"]), seconds=5)
    assert proxy.present_speech(None, retire=1)
    images = []
    proxy.request_snapshot(images.append)
    wait(lambda: bool(images), seconds=5)
    assert not images[0].isNull()
    before = animation()["updates"]
    start = time.monotonic()
    QTest.qWait(1000)
    frames = animation()["updates"] - before
    elapsed = time.monotonic() - start
    assert frames > 0
    if os.environ.get("AMANE_VRM_FPS_LIMIT") == "30":
        assert frames / elapsed <= 32
    creator.save()
    assert creator.saved_id
    saved = store.record(creator.saved_id)
    assert saved["creation_method"] == "reference_creator"
    assert saved["appearance_parameters"]["outfit"] == "flared_dress"
    assert store.load(creator.saved_id).sha256 == saved["model_sha256"]
    print(f"Vivi preview animation measured {frames / elapsed:.1f} updates/s, with an in-memory render snapshot.")
