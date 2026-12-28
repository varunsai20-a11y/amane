"""Native Qt renderer tests using disposable settings, avatars, and SQLite."""

import json
import os
from pathlib import Path
import socket
from time import monotonic
from unittest.mock import Mock

import pytest
from amane.desktop.app import QApplication
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, Qt, QUrl
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineSettings
from PySide6.QtWebEngineWidgets import QWebEngineView
from shiboken6 import isValid

from amane.avatar.renderers import webgl_renderer
from amane.avatar.renderers.base import CharacterState
from amane.avatar.renderers.webgl_renderer import RendererPhase, WebGLTestRenderer
from amane.config import Settings
from amane.desktop.backend_bridge import DesktopBackendBridge
from amane.desktop.settings import CompanionSettings
from amane.desktop.window_manager import WindowManager
from amane.storage.db import connect_db
from amane.storage.repository import ConversationRepository


webgl_renderer.register_renderer_scheme()


def wait_until(condition, timeout=14):
    deadline = monotonic() + timeout
    while not condition() and monotonic() < deadline:
        QTest.qWait(15)
    assert condition()


def javascript(page, expression):
    values = []
    page.runJavaScript(expression, values.append)
    wait_until(lambda: bool(values), timeout=5)
    return values[0]


def sample(renderer):
    return json.loads(javascript(renderer._page, "JSON.stringify(window.amaneScene.inspect())"))


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    previous = application.quitOnLastWindowClosed()
    application.setQuitOnLastWindowClosed(False)
    yield application
    application.setQuitOnLastWindowClosed(previous)


@pytest.fixture
def manager(app, tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    connection = connect_db(":memory:", check_same_thread=False)
    settings = CompanionSettings(custom_settings_path=tmp_path / "companion.json")
    provider = Mock()
    provider.chat.return_value = "The local backend is still available."
    bridge = DesktopBackendBridge(
        settings=Settings(), companion_settings=settings, provider=provider,
        repository=ConversationRepository(connection), audio_output=Mock(is_playing=False), session_manager=Mock(),
    )
    wm = WindowManager(settings=settings, backend_bridge=bridge)
    wm.companion.show()
    yield wm
    wm._dispose_renderer_for_exit()
    bridge.shutdown()
    wm.shortcuts.unregister()
    wm.overlay.close()
    wm.companion.close()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    connection.close()


def start(manager):
    old = manager.companion.renderer
    manager.tray.test_renderer_act.trigger()
    current = manager._test_renderer
    assert current.phase == RendererPhase.LOADING
    assert manager.companion.renderer is old
    wait_until(lambda: manager.companion.renderer is current)
    assert current.phase == RendererPhase.VISIBLE
    return current, old


def flush_deletions():
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    QTest.qWait(25)


def test_opt_in_mesh_transparency_theme_motion_and_overlay(manager):
    renderer, old = start(manager)
    before = sample(renderer)
    QTest.qWait(350)
    after = sample(renderer)
    assert after["drawn"] > before["drawn"]
    assert after["clearAlpha"] == 0
    assert renderer._page.backgroundColor() == QColor(Qt.GlobalColor.transparent)
    frame = manager.companion.grab().toImage()
    assert frame.pixelColor(1, 1).alpha() == 0
    assert frame.pixelColor(frame.width() // 2, frame.height() // 2).alpha() > 0

    manager.set_state(CharacterState.SPEAKING)
    manager.set_theme("light")
    manager.set_reduced_motion(True)
    manager.set_companion_size("small")
    settled = sample(renderer)
    assert settled["state"] == "SPEAKING"
    assert settled["accent"] == "#0077b6"
    assert settled["reduceMotion"]
    assert not settled["animating"]
    assert renderer.size() == manager.companion.size()
    assert renderer.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    assert manager.companion.childAt(100, 100) is None
    companion = manager.companion
    position = companion.pos()
    QTest.mousePress(companion, Qt.MouseButton.LeftButton, pos=QPoint(100, 100))
    QTest.mouseMove(companion, QPoint(60, 60))
    QTest.mouseRelease(companion, Qt.MouseButton.LeftButton, pos=QPoint(60, 60))
    assert companion.pos() == companion._clamp_to_screen(position - QPoint(40, 40))
    QTest.mouseClick(companion, Qt.MouseButton.LeftButton, pos=QPoint(100, 100))
    wait_until(lambda: manager.overlay.is_expanded)

    manager.tray.test_renderer_act.trigger()
    assert manager.companion.renderer is old
    assert renderer.phase == RendererPhase.HIDDEN
    assert old.current_state == CharacterState.SPEAKING
    manager._remove_test_renderer(restore=True)
    assert renderer.phase == RendererPhase.DISPOSED


def test_real_browser_denies_remote_file_and_unknown_resources(manager, tmp_path):
    renderer, _ = start(manager)
    page = renderer._page
    fixture = tmp_path / "private.txt"
    fixture.write_text("temporary test data")
    assert renderer._profile.isOffTheRecord()
    assert page.webChannel() is None
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.setblocking(False)
        remote = f"http://127.0.0.1:{listener.getsockname()[1]}/unexpected"
        urls = [remote, QUrl.fromLocalFile(str(fixture)).toString(),
                "amane-render://scene/vendor/LICENSE"]
        script = f"""
          window.testDenials = null;
          Promise.all({json.dumps(urls)}.map(url =>
              fetch(url).then(() => false, () => true)
          )).then(value => window.testDenials = value);
        """
        javascript(page, script)
        assert json.loads(javascript(page, "JSON.stringify(window.testDenials)")) == [True, True, True]
        assert javascript(page, f"window.open({json.dumps(remote)}) === null")
        assert not page.acceptNavigationRequest(QUrl(remote), None, True)
        assert not page.acceptNavigationRequest(QUrl.fromLocalFile(str(fixture)), None, True)
        with pytest.raises(BlockingIOError):
            listener.accept()
    assert page.chooseFiles(None, [], []) == []
    request = Mock()
    request.requestMethod.return_value = b"GET"
    request.requestUrl.return_value = QUrl("https://example.invalid/")
    renderer._request_guard.interceptRequest(request)
    request.block.assert_called_once_with(True)
    permission, download = Mock(), Mock()
    renderer._deny_permission(permission)
    renderer._reject_download(download)
    permission.deny.assert_called_once_with()
    download.cancel.assert_called_once_with()


def test_twenty_hide_show_cycles_pause_frames(manager):
    renderer, _ = start(manager)
    for _ in range(20):
        manager.hide_companion()
        assert renderer.phase == RendererPhase.HIDDEN
        hidden = sample(renderer)
        assert not hidden["visible"]
        assert not hidden["animating"]
        QTest.qWait(35)
        assert sample(renderer)["drawn"] == hidden["drawn"]
        manager.show_companion()
        assert renderer.phase == RendererPhase.VISIBLE
        assert sample(renderer)["visible"]
    wait_until(lambda: sample(renderer)["animating"])


def test_twenty_start_dispose_cycles_do_not_keep_views_or_pages(manager):
    for _ in range(20):
        renderer, old = start(manager)
        page = renderer._page
        assert len(manager.companion.findChildren(QWebEngineView)) == 1
        manager._remove_test_renderer(restore=True)
        assert manager.companion.renderer is old
        assert renderer.phase == RendererPhase.DISPOSED
        # Simulate a result that was queued before disposal.
        renderer._on_scene_status("AMANE_SCENE_READY")
        assert renderer.phase == RendererPhase.DISPOSED
        flush_deletions()
        assert not isValid(page)
        assert not isValid(renderer)
        assert not manager.companion.findChildren(QWebEngineView)


def test_fifty_switches_keep_one_host_and_pause_the_parked_scene(manager):
    renderer, old = start(manager)
    page, profile = renderer._page, renderer._profile
    for _ in range(50):
        manager.set_test_renderer(False)
        assert manager.companion.renderer is old
        assert renderer.phase == RendererPhase.HIDDEN
        parked = sample(renderer)
        assert not parked["visible"]
        assert not parked["animating"]
        assert sample(renderer)["drawn"] == parked["drawn"]
        manager.set_test_renderer(True)
        assert manager.companion.renderer is renderer
        assert renderer._page is page
        assert renderer._profile is profile
        assert len(manager.companion.findChildren(QWebEngineView)) == 1
    manager.set_test_renderer(False)
    manager._dispose_renderer_for_exit()
    assert renderer.phase == RendererPhase.DISPOSED
    flush_deletions()
    assert not isValid(page)
    assert not isValid(profile)
    assert not manager.companion.findChildren(QWebEngineView)


def test_parked_context_failure_discards_host_and_next_opt_in_recreates(manager):
    renderer, old = start(manager)
    page = renderer._page
    manager.set_test_renderer(False)
    javascript(page, """
        document.querySelector('canvas').getContext('webgl2')
            .getExtension('WEBGL_lose_context').loseContext()
    """)
    wait_until(lambda: manager._test_renderer is None)
    assert manager.companion.renderer is old
    assert not manager.tray.test_renderer_act.isChecked()
    flush_deletions()
    assert not isValid(page)
    replacement, _ = start(manager)
    assert replacement is not renderer


def test_scene_disposal_is_idempotent_and_stops_future_frames(manager):
    renderer, _ = start(manager)
    javascript(renderer._page, "window.amaneScene.dispose(); window.amaneScene.dispose()")
    stopped = sample(renderer)
    assert stopped["disposed"]
    assert not stopped["animating"]
    QTest.qWait(50)
    assert sample(renderer)["drawn"] == stopped["drawn"]


def test_renderer_declines_inherited_sandbox_override(manager, monkeypatch):
    old = manager.companion.renderer
    monkeypatch.setenv("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox")
    manager.set_test_renderer(True)
    wait_until(lambda: manager._test_renderer is None)
    assert manager.companion.renderer is old
    assert not manager.companion.findChildren(QWebEngineView)


@pytest.mark.parametrize("failure", [
    "missing-assets", "load", "timeout", "javascript", "webgl-unavailable", "context", "process",
])
def test_failure_restores_same_imported_avatar(manager, tmp_path, monkeypatch, failure):
    artwork = tmp_path / "character.png"
    image = QImage(160, 160, QImage.Format.Format_ARGB32)
    image.fill(QColor("cornflowerblue"))
    assert image.save(str(artwork))
    profile = manager.avatar_manager.import_character(artwork, name="Fixture", make_active=True)
    old = manager.companion.renderer
    original = artwork.read_bytes()
    metadata = (tmp_path / "Amane" / "avatar_profiles.json").read_bytes()
    if failure == "missing-assets":
        monkeypatch.setattr(webgl_renderer, "_ASSETS", tmp_path / "missing")
        manager.set_test_renderer(True)
    elif failure == "webgl-unavailable":
        page_init = webgl_renderer._ScenePage.__init__

        def disable_webgl(page, *args):
            page_init(page, *args)
            page.settings().setAttribute(QWebEngineSettings.WebAttribute.WebGLEnabled, False)

        monkeypatch.setattr(webgl_renderer._ScenePage, "__init__", disable_webgl)
        manager.set_test_renderer(True)
    elif failure in ("load", "timeout", "javascript"):
        manager.set_test_renderer(True)
        renderer = manager._test_renderer
        if failure == "load":
            renderer._on_load_finished(False)
        elif failure == "timeout":
            renderer._on_timeout()
        else:
            renderer._on_scene_status("AMANE_SCENE_INIT_FAILED")
    else:
        renderer, _ = start(manager)
        if failure == "context":
            javascript(renderer._page, """
                document.querySelector('canvas').getContext('webgl2')
                    .getExtension('WEBGL_lose_context').loseContext()
            """)
        else:
            renderer._page.renderProcessTerminated.emit(
                QWebEnginePage.RenderProcessTerminationStatus.CrashedTerminationStatus, 9
            )
    wait_until(lambda: manager._test_renderer is None)
    assert manager.companion.renderer is old
    assert not manager.tray.test_renderer_act.isChecked()
    assert manager.settings.active_avatar_id == profile.profile_id
    assert artwork.read_bytes() == original
    assert (tmp_path / "Amane" / "avatar_profiles.json").read_bytes() == metadata
    if failure == "context":
        messages = []
        manager.backend_bridge.message_received.connect(lambda role, text: messages.append((role, text)))
        manager.backend_bridge.submit_text_prompt("Hello there.")
        wait_until(lambda: ("assistant", "The local backend is still available.") in messages)
        wait_until(lambda: not manager.backend_bridge.is_generating)
        manager.backend_bridge.audio_output.play.assert_called_once()


@pytest.mark.parametrize("ready", [False, True])
def test_exit_during_renderer_initialisation_or_animation(manager, ready):
    if ready:
        renderer, _ = start(manager)
    else:
        manager.set_test_renderer(True)
        renderer = manager._test_renderer
    manager._dispose_renderer_for_exit()
    assert renderer.phase == RendererPhase.DISPOSED
    manager.set_test_renderer(True)
    manager.set_state(CharacterState.SPEAKING)
    renderer._on_scene_status("AMANE_SCENE_READY")
    assert manager._test_renderer is None
    flush_deletions()
    assert not manager.companion.findChildren(QWebEngineView)


def test_missing_vrm_keeps_the_existing_2d_renderer(manager):
    old = manager.companion.renderer
    manager.tray.character_renderer_act.trigger()
    assert manager.companion.renderer is old
    assert manager._test_renderer is None
    assert not manager.tray.character_renderer_act.isChecked()


def test_companion_context_menu_owns_separate_actions_and_opens_appearance(manager, monkeypatch):
    from amane.desktop.appearance_dialog import AppearanceDialog

    opened = []
    monkeypatch.setattr(AppearanceDialog, "exec", lambda dialog: opened.append(dialog.manager))
    menu = manager.companion._create_context_menu()
    renderer_menu = next(action.menu() for action in menu.actions() if action.text() == "Renderer")
    mesh, character = renderer_menu.actions()
    assert mesh is not manager.tray.test_renderer_act
    assert character is not manager.tray.character_renderer_act
    next(action for action in menu.actions() if action.text() == "Appearance Settings...").trigger()
    assert opened == [manager.avatar_manager]
    old = manager.companion.renderer
    mesh.trigger()
    assert not mesh.isChecked() and not character.isChecked()
    assert manager.companion.renderer is old
    assert not manager.tray.test_renderer_act.isChecked()
    menu.deleteLater()
    flush_deletions()
    wait_until(lambda: manager.companion.renderer is manager._test_renderer)
    assert isValid(manager.tray.test_renderer_act)
    assert manager.tray.test_renderer_act.isChecked()
    assert not manager.tray.character_renderer_act.isChecked()


@pytest.fixture
def seed_character(manager):
    source = os.environ.get("AMANE_TEST_SEED_VRM")
    if not source:
        pytest.skip("Set AMANE_TEST_SEED_VRM to the approved local Seed-san fixture.")
    from amane.avatar.character_store import install_seed_character

    install_seed_character(Path(source))
    return manager


def test_vrm_reuses_host_and_releases_resources_on_explicit_eviction(seed_character):
    manager = seed_character
    host, old = start(manager)
    page, profile = host._page, host._profile
    manager.tray.character_renderer_act.trigger()
    assert manager.companion.renderer is old
    wait_until(lambda: manager.companion.renderer is host and host.has_model)
    assert sample(host)["mode"] == "vrm"
    assert sample(host)["textures"] > 0
    assert sample(host)["clearAlpha"] == 0
    evidence_dir = os.environ.get("AMANE_EVIDENCE_DIR")
    if evidence_dir:
        QTest.qWait(500)
        image = manager.companion.grab().toImage()
        target = Path(evidence_dir) / "seed-san-wayland.png"
        assert not target.exists(), "Refusing to overwrite evidence"
        assert not image.isNull() and image.save(str(target))
    assert host._request_guard.model_url == b""
    assert host._assets_handler.model is None
    javascript(page, """
        window.staleModelDenied = null;
        fetch('./model/' + '0'.repeat(32) + '.vrm').then(
            response => window.staleModelDenied = !response.ok,
            () => window.staleModelDenied = true);
    """)
    wait_until(lambda: javascript(page, "window.staleModelDenied") is True)
    manager.tray.character_renderer_act.trigger()
    assert manager.companion.renderer is old
    parked = sample(host)
    QTest.qWait(80)
    assert not parked["animating"]
    assert sample(host)["drawn"] == parked["drawn"]
    manager.tray.character_renderer_act.trigger()
    assert manager.companion.renderer is host
    assert host._page is page and host._profile is profile
    manager.tray.test_renderer_act.trigger()
    mesh = sample(host)
    assert mesh["mode"] == "mesh"
    assert mesh["textures"] > 0
    host.clear_model()
    mesh = sample(host)
    assert mesh["textures"] == 0 and mesh["geometries"] == 1
    assert host._page is page and host._profile is profile


@pytest.mark.parametrize("action", ["cancel", "timeout", "dispose"])
def test_vrm_obsolete_results_cannot_activate_a_loading_model(seed_character, action):
    manager = seed_character
    host, old = start(manager)
    manager.set_character_renderer(True)
    token = host._model_token
    assert token and manager.companion.renderer is old
    if action == "cancel":
        manager.set_character_renderer(False)
    elif action == "timeout":
        host._on_model_timeout()
    else:
        manager._dispose_renderer_for_exit()
    host._on_scene_status(f"AMANE_MODEL_READY:{token}")
    QTest.qWait(60)
    assert manager.companion.renderer is old
    assert not host.has_model


@pytest.mark.parametrize("reason", ["context", "process"])
def test_active_vrm_failure_restores_original_2d(seed_character, reason):
    manager = seed_character
    old = manager.companion.renderer
    manager.set_character_renderer(True)
    host = manager._test_renderer
    wait_until(lambda: manager.companion.renderer is host and host.has_model)
    if reason == "context":
        javascript(host._page, """
            document.querySelector('canvas').getContext('webgl2')
                .getExtension('WEBGL_lose_context').loseContext()
        """)
    else:
        host._page.renderProcessTerminated.emit(
            QWebEnginePage.RenderProcessTerminationStatus.CrashedTerminationStatus, 9
        )
    wait_until(lambda: manager._test_renderer is None)
    assert manager.companion.renderer is old
    assert not manager.tray.character_renderer_act.isChecked()


def test_character_library_import_preview_default_and_confirmed_remove(manager, monkeypatch):
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    from amane.desktop.character_library import CharacterLibrary

    source = os.environ.get("AMANE_TEST_SEED_VRM")
    if not source:
        pytest.skip("Set AMANE_TEST_SEED_VRM to the approved local fixture.")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (source, ""))
    monkeypatch.setattr(QMessageBox, "exec", lambda _: QMessageBox.StandardButton.Yes)
    library = CharacterLibrary(manager)
    try:
        library.import_vrm()
        selected = library.selected_id()
        assert selected and not selected.startswith("2d:")
        assert "VirtualCast" in library.details.toPlainText()
        assert manager.active_character_id is None
        library.preview_selected()
        wait_until(lambda: manager.active_character_id == selected)
        host = manager._test_renderer
        assert sample(host)["mode"] == "vrm"
        manager.set_companion_size("small")
        companion = manager.companion
        assert host.size() == companion.size()
        original_position = companion.pos()
        QTest.mousePress(companion, Qt.MouseButton.LeftButton, pos=QPoint(100, 100))
        QTest.mouseMove(companion, QPoint(-3000, -3000))
        QTest.mouseRelease(companion, Qt.MouseButton.LeftButton, pos=QPoint(-3000, -3000))
        assert companion.pos() == companion._clamp_to_screen(original_position - QPoint(3100, 3100))
        library.adjust_view(0.35, 1.15)
        library.finish_preview()
        assert manager.active_character_id is None
        assert not sample(host)["animating"]
        library.set_default()
        assert CompanionSettings.load(manager.settings.custom_settings_path).default_character_id == selected
        manager.start()
        wait_until(lambda: manager.active_character_id == selected)
        assert manager.tray.character_renderer_act.isChecked()
        assert not manager.tray.test_renderer_act.isChecked()
        monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.No)
        library.remove_selected()
        assert manager.active_character_id == selected
        monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.Yes)
        library.remove_selected()
        assert manager.active_character_id is None
        assert not manager.avatar_manager.characters.list_records()
        assert manager.settings.default_character_id is None
        assert Path(source).is_file()
    finally:
        library.finish_preview()
        library.deleteLater()


def test_failed_vrm_replacement_keeps_previous_active_character(seed_character, monkeypatch):
    from dataclasses import replace
    from amane.avatar.character_store import SEED_ID

    manager = seed_character
    manager.set_character_renderer(True)
    wait_until(lambda: manager.active_character_id == SEED_ID)
    host = manager._test_renderer
    previous = manager.avatar_manager.characters.load(SEED_ID)
    monkeypatch.setattr(manager.avatar_manager.characters, "load",
                        lambda _: replace(previous, sha256="0" * 64))
    assert manager.activate_character("1" * 32)
    assert manager.active_character_id == SEED_ID
    assert manager.companion.renderer is host
    host._on_scene_status(f"AMANE_MODEL_FAILED:{host._model_token}")
    assert manager.active_character_id == SEED_ID
    assert manager.companion.renderer is host
    assert manager.tray.character_renderer_act.isChecked()
    assert not manager.tray.test_renderer_act.isChecked()
    assert sample(host)["mode"] == "vrm"


def test_deterministic_animation_timeline_and_capability_fallback(manager):
    host, _ = start(manager)
    source = """
      import(new URL('./character_animation.js', document.baseURI).href).then(({ CharacterAnimation }) => {
        const rotation = {
          x: 0.1, y: 0.2, z: 0.3, order: 'XYZ',
          set(x,y,z) { this.x=x; this.y=y; this.z=z; }
        };
        const rig = {
          humanoid: { getNormalizedBoneNode: name => name === 'head' ? { rotation } : null, update() {} },
          expressionManager: { setValue() {}, update() {} }
        };
        const animation = new CharacterAnimation(rig, {
          supported: new Set(['blink','happy','sad']), streams: [], targetSlots: 3, estimatedBytes: 0
        }, () => 0);
        animation.configure({idle:true,blink:true,expressions:true,gestures:true,intensity:1}, false);
        const result = {
          waveUnavailable: !animation.playGesture('wave'),
          unsupportedExpression: !animation.previewExpression('relaxed'),
          badMouthRejected: !animation.setMouthWeights({aa:1.1}),
        };
        for (let frame=0; frame<51; frame++) animation.step(.05);
        result.blink = animation.inspect().blink;
        result.noGaze = animation.inspect().yaw === 0;
        animation.setState('LISTENING');
        animation.setState('HAPPY');
        for (let frame=0; frame<12; frame++) animation.step(.05);
        result.happy = animation.inspect().weights.happy;
        result.canPreview = animation.previewExpression('sad');
        animation.step(.05);
        const weights = Object.values(animation.inspect().weights);
        result.boundedBlend = weights.every(w => w >= 0 && w <= 1) && weights.reduce((a,b)=>a+b,0) <= 1;
        animation.setState('ERROR');
        result.interrupted = animation.inspect().gesture === null && animation.inspect().preview === null;
        result.nod = animation.playGesture('nod');
        for (let frame=0; frame<20; frame++) animation.step(.05);
        result.completed = animation.inspect().gesture === null;
        for (let frame=0; frame<25; frame++) animation.step(.05);
        result.overrideClears = animation.inspect().weights.happy === 0;
        const oldTime = animation.inspect().time;
        animation.configure(animation.options, true);
        animation.step(.05);
        result.restored = animation.inspect().head.join(',') === '0.1,0.2,0.3';
        result.paused = animation.inspect().time === oldTime;
        window.amaneAnimationTest = result;
      }).catch(error => window.amaneAnimationTest = {error: String(error)});
    """
    javascript(host._page, source)
    wait_until(lambda: javascript(host._page, "!!window.amaneAnimationTest"))
    result = json.loads(javascript(host._page, "JSON.stringify(window.amaneAnimationTest)"))
    assert "error" not in result, result
    assert 0 < result.pop("blink") < 1
    assert 0.45 < result.pop("happy") < 0.75
    assert all(value is True for value in result.values()), result


def test_seed_animation_changes_pose_blinks_and_resumes_without_hidden_time(seed_character):
    manager = seed_character
    old = manager.companion.renderer
    manager.set_character_renderer(True)
    wait_until(lambda: manager.active_character_id is not None)
    host = manager._test_renderer
    wait_until(lambda: sample(host)["animation"]["updates"] >= 3)
    first = sample(host)
    assert first["animation"]["targetSlots"] == 36
    assert 0 < first["animation"]["estimatedMorphBytes"] < 8 * 1024 * 1024
    assert {"happy", "sad", "blink", "lookLeft"} <= set(first["animation"]["supported"])
    assert first["animation"]["mouth"] == ["aa"]
    assert not {"ih", "ou", "ee", "oh"} & set(first["animation"]["supported"])
    assert javascript(host._page, "window.amaneScene.previewAnimation('gesture', 'wave')")
    wait_until(lambda: abs(sample(host)["animation"]["arm"] - first["animation"]["arm"]) > 0.08)
    manager.set_state(CharacterState.ERROR)
    wait_until(lambda: sample(host)["animation"]["weights"]["sad"] > 0.1)
    assert sample(host)["animation"]["gesture"] is None
    manager.set_reduced_motion(True)
    reduced = sample(host)
    assert not reduced["animating"]
    assert reduced["animation"]["blink"] == 0
    assert all(w == 0 for w in reduced["animation"]["weights"].values())
    manager.set_reduced_motion(False)
    manager.set_state(CharacterState.IDLE)
    manager.hide_companion()
    hidden = sample(host)
    QTest.qWait(200)
    assert not hidden["animating"]
    assert sample(host)["animation"]["time"] == hidden["animation"]["time"]
    manager.show_companion()
    wait_until(lambda: sample(host)["animation"]["time"] > hidden["animation"]["time"])
    manager.set_character_renderer(False)
    assert manager.companion.renderer is old
    assert not sample(host)["animating"]


def test_animation_preferences_preserve_defaults_and_persist_explicit_choices(tmp_path):
    from amane.desktop.settings import animation_preferences

    path = tmp_path / "companion.json"
    settings = CompanionSettings(custom_settings_path=path)
    settings.save()
    assert "animation" not in json.loads(path.read_bytes())
    settings.animation = animation_preferences({"idle": False, "blink": False, "intensity": 0.35})
    settings.save()
    assert CompanionSettings.load(path).animation == settings.animation
    malformed = animation_preferences({"intensity": 10**310, "blink": "off"})
    assert malformed["intensity"] == 0.7 and malformed["blink"] is True


def test_vrm_rejects_stale_speech_and_honors_reduced_motion(seed_character):
    manager = seed_character
    manager.set_character_renderer(True)
    wait_until(lambda: manager.active_character_id is not None)
    host = manager._test_renderer
    assert javascript(host._page, "window.amaneScene.presentSpeech({session:7,frame:400,opening:0.65})")
    wait_until(lambda: sample(host)["animation"]["mouthWeights"]["aa"] == 0.65)
    assert javascript(host._page, "window.amaneScene.presentSpeech({end:7})")
    assert sample(host)["animation"]["mouthWeights"]["aa"] == 0
    assert not javascript(host._page, "window.amaneScene.presentSpeech({session:7,frame:600,opening:1})")
    assert not javascript(host._page, "window.amaneScene.presentSpeech({session:8,frame:0,opening:2})")
    manager.hide_companion()
    assert not javascript(host._page, "window.amaneScene.presentSpeech({session:8,frame:200,opening:1})")
    manager.show_companion()
    assert javascript(host._page, "window.amaneScene.presentSpeech({session:8,frame:400,opening:0.5})")
    manager.set_reduced_motion(True)
    assert not javascript(host._page, "window.amaneScene.presentSpeech({session:8,frame:0,opening:1})")
    assert sample(host)["animation"]["mouthWeights"]["aa"] == 0
