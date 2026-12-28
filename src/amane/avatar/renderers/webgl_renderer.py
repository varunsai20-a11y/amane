"""Experimental local Three.js renderer for the desktop companion."""

from enum import Enum
import json
import logging
import os
from pathlib import Path
import re
import sys
from uuid import uuid4

from PySide6.QtCore import QBuffer, QCoreApplication, QIODevice, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QColor
from PySide6.QtWebEngineCore import (
    QWebEnginePage, QWebEngineProfile, QWebEngineSettings, QWebEngineUrlRequestInterceptor,
    QWebEngineUrlRequestJob, QWebEngineUrlScheme, QWebEngineUrlSchemeHandler,
)
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import QVBoxLayout

from amane.avatar.renderers.base import BaseCharacterRenderer, CharacterState

logger = logging.getLogger(__name__)
_SCHEME = b"amane-render"
_ORIGIN = b"amane-render://scene/"
_INDEX = _ORIGIN + b"index.html"
_SCENE = _ORIGIN + b"scene.js"
_ASSETS = Path(__file__).with_name("assets")
_MIME = {
    b"index.html": b"text/html",
    b"scene.css": b"text/css",
    b"scene.js": b"text/javascript",
    b"vrm_scene.js": b"text/javascript",
    b"character_animation.js": b"text/javascript",
    b"vendor/GLTFLoader.js": b"text/javascript",
    b"vendor/BufferGeometryUtils.js": b"text/javascript",
    b"vendor/three-vrm.module.min.js": b"text/javascript",
    b"vendor/three.module.min.js": b"text/javascript",
    b"vendor/three.core.min.js": b"text/javascript",
}
_TRANSITIONS = {
    "AMANE_SCENE_INIT_FAILED": "WebGL2 or scene initialisation failed.",
    "AMANE_SCENE_CONTEXT_LOST": "The WebGL context was lost.",
}


# Conservative startup reserve; this is not a limit on GPU memory or peak RSS.
LINUX_RENDERER_MIN_AVAILABLE_BYTES = 1024 ** 3


def _linux_renderer_headroom_issue() -> str | None:
    if sys.platform != "linux":
        return None
    try:
        import psutil
        available = psutil.virtual_memory().available
    except (ImportError, OSError, AttributeError) as exc:
        return f"Cannot check available system memory before starting 3D: {exc}"
    if available < LINUX_RENDERER_MIN_AVAILABLE_BYTES:
        return "At least 1 GiB of available system memory is required to start 3D."
    return None


def _unsafe_webengine_configuration() -> bool:
    inherited = " ".join([
        os.environ.get("QTWEBENGINE_CHROMIUM_FLAGS", ""),
        *QCoreApplication.arguments(),
    ]).lower()
    return (
        bool(os.environ.get("QTWEBENGINE_DISABLE_SANDBOX") or os.environ.get("QTWEBENGINE_REMOTE_DEBUGGING"))
        or any(flag in inherited for flag in (
            "--no-sandbox", "--disable-gpu-sandbox", "--disable-web-security",
            "--single-process", "--in-process-gpu", "--remote-debugging",
        ))
    )


def register_renderer_scheme() -> None:
    """Register the isolated origin before constructing QApplication."""
    if bytes(QWebEngineUrlScheme.schemeByName(_SCHEME).name()) == _SCHEME:
        return
    scheme = QWebEngineUrlScheme(_SCHEME)
    scheme.setSyntax(QWebEngineUrlScheme.Syntax.Host)
    scheme.setFlags(QWebEngineUrlScheme.Flag.SecureScheme | QWebEngineUrlScheme.Flag.CorsEnabled
                    | QWebEngineUrlScheme.Flag.FetchApiAllowed)
    QWebEngineUrlScheme.registerScheme(scheme)


def _asset_key(url: QUrl) -> bytes | None:
    encoded = bytes(url.toEncoded())
    if encoded.startswith(_ORIGIN):
        key = encoded[len(_ORIGIN):]
        if key in _MIME:
            return key
    return None


class _LocalRequests(QWebEngineUrlRequestInterceptor):
    model_url = b""

    def interceptRequest(self, info) -> None:
        url = info.requestUrl()
        encoded = bytes(url.toEncoded())
        local_blob = encoded.startswith(b"blob:" + _ORIGIN) and bool(
            re.fullmatch(rb"[0-9a-f-]{36}", encoded[len(b"blob:" + _ORIGIN):])
        )
        if bytes(info.requestMethod()) != b"GET" or (
            _asset_key(url) is None and encoded != self.model_url and not local_blob
        ):
            info.block(True)


class _LocalAssets(QWebEngineUrlSchemeHandler):
    def __init__(self, parent) -> None:
        super().__init__(parent)
        root = _ASSETS.resolve(strict=True)
        self.assets = {}
        self.model = None
        for key in _MIME:
            asset = (root / key.decode("ascii")).resolve(strict=True)
            if not asset.is_relative_to(root) or not asset.is_file():
                raise OSError(f"Invalid bundled asset: {key.decode('ascii')}")
            self.assets[key] = asset.read_bytes()

    def requestStarted(self, job) -> None:
        key = _asset_key(job.requestUrl())
        model = self.model
        if bytes(job.requestMethod()) != b"GET":
            job.fail(QWebEngineUrlRequestJob.Error.RequestDenied)
            return
        if key is not None:
            data, mime = self.assets[key], _MIME[key]
        elif model is not None and bytes(job.requestUrl().toEncoded()) == model[0]:
            data, mime = model[1], b"model/gltf-binary"
        else:
            job.fail(QWebEngineUrlRequestJob.Error.RequestDenied)
            return
        buffer = QBuffer(job)
        buffer.setData(data)
        buffer.open(QIODevice.OpenModeFlag.ReadOnly)
        job.reply(mime, buffer)


class _ScenePage(QWebEnginePage):
    scene_status = Signal(str)

    def acceptNavigationRequest(self, url, navigation_type, is_main_frame):
        return is_main_frame and bytes(url.toEncoded()) == _INDEX

    def createWindow(self, window_type):
        return None

    def chooseFiles(self, mode, old_files, accepted_mime_types):
        return []

    def javaScriptConsoleMessage(self, level, message, line_number, source_id):
        if source_id == _SCENE.decode("ascii") and (
            message == "AMANE_SCENE_READY" or message in _TRANSITIONS
            or re.fullmatch(r"AMANE_MODEL_(?:READY|FAILED):[0-9a-f]{32}", message)
        ):
            self.scene_status.emit(message)
        elif level == QWebEnginePage.JavaScriptConsoleMessageLevel.ErrorMessageLevel:
            logger.debug("3D scene JavaScript reported an error at line %s", line_number)


class RendererPhase(str, Enum):
    UNINITIALISED = "uninitialised"
    LOADING = "loading"
    READY = "ready"
    VISIBLE = "visible"
    HIDDEN = "hidden"
    FAILED = "failed"
    DISPOSED = "disposed"


class WebGLTestRenderer(BaseCharacterRenderer):
    ready = Signal()
    failed = Signal(str)
    model_ready = Signal()
    replacement_failed = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.phase = RendererPhase.UNINITIALISED
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._timeout = QTimer(self)
        self._timeout.setSingleShot(True)
        self._timeout.timeout.connect(self._on_timeout)
        self._profile = None
        self._page = None
        self._animation_options = None
        self._speech_pending = False
        self._view = None
        self._model_token = None
        self._model_ready = False
        self._replacing_model = False
        self._model_timeout = QTimer(self)
        self._model_timeout.setSingleShot(True)
        self._model_timeout.timeout.connect(self._on_model_timeout)

    @property
    def has_model(self) -> bool:
        return self._model_ready

    def load_model(self, model, *, preserve=False) -> None:
        if not self.can_reuse:
            raise RuntimeError("The rendering host is unavailable.")
        self._replacing_model = bool(preserve and self.has_model)
        if not self._replacing_model:
            self.clear_model()
        token = self._model_token = uuid4().hex
        url = _ORIGIN + b"model/" + token.encode("ascii") + b".vrm"
        self._assets_handler.model = (url, model.data)
        self._request_guard.model_url = url
        self._model_timeout.start(12000)
        self._page.runJavaScript(
            f"window.amaneScene.loadModel({json.dumps(token)}, {json.dumps(self._replacing_model)})"
        )

    def _revoke_model_url(self) -> None:
        if self._page is not None:
            self._request_guard.model_url = b""
            self._assets_handler.model = None

    def clear_model(self) -> None:
        if self._model_token is None and not self._model_ready:
            return
        self._model_timeout.stop()
        self._model_token = None
        self._model_ready = False
        self._replacing_model = False
        self._revoke_model_url()
        if self.can_reuse:
            self._page.runJavaScript("window.amaneScene.clearModel()")

    def _on_model_timeout(self) -> None:
        if self._replacing_model:
            self._replacement_failure("Timed out loading the local VRM character.")
        elif self._model_token and not self._model_ready:
            self._fail("Timed out loading the local VRM character.")

    def cancel_replacement(self) -> None:
        if not self._replacing_model:
            return
        self._replacing_model = False
        self._model_token = None
        self._model_timeout.stop()
        self._revoke_model_url()
        self._page.runJavaScript("window.amaneScene.cancelLoad()")

    def _replacement_failure(self, reason: str) -> None:
        self.cancel_replacement()
        self.replacement_failed.emit(reason)

    def set_character_view(self, angle: float, zoom: float, *, face: bool = False) -> None:
        if self.can_reuse and self.has_model:
            payload = json.dumps([angle, zoom, face], allow_nan=False)
            self._page.runJavaScript(f"window.amaneScene.setView(...{payload})")

    def set_animation_options(self, options: dict) -> None:
        self._animation_options = json.dumps(options, allow_nan=False)
        if self.can_reuse:
            self._page.runJavaScript(f"window.amaneScene.configureAnimation({self._animation_options})")

    def preview_animation(self, kind: str, name: str, callback) -> None:
        if not self.can_reuse or not self.has_model or not self.isVisible():
            callback(False)
            return
        if name not in {
            "expression": ("neutral", "happy", "sad", "angry", "relaxed", "surprised"),
            "gesture": ("wave", "nod", "tilt", "acknowledge"),
        }.get(kind, ()):
            callback(False)
            return
        args = json.dumps([kind, name])
        self._page.runJavaScript(f"window.amaneScene.previewAnimation(...{args})", callback)

    def animation_capabilities(self, callback) -> None:
        if not self.can_reuse or not self.has_model:
            callback(None)
            return
        self._page.runJavaScript("JSON.stringify(window.amaneScene.inspect().animation)", callback)

    def present_speech(self, position, intensity=1.0, *, retire=None) -> bool:
        if not self.can_reuse or not self.has_model:
            return False
        if position is None:
            payload = json.dumps({"end": retire} if retire is not None else None)
            self._page.runJavaScript(f"window.amaneScene.presentSpeech({payload})")
            return True
        if self._speech_pending or not self.isVisible() or self._reduced_motion:
            return False
        payload = json.dumps(dict(session=position.identity, frame=position.frames,
                                  opening=position.opening * intensity), allow_nan=False)
        self._speech_pending = True

        def acknowledged(_):
            self._speech_pending = False

        self._page.runJavaScript(f"window.amaneScene.presentSpeech({payload})", acknowledged)
        return True

    def select_model_scene(self, enabled: bool) -> None:
        if self.can_reuse:
            command = "true" if enabled and self.has_model else "false"
            self._page.runJavaScript(f"window.amaneScene.showCharacter({command})")

    @property
    def is_placeholder(self) -> bool:
        return False

    @property
    def can_reuse(self) -> bool:
        return self.phase in (RendererPhase.READY, RendererPhase.VISIBLE, RendererPhase.HIDDEN)

    def reset_pose(self) -> None:
        self._require_gui_thread()
        if self.can_reuse:
            self._page.runJavaScript("window.amaneScene?.resetPose()")

    def _require_gui_thread(self) -> None:
        if QThread.currentThread() != self.thread():
            raise RuntimeError("The 3D renderer must be managed on the Qt GUI thread.")

    def start(self) -> None:
        self._require_gui_thread()
        if self.phase != RendererPhase.UNINITIALISED:
            return
        self.phase = RendererPhase.LOADING
        headroom_issue = _linux_renderer_headroom_issue()
        if headroom_issue:
            self._fail(headroom_issue)
            return
        if _unsafe_webengine_configuration():
            self._fail("Remove WebEngine sandbox, security, or remote-debugging overrides and restart Amane.")
            return
        if bytes(QWebEngineUrlScheme.schemeByName(_SCHEME).name()) != _SCHEME:
            self._fail("The local renderer URL scheme was not registered before Qt startup.")
            return
        profile = self._profile = QWebEngineProfile(self)
        try:
            assets = _LocalAssets(profile)
        except OSError as exc:
            self._fail(f"Bundled renderer assets could not be opened: {exc.filename or exc}")
            return
        guard = _LocalRequests(profile)
        self._assets_handler, self._request_guard = assets, guard
        profile.setUrlRequestInterceptor(guard)
        profile.installUrlSchemeHandler(_SCHEME, assets)
        profile.setHttpCacheType(QWebEngineProfile.HttpCacheType.NoCache)
        profile.downloadRequested.connect(self._reject_download)

        view = self._view = QWebEngineView(self)
        view.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        view.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        view.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
        page = self._page = _ScenePage(profile, view)
        page.setBackgroundColor(QColor(Qt.GlobalColor.transparent))
        page.permissionRequested.connect(self._deny_permission)
        page.renderProcessTerminated.connect(self._on_process_terminated)
        page.scene_status.connect(self._on_scene_status)
        page.loadFinished.connect(self._on_load_finished)
        settings = page.settings()
        attributes = QWebEngineSettings.WebAttribute
        for attribute in (
            attributes.LocalContentCanAccessRemoteUrls, attributes.LocalContentCanAccessFileUrls,
            attributes.JavascriptCanOpenWindows, attributes.JavascriptCanAccessClipboard,
            attributes.JavascriptCanPaste, attributes.LocalStorageEnabled,
            attributes.PluginsEnabled, attributes.DnsPrefetchEnabled, attributes.HyperlinkAuditingEnabled,
            attributes.AllowRunningInsecureContent, attributes.ScreenCaptureEnabled,
        ):
            settings.setAttribute(attribute, False)
        view.setPage(page)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(view)
        self._timeout.start(12000)
        page.load(QUrl.fromEncoded(_INDEX))

    def _reject_download(self, download) -> None:
        download.cancel()

    def _deny_permission(self, permission) -> None:
        permission.deny()

    def _on_timeout(self) -> None:
        if self.phase == RendererPhase.LOADING:
            self._fail("Timed out waiting for the local 3D scene.")

    def _on_load_finished(self, ok: bool) -> None:
        if self.phase == RendererPhase.LOADING and not ok:
            self._fail("The local 3D page did not load.")

    def _on_process_terminated(self, status, exit_code: int) -> None:
        self._fail(f"WebEngine renderer terminated ({status.name}, exit {exit_code}).")

    def _on_scene_status(self, message: str) -> None:
        if message in _TRANSITIONS:
            self._fail(_TRANSITIONS[message])
        elif message == "AMANE_SCENE_READY" and self.phase == RendererPhase.LOADING:
            self._timeout.stop()
            self.phase = RendererPhase.READY
            if self._animation_options is not None:
                self._page.runJavaScript(f"window.amaneScene.configureAnimation({self._animation_options})")
            self._present()
            self.ready.emit()
        elif self.can_reuse and self._model_token:
            if message == f"AMANE_MODEL_READY:{self._model_token}":
                token, self._model_token = self._model_token, None
                self._model_timeout.stop()
                self._replacing_model = False
                self._revoke_model_url()
                self._model_ready = True
                self._page.runJavaScript(f"window.amaneScene.commitModel({json.dumps(token)})")
                self.model_ready.emit()
            elif message == f"AMANE_MODEL_FAILED:{self._model_token}":
                if self._replacing_model:
                    self._replacement_failure("The new VRM could not be loaded. The previous character is still active.")
                else:
                    self._fail("The local VRM character could not be loaded.")

    def _fail(self, reason: str) -> None:
        if self.phase in (RendererPhase.FAILED, RendererPhase.DISPOSED):
            return
        self._timeout.stop()
        self._model_timeout.stop()
        self._revoke_model_url()
        self._model_ready = False
        self.phase = RendererPhase.FAILED
        logger.warning("Experimental 3D renderer: %s", reason)
        self.failed.emit(reason)

    def _present(self) -> None:
        if not self.can_reuse:
            return
        color = QColor(self._palette.accent_primary)
        if not color.isValid():
            color = QColor("#48cae4")
        payload = json.dumps({
            "state": self.current_state.value,
            "accent": color.name(),
            "reduceMotion": self._reduced_motion,
            "visible": self.isVisible(),
            "limitFrameRate": os.environ.get("AMANE_VRM_FPS_LIMIT") == "30",
        })
        self._page.runJavaScript(f"window.amaneScene?.update({payload})")

    def set_state(self, state: CharacterState) -> None:
        if not isinstance(state, CharacterState) or self.phase in (RendererPhase.FAILED, RendererPhase.DISPOSED):
            return
        super().set_state(state)
        self._present()

    def set_theme(self, palette) -> None:
        super().set_theme(palette)
        self._present()

    def set_reduced_motion(self, reduced: bool) -> None:
        if isinstance(reduced, bool):
            super().set_reduced_motion(reduced)
            self._present()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self.phase in (RendererPhase.READY, RendererPhase.HIDDEN):
            self.phase = RendererPhase.VISIBLE
            self._present()

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        if self.phase == RendererPhase.VISIBLE:
            self.phase = RendererPhase.HIDDEN
            self._present()

    def dispose(self) -> None:
        self._require_gui_thread()
        if self.phase == RendererPhase.DISPOSED:
            return
        self.phase = RendererPhase.DISPOSED
        self._timeout.stop()
        self._model_timeout.stop()
        self._revoke_model_url()
        self._model_token = None
        self._model_ready = False
        page, view, profile = self._page, self._view, self._profile
        self._page = self._view = self._profile = None
        if page is not None:
            page.scene_status.disconnect(self._on_scene_status)
            page.loadFinished.disconnect(self._on_load_finished)
            page.renderProcessTerminated.disconnect(self._on_process_terminated)
            # The page may be gone after a crash. Qt ownership remains the terminal cleanup.
            page.runJavaScript("window.amaneScene?.dispose()")
            page.triggerAction(QWebEnginePage.WebAction.Stop)
        if view is not None:
            view.hide()
            view.deleteLater()
        if profile is not None:
            # The view owns the page. Its deferred deletion must precede the profile.
            profile.deleteLater()
