"""Qt-side adapter for a supervised separate Linux renderer process."""
from __future__ import annotations

import base64
import json
import sys
from enum import Enum
from uuid import uuid4
from PySide6.QtCore import Signal, QTimer
from PySide6.QtGui import QPixmap
from amane.avatar.renderers.base import BaseCharacterRenderer, CharacterState
from amane.avatar.renderers.isolated_supervisor import RendererSupervisor


class RendererPhase(Enum):
    UNINITIALISED = 'uninitialised'
    LOADING = 'loading'
    READY = 'ready'
    VISIBLE = 'visible'
    HIDDEN = 'hidden'
    FAILED = 'failed'
    DISPOSED = 'disposed'


class IsolatedRendererProxy(BaseCharacterRenderer):
    """A lightweight main-process widget; no Qt WebEngine is imported here."""
    ready = Signal()
    failed = Signal(str)
    model_ready = Signal()
    replacement_failed = Signal(str)
    activated = Signal()
    _event = Signal(str, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.phase = RendererPhase.UNINITIALISED
        self._model_ready = False
        self._replacing = False
        self._animation = None
        self._window_title = None
        self._gesture_callback = None
        self._capability_callback = None
        self._snapshot_callback = None
        self._event.connect(self._on_event)
        self._supervisor = RendererSupervisor(self._post_event)

    def _post_event(self, kind, payload):
        try:
            self._event.emit(kind, payload)
        except RuntimeError:
            pass  # Qt object was disposed during shutdown.

    @property
    def has_model(self):
        return self._model_ready

    @property
    def can_reuse(self):
        return self.phase in (RendererPhase.READY, RendererPhase.VISIBLE, RendererPhase.HIDDEN)

    @property
    def is_placeholder(self):
        return False

    def start(self):
        if self.phase != RendererPhase.UNINITIALISED:
            return
        self.phase = RendererPhase.LOADING
        try:
            self._supervisor.start()
        except (OSError, RuntimeError) as exc:
            self._fail(f'Could not start isolated renderer: {exc}')

    def _send(self, kind, payload=None):
        if not self.can_reuse:
            return False
        try:
            self._supervisor.send(kind, payload)
            return True
        except (RuntimeError, OSError, ValueError) as exc:
            self._fail(f'Isolated renderer communication failed: {exc}')
            return False

    def _fail(self, reason):
        if self.phase in (RendererPhase.FAILED, RendererPhase.DISPOSED):
            return
        self.phase = RendererPhase.FAILED
        self._model_ready = False
        self.failed.emit(reason)

    def _on_event(self, kind, payload):
        if self.phase in (RendererPhase.FAILED, RendererPhase.DISPOSED):
            return
        if kind == 'ready' and self.phase == RendererPhase.LOADING:
            self.phase = RendererPhase.READY
            if self._animation is not None:
                self._send('animation', {'options': self._animation})
            self._send('reduced', {'enabled': self._reduced_motion})
            if self._window_title is not None:
                self._send('window_title', {'title': self._window_title})
            self.ready.emit()
        elif kind == 'model_ready' and self.can_reuse:
            self._model_ready = True
            self._replacing = False
            self.model_ready.emit()
        elif kind == 'model_failed':
            self._replacing = False
            self.replacement_failed.emit(str(payload.get('reason', 'Character load failed')))
        elif kind in ('error', 'failed'):
            self._fail(str(payload.get('reason', 'Renderer process failed')))
        elif kind == 'interaction' and payload.get('action') == 'activate':
            self.activated.emit()
        elif kind == 'status':
            request_id = payload.get('request_id')
            if 'gesture' in payload and self._gesture_callback and self._gesture_callback[0] == request_id:
                (_, callback), self._gesture_callback = self._gesture_callback, None
                callback(bool(payload['gesture']))
            if 'capabilities' in payload and self._capability_callback and self._capability_callback[0] == request_id:
                (_, callback), self._capability_callback = self._capability_callback, None
                callback(payload['capabilities'])
            if 'snapshot' in payload and self._snapshot_callback and self._snapshot_callback[0] == request_id:
                (_, callback), self._snapshot_callback = self._snapshot_callback, None
                image = QPixmap()
                try:
                    raw = base64.b64decode(payload['snapshot'], validate=True)
                    if len(raw) <= 45000:
                        image.loadFromData(raw, 'PNG')
                except (ValueError, TypeError):
                    pass
                callback(image)

    def load_model(self, model, *, preserve=False):
        if not self.can_reuse:
            raise RuntimeError('The isolated rendering host is unavailable.')
        self._replacing = bool(preserve and self._model_ready)
        if not self._replacing:
            self._model_ready = False
        try:
            self._supervisor.send_model(model)
        except (OSError, RuntimeError, ValueError) as exc:
            if self._replacing:
                self._replacing = False
                self.replacement_failed.emit(f'Could not transfer character: {exc}')
            else:
                self._fail(f'Could not transfer character: {exc}')

    def cancel_replacement(self):
        # The child may already be processing the descriptor. Discard the host
        # rather than allowing an obsolete replacement to activate silently.
        if self._replacing:
            self._fail('Character replacement was cancelled; the 2D character remains available.')

    def clear_model(self):
        self._model_ready = False
        self._send('clear')

    def select_model_scene(self, enabled):
        self._send('scene', {'enabled': bool(enabled)})

    def reset_pose(self):
        self._send('reset')

    def set_character_view(self, angle, zoom, *, face=False):
        self._send('camera', {'angle': angle, 'zoom': zoom, 'face': face})

    def set_window_title(self, title):
        self._window_title = title
        self._send('window_title', {'title': title})

    def set_animation_options(self, options):
        self._animation = dict(options)
        self._send('animation', {'options': self._animation})

    def _expire_callback(self, attribute, request_id, fallback):
        pending = getattr(self, attribute)
        if pending and pending[0] == request_id:
            setattr(self, attribute, None)
            pending[1](fallback)

    def preview_animation(self, kind, name, callback):
        if self._gesture_callback or not self.isVisible():
            callback(False)
            return
        request_id = uuid4().hex
        self._gesture_callback = (request_id, callback)
        QTimer.singleShot(2000, lambda: self._expire_callback('_gesture_callback', request_id, False))
        if not self._send('gesture', {'kind': kind, 'name': name, 'request_id': request_id}):
            self._gesture_callback = None
            callback(False)

    def animation_capabilities(self, callback):
        if self._capability_callback:
            callback(None)
            return
        request_id = uuid4().hex
        self._capability_callback = (request_id, callback)
        QTimer.singleShot(2000, lambda: self._expire_callback('_capability_callback', request_id, None))
        if not self._send('capabilities', {'request_id': request_id}):
            self._capability_callback = None
            callback(None)

    def request_snapshot(self, callback):
        if self._snapshot_callback:
            return
        request_id = uuid4().hex
        self._snapshot_callback = (request_id, callback)
        QTimer.singleShot(2000, lambda: self._expire_callback('_snapshot_callback', request_id, QPixmap()))
        if not self._send('snapshot', {'request_id': request_id}):
            self._snapshot_callback = None
            callback(QPixmap())

    def present_speech(self, position, intensity=1.0, *, retire=None):
        if position is None:
            return self._send('speech_end', {'retire': retire})
        return self._send('speech', dict(identity=position.identity, frames=position.frames,
                                         rate=position.rate, opening=position.opening,
                                         clock=position.clock, intensity=intensity))

    def set_state(self, state):
        if not isinstance(state, CharacterState) or self.phase in (RendererPhase.FAILED, RendererPhase.DISPOSED):
            return
        super().set_state(state)
        self._send('state', {'state': state.value})

    def set_reduced_motion(self, reduced):
        if not isinstance(reduced, bool):
            return
        super().set_reduced_motion(reduced)
        self._send('reduced', {'enabled': reduced})

    def set_theme(self, palette):
        super().set_theme(palette)
        self._send('theme', {'accent': palette.accent_primary})

    def resizeEvent(self, event):
        super().resizeEvent(event)
        width, height = self.width(), self.height()
        if 64 <= width <= 1200 and 64 <= height <= 1200:
            self._send('resize', {'width': width, 'height': height})

    def showEvent(self, event):
        super().showEvent(event)
        if self.can_reuse:
            self.phase = RendererPhase.VISIBLE
            self._send('show')

    def hideEvent(self, event):
        super().hideEvent(event)
        if self.can_reuse:
            self.phase = RendererPhase.HIDDEN
            self._send('hide')

    def dispose(self):
        if self.phase == RendererPhase.DISPOSED:
            return
        self.phase = RendererPhase.DISPOSED
        self._model_ready = False
        self._supervisor.close()
