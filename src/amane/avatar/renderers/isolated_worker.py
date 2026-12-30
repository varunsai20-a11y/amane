"""Supervised Wayland VRM worker with its own WebEngine event loop."""
from __future__ import annotations

import array
import fcntl
import math
import os
import re
import socket
import sys

from PySide6.QtCore import QSocketNotifier, QTimer, Qt, Signal
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

from amane.avatar.renderers.isolated_supervisor import MAX_MESSAGE, ProtocolError, decode_message, encode_message
from amane.avatar.renderers.linux_memfd import F_GET_SEALS, REQUIRED_SEALS
from amane.avatar.renderers.webgl_renderer import WebGLTestRenderer, register_renderer_scheme
from amane.avatar.renderers.base import CharacterState
from amane.avatar.character_store import CharacterStore
from amane.avatar.vrm_model import MAX_FILE, validate_model


def main():
    fd = int(os.environ.pop('AMANE_RENDERER_FD'))
    session = os.environ.pop('AMANE_RENDERER_SESSION')
    if len(session) != 64:
        raise ProtocolError('Invalid session')
    channel = socket.socket(fileno=fd)
    channel.setblocking(False)
    register_renderer_scheme()
    app = QApplication([])
    app.setQuitOnLastWindowClosed(False)
    class AvatarWindow(QWidget):
        activated = Signal()
        def __init__(self):
            super().__init__()
            self._press = None
            self._moving = False
        def mousePressEvent(self, event):
            if event.button() == Qt.MouseButton.LeftButton:
                self._press = event.globalPosition().toPoint()
                self._moving = False
                event.accept()
            else:
                super().mousePressEvent(event)
        def mouseMoveEvent(self, event):
            if self._press is not None and not self._moving:
                if (event.globalPosition().toPoint() - self._press).manhattanLength() > 5:
                    self._moving = True
                    handle = self.windowHandle()
                    if handle is not None:
                        handle.startSystemMove()
                event.accept()
            else:
                super().mouseMoveEvent(event)
        def mouseReleaseEvent(self, event):
            if event.button() == Qt.MouseButton.LeftButton and self._press is not None:
                if not self._moving:
                    self.activated.emit()
                self._press = None
                event.accept()
            else:
                super().mouseReleaseEvent(event)
    window = AvatarWindow()
    window.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.Tool | Qt.WindowType.WindowStaysOnTopHint)
    window.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
    window.setWindowTitle("Amane Renderer")
    display_title = "Amane Avatar"
    window.resize(300, 420)
    layout = QVBoxLayout(window)
    layout.setContentsMargins(0, 0, 0, 0)
    renderer = WebGLTestRenderer(window)
    layout.addWidget(renderer)
    ready = False

    def emit(kind, payload=None):
        try:
            channel.send(encode_message(session, kind, payload))
        except (OSError, ProtocolError):
            app.quit()

    def scene_ready():
        nonlocal ready
        ready = True
        emit('ready')

    window.activated.connect(lambda: emit('interaction', {'action': 'activate'}))
    renderer.ready.connect(scene_ready)
    renderer.failed.connect(lambda reason: (emit('error', {'reason': reason[:300]}), app.quit()))
    renderer.model_ready.connect(lambda: (renderer.select_model_scene(True), emit('model_ready')))
    renderer.replacement_failed.connect(lambda reason: emit('model_failed', {'reason': reason[:300]}))
    timer = QTimer()
    timer.setInterval(1000)
    # A Qt-only heartbeat would remain healthy if Chromium's render process
    # were wedged. Require a JavaScript round-trip for each heartbeat.
    heartbeat = {'pending': False}
    def heartbeat_tick():
        if not ready or heartbeat['pending'] or renderer._page is None:
            return
        heartbeat['pending'] = True
        def acknowledge(value):
            heartbeat['pending'] = False
            if value == 1:
                emit('heartbeat')
        renderer._page.runJavaScript('1', acknowledge)
    timer.timeout.connect(heartbeat_tick)
    timer.start()
    notifier = QSocketNotifier(channel.fileno(), QSocketNotifier.Type.Read)

    def read_command(*_):
        nonlocal display_title
        received = []
        try:
            data, ancillary, flags, _ = channel.recvmsg(MAX_MESSAGE + 1, socket.CMSG_SPACE(4 * 4))
            for level, kind, value in ancillary:
                if (level, kind) != (socket.SOL_SOCKET, socket.SCM_RIGHTS):
                    raise ProtocolError('Unsupported ancillary data')
                rights = array.array('i')
                rights.frombytes(value[:len(value) - len(value) % rights.itemsize])
                received.extend(rights.tolist())
            if not data or flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
                raise ProtocolError('Closed or truncated packet')
            message = decode_message(data, session)
            kind, payload = message['type'], message['payload']
            if kind != 'load' and received:
                raise ProtocolError('Unexpected model descriptor')
            if kind == 'load':
                if len(received) != 1 or set(payload) != {'sha256', 'size'}:
                    raise ProtocolError('Expected one bounded model descriptor')
                model_fd = received[0]
                info = os.fstat(model_fd)
                seals = fcntl.fcntl(model_fd, F_GET_SEALS)
                required = REQUIRED_SEALS
                if (type(payload['size']) is not int or not 0 < payload['size'] <= MAX_FILE
                        or info.st_size != payload['size'] or seals & required != required):
                    raise ProtocolError('Unsealed or oversized model')
                data = os.pread(model_fd, info.st_size + 1, 0)
                model = CharacterStore._licensed(validate_model(data))
                if model.sha256 != payload['sha256']:
                    raise ProtocolError('Model digest mismatch')
                renderer.load_model(model, preserve=renderer.has_model)
            elif kind == 'ping' and set(payload) == {'id'} and type(payload['id']) is int:
                emit('status', {'pong': payload['id']})
            elif kind == 'inspect' and not payload:
                def inspected(value):
                    import json
                    try:
                        scene = json.loads(value)
                        emit('status', {'drawn': scene['drawn'], 'animating': scene['animating'],
                                        'adapter': str(scene.get('adapter', ''))[:200],
                                        'textures': scene.get('textures', 0)})
                    except (TypeError, ValueError, KeyError):
                        emit('status', {'inspection_error': True})
                renderer._page.runJavaScript('JSON.stringify(window.amaneScene.inspect())', inspected)
            elif kind == 'scene' and set(payload) == {'enabled'} and type(payload['enabled']) is bool:
                renderer.select_model_scene(payload['enabled'])
            elif kind == 'clear' and not payload:
                renderer.clear_model()
            elif kind == 'reset' and not payload:
                renderer.reset_pose()
            elif kind == 'reduced' and set(payload) == {'enabled'} and type(payload['enabled']) is bool:
                renderer.set_reduced_motion(payload['enabled'])
            elif kind == 'resize' and set(payload) == {'width', 'height'}:
                width, height = payload['width'], payload['height']
                if type(width) is not int or type(height) is not int or not (64 <= width <= 1200 and 64 <= height <= 1200):
                    raise ProtocolError('Invalid window dimensions')
                window.resize(width, height)
            elif kind == 'theme' and set(payload) == {'accent'}:
                from amane.desktop.themes import DARK_PALETTE
                from dataclasses import replace
                from PySide6.QtGui import QColor
                accent = payload['accent']
                if not isinstance(accent, str) or len(accent) > 24 or not QColor(accent).isValid():
                    raise ProtocolError('Invalid theme accent')
                renderer.set_theme(replace(DARK_PALETTE, accent_primary=accent))
            elif kind == 'capabilities' and set(payload) == {'request_id'} and isinstance(payload['request_id'], str) and re.fullmatch(r'[0-9a-f]{32}', payload['request_id']):
                request_id = payload['request_id']
                renderer.animation_capabilities(lambda result: emit('status', {'request_id': request_id, 'capabilities': result}))
            elif kind == 'snapshot' and set(payload) == {'request_id'} and isinstance(payload['request_id'], str) and re.fullmatch(r'[0-9a-f]{32}', payload['request_id']):
                request_id = payload['request_id']
                import base64
                from PySide6.QtCore import QBuffer, QIODevice
                image = window.grab().scaled(200, 280, Qt.AspectRatioMode.KeepAspectRatio,
                                              Qt.TransformationMode.SmoothTransformation)
                buffer = QBuffer()
                buffer.open(QIODevice.OpenModeFlag.WriteOnly)
                image.save(buffer, 'PNG')
                encoded = base64.b64encode(bytes(buffer.data())).decode('ascii')
                emit('status', {'request_id': request_id, 'snapshot': encoded if len(encoded) < 60000 else ''})
            elif kind == 'window_title' and set(payload) == {'title'}:
                title = payload['title']
                if not isinstance(title, str) or not re.fullmatch(r'Amane Avatar amane-layout-[0-9a-f]{32}', title):
                    raise ProtocolError('Invalid compositor placement title')
                display_title = title
            elif kind == 'show' and not payload:
                window.setWindowTitle(display_title)
                window.show()
            elif kind == 'hide' and not payload:
                window.hide()
            elif kind == 'state' and set(payload) == {'state'}:
                renderer.set_state(CharacterState(payload['state']))
            elif kind == 'animation' and set(payload) == {'options'} and isinstance(payload['options'], dict):
                from amane.desktop.settings import animation_preferences
                renderer.set_animation_options(animation_preferences(payload['options']))
            elif kind == 'camera' and set(payload) == {'angle', 'zoom', 'face'}:
                angle, zoom, face = payload['angle'], payload['zoom'], payload['face']
                if (type(angle) not in (int, float) or type(zoom) not in (int, float)
                        or not math.isfinite(angle) or not math.isfinite(zoom)
                        or not -180 <= angle <= 180 or not 0.1 <= zoom <= 5 or type(face) is not bool):
                    raise ProtocolError('Invalid camera')
                renderer.set_character_view(angle, zoom, face=face)
            elif kind == 'gesture' and set(payload) == {'kind', 'name', 'request_id'} and isinstance(payload['request_id'], str) and re.fullmatch(r'[0-9a-f]{32}', payload['request_id']):
                request_id = payload['request_id']
                renderer.preview_animation(payload['kind'], payload['name'], lambda ok: emit('status', {'request_id': request_id, 'gesture': bool(ok)}))
            elif kind == 'speech_end' and set(payload) == {'retire'} and (payload['retire'] is None or type(payload['retire']) is int):
                renderer.present_speech(None, retire=payload['retire'])
            elif kind == 'speech' and set(payload) == {'identity', 'frames', 'rate', 'opening', 'clock', 'intensity'}:
                from amane.voice.speech_animation import SpeechPosition
                identity, frames, rate = payload['identity'], payload['frames'], payload['rate']
                opening, intensity, clock = payload['opening'], payload['intensity'], payload['clock']
                if (type(identity) is not int or identity < 0 or type(frames) is not int or frames < 0
                        or type(rate) is not int or not 1 <= rate <= 384000
                        or type(opening) not in (int, float) or not 0 <= opening <= 1
                        or type(intensity) not in (int, float) or not 0 <= intensity <= 1
                        or clock not in ('dac', 'latency')):
                    raise ProtocolError('Invalid speech data')
                renderer.present_speech(SpeechPosition(identity, frames, rate, opening, clock), intensity)
            elif kind == 'shutdown' and not payload:
                app.quit()
            else:
                raise ProtocolError('Unknown command or payload')
        except (OSError, ValueError, TypeError, KeyError, ProtocolError) as exc:
            emit('error', {'reason': str(exc)[:300]})
            app.quit()
        finally:
            for received_fd in received:
                os.close(received_fd)

    notifier.activated.connect(read_command)
    # A mapped transparent surface is needed for WebEngine compositing on Wayland.
    window.show()
    renderer.start()
    try:
        return app.exec()
    finally:
        notifier.setEnabled(False)
        renderer.dispose()
        window.close()
        channel.close()


if __name__ == '__main__':
    sys.exit(main())
