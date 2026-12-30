"""Session-only placement for Amane's own KDE Wayland windows."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from PySide6.QtDBus import QDBusConnection, QDBusMessage

logger = logging.getLogger(__name__)
_SERVICE = "org.kde.KWin"
_SCRIPTING = "org.kde.kwin.Scripting"


class KWinLayout:
    """Keep the compositor script scoped to this companion's three surfaces."""

    def __init__(self, companion, overlay):
        self._tag = f"amane-layout-{uuid4().hex}"
        self._companion = companion
        self._overlay = overlay
        self._dir = None
        self._loaded = False

    @property
    def avatar_title(self) -> str:
        return f"Amane Avatar {self._tag}"

    def _call(self, path, interface, method, *args):
        request = QDBusMessage.createMethodCall(_SERVICE, path, interface, method)
        request.setArguments(list(args))
        return QDBusConnection.sessionBus().call(request, timeout=1200)

    def start(self) -> bool:
        self._dir = TemporaryDirectory(prefix="amane-kwin-layout-")
        source = Path(self._dir.name) / "layout.js"
        titles = {
            "avatar": self.avatar_title,
            "fallback": f"Amane Companion {self._tag}",
            "chat": f"Amane Assistant {self._tag}",
        }
        try:
            script = Path(__file__).with_name("kwin_layout.js").read_text(encoding="utf-8")
            source.write_text(
                f"const titles = {json.dumps(titles)};\n"
                f"const trace = {json.dumps(os.environ.get('AMANE_KWIN_LAYOUT_TRACE') == '1')};\n"
                + script,
                encoding="utf-8",
            )
            reply = self._call("/Scripting", _SCRIPTING, "loadScript", str(source), self._tag)
            args = reply.arguments()
            if reply.type() == QDBusMessage.MessageType.ErrorMessage or not args or args[0] < 0:
                self.close()
                return False
            self._loaded = True
            reply = self._call(f"/Scripting/Script{args[0]}", "org.kde.kwin.Script", "run")
            if reply.type() == QDBusMessage.MessageType.ErrorMessage:
                self.close()
                return False
        except (OSError, TypeError, RuntimeError) as exc:
            logger.warning("Could not initialize KDE window placement: %s", exc)
            self.close()
            return False

        self._companion.setWindowTitle(titles["fallback"])
        self._overlay.setWindowTitle(titles["chat"])
        return True

    def close(self):
        if self._loaded:
            self._loaded = False
            self._call("/Scripting", _SCRIPTING, "unloadScript", self._tag)
        if self._dir is not None:
            self._dir.cleanup()
            self._dir = None
