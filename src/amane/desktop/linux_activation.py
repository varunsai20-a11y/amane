"""Per-user Cinnamon activation endpoint, owned by the running Qt application."""

import os
from pathlib import Path

from PySide6.QtCore import QLockFile
from PySide6.QtNetwork import QLocalServer, QLocalSocket

from amane.paths import state_dir


def _endpoint() -> Path:
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR", ""))
    if runtime.is_absolute():
        return runtime / "amane-companion"
    return state_dir() / "companion.sock"


def contact_companion(*, activate: bool) -> bool:
    socket = QLocalSocket()
    socket.connectToServer(str(_endpoint()))
    if not socket.waitForConnected(500):
        return False
    if activate:
        socket.write(b"activate\n")
        socket.flush()
        if socket.bytesToWrite() and not socket.waitForBytesWritten(500):
            return False
    socket.disconnectFromServer()
    return True


class LinuxActivationServer:
    def __init__(self):
        self.path = _endpoint()
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.lock = QLockFile(str(self.path) + ".lock")
        self.server = QLocalServer()

    def start(self, activate) -> bool:
        if not self.lock.tryLock(0):
            contact_companion(activate=True)
            return False
        QLocalServer.removeServer(str(self.path))
        self.server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
        if not self.server.listen(str(self.path)):
            self.lock.unlock()
            raise OSError(self.server.errorString())

        def accept():
            while self.server.hasPendingConnections():
                socket = self.server.nextPendingConnection()
                socket.disconnected.connect(socket.deleteLater)

                def receive(peer=socket):
                    if peer.canReadLine() and bytes(peer.readLine()) == b"activate\n":
                        activate()

                socket.readyRead.connect(receive)
                if socket.bytesAvailable():
                    receive()

        self.server.newConnection.connect(accept)
        return True

    def close(self):
        self.server.close()
        self.lock.unlock()
