"""One explicitly selected Wayland frame through the desktop portal and PipeWire."""

from contextlib import suppress
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from amane.integrations.local_documents import DocumentExtractionError, _sandboxed_extract

BUS = "org.freedesktop.portal.Desktop"
ROOT = "/org/freedesktop/portal/desktop"
CAST = "org.freedesktop.portal.ScreenCast"
REQUEST = "org.freedesktop.portal.Request"
SESSION = "org.freedesktop.portal.Session"
WIDTH, HEIGHT = 1280, 720
FRAME_BYTES = WIDTH * HEIGHT * 3


class ScreenCaptureError(RuntimeError):
    pass


def _call(connection, destination, path, interface, method, signature=None, body=(), *, timeout=3):
    from jeepney import DBusAddress, new_method_call
    from jeepney.wrappers import unwrap_msg

    message = new_method_call(DBusAddress(path, bus_name=destination, interface=interface),
                              method, signature, body)
    return unwrap_msg(connection.send_and_get_reply(message, timeout=timeout))


class _Portal:
    def __init__(self, connection):
        self.connection = connection
        (self.owner,) = _call(connection, "org.freedesktop.DBus", "/org/freedesktop/DBus",
                              "org.freedesktop.DBus", "GetNameOwner", "s", (BUS,))
        self.sender_path = connection.unique_name[1:].replace(".", "_")

    def close(self, path, interface):
        with suppress(Exception):
            _call(self.connection, self.owner, path, interface, "Close", timeout=1)

    def request(self, method, prefix=(), options=None, *, timeout=5):
        from jeepney import MatchRule
        from jeepney.bus_messages import message_bus
        from jeepney.wrappers import unwrap_msg

        token = "amane_" + secrets.token_hex(16)
        request_path = f"/org/freedesktop/portal/desktop/request/{self.sender_path}/{token}"
        match = MatchRule(type="signal", sender=self.owner, path=request_path,
                          interface=REQUEST, member="Response")
        connection = self.connection
        unwrap_msg(connection.send_and_get_reply(message_bus.AddMatch(match), timeout=3))
        try:
            with connection.filter(match) as responses:
                signature = {"CreateSession": "", "SelectSources": "o", "Start": "os"}[method]
                values = {**(options or {}), "handle_token": ("s", token)}
                (handle,) = _call(connection, self.owner, ROOT, CAST, method,
                                  signature + "a{sv}", (*prefix, values))
                if handle != request_path:
                    raise ScreenCaptureError("The desktop portal returned an unexpected request handle.")
                code, results = connection.recv_until_filtered(responses, timeout=timeout).body
                if code:
                    raise ScreenCaptureError("The desktop portal declined or canceled the screen request.")
                return results
        except BaseException:
            self.close(request_path, REQUEST)
            raise
        finally:
            with suppress(Exception):
                unwrap_msg(connection.send_and_get_reply(message_bus.RemoveMatch(match), timeout=1))


def _read_frame(source: list[str], *, pass_fds=()) -> bytes:
    """Receive exactly one fixed-size RGB frame into an anonymous memory file."""
    command = [
        "/usr/bin/prlimit", f"--fsize={FRAME_BYTES}", "--as=1073741824", "--cpu=6", "--",
        "/usr/bin/gst-launch-1.0", "-q", *source, "!", "videoconvert", "!",
        "videoscale", "add-borders=true", "!",
        f"video/x-raw,format=RGB,width={WIDTH},height={HEIGHT},pixel-aspect-ratio=1/1",
        "!", "fdsink", "fd=1", "sync=false",
    ]
    try:
        fd = os.open("/dev/shm", os.O_TMPFILE | os.O_RDWR | os.O_CLOEXEC, 0o600)
    except (AttributeError, OSError) as error:
        raise ScreenCaptureError("Anonymous in-memory capture storage is unavailable.") from error
    with os.fdopen(fd, "w+b") as output, TemporaryDirectory(prefix="amane-screen-worker-") as cache:
        env = {"PATH": "/usr/bin", "HOME": cache, "XDG_CACHE_HOME": cache, "XDG_CONFIG_HOME": cache}
        try:
            worker = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output,
                                      stderr=subprocess.DEVNULL, pass_fds=pass_fds, env=env)
        except OSError as error:
            raise ScreenCaptureError("The PipeWire frame worker could not start.") from error
        deadline = time.monotonic() + 9
        try:
            while os.fstat(output.fileno()).st_size < FRAME_BYTES and worker.poll() is None:
                if time.monotonic() >= deadline:
                    size = os.fstat(output.fileno()).st_size
                    if size != FRAME_BYTES:
                        raise ScreenCaptureError(f"PipeWire timed out after delivering {size} of {FRAME_BYTES} frame bytes.")
                    break
                time.sleep(.01)
        finally:
            # A static window may never emit a second buffer to drive EOS.
            # Stop the owned worker as soon as the one complete frame arrives.
            if worker.poll() is None:
                worker.terminate()
                try:
                    worker.wait(timeout=.25)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait(timeout=1)
        output.seek(0)
        data = output.read(FRAME_BYTES + 1)
    if len(data) != FRAME_BYTES:
        raise ScreenCaptureError("PipeWire returned an unexpected frame size.")
    return f"P6\n{WIDTH} {HEIGHT}\n255\n".encode("ascii") + data


def capture_selected_frame(source: str = "window") -> bytes:
    """The compositor must grant a single-source ScreenCast session for every invocation."""
    if source not in {"window", "monitor"}:
        raise ScreenCaptureError("Select window or monitor.")
    if (sys.platform != "linux" or not os.environ.get("WAYLAND_DISPLAY")
            or not all(Path(path).is_file() for path in ("/usr/bin/gst-launch-1.0", "/usr/bin/prlimit"))):
        raise ScreenCaptureError("Wayland portal capture or its installed video tools are unavailable.")
    try:
        from jeepney.io.blocking import open_dbus_connection
        from jeepney.wrappers import DBusErrorResponse
    except ImportError as error:
        raise ScreenCaptureError("The optional Wayland D-Bus adapter is unavailable.") from error

    try:
        with open_dbus_connection(enable_fds=True) as connection:
            # Wake the portal using the standard properties interface before resolving its owner.
            _call(connection, BUS, ROOT, "org.freedesktop.DBus.Properties", "Get", "ss",
                  (CAST, "AvailableSourceTypes"))
            portal = _Portal(connection)
            token = "amane_" + secrets.token_hex(16)
            created = portal.request("CreateSession", options={"session_handle_token": ("s", token)})
            kind, session = created.get("session_handle", ("", ""))
            expected = f"/org/freedesktop/portal/desktop/session/{portal.sender_path}/{token}"
            if kind not in {"s", "o"} or session != expected:
                raise ScreenCaptureError("The desktop portal returned an unexpected session handle.")
            try:
                portal.request("SelectSources", (session,),
                               {"types": ("u", 2 if source == "window" else 1), "multiple": ("b", False)})
                started = portal.request("Start", (session, ""), timeout=60)
                flags, streams = started.get("streams", ("", []))
                if flags != "a(ua{sv})" or len(streams) != 1:
                    raise ScreenCaptureError("Select exactly one screen source in the desktop portal.")
                node, _properties = streams[0]
                if type(node) is not int or not 0 < node < 2**32 - 1:
                    raise ScreenCaptureError("The portal did not grant a valid PipeWire node.")
                (remote_fd,) = _call(connection, portal.owner, ROOT, CAST, "OpenPipeWireRemote",
                                     "oa{sv}", (session, {}))
                with remote_fd:
                    fd = remote_fd.fileno()
                    with socket.socket(fileno=os.dup(fd)) as probe:
                        if probe.family != socket.AF_UNIX or probe.type != socket.SOCK_STREAM:
                            raise ScreenCaptureError("The portal did not return a PipeWire stream socket.")
                        probe.getpeername()
                    # This GStreamer backend can stall if both selectors are set
                    # on a handed-off remote. The portal grants the exact node ID.
                    return _read_frame(["pipewiresrc", f"fd={fd}", f"path={node}",
                                        "num-buffers=1", "keepalive-time=100"], pass_fds=(fd,))
            finally:
                portal.close(session, SESSION)
    except (OSError, DBusErrorResponse, TimeoutError) as error:
        raise ScreenCaptureError("The Wayland portal is unavailable or timed out.") from error


def read_selected_screen(source: str = "window") -> str:
    """Capture one frame, close the portal session, then OCR offline."""
    frame = capture_selected_frame(source)
    try:
        return _sandboxed_extract(["/usr/bin/tesseract", "stdin", "stdout", "-l", "eng"], frame)
    except DocumentExtractionError as error:
        raise ScreenCaptureError("Local English OCR could not read the selected frame.") from error
