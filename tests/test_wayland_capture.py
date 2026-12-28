"""Test the consent boundary and frame limits without selecting a desktop source."""

from contextlib import nullcontext
import os

import pytest

from amane.integrations import wayland_capture


def test_declined_portal_session_never_opens_pipewire(monkeypatch):
    from jeepney.io import blocking

    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-test")
    monkeypatch.setattr(wayland_capture.Path, "is_file", lambda _path: True)
    monkeypatch.setattr(blocking, "open_dbus_connection", lambda **_kwargs: nullcontext(object()))
    calls = []

    class DeclinedPortal:
        sender_path = "test_sender"

        def __init__(self, _connection):
            pass

        def request(self, method, prefix=(), options=None, **kwargs):
            calls.append(method)
            if method == "CreateSession":
                return {"session_handle": ("o", "/org/freedesktop/portal/desktop/session/test_sender/"
                                          + options["session_handle_token"][1])}
            if method == "Start":
                raise wayland_capture.ScreenCaptureError("Consent declined.")

        def close(self, session, interface):
            calls.append(("close", interface))

    def call(_connection, _destination, _path, _interface, method, *_args, **_kwargs):
        assert method == "Get"

    monkeypatch.setattr(wayland_capture, "_call", call)
    monkeypatch.setattr(wayland_capture, "_Portal", DeclinedPortal)
    if wayland_capture.sys.platform != "linux":
        pytest.skip("Wayland only")
    with pytest.raises(wayland_capture.ScreenCaptureError, match="Consent declined"):
        wayland_capture.capture_selected_frame()
    assert calls == ["CreateSession", "SelectSources", "Start", ("close", wayland_capture.SESSION)]


def test_wrong_sized_frame_is_rejected(monkeypatch):
    import os

    if not hasattr(os, "O_TMPFILE"):
        pytest.skip("Linux anonymous frame storage")
    from types import SimpleNamespace

    def write_partial(_command, *, stdout, **_kwargs):
        os.write(stdout.fileno(), b"partial")
        return SimpleNamespace(poll=lambda: 0)

    monkeypatch.setattr(wayland_capture.subprocess, "Popen", write_partial)
    with pytest.raises(wayland_capture.ScreenCaptureError, match="frame size"):
        wayland_capture._read_frame(["videotestsrc", "num-buffers=1"])

@pytest.mark.skipif(os.environ.get("AMANE_WAYLAND_LIVE_CONSENT") != "1",
                    reason="Requires the operator to share the disposable KDE test window")
def test_live_ocr_of_consented_disposable_wayland_window(monkeypatch, tmp_path):
    import concurrent.futures
    import time

    from PySide6.QtCore import Qt
    import tempfile
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication, QLabel

    # Observe actual portal/GStreamer calls and check that the session and its
    # descriptor are gone before OCR. Only the synthetic marker is reported.
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    evidence = {}
    original_frame = wayland_capture._read_frame
    original_call = wayland_capture._call
    original_ocr = wayland_capture._sandboxed_extract

    def observe_frame(source, *, pass_fds=()):
        (evidence["descriptor"],) = pass_fds
        result = original_frame(source, pass_fds=pass_fds)
        evidence["frame_ready"] = time.monotonic()
        return result

    def observe_call(connection, destination, path, interface, method, *args, **kwargs):
        response = original_call(connection, destination, path, interface, method, *args, **kwargs)
        if interface == wayland_capture.SESSION and method == "Close":
            evidence["session_closed"] = time.monotonic()
        return response

    def check_before_ocr(command, frame):
        assert 0 <= evidence["session_closed"] - evidence["frame_ready"] < 1
        with pytest.raises(OSError):
            os.fstat(evidence["descriptor"])
        assert not list(scratch.iterdir())
        result = original_ocr(command, frame)
        assert not list(scratch.iterdir())
        return result

    monkeypatch.setattr(wayland_capture, "_read_frame", observe_frame)
    monkeypatch.setattr(wayland_capture, "_call", observe_call)
    monkeypatch.setattr(wayland_capture, "_sandboxed_extract", check_before_ocr)

    phrase = "AMANE SCREEN OCR TEST"
    app = QApplication.instance() or QApplication([])
    window = QLabel(phrase)
    window.setWindowTitle("Amane Screen OCR Test")
    window.setFont(QFont("DejaVu Sans", 34))
    window.setAlignment(Qt.AlignmentFlag.AlignCenter)
    window.setStyleSheet("background: white; color: black;")
    window.resize(860, 360)
    window.show()

    def wait_until(deadline, ready):
        while time.monotonic() < deadline:
            app.processEvents()
            if ready():
                return True
            time.sleep(.015)
        return False

    try:
        assert wait_until(time.monotonic() + 5, lambda: window.windowHandle().isExposed())
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            check = pool.submit(wayland_capture.read_selected_screen, "window")
            assert wait_until(time.monotonic() + 82, check.done), "Consent or capture did not complete."
            # A wrong selection must not leak real screen text in test output.
            recognized = phrase in " ".join(check.result().upper().split())
            assert recognized, "OCR did not recognize the disposable window marker."
            elapsed_ms = (evidence["session_closed"] - evidence["frame_ready"]) * 1000
            print(f"Synthetic marker recognized. Session closed {elapsed_ms:.1f} ms after receiving the frame.")
            print("PipeWire descriptor closed before OCR. No files retained in the capture scratch directory.")
    finally:
        window.close()
