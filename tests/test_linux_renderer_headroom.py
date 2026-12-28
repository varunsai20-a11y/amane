from types import SimpleNamespace
from unittest.mock import patch
from amane.avatar.renderers import webgl_renderer as renderer


def test_linux_guard_blocks_low_memory_and_allows_available_memory():
    with patch.object(renderer.sys, 'platform', 'linux'), patch('psutil.virtual_memory') as vm:
        vm.return_value = SimpleNamespace(available=renderer.LINUX_RENDERER_MIN_AVAILABLE_BYTES - 1)
        assert '1 GiB' in renderer._linux_renderer_headroom_issue()
        vm.return_value = SimpleNamespace(available=renderer.LINUX_RENDERER_MIN_AVAILABLE_BYTES)
        assert renderer._linux_renderer_headroom_issue() is None


def test_linux_guard_fails_closed_if_memory_unavailable():
    with patch.object(renderer.sys, 'platform', 'linux'), patch('psutil.virtual_memory', side_effect=OSError('unavailable')):
        assert 'Cannot check' in renderer._linux_renderer_headroom_issue()


def test_windows_does_not_apply_linux_guard():
    with patch.object(renderer.sys, 'platform', 'win32'):
        assert renderer._linux_renderer_headroom_issue() is None


def test_low_memory_falls_back_before_webengine_creation():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    host = renderer.WebGLTestRenderer()
    failures = []
    host.failed.connect(failures.append)
    with patch.object(renderer.sys, 'platform', 'linux'), patch('psutil.virtual_memory') as vm:
        vm.return_value = SimpleNamespace(available=128 * 1024 * 1024)
        host.start()
    assert host.phase == renderer.RendererPhase.FAILED
    assert host._profile is None and host._page is None
    assert failures and '1 GiB' in failures[0]
    host.deleteLater()
    app.processEvents()
