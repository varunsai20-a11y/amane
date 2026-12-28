"""Opt-in real child-process termination for renderer fallback."""
import os
import signal
import psutil
import pytest
from test_webgl_renderer import app, manager, seed_character, start, wait_until

@pytest.mark.skipif(os.environ.get('AMANE_CRASH_TEST') != '1', reason='explicit process crash test only')
def test_owned_renderer_process_crash_restores_2d(seed_character):
    manager = seed_character
    host, old = start(manager)
    manager.tray.character_renderer_act.trigger()
    wait_until(lambda: manager.companion.renderer is host and host.has_model)
    children = psutil.Process().children(recursive=True)
    renderers = []
    for child in children:
        try:
            if '--type=renderer' in child.cmdline(): renderers.append(child)
        except (psutil.NoSuchProcess, psutil.AccessDenied): pass
    assert len(renderers) == 1, f'Expected one owned renderer, found {len(renderers)}'
    renderers[0].send_signal(signal.SIGKILL)
    wait_until(lambda: manager._test_renderer is None)
    assert manager.companion.renderer is old
    assert not manager.tray.character_renderer_act.isChecked()
