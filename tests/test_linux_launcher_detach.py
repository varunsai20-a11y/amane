import os
import sys
from unittest.mock import Mock
import pytest
from amane.desktop import launcher

pytestmark = pytest.mark.skipif(sys.platform != 'linux', reason='Linux launcher')

def test_linux_detached_launch_starts_new_session(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, 'is_companion_running', lambda: False)
    monkeypatch.setattr(launcher, 'get_log_dir', lambda: tmp_path)
    monkeypatch.setattr(launcher.time, 'sleep', lambda _: None)
    process = Mock(pid=123)
    process.poll.return_value = None
    spawn = Mock(return_value=process)
    monkeypatch.setattr(launcher.subprocess, 'Popen', spawn)
    assert launcher.launch_detached() == 0
    assert spawn.call_args.kwargs['start_new_session'] is True
    assert 'creationflags' not in spawn.call_args.kwargs
    assert os.pathsep in launcher.build_environment()['PATH']



def test_linux_activate_starts_closed_companion(monkeypatch):
    from unittest.mock import Mock
    from amane.desktop import launcher

    launch = Mock(return_value=0)
    monkeypatch.setattr(launcher, "activate_running_companion", lambda: False)
    monkeypatch.setattr(launcher, "launch_detached", launch)
    assert launcher.main(["--activate"]) == 0
    launch.assert_called_once_with(extra_args=["--open-overlay"])
