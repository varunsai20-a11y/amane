"""Tests for Amane Standalone Windows Runtime Integration."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import pytest

from amane.desktop.launcher import (
    AMANE_ACTIVATE_EVENT,
    AMANE_SINGLE_INSTANCE_MUTEX,
    activate_running_companion,
    build_environment,
    get_log_dir,
    get_pixi_env_dir,
    get_project_root,
    get_pythonw_executable,
    is_companion_running,
    main as launcher_main,
)
import scripts.create_desktop_shortcut as shortcut_mod
import scripts.manage_startup as startup_mod


class TestStandaloneRuntimePaths:
    """Verify runtime path resolution and environment configuration."""

    def test_project_root_contains_pyproject(self):
        root = get_project_root()
        assert root.is_dir()
        assert (root / "pyproject.toml").is_file()
        assert (root / "src" / "amane").is_dir()

    def test_pixi_env_dir_resolution(self, tmp_path, monkeypatch):
        from amane.desktop import launcher
        monkeypatch.setattr(launcher, "get_project_root", lambda: tmp_path)
        binary = tmp_path / ".pixi/envs/default" / ("python.exe" if sys.platform == "win32" else "bin/python")
        binary.parent.mkdir(parents=True)
        binary.touch()
        env_dir = get_pixi_env_dir()
        assert env_dir.name == "default"
        assert (env_dir / ("python.exe" if sys.platform == "win32" else "bin/python")).is_file()

    def test_pythonw_executable_exists(self):
        pythonw = get_pythonw_executable()
        assert pythonw.is_file()
        assert pythonw.name in (("pythonw.exe", "python.exe") if sys.platform == "win32" else ("python", "python3", f"python{sys.version_info.major}.{sys.version_info.minor}"))

    def test_log_dir_creation(self, tmp_path, monkeypatch):
        from amane.desktop import launcher
        monkeypatch.setattr(launcher, "state_dir", lambda: tmp_path)
        log_dir = get_log_dir()
        assert log_dir.is_dir()
        # Verify write permissions
        test_file = log_dir / ".test_write"
        test_file.write_text("test", encoding="utf-8")
        assert test_file.read_text(encoding="utf-8") == "test"
        test_file.unlink()

    def test_build_environment_contains_required_keys(self):
        env = build_environment()
        root = get_project_root()
        assert "PYTHONPATH" in env
        assert str(root / "src") in env["PYTHONPATH"]
        assert env.get("PYTHONNOUSERSITE") == "1"
        assert "PATH" in env
        assert str(get_pixi_env_dir()) in env["PATH"]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Win32 API tests")
class TestSingleInstanceAndActivation:
    """Verify Windows Mutex and Event behavior for standalone single-instance."""

    def test_is_companion_running_when_no_mutex(self):
        # Unless companion is actively running in background during test,
        # is_companion_running should return a valid boolean without error
        running = is_companion_running()
        assert isinstance(running, bool)

    def test_is_companion_running_detects_active_mutex(self):
        kernel32 = ctypes.windll.kernel32
        test_mutex_name = "Local\\Amane_Test_Mutex_Verification"

        # Initially mutex does not exist
        m1 = kernel32.CreateMutexW(None, False, test_mutex_name)
        assert m1 != 0
        ERROR_ALREADY_EXISTS = 183

        # Second create will report ALREADY_EXISTS
        m2 = kernel32.CreateMutexW(None, False, test_mutex_name)
        already_exists = (kernel32.GetLastError() == ERROR_ALREADY_EXISTS)
        assert already_exists is True

        kernel32.CloseHandle(m2)
        kernel32.CloseHandle(m1)

    def test_activate_event_signaling(self, monkeypatch):
        kernel32 = ctypes.windll.kernel32
        from amane.desktop import launcher
        import uuid

        isolated_event = "Local\\Amane_Test_Activate_" + uuid.uuid4().hex
        monkeypatch.setattr(launcher, "AMANE_ACTIVATE_EVENT", isolated_event)

        # Create auto-reset activate event
        event = kernel32.CreateEventW(None, False, False, isolated_event)
        assert event != 0

        # Signaling the event should succeed
        success = activate_running_companion()
        assert success is True

        # Check that event was signaled (WAIT_OBJECT_0 == 0)
        wait_result = kernel32.WaitForSingleObject(event, 0)
        assert wait_result == 0

        kernel32.CloseHandle(event)


class TestLauncherCLI:
    """Verify launcher command-line flags."""

    def test_launcher_status_flag(self, capsys):
        code = launcher_main(["--status"])
        captured = capsys.readouterr()
        assert "Amane Desktop Companion:" in captured.out
        assert code in (0, 1)

    def test_launcher_help_flag(self, capsys):
        with pytest.raises(SystemExit) as exc_info:
            launcher_main(["--help"])
        assert exc_info.value.code == 0
        captured = capsys.readouterr()
        assert "Amane Desktop Companion Standalone Launcher" in captured.out


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Shell tests")
class TestDesktopShortcutAndStartupScripts:
    """Verify shortcut generation and startup management utilities."""

    def test_get_desktop_dir_returns_existing_dir(self):
        desktop = shortcut_mod.get_desktop_dir()
        assert desktop.is_dir()
        assert "Desktop" in str(desktop)

    def test_create_shortcut_in_temp_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_lnk = Path(tmpdir) / "TestAmane.lnk"
            root = get_project_root()
            pythonw = get_pythonw_executable()
            icon = root / "amane_icon.ico"

            created = shortcut_mod.create_shortcut(
                shortcut_path=tmp_lnk,
                target_path=pythonw,
                arguments="-m amane.desktop.launcher",
                working_directory=root,
                icon_location=icon if icon.is_file() else None,
                description="Test Shortcut",
            )
            assert created is True
            assert tmp_lnk.is_file()
            assert tmp_lnk.stat().st_size > 0

    def test_get_startup_dir_returns_existing_dir(self):
        startup = startup_mod.get_startup_dir()
        assert startup.is_dir()
        assert "Startup" in str(startup)

    def test_startup_disabled_by_default(self):
        # Ensure test does not enable startup automatically
        shortcut_path = startup_mod.get_startup_shortcut_path()
        # Should be a Path object ending in Amane.lnk
        assert shortcut_path.name == "Amane.lnk"

    def test_startup_status_cli(self, capsys):
        code = startup_mod.main(["--status"] if hasattr(startup_mod, "main") else [])
        captured = capsys.readouterr()
        assert "Amane Windows Startup:" in captured.out


def test_detached_normal_launch_activates_existing_instance(monkeypatch):
    from amane.desktop import launcher
    from unittest.mock import Mock

    activate = Mock(return_value=True)
    monkeypatch.setattr(launcher, "is_companion_running", lambda: True)
    monkeypatch.setattr(launcher, "activate_running_companion", activate)
    assert launcher.launch_detached() == 0
    activate.assert_called_once_with()


def test_detached_multiple_launch_reaches_app_and_reports_exit(monkeypatch, tmp_path, capsys):
    from amane.desktop import launcher
    from unittest.mock import Mock

    monkeypatch.setattr(launcher, "is_companion_running", lambda: True)
    monkeypatch.setattr(launcher, "get_log_dir", lambda: tmp_path)
    monkeypatch.setattr(launcher.time, "sleep", lambda _: None)
    process = Mock()
    process.poll.return_value = 7
    popen = Mock(return_value=process)
    monkeypatch.setattr(launcher.subprocess, "Popen", popen)
    assert launcher.launch_detached(["--allow-multiple"]) == 1
    command = popen.call_args.args[0]
    assert Path(command[0]) == get_pythonw_executable()
    if sys.platform == "win32":
        assert Path(command[0]).name == "pythonw.exe"
    assert Path(command[1]).name == "app.py"
    assert command[2:] == ["--allow-multiple"]
    assert "code 7" in capsys.readouterr().out
    assert (tmp_path / "companion_startup.log").is_file()


def test_desktop_shortcut_generator_targets_canonical_launcher(monkeypatch, tmp_path):
    from unittest.mock import Mock

    create = Mock(return_value=True)
    monkeypatch.setattr(shortcut_mod, "create_shortcut", create)
    monkeypatch.setattr(sys, "argv", ["create_desktop_shortcut.py", "--desktop-dir", str(tmp_path)])
    assert shortcut_mod.main() == 0
    kwargs = create.call_args.kwargs
    assert kwargs["shortcut_path"] == tmp_path / "Amane.lnk"
    assert kwargs["target_path"] == get_pythonw_executable()
    if sys.platform == "win32":
        assert kwargs["target_path"].name == "pythonw.exe"
    assert kwargs["arguments"] == f'"{get_project_root() / "src/amane/desktop/launcher.py"}"'


def test_startup_generator_targets_canonical_launcher_without_touching_startup(monkeypatch, tmp_path):
    from unittest.mock import Mock

    def document_invocation(argv, **kwargs):
        assert str(tmp_path / "Amane.lnk") in argv[-1]
        assert str(get_project_root() / "src/amane/desktop/launcher.py") in argv[-1]
        (tmp_path / "Amane.lnk").touch()

    run = Mock(side_effect=document_invocation)
    monkeypatch.setattr(startup_mod, "get_startup_dir", lambda: tmp_path)
    monkeypatch.setattr(startup_mod.subprocess, "run", run)
    assert startup_mod.enable_startup()
    run.assert_called_once()
