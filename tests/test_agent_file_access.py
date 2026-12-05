from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
from threading import Barrier
from unittest.mock import Mock

import pytest

from amane.agent.executor import TaskExecutor
from amane.agent.file_access import AgentFileAccess, FileAccessError, _WindowsFiles
from amane.agent.models import TaskIntent, TaskPlan, TaskStatus, TaskStep
from amane.agent.permissions import PermissionManager, ToolCategory
from amane.agent.tools import create_default_tool_registry
from amane.config import Settings


pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Native Windows file access")


def test_create_only_and_audit(tmp_path):
    registry = create_default_tool_registry(file_access=AgentFileAccess((str(tmp_path),)))
    permissions = PermissionManager()
    executor = TaskExecutor(registry, permissions)
    draft = tmp_path / "draft.txt"

    def write(content):
        return executor.execute_plan(TaskPlan(
            goal="Create draft", intent=TaskIntent.FILE_OPERATION,
            steps=[TaskStep(id="write", title="Create draft", tool_name="write_draft_file",
                            arguments={"file_path": str(draft), "content": content})],
        ))

    assert write("original").status == TaskStatus.COMPLETED
    rejected = write("replacement")
    assert rejected.status == TaskStatus.FAILED
    assert "Choose a new filename" in rejected.error_message
    assert draft.read_text() == "original"
    assert len(permissions.audit_log) == 2
    assert all(record.category == ToolCategory.CATEGORY_B_REVERSIBLE
               and record.authorized and not record.confirmed_by_user for record in permissions.audit_log)


def test_concurrent_exclusive_create(tmp_path):
    access = AgentFileAccess((str(tmp_path),))
    path = tmp_path / "same.txt"
    gate = Barrier(2)

    def create(text):
        gate.wait(timeout=5)
        try:
            access.file(str(path), content=text)
            return text
        except FileAccessError:
            return None

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(create, ("first", "second")))
    assert results.count(None) == 1
    assert path.read_text() in [value for value in results if value is not None]


def test_containment_and_windows_path_forms(tmp_path, monkeypatch):
    approved = tmp_path / "approved"
    lookalike = tmp_path / "approved-other"
    approved.mkdir()
    lookalike.mkdir()
    secret = lookalike / "secret.txt"
    secret.write_text("private")
    monkeypatch.chdir(approved)
    access = AgentFileAccess((str(approved).upper(),))
    (approved / "local.txt").write_text("local")
    assert access.file("local.txt") == "local"
    assert [item["name"] for item in access.listing(".")] == ["local.txt"]
    assert [item["name"] for item in access.listing(".", "*.txt")] == ["local.txt"]
    for path in (str(secret), r"..\approved-other\secret.txt", "local.txt:hidden",
                 r"\\server\share\file.txt", r"\\.\C:\file.txt", r"C:relative", "NUL.txt"):
        with pytest.raises(FileAccessError):
            access.file(path)
        with pytest.raises(FileAccessError):
            access.file(path, content="blocked")
    for pattern in (None, "*.txt"):
        with pytest.raises(FileAccessError, match="AMANE_AGENT_FILE_ROOTS"):
            access.listing(str(lookalike), pattern)
    with pytest.raises(FileAccessError):
        AgentFileAccess().file("local.txt")
    assert secret.read_text() == "private"


def test_junction_escape_and_search(tmp_path):
    approved, outside = tmp_path / "approved", tmp_path / "outside"
    approved.mkdir()
    outside.mkdir()
    (outside / "hidden.txt").write_text("private")
    junction = approved / "escape"
    result = subprocess.run(
        ["cmd.exe", "/d", "/c", "mklink", "/J", str(junction), str(outside)], capture_output=True,
    )
    if result.returncode:
        pytest.skip("The temporary filesystem does not permit junction creation")
    try:
        access = AgentFileAccess((str(approved),))
        assert access.listing(str(approved)) == []
        assert access.listing(str(approved), "*.txt") == []
        with pytest.raises(FileAccessError):
            access.file(str(junction / "hidden.txt"))
        with pytest.raises(FileAccessError):
            access.file(str(junction / "new.txt"), content="blocked")
        assert not (outside / "new.txt").exists()
    finally:
        junction.rmdir()


def test_parent_cannot_be_replaced_between_validation_and_create(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    parent.mkdir()
    real_child = _WindowsFiles.child
    attempts = []

    def attempt_replacement(files, handle, name, **options):
        if options.get("create"):
            with pytest.raises(PermissionError):
                parent.rename(tmp_path / "moved")
            attempts.append(name)
        return real_child(files, handle, name, **options)

    monkeypatch.setattr(_WindowsFiles, "child", attempt_replacement)
    AgentFileAccess((str(parent),)).file(str(parent / "draft.txt"), content="draft")
    assert attempts == ["draft.txt"]


def test_cli_style_one_off_confirmation_is_exact_and_not_reused(tmp_path):
    draft = tmp_path / "draft.txt"
    requests = []
    permissions = PermissionManager(confirmation_callback=lambda prompt, context: (
        requests.append((prompt, context)) or len(requests) == 1
    ))
    access = AgentFileAccess(confirm_file=permissions.confirm_file_operation)
    access.file(str(draft), content="only once")
    with pytest.raises(FileAccessError, match="denied"):
        access.file(str(draft))
    with pytest.raises(FileAccessError, match="AMANE_AGENT_FILE_ROOTS"):
        access.listing(str(tmp_path))
    assert requests[0][1] == {"tool": "write_draft_file", "args": {"file_path": str(draft)}}
    assert requests[1][1]["tool"] == "read_file"
    assert [record.confirmed_by_user for record in permissions.audit_log] == [True, False]


def test_config_has_no_implicit_root(monkeypatch, tmp_path):
    monkeypatch.delenv("AMANE_AGENT_FILE_ROOTS", raising=False)
    assert Settings.from_env().agent_file_roots == ()
    monkeypatch.setenv("AMANE_AGENT_FILE_ROOTS", str(tmp_path))
    assert Settings.from_env().agent_file_roots == (str(tmp_path),)


def test_cli_registry_uses_configured_roots_and_synchronous_confirmation(monkeypatch, tmp_path):
    from amane.agent import tools
    from amane.cli import run_repl
    from amane.storage.db import connect_db
    from amane.storage.repository import ConversationRepository

    captured = []
    factory = tools.create_default_tool_registry

    def capture(**kwargs):
        captured.append(factory(**kwargs))
        return captured[-1]

    monkeypatch.setattr(tools, "create_default_tool_registry", capture)
    conn = connect_db(":memory:")
    try:
        assert run_repl(
            provider=Mock(), repository=ConversationRepository(conn),
            settings=Settings(agent_file_roots=(str(tmp_path),)),
            input_fn=lambda _: "/exit", print_fn=lambda _: None,
        ) == 0
    finally:
        conn.close()
    read = captured[0].get("read_file")
    assert read.file_access.roots == (tmp_path,)
    assert read.file_access.confirm_file is not None


def test_desktop_registry_uses_configured_roots_without_shared_one_off(monkeypatch, tmp_path):
    from amane.desktop.backend_bridge import DesktopBackendBridge
    from amane.desktop.settings import CompanionSettings
    from amane.storage.db import connect_db
    from amane.storage.repository import ConversationRepository

    conn = connect_db(":memory:", check_same_thread=False)
    bridge = DesktopBackendBridge(
        settings=Settings(agent_file_roots=(str(tmp_path),)),
        companion_settings=CompanionSettings(custom_settings_path=tmp_path / "settings.json"),
        repository=ConversationRepository(conn), provider=Mock(),
        audio_output=Mock(), session_manager=Mock(),
    )
    try:
        read = bridge.agent_orchestrator.tool_registry.get("read_file")
        assert read.file_access.roots == (tmp_path,)
        assert read.file_access.confirm_file is None
        sample = tmp_path / "sample.txt"
        sample.write_text("desktop")
        assert read.execute({"file_path": str(sample)}) == "desktop"
    finally:
        bridge.shutdown()
        conn.close()
