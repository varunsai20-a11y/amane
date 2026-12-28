"""Release checks for desktop-only permission and availability gates."""

import pytest

from amane.agent.file_access import AgentFileAccess, FileAccessError
from amane.agent.tools import create_default_tool_registry
from amane.desktop.local_tools import run_local_tool


def test_selected_file_permission_does_not_grant_access_to_a_sibling(tmp_path):
    selected = tmp_path / "selected.py"
    selected.write_text("def selected_function():\n    pass\n", encoding="utf-8")
    sibling = tmp_path / "sibling.py"
    sibling.write_text("def sibling_function():\n    pass\n", encoding="utf-8")
    registry = create_default_tool_registry(file_access=AgentFileAccess())

    result = run_local_tool("/inspect-source", str(selected), registry, selected_file=str(selected))
    assert "selected_function" in result
    with pytest.raises(FileAccessError):
        run_local_tool("/inspect-source", str(sibling), registry, selected_file=str(selected))


def test_screen_ocr_is_disabled_without_explicit_opt_in(monkeypatch):
    monkeypatch.delenv("AMANE_EXPERIMENTAL_SCREEN_OCR", raising=False)

    result = run_local_tool("/read-screen", "monitor", None)

    assert "disabled by default" in result
    assert "local image" in result
