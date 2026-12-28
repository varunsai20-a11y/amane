"""Regression for Linux PySide reference ownership during drawing."""
import subprocess
import sys

import pytest


@pytest.mark.skipif(sys.platform != "linux", reason="Linux Qt runtime regression")
def test_qt_drawing_does_not_corrupt_none_reference_count():
    result = subprocess.run(
        [sys.executable, "-c", "from PySide6.QtGui import QPainterPath; p=QPainterPath(); [p.lineTo(1., 2.) for _ in range(10000)]"],
        capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0, result.stderr
