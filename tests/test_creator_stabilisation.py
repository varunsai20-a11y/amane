"""Creator lifecycle checks that require no rendering process."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from amane.desktop.app import QApplication  # Load Qt with the desktop DLL bootstrap.
from amane.desktop.portrait_alignment import PortraitAlignment
from amane.desktop import vivi_creator
from amane.desktop.window_manager import WindowManager


def test_return_to_2d_discards_only_temporary_preview():
    original = object()
    host = Mock(can_reuse=True, has_model=True)
    host.clear_model.side_effect = lambda: setattr(host, "has_model", False)
    manager = SimpleNamespace(
        _test_renderer=host, _active_renderer_mode="vrm",
        _previous_renderer=original, _loaded_character_id="creator-preview",
        _loaded_character_checksum="temporary", active_character_id="creator-preview",
        _pending_character=object(), companion=Mock(), _sync_renderer_actions=Mock(),
        _remove_test_renderer=Mock(),
    )
    WindowManager._select_renderer(manager, None)
    manager.companion.set_renderer.assert_called_once_with(original, keep_previous=True)
    host.cancel_replacement.assert_called_once_with()
    host.clear_model.assert_called_once_with()
    assert manager._pending_character is None
    assert manager._loaded_character_id is None
    assert manager._loaded_character_checksum is None
    manager._remove_test_renderer.assert_not_called()


def test_review_rejected_after_landmark_adjustment_until_recomputed():
    points = np.zeros((28, 2))
    points[:5] = [[114, 294], [150, 386], [256, 448], [361, 386], [396, 294]]
    points[[11, 13, 17, 19]] = [[138, 285], [206, 275], [306, 275], [373, 285]]
    colours = Mock()
    colours.isChecked.return_value = False
    dial = SimpleNamespace(
        result=SimpleNamespace(reliable=True, points=points.copy()), points=[object()],
        reviewed=None, landmarks=lambda: points.copy(), use_colours=colours,
        estimates=Mock(), status=Mock(), selected={}, accept=Mock(),
    )
    PortraitAlignment.apply(dial)
    dial.accept.assert_not_called()
    first = PortraitAlignment.review(dial)
    points[1, 0] -= 12
    points[3, 0] += 12
    PortraitAlignment.apply(dial)
    dial.accept.assert_not_called()
    revised = PortraitAlignment.review(dial)
    assert revised["jaw_width"] - first["jaw_width"] > .5
    PortraitAlignment.apply(dial)
    dial.accept.assert_called_once_with()
    assert dial.parameters == revised


def test_failed_replacement_does_not_suppress_retry(monkeypatch):
    model = SimpleNamespace(sha256="new")
    monkeypatch.setattr(vivi_creator, "deform_vivi", lambda source, values: source)
    monkeypatch.setattr(vivi_creator, "validate_model", lambda source: model)
    controller = SimpleNamespace(
        active_character_id="creator-preview", _requested_character_id="creator-preview",
        _loaded_character_checksum="old", preview_creator_model=Mock(return_value=True),
    )
    values = {"jaw_width": .4}
    creator = SimpleNamespace(
        source=b"base", controller=controller, values=lambda: values,
        preview_values=values, preview_checksum="new",
    )
    vivi_creator.ViviCreator.preview(creator)
    controller.preview_creator_model.assert_called_once_with(model)
    controller._loaded_character_checksum = "new"
    vivi_creator.ViviCreator.preview(creator)
    controller.preview_creator_model.assert_called_once_with(model)
