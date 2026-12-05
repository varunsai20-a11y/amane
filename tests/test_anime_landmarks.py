"""Landmark preprocessing, decoding and parameter mapping contract."""
import numpy as np
import pytest

from amane.avatar.anime_landmarks import appearance_from_points, decode, prepare


def test_affine_crop_uses_padded_square_and_float_rgb():
    rgb = np.full((128, 160, 3), [64, 128, 192], dtype=np.uint8)
    tensor, mapping = prepare(rgb, (40, 32, 64, 48))
    assert mapping == (32, 16, 80)
    assert tensor.shape == (1, 3, 256, 256)
    assert tensor.dtype == np.float32 and tensor.flags.c_contiguous
    np.testing.assert_allclose(tensor[0, :, 128, 128],
                               (np.array([64, 128, 192]) / 255 - [.485, .456, .406])
                               / [.229, .224, .225], atol=1e-6)
    with pytest.raises(ValueError, match="within the image"):
        prepare(rgb, (-3, 32, 64, 48))


def test_dark_recovers_subpixel_gaussian_locations():
    y, x = np.indices((64, 64))
    plane = np.exp(-((x - 30.3)**2 + (y - 27.7)**2) / 8)
    maps = np.broadcast_to(plane, (1, 28, 64, 64)).copy()
    points, scores = decode(maps, (10, 20, 128))
    np.testing.assert_allclose(points, np.tile([70.6, 75.4], (28, 1)), atol=.03)
    assert np.all(scores > .9)
    maps[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="model output"):
        decode(maps, (10, 20, 128))


def test_corrected_outline_changes_jaw_and_rejects_implausible_ratios():
    points = np.zeros((28, 2))
    points[:5] = [[114, 294], [150, 386], [256, 448], [361, 386], [396, 294]]
    points[[11, 13, 17, 19]] = [[138, 285], [206, 275], [306, 275], [373, 285]]
    baseline = appearance_from_points(points)
    points[1, 0] -= 15
    points[3, 0] += 15
    adjusted = appearance_from_points(points)
    assert adjusted["jaw_width"] - baseline["jaw_width"] > .6
    assert adjusted["chin_shape"] == baseline["chin_shape"]
    points[[24, 26]] = [[222, 380], [288, 380]]
    points[23] = [255, 332]
    assert appearance_from_points(points)["nose_height"] > .3
    points[23, 0] += 80
    assert appearance_from_points(points)["nose_height"] == 0
    points[4, 0] = 120
    with pytest.raises(ValueError, match="inconsistent"):
        appearance_from_points(points)
