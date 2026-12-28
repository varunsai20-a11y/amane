"""Bounded, process-local CPU estimation for an aligned anime portrait."""
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import sys

import numpy as np

from amane.paths import data_dir

MODEL_SHA256 = "eacea92846c14b6dc6c6cc37d3db74fc95d728db1068e9bffe40d9788d5a0388"
MODEL_SIZE = 38_757_327
LINUX_MODEL_SHA256 = "e0b0b23d8c56c09185852ed1a80f73b873bef0597bcdd9b9325e906d40baf3aa"
LINUX_MODEL_SIZE = 38_757_295
FLIP_PAIRS = ((0, 4), (1, 3), (5, 10), (6, 9), (7, 8), (11, 19),
              (12, 18), (13, 17), (14, 22), (15, 21), (16, 20), (24, 26))


@dataclass(frozen=True)
class PortraitEstimate:
    points: np.ndarray
    scores: np.ndarray
    reliable: bool
    warning: str
    consistency: float


def load_portrait(path):
    from PySide6.QtCore import QBuffer, QIODevice
    from PySide6.QtGui import QImage, QImageReader

    from amane.avatar.character_store import _read

    path = Path(path)
    formats = {".png": b"png", ".jpg": b"jpeg", ".jpeg": b"jpeg"}
    if path.suffix.lower() not in formats:
        raise ValueError("Choose a local PNG or JPEG reference image.")
    buffer = QBuffer()
    buffer.setData(_read(path.absolute(), 8 * 1024**2))
    buffer.open(QIODevice.OpenModeFlag.ReadOnly)
    reader = QImageReader(buffer, formats[path.suffix.lower()])
    reader.setAutoDetectImageFormat(False)
    reader.setAutoTransform(True)
    size = reader.size()
    if not (64 <= size.width() <= 4096 and 64 <= size.height() <= 4096
            and size.width() * size.height() <= 8 * 1024**2):
        raise ValueError("Reference dimensions exceed the portrait limits.")
    decoded = reader.read()
    if decoded.isNull():
        raise ValueError("The portrait could not be decoded.")
    decoded = decoded.convertToFormat(QImage.Format.Format_RGB888)
    raw = np.frombuffer(decoded.constBits(), np.uint8).reshape(decoded.height(), decoded.bytesPerLine())
    return raw[:, :decoded.width() * 3].reshape(decoded.height(), decoded.width(), 3).copy()


def prepare(rgb, box):
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3
            or rgb.shape[2] != 3 or not all(64 <= side <= 4096 for side in rgb.shape[:2])
            or rgb.shape[0] * rgb.shape[1] > 8 * 1024**2):
        raise ValueError("Expected a bounded RGB portrait.")
    if len(box) != 4 or not all(math.isfinite(value) for value in box):
        raise ValueError("Choose a valid face box.")
    x, y, w, h = box
    if min(x, y) < 0 or min(w, h) < 24 or x + w > rgb.shape[1] or y + h > rgb.shape[0]:
        raise ValueError("The face box must lie within the image.")
    side = max(w, h) * 1.25
    left, top = x + w / 2 - side / 2, y + h / 2 - side / 2
    horizontal = left + np.arange(256) * side / 256
    vertical = top + np.arange(256) * side / 256
    x0, y0 = np.floor(horizontal).astype(int), np.floor(vertical).astype(int)
    fx, fy = horizontal - x0, vertical - y0
    crop = np.zeros((256, 256, 3), dtype=np.float32)
    for dy, wy in ((0, 1 - fy), (1, fy)):
        rows = y0 + dy
        for dx, wx in ((0, 1 - fx), (1, fx)):
            cols = x0 + dx
            valid = ((rows >= 0) & (rows < rgb.shape[0]))[:, None] & ((cols >= 0) & (cols < rgb.shape[1]))
            pixels = rgb[np.ix_(rows.clip(0, rgb.shape[0] - 1), cols.clip(0, rgb.shape[1] - 1))]
            crop += pixels * (wy[:, None] * wx * valid)[..., None]
    crop = (np.rint(crop) / 255 - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
    return np.ascontiguousarray(crop.transpose(2, 0, 1)[None]), (left, top, side)


def decode(heatmaps, mapping):
    if heatmaps.shape != (1, 28, 64, 64) or not np.isfinite(heatmaps).all():
        raise ValueError("Invalid portrait model output.")
    axis = np.arange(-5, 6)
    kernel = np.exp(-(axis ** 2) / (2 * 2.0 ** 2))
    kernel /= kernel.sum()
    points = np.empty((28, 2))
    scores = heatmaps[0].max(axis=(1, 2))
    for i, heat in enumerate(heatmaps[0]):
        y, x = np.unravel_index(heat.argmax(), heat.shape)
        points[i] = x, y
        if not (1 < x < 62 and 1 < y < 62 and scores[i] > 0):
            continue
        blurred = np.apply_along_axis(lambda line: np.convolve(line, kernel, "same"), 1, heat)
        blurred = np.apply_along_axis(lambda line: np.convolve(line, kernel, "same"), 0, blurred)
        if blurred.max() <= 0:
            continue
        z = np.log(np.maximum(blurred * (scores[i] / blurred.max()), 1e-10))
        dx, dy = (z[y, x+1] - z[y, x-1]) / 2, (z[y+1, x] - z[y-1, x]) / 2
        xx = (z[y, x+2] - 2*z[y, x] + z[y, x-2]) / 4
        yy = (z[y+2, x] - 2*z[y, x] + z[y-2, x]) / 4
        xy = (z[y+1, x+1] - z[y-1, x+1] - z[y+1, x-1] + z[y-1, x-1]) / 4
        determinant = xx * yy - xy * xy
        if abs(determinant) > 1e-10:
            step = np.array([xy * dy - yy * dx, xy * dx - xx * dy]) / determinant
            if np.max(np.abs(step)) <= 2:
                points[i] += step
    left, top, side = mapping
    return points * side / 64 + [left, top], scores


def _approved_model_digests(platform):
    digests = {MODEL_SIZE: MODEL_SHA256}
    if platform == "linux":
        digests[LINUX_MODEL_SIZE] = LINUX_MODEL_SHA256
    return digests


def _managed_model_path():
    return data_dir(windows_default="Amane") / "models/anime-landmarks/hrnetv2-w18-op17.onnx"


def _read_approved_model(path):
    from amane.avatar.character_store import _read

    approved = _approved_model_digests(sys.platform)
    model = _read(path, max(approved))
    expected_digest = approved.get(len(model))
    if expected_digest is None or hashlib.sha256(model).hexdigest() != expected_digest:
        raise ValueError("The managed landmark model checksum does not match.")
    return model


def install_landmark_model(source: Path) -> Path:
    """Verify and create the managed model without replacing any existing asset."""
    from amane.avatar.character_store import _publish

    payload = _read_approved_model(source)
    destination = _managed_model_path()
    try:
        _publish(destination, payload)
    except FileExistsError:
        if _read_approved_model(destination) != payload:
            raise FileExistsError("A different approved landmark model is already installed.") from None
    return destination


def estimate(rgb, box, model_path=None):
    import onnxruntime as ort

    model = _read_approved_model(Path(model_path) if model_path else _managed_model_path())
    tensor, mapping = prepare(rgb, box)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
    try:
        raw = session.run(["heatmaps"], {"image": tensor})[0]
        flip = session.run(["heatmaps"], {"image": tensor[..., ::-1].copy()})[0][..., ::-1].copy()
        for left, right in FLIP_PAIRS:
            flip[:, [left, right]] = flip[:, [right, left]]
        flip[..., 1:] = flip[..., :-1].copy()
        points, scores = decode((raw + flip) * .5, mapping)
        original, _ = decode(raw, mapping)
        reflected, _ = decode(flip, mapping)
    finally:
        del session
    x, y, w, h = box
    agreement = np.linalg.norm(original - reflected, axis=1) / max(w, h)
    consistency = float(agreement.mean())
    inside = ((points[:, 0] >= x) & (points[:, 0] <= x+w)
              & (points[:, 1] >= y) & (points[:, 1] <= y+h)).mean()
    ordered = np.all(np.diff(points[[0, 1, 2, 3, 4], 0]) > 0)
    outline_agrees = np.max(agreement[:5]) <= .055
    reliable = bool(inside >= .86 and ordered and consistency <= .035 and outline_agrees
                    and np.min(scores[:5]) >= .25)
    warning = ("Check both side contours against the skin edge before reviewing."
               if reliable else "Face proportions are uncertain. Adjust the crop or correct the landmarks.")
    return PortraitEstimate(points, scores, reliable, warning, consistency)


def appearance_from_points(points):
    """Map frontal ratios relative to Vivi's embedded portrait; depth stays authored."""
    from amane.avatar.vivi_appearance import parameters

    points = np.asarray(points, dtype=float)
    if points.shape != (28, 2) or not np.isfinite(points).all():
        raise ValueError("Correct the 28 facial landmarks before applying them.")
    left, jaw_left, chin, jaw_right, right = points[:5]
    eye_left = (points[11] + points[13]) / 2
    eye_right = (points[17] + points[19]) / 2
    horizontal = eye_right - eye_left
    eye_spacing = np.linalg.norm(horizontal)
    if eye_spacing < 6:
        raise ValueError("Eye landmarks are too close to estimate facial proportions.")
    horizontal /= eye_spacing
    vertical = np.array([-horizontal[1], horizontal[0]])
    width = float((right - left) @ horizontal)
    jaw = float((jaw_right - jaw_left) @ horizontal)
    chin_depth = float((chin - (jaw_left + jaw_right) / 2) @ vertical)
    face_height = float((chin - (eye_left + eye_right) / 2) @ vertical)
    if not (1.1 * eye_spacing < width < 2.6 * eye_spacing
            and .35 * width < jaw < .96 * width and .06 * width < chin_depth < .42 * width):
        raise ValueError("Face outline is inconsistent with a frontal portrait. Correct the landmarks.")
    if not .35 * width < face_height < .85 * width:
        raise ValueError("Eye-to-chin proportions are inconsistent with a frontal portrait.")
    eye_width = float(((points[13] - points[11]) + (points[19] - points[17])) @ horizontal) / 2
    mouth_width = float((points[26] - points[24]) @ horizontal)
    values = {
        "face_width": float(np.clip((width / face_height - 1.679) / .25, -1, 1)),
        "jaw_width": float(np.clip((jaw / width - .750) / .16, -1, 1)),
        "chin_shape": float(np.clip((chin_depth / width - .218) / .12, -1, 1)),
        "eye_size": float(np.clip((eye_width / width - .240) / .085, -1, 1)),
        "eye_spacing": float(np.clip((eye_spacing / width - .593) / .13, -1, 1)),
    }
    if .10 * width < mouth_width < .36 * width:
        values["mouth_width"] = float(np.clip((mouth_width / width - .217) / .09, -1, 1))
        # HRNet provides one nose point. Its vertical placement can support
        # a modest suggestion; the landmark does not describe nose width.
        eye_centre = (eye_left + eye_right) / 2
        mouth_centre = (points[24] + points[26]) / 2
        mouth_depth = float((mouth_centre - eye_centre) @ vertical)
        nose = points[23] - eye_centre
        if .20 * width < mouth_depth < .66 * width and abs(nose @ horizontal) < .10 * width:
            fraction = float(nose @ vertical) / mouth_depth
            if .27 < fraction < .84:
                values["nose_height"] = float(np.clip((.6644 - fraction) / .30, -.7, .7))
    return parameters(values)


def sample_portrait_tints(rgb, points):
    """Return conservative, optional colour multipliers from small coherent patches."""
    points = np.asarray(points, dtype=float)
    appearance_from_points(points)  # Validate the corrected frontal outline first.
    left = (points[11] + points[13]) / 2
    right = (points[17] + points[19]) / 2
    horizontal = right - left
    spacing = float(np.linalg.norm(horizontal))
    horizontal /= spacing
    vertical = np.array([-horizontal[1], horizontal[0]])
    centre = (left + right) / 2
    radius = max(2, min(8, round(spacing * .025)))

    def patch(point):
        x, y = np.rint(point).astype(int)
        if not (radius <= x < rgb.shape[1] - radius and radius <= y < rgb.shape[0] - radius):
            return None
        pixels = rgb[y-radius:y+radius+1, x-radius:x+radius+1].reshape(-1, 3)
        median = np.median(pixels, axis=0)
        if np.max(np.median(abs(pixels - median), axis=0)) > 15 or median.mean() < 28:
            return None
        return median

    samples = {
        "hair_colour": (patch(centre - vertical * .56 * spacing), (162, 123, 105)),
        "iris_colour": (patch(left + vertical * .09 * spacing), (100, 175, 171)),
        "skin_tone": (patch(centre + vertical * .33 * spacing + horizontal * .21 * spacing),
                      (247, 206, 189)),
    }
    result = {}
    for key, (sample, reference) in samples.items():
        if sample is None:
            continue
        # The authored texture is multiplied in the renderer. Ratios above
        # white cannot brighten it, so these are tint suggestions only.
        tint = np.rint(np.clip(sample / reference, .35, 1) * 255).astype(int)
        result[key] = "#" + "".join(f"{channel:02x}" for channel in tint)
    return result
