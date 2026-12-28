"""Export and verify the reviewed HRNet candidate in the separate CPU environment.

Use only the pinned reference package, the verified safetensors weights and a
fresh staging output directory. This command never writes to Amane's asset root.
"""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import time

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch

from anime_face_detector import _landmark as reference
from amane.avatar.anime_landmarks import FLIP_PAIRS, MODEL_SHA256, MODEL_SIZE, decode, prepare

WEIGHTS_SHA256 = "e71271376406a743c01528a0460637fcc06e72aeeea583f85007cc72dc8b7a4a"
SETTINGS = {"max_heatmap_difference": 1e-4, "max_coordinate_difference_px": .05,
            "near_tie_threshold": 2e-4, "low_confidence_threshold": .25}


def file_sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


class Heatmaps(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.backbone = model.backbone
        self.keypoint_head = model.keypoint_head

    def forward(self, image):
        return self.keypoint_head(self.backbone(image))


def check_upstream_goldens(model, fixtures):
    runs = {}
    with np.load(fixtures / "landmarks.npz", allow_pickle=False) as expected:
        bgr = cv2.imread(str(fixtures / "images/crop.png"))
        if bgr is None:
            raise ValueError("Pinned crop fixture could not be decoded.")
        boxes = expected["crop/boxes"]
        for flip in (False, True):
            points, heatmaps = model.detect(bgr, boxes, flip_test=flip, return_heatmap=True)
            mode = "flip" if flip else "noflip"
            xy_error = float(np.max(np.abs(points[..., :2] - expected[f"crop/keypoints_{mode}"][..., :2])))
            heatmap_error = float(np.max(np.abs(heatmaps - expected[f"crop/heatmap_{mode}"])))
            score_error = float(np.max(np.abs(points[..., 2] - expected[f"crop/keypoints_{mode}"][..., 2])))
            if max(heatmap_error, score_error) > 1e-2 or xy_error > .5:
                raise ValueError("Pinned reference model failed upstream numerical checks.")
            runs[mode] = {"coordinate_px": xy_error, "heatmaps": heatmap_error, "scores": score_error}
    return runs


def validation_inputs(root):
    fixture_dir = root / "tests/golden"
    with np.load(fixture_dir / "landmarks.npz", allow_pickle=False) as corpus:
        paths = (("crop", fixture_dir / "images/crop.png"), ("input", root / "assets/input.jpg"))
        for name, path in paths:
            bgr = cv2.imread(str(path))
            if bgr is None:
                raise ValueError(f"Pinned {name} fixture could not be decoded.")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            for index, box in enumerate(corpus[f"{name}/boxes"][:3]):
                x0, y0, x1, y1 = map(float, box[:4])
                # Keep the original pixels and surrounding padding without
                # exceeding the desktop input area limit on the full collage.
                width, height = x1 - x0, y1 - y0
                pad = max(32, int(max(width, height) / 4))
                left, top = max(0, int(x0) - pad), max(0, int(y0) - pad)
                right = min(rgb.shape[1], int(x1) + pad + 1)
                bottom = min(rgb.shape[0], int(y1) + pad + 1)
                local = rgb[top:bottom, left:right]
                yield f"pinned-{name}-{index}", prepare(local, (x0-left, y0-top, width, height))[0]

    generator = np.random.default_rng(41)
    rgb = generator.integers(30, 90, size=(320, 320, 3), dtype=np.uint8)
    cv2.ellipse(rgb, (160, 165), (90, 105), 0, 0, 360, (233, 195, 172), -1)
    for horizontal in (125, 197):
        cv2.ellipse(rgb, (horizontal, 149), (23, 14), 0, 0, 360, (236, 237, 219), -1)
        cv2.circle(rgb, (horizontal, 149), 8, (51, 67, 108), -1)
    cv2.ellipse(rgb, (160, 208), (22, 8), 0, 0, 180, (132, 63, 76), 2)
    yield "synthetic-portrait", prepare(rgb, (65, 55, 190, 220))[0]
    yield "uniform-nonportrait", prepare(np.full_like(rgb, 128), (65, 55, 190, 220))[0]


def ort_options():
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 2
    settings.inter_op_num_threads = 1
    return settings


def evaluate_sample(model, session, inp):
    with torch.inference_mode():
        tensor = torch.from_numpy(inp)
        raw_reference = model._heatmaps(tensor, flip_test=False)
        flipped_reference = model._heatmaps(tensor, flip_test=True)
    started = time.perf_counter()
    raw = session.run(["heatmaps"], {"image": inp})[0]
    flip = session.run(["heatmaps"], {"image": inp[..., ::-1].copy()})[0][..., ::-1].copy()
    infer_ms = (time.perf_counter() - started) * 1000
    for left, right in FLIP_PAIRS:
        flip[:, [left, right]] = flip[:, [right, left]]
    flip[..., 1:] = flip[..., :-1].copy()
    averaged = (raw + flip) * .5
    if not all(np.isfinite(data).all() for data in (raw, flip, averaged, raw_reference, flipped_reference)):
        raise ValueError("Model parity produced non-finite tensors.")
    ref_points, ref_scores = decode(flipped_reference, (0, 0, 256))
    points, scores = decode(averaged, (0, 0, 256))
    top = np.partition(flipped_reference.reshape(28, -1), -2)[:, -2:]
    good = ((top[:,1] - top[:,0]) > SETTINGS["near_tie_threshold"]) & (
        ref_scores >= SETTINGS["low_confidence_threshold"]
    )
    error = np.abs(points - ref_points)
    reference_valid = ref_scores >= SETTINGS["low_confidence_threshold"]
    candidate_valid = scores >= SETTINGS["low_confidence_threshold"]
    report = {
        "raw_max_abs": float(np.max(np.abs(raw - raw_reference))),
        "flip_max_abs": float(np.max(np.abs(averaged - flipped_reference))),
        "coordinate_max_accepted_px": float(np.max(error[good])) if good.any() else None,
        "coordinate_max_all_px": float(np.max(error)),
        "score_max_abs": float(np.max(np.abs(scores - ref_scores))),
        "near_tied_peaks": int(np.count_nonzero((top[:, 1] - top[:, 0]) <= SETTINGS["near_tie_threshold"])),
        "low_confidence_landmarks": int(np.count_nonzero(~reference_valid)),
        "coordinate_checks": int(np.count_nonzero(good)),
        "confidence_threshold_disagreements": int(np.count_nonzero(reference_valid != candidate_valid)),
        "cpu_run_two_passes_ms": round(infer_ms,3),
    }
    report["passes"] = (
        max(report["raw_max_abs"], report["flip_max_abs"]) <= SETTINGS["max_heatmap_difference"]
        and (report["coordinate_max_accepted_px"] or 0) <= SETTINGS["max_coordinate_difference_px"]
        and report["confidence_threshold_disagreements"] == 0
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.weights.suffix != ".safetensors" or file_sha256(args.weights) != WEIGHTS_SHA256:
        raise ValueError("Source weights failed the pinned safe-format digest.")
    args.output_dir.mkdir(mode=0o700, exist_ok=False)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(2)
    if not torch.__version__.endswith("+cpu") or torch.cuda.is_available():
        raise ValueError("Conversion requires the pinned CPU-only PyTorch build.")
    model = reference.load_landmark_model(str(args.weights), device="cpu")
    original_goldens = check_upstream_goldens(model, args.reference / "tests/golden")
    candidate = args.output_dir / "hrnetv2-w18-op17.candidate.onnx"
    start = time.perf_counter()
    with torch.inference_mode():
        torch.onnx.export(Heatmaps(model).eval(), torch.zeros((1,3,256,256),dtype=torch.float32),
                          str(candidate), opset_version=17, input_names=["image"],
                          output_names=["heatmaps"], dynamo=False, external_data=False)
    export_seconds = time.perf_counter() - start
    graph = onnx.load(candidate, load_external_data=False)
    onnx.checker.check_model(graph)
    if any(initializer.data_location == onnx.TensorProto.EXTERNAL for initializer in graph.graph.initializer):
        raise ValueError("The candidate must contain all weights inline.")
    if [(symbol.domain, symbol.version) for symbol in graph.opset_import] != [("", 17)]:
        raise ValueError("Unexpected candidate opset.")
    start = time.perf_counter()
    session = ort.InferenceSession(str(candidate), sess_options=ort_options(), providers=["CPUExecutionProvider"])
    session_ms = (time.perf_counter() - start) * 1000
    (image,) = session.get_inputs()
    (heatmaps,) = session.get_outputs()
    assert (image.name, image.shape, image.type) == ("image", [1, 3, 256, 256], "tensor(float)")
    assert (heatmaps.name, heatmaps.shape, heatmaps.type) == ("heatmaps", [1, 28, 64, 64], "tensor(float)")
    samples = {name: evaluate_sample(model, session, inp) for name, inp in validation_inputs(args.reference)}
    all_checks = all(entry["passes"] for entry in samples.values()) and sum(
        entry["coordinate_checks"] for name, entry in samples.items() if name.startswith("pinned-")
    ) > 0
    fingerprint = file_sha256(candidate)
    result = {
        "python": __import__("sys").version.split()[0], "pytorch": torch.__version__,
        "onnx": onnx.__version__, "onnxruntime": ort.__version__, "weights_sha256": WEIGHTS_SHA256,
        "candidate_bytes": candidate.stat().st_size, "candidate_sha256": fingerprint,
        "matches_historical_artifact": candidate.stat().st_size == MODEL_SIZE and fingerprint == MODEL_SHA256,
        "proposed_tolerances": SETTINGS, "upstream_golden_checks": original_goldens, "samples": samples,
        "export_seconds": round(export_seconds,3), "cpu_session_creation_ms": round(session_ms,3),
        "process_peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,2),
        "passes_numerical_and_graph_checks": all_checks,
    }
    with (args.output_dir / "verification.json").open("x") as out:
        json.dump(result, out, indent=2)
    print(json.dumps(result, indent=2))
    if not all_checks:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
