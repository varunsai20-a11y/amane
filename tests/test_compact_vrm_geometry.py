"""Tests for the offline dense triangle compactor."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest


spec = importlib.util.spec_from_file_location(
    "compact_vrm_geometry", Path(__file__).parents[1] / "scripts" / "compact_vrm_geometry.py"
)
compactor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compactor)


def make_fixture(indices):
    # Interleaved positions and normalized RGBA, with an independent morph stream.
    binary = bytearray()
    for x in range(5):
        binary.extend(np.array([x, x + 1, x + 2], dtype="<f4").tobytes())
        binary.extend(bytes([x, 4, 5, 255]))
    binary.extend(np.arange(15, dtype="<f4").tobytes())
    binary.extend(np.array(indices, dtype="<u2").tobytes())
    doc = {
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [
            {"buffer": 0, "byteLength": 80, "byteStride": 16},
            {"buffer": 0, "byteOffset": 80, "byteLength": 60},
            {"buffer": 0, "byteOffset": 140, "byteLength": 2 * len(indices)},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 5, "type": "VEC3"},
            {"bufferView": 0, "byteOffset": 12, "componentType": 5121,
             "count": 5, "type": "VEC4", "normalized": True},
            {"bufferView": 1, "componentType": 5126, "count": 5, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5123, "count": len(indices), "type": "SCALAR"},
        ],
        "meshes": [{"primitives": [
            {"attributes": {"POSITION": 0, "COLOR_0": 1}, "indices": 3,
             "material": 2, "targets": [{"POSITION": 2}]},
        ]}],
    }
    return compactor.pack_glb(doc, binary)


def test_compacts_interleaved_vertices_and_morphs_deterministically():
    original = make_fixture([4, 0, 2, 2, 0, 4])
    result, stats = compactor.compact(original)
    assert stats == {"vertices": 3, "triangles": 2}
    assert compactor.compact(original)[0] == result
    doc, binary = compactor.unpack_glb(result)
    primitive = doc["meshes"][0]["primitives"][0]
    assert primitive["material"] == 2
    assert compactor.read_accessor(doc, binary, primitive["indices"]).ravel().tolist() == [2, 0, 1, 1, 0, 2]
    color = primitive["attributes"]["COLOR_0"]
    assert doc["accessors"][color]["normalized"] is True
    assert compactor.read_accessor(doc, binary, color).tolist() == [[0, 4, 5, 255], [2, 4, 5, 255], [4, 4, 5, 255]]
    morph = primitive["targets"][0]["POSITION"]
    assert compactor.read_accessor(doc, binary, morph).tolist() == [[0, 1, 2], [6, 7, 8], [12, 13, 14]]


@pytest.mark.parametrize("indices", [[0, 1, 5], [0, 1]])
def test_rejects_invalid_triangle_indices(indices):
    with pytest.raises(ValueError, match="Incomplete triangle or out-of-range index"):
        compactor.compact(make_fixture(indices))
