"""Deterministic tests for the Vivi creator deformation field."""
import json
import os
from pathlib import Path
import struct

import numpy as np
import pytest

from amane.avatar.vivi_appearance import (
    BLUSH, CONTROLS, GEM_PIN, HAIR_PIN, _field, _normal_field, deform_vivi, manifest, parameters,
)
from amane.avatar.vrm_model import validate_model


@pytest.mark.parametrize("invalid", [{"eye_twist": 0.1}, {"face_width": float("nan")},
                                     {"jaw_width": True}, {"chin_shape": 1.01}, []])
def test_appearance_rejects_invalid_values(invalid):
    with pytest.raises(ValueError):
        parameters(invalid)


def test_independent_fields_preserve_duplicate_positions_and_protected_eyes():
    points = np.array([[.046, 1.191, -.075], [.031, 1.177, -.082],
                       [.041, 1.255, -.073], [.046, 1.191, -.075]])
    distinct = set()
    for key in ("face_width", "jaw_width", "chin_shape"):
        for strength in (-1, 1):
            values = parameters({key: strength})
            output = _field(points, values)
            assert not np.array_equal(output, points)
            np.testing.assert_array_equal(output[0], output[3])
            np.testing.assert_array_equal(output[2], points[2])
            distinct.add(output.tobytes())
            normal = _normal_field(points, np.tile([0, 0, -1], (len(points), 1)), values)
            np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1)
    assert len(distinct) == 6
    assert manifest()["parameters"].keys() == CONTROLS.keys()


@pytest.mark.parametrize(("key", "centre", "axis"), [
    ("cheek_width", [.05, 1.222, -.078], 0),
    ("chin_width", [.013, 1.183, -.075], 0),
    ("nose_width", [.007, 1.223, -.085], 0),
    ("nose_height", [.007, 1.223, -.085], 1),
])
def test_local_fields_move_their_region_without_opening_seams(key, centre, axis):
    points = np.array([centre, centre, [.041, 1.260, -.078], [.015, 1.198, -.080]])
    for strength in (-1, 1):
        result = _field(points, parameters({key: strength}))
        assert (result[0, axis] - points[0, axis]) * strength > .0002
        np.testing.assert_array_equal(result[0], result[1])
        np.testing.assert_array_equal(result[2:], points[2:])


@pytest.fixture(scope="module")
def vivi_data():
    path = os.environ.get("AMANE_TEST_VIVI_VRM")
    if not path:
        pytest.skip("Set AMANE_TEST_VIVI_VRM to the exact locally migrated Vivi base.")
    return Path(path).read_bytes()


def test_vivi_derivative_preserves_geometry_contract_and_expression_bindings(vivi_data):
    base = validate_model(vivi_data)
    assert deform_vivi(vivi_data, {}) is vivi_data
    variants = [deform_vivi(vivi_data, dict.fromkeys(CONTROLS, value)) for value in (-1, 1)]
    for output in variants:
        model = validate_model(output)
        assert model.sha256 != base.sha256
        assert model.capabilities == base.capabilities
        assert model.complexity["vertices"] == 18743
        assert model.complexity["triangles"] == 26706
        assert {"aa", "ih", "ou", "ee", "oh"} <= set(model.capabilities["expression_presets"])
    assert variants[0] != variants[1]
    assert all(struct.unpack_from("<I", variant, 8)[0] == len(variant) for variant in variants)


def test_hair_pin_is_optional_geometry_attached_to_the_head(vivi_data):
    assert deform_vivi(vivi_data, {HAIR_PIN: False}) is vivi_data
    with pytest.raises(ValueError, match="on or off"):
        parameters({HAIR_PIN: 1})
    data = deform_vivi(vivi_data, {HAIR_PIN: True})
    model = validate_model(data)
    base = validate_model(vivi_data)
    assert model.complexity["vertices"] - base.complexity["vertices"] == 11
    assert model.complexity["triangles"] - base.complexity["triangles"] == 10
    assert model.complexity["textures"] == base.complexity["textures"]
    json_size = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20:20 + json_size])
    head = doc["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"]["head"]["node"]
    pin = doc["nodes"][doc["nodes"][head]["children"][-1]]
    assert pin["name"] == "Star hair pin" and pin["mesh"] == len(doc["meshes"]) - 1
    gem = validate_model(deform_vivi(vivi_data, {GEM_PIN: True}))
    assert gem.complexity["triangles"] - base.complexity["triangles"] == 4
    with pytest.raises(ValueError, match="one accessory"):
        parameters({GEM_PIN: True, HAIR_PIN: True})


def test_style_derivatives_change_only_the_target_mesh_streams(vivi_data):
    def split(data):
        size = struct.unpack_from("<I", data, 12)[0]
        return json.loads(data[20:20 + size]), memoryview(data)[28 + size:]

    base, binary = split(vivi_data)
    data = deform_vivi(vivi_data, {"hair_style": "cropped_bob", "outfit": "flared_dress"})
    assert validate_model(data).capabilities == validate_model(vivi_data).capabilities
    styled, new_binary = split(data)
    assert styled["skins"] == base["skins"]
    assert styled["extensions"] == base["extensions"]
    assert styled["images"] == base["images"]
    allowed = set()
    for mesh_id, mesh in enumerate(base["meshes"]):
        for primitive in mesh["primitives"]:
            if mesh_id == 2 or (mesh_id == 1 and primitive["material"] == 10):
                for attr in ("POSITION", "NORMAL"):
                    accessor = base["accessors"][primitive["attributes"][attr]]
                    allowed.add(accessor["bufferView"])
    changed = set()
    for index, view in enumerate(base["bufferViews"]):
        offset = view.get("byteOffset", 0)
        window = slice(offset, offset + view["byteLength"])
        if binary[window] != new_binary[window]:
            changed.add(index)
    assert changed and changed <= allowed
    assert len(changed) > 2


def test_leg_length_changes_bone_spacing_and_compensates_inverse_bind(vivi_data):
    def inspect(data):
        size = struct.unpack_from("<I", data, 12)[0]
        doc = json.loads(data[20:20 + size])
        bones = doc["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"]
        hip = bones["hips"]["node"]
        leg = bones["leftLowerLeg"]["node"]
        skin = doc["skins"][1]
        accessor = doc["accessors"][skin["inverseBindMatrices"]]
        view = doc["bufferViews"][accessor["bufferView"]]
        offset = 28 + size + view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        row = np.frombuffer(data, "<f4", offset=offset, count=accessor["count"] * 16).reshape(-1, 16)
        return doc["nodes"][hip]["translation"][1], doc["nodes"][leg]["translation"][1], row[skin["joints"].index(hip)]

    base_hip, base_leg, base_bind = inspect(vivi_data)
    for length in (-1, 1):
        data = deform_vivi(vivi_data, {"leg_length": length, "outfit": "flared_dress"})
        validate_model(data)
        hip, leg, bind = inspect(data)
        assert hip - base_hip == pytest.approx(.05 * length)
        assert (leg - base_leg) * length < -.01
        np.testing.assert_allclose(bind[12:15] - base_bind[12:15],
                                   -.05 * length * base_bind[4:7], atol=1e-7)


@pytest.mark.parametrize(("key", "bone", "axis"), [
    ("torso_length", "spine", 1),
    ("shoulder_width", "leftUpperArm", 0),
    ("arm_length", "leftLowerArm", 0),
])
def test_body_controls_change_the_intended_bind_spacing(vivi_data, key, bone, axis):
    def spacing(data):
        size = struct.unpack_from("<I", data, 12)[0]
        doc = json.loads(data[20:20 + size])
        joint = doc["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"][bone]["node"]
        return doc["nodes"][joint]["translation"][axis]

    baseline = spacing(vivi_data)
    endpoints = []
    for value in (-1, 1):
        model = deform_vivi(vivi_data, {key: value, "outfit": "flared_dress"})
        validate_model(model)
        endpoints.append(spacing(model))
    assert min(endpoints) < baseline < max(endpoints)


def test_overall_scale_applies_to_the_shared_scene_root(vivi_data):
    for value in (-1, 1):
        model = deform_vivi(vivi_data, {"body_scale": value})
        validate_model(model)
        size = struct.unpack_from("<I", model, 12)[0]
        doc = json.loads(model[20:20 + size])
        root, = doc["scenes"][0]["nodes"]
        assert doc["nodes"][root]["scale"] == [1 + value * .08] * 3
        original_size = struct.unpack_from("<I", vivi_data, 12)[0]
        assert model[28 + size:] == vivi_data[28 + original_size:]


@pytest.mark.parametrize(("makeup", "centres", "v", "rx", "ry"), [
    (BLUSH, (.332, .668), .645, 48, 34),
    ("lipstick", (.5,), .752, 41, 19),
    ("eyeshadow", (.354, .646), .477, 44, 18),
])
def test_makeup_only_changes_the_selected_region_of_existing_atlas(vivi_data, makeup, centres, v, rx, ry):
    from amane.desktop import app  # noqa: F401  Load the pinned Qt DLLs first.
    from PySide6.QtGui import QImage

    def images(payload):
        json_size = struct.unpack_from("<I", payload, 12)[0]
        doc = json.loads(payload[20:20 + json_size])
        for image in doc["images"]:
            view = doc["bufferViews"][image["bufferView"]]
            start = 28 + json_size + view.get("byteOffset", 0)
            yield payload[start:start + view["byteLength"]]

    assert deform_vivi(vivi_data, {makeup: 0}) is vivi_data
    with pytest.raises(ValueError, match="intensity"):
        parameters({makeup: -1})
    data = deform_vivi(vivi_data, {makeup: 1})
    before_counts = dict(validate_model(vivi_data).complexity)
    after_counts = dict(validate_model(data).complexity)
    assert 0 < after_counts.pop("bytes") - before_counts.pop("bytes") < 512 * 1024
    assert after_counts == before_counts
    originals, derived = list(images(vivi_data)), list(images(data))
    assert [i for i, pair in enumerate(zip(originals, derived, strict=True)) if pair[0] != pair[1]] == [8]
    atlas = QImage.fromData(derived[8])
    assert (atlas.dotsPerMeterX(), atlas.dotsPerMeterY()) == (3780, 3780)

    def pixels(png):
        image = QImage.fromData(png).convertToFormat(QImage.Format.Format_RGBA8888)
        return np.frombuffer(image.constBits(), dtype=np.uint8).copy().reshape((1024, 1024, 4))

    before, after = pixels(originals[8]), pixels(derived[8])
    changed = np.any(before != after, axis=2)
    allowed = np.zeros(changed.shape, dtype=bool)
    y = round(v * 1024)
    for u in centres:
        x = round(u * 1024)
        allowed[y-ry:y+ry+1, x-rx:x+rx+1] = True
    assert changed.sum() > 1000 and not np.any(changed & ~allowed)
    np.testing.assert_array_equal(before[..., 3], after[..., 3])


def test_shared_creator_profiles_restore_duplicate_and_remove(vivi_data, tmp_path):
    from amane.avatar.character_store import CharacterStore, VIVI_MODEL_PATH

    store = CharacterStore(tmp_path / "characters")
    combined = {"face_width": 0.8, BLUSH: 0.45, HAIR_PIN: True}
    first = store.add_vivi(vivi_data, combined, "Wide")
    second = store.add_vivi(vivi_data, {"jaw_width": -0.6}, "Narrow")
    assert first["id"] != second["id"]
    assert first["model_sha256"] != second["model_sha256"]
    shared = store.root / VIVI_MODEL_PATH
    assert shared.read_bytes() == vivi_data
    restarted = CharacterStore(store.root)
    assert restarted.load(first["id"]).data == deform_vivi(vivi_data, combined)
    restarted.rename(first["id"], "Wide renamed")
    duplicate = restarted.duplicate(first["id"])
    assert duplicate["appearance_parameters"] == first["appearance_parameters"]
    assert restarted.load(duplicate["id"]).sha256 == first["model_sha256"]
    restarted.remove(first["id"])
    assert restarted.load(second["id"]).sha256 == second["model_sha256"]
    assert shared.read_bytes() == vivi_data
    assert list(store.root.rglob("*.vrm")) == [shared]


@pytest.mark.parametrize(("key", "expected_indices"), [
    ("hair_colour", [12, 13, 14, 15]),
    ("iris_colour", [5]),
    ("skin_tone", [7, 9]),
    ("eyebrow_colour", [4]),
    ("clothing_colour", [10]),
])
def test_colour_is_confined_to_the_named_material(vivi_data, key, expected_indices):
    import json

    def document(payload):
        size = struct.unpack_from("<I", payload, 12)[0]
        return json.loads(payload[20:20 + size]), payload[28 + size:]

    original, baseline_binary = document(vivi_data)
    coloured = deform_vivi(vivi_data, {key: "#70F080"})
    updated, binary = document(coloured)
    assert binary == baseline_binary
    changed = [i for i, (first, second) in enumerate(zip(original["materials"], updated["materials"], strict=True))
               if first != second]
    assert changed == expected_indices
    for index in changed:
        before, after = (doc["materials"][index]["pbrMetallicRoughness"]["baseColorFactor"][3]
                         for doc in (original, updated))
        assert after == before
    validate_model(coloured)


def test_each_vowel_has_an_independent_nonzero_position_delta(vivi_data):
    import json

    payload = deform_vivi(vivi_data, {"jaw_width": .8, "chin_shape": -.6})
    size = struct.unpack_from("<I", payload, 12)[0]
    doc = json.loads(payload[20:20 + size])
    expressions = doc["extensions"]["VRMC_vrm"]["expressions"]["preset"]
    samples = []
    for vowel in ("aa", "ih", "ou", "ee", "oh"):
        bind, = expressions[vowel]["morphTargetBinds"]
        primitive = doc["meshes"][doc["nodes"][bind["node"]]["mesh"]]["primitives"][0]
        accessor = doc["accessors"][primitive["targets"][bind["index"]]["POSITION"]]
        view = doc["bufferViews"][accessor["bufferView"]]
        delta = np.frombuffer(payload, "<f4", offset=28 + size + view.get("byteOffset", 0),
                              count=accessor["count"] * 3)
        assert np.max(abs(delta)) > .001
        samples.append(delta.tobytes())
    assert len(set(samples)) == 5


@pytest.mark.parametrize("direction", [-1, 1])
def test_eye_spacing_moves_pivots_and_compensates_bind_matrices(vivi_data, direction):
    import json

    def split(payload):
        length = struct.unpack_from("<I", payload, 12)[0]
        return json.loads(payload[20:20 + length]), memoryview(payload)[28 + length:]

    neutral_doc, neutral_bin = split(vivi_data)
    result = deform_vivi(vivi_data, {"eye_spacing": direction})
    doc, binary = split(result)
    validate_model(result)
    for parent, child, expected in ((21, 22, -direction * .0025), (23, 24, direction * .0025)):
        assert doc["nodes"][parent]["translation"][0] - neutral_doc["nodes"][parent]["translation"][0] == pytest.approx(expected)
        assert doc["nodes"][child] == neutral_doc["nodes"][child]
        for skin in doc["skins"]:
            if parent not in skin["joints"] and child not in skin["joints"]:
                continue
            accessor = doc["accessors"][skin["inverseBindMatrices"]]
            view = doc["bufferViews"][accessor["bufferView"]]
            offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
            count = accessor["count"] * 16
            neutral = np.frombuffer(neutral_bin, "<f4", count=count, offset=offset).reshape(-1, 16)
            changed = np.frombuffer(binary, "<f4", count=count, offset=offset).reshape(-1, 16)
            for joint in (parent, child):
                if joint in skin["joints"]:
                    row = skin["joints"].index(joint)
                    assert changed[row, 12] - neutral[row, 12] == pytest.approx(-expected, abs=2e-8)
                    np.testing.assert_array_equal(changed[row, :12], neutral[row, :12])


def test_correcting_portrait_jaw_changes_renderable_vertex_bytes(vivi_data):
    import json

    from amane.avatar.anime_landmarks import appearance_from_points

    points = np.zeros((28, 2))
    points[:5] = [[114, 294], [150, 386], [256, 448], [361, 386], [396, 294]]
    points[[11, 13, 17, 19]] = [[138, 285], [206, 275], [306, 275], [373, 285]]

    def face_positions(payload):
        length = struct.unpack_from("<I", payload, 12)[0]
        doc = json.loads(payload[20:20 + length])
        skin = doc["meshes"][0]["primitives"][7]
        accessor = doc["accessors"][skin["attributes"]["POSITION"]]
        view = doc["bufferViews"][accessor["bufferView"]]
        return np.frombuffer(payload, "<f4", count=accessor["count"] * 3,
                             offset=28 + length + view.get("byteOffset", 0)
                             + accessor.get("byteOffset", 0)).copy()

    before = face_positions(deform_vivi(vivi_data, appearance_from_points(points)))
    points[1, 0] -= 12
    points[3, 0] += 12
    after = face_positions(deform_vivi(vivi_data, appearance_from_points(points)))
    assert np.max(np.abs(before - after)) > .001
