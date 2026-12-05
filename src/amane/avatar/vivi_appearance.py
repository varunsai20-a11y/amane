"""Persistent facial geometry for the exact, validated Vivi creator base."""
from dataclasses import dataclass
import hashlib
import json
import math
import re
import struct

import numpy as np


BASE_SHA256 = "2f19e543c7f74cf79b1e82e84d16b50189e3b24cf438ee9fc461fd5a8960c6e6"
SCHEMA_VERSION = 1
EYE_CONTROLS = ("eye_size", "eye_spacing", "brow_height")
HAIR_PIN = "star_hair_pin"
GEM_PIN = "gem_hair_pin"
ACCESSORIES = {HAIR_PIN: "Star hair pin", GEM_PIN: "Sapphire hair clip"}
BLUSH = "blush"
MAKEUP = {BLUSH: "Cheek blush", "lipstick": "Rose lip colour", "eyeshadow": "Plum eyeshadow"}
STYLES = {"hair_style": ("cropped_bob", "Cropped bob"), "outfit": ("flared_dress", "Flared midi dress")}
BODY_CONTROLS = {
    "leg_length": "Leg length", "body_scale": "Overall scale", "torso_length": "Torso length",
    "shoulder_width": "Shoulder width", "arm_length": "Arm length",
}


@dataclass(frozen=True)
class Control:
    label: str
    magnitude: float


CONTROLS = {
    "face_width": Control("Face width", 0.12),
    "jaw_width": Control("Jaw width", 0.16),
    "chin_shape": Control("Chin length", 0.009),
    "eye_size": Control("Eye size", 0.065),
    "eye_spacing": Control("Eye spacing", 0.0025),
    "mouth_width": Control("Mouth width", 0.055),
    "cheek_width": Control("Cheek fullness", 0.050),
    "chin_width": Control("Chin width", 0.045),
    "nose_width": Control("Nose width", 0.09),
    "nose_height": Control("Nose position", 0.0018),
    "brow_height": Control("Eyebrow height", 0.0024),
}
MATERIAL_TARGETS = {
    "hair_colour": ("Hair colour", (12, 13, 14, 15)),
    "iris_colour": ("Iris colour", (5,)),
    "skin_tone": ("Skin tint", (7, 9)),
    "eyebrow_colour": ("Eyebrow colour", (4,)),
    "clothing_colour": ("Dress colour", (10,)),
}


def manifest():
    return {
        "schema_version": SCHEMA_VERSION,
        "base_sha256": BASE_SHA256,
        "source": "https://hub.vroid.com/en/characters/945152946522067123/models/1622417912888236740",
        "source_license": "https://vroid.pixiv.help/hc/en-us/articles/360014900273",
        "parameters": {
            key: {"label": control.label, "minimum": -1, "maximum": 1, "default": 0,
                  "magnitude": control.magnitude}
            for key, control in CONTROLS.items()
        },
        "deformation": "Vivi face mesh, object-space position field and inverse-transpose normal field",
        "compatibility": "Exact migrated Vivi VRM 1.0 checksum required",
        "material_targets": {key: {"label": label, "indices": ids, "default": "#ffffff"}
                             for key, (label, ids) in MATERIAL_TARGETS.items()},
        "optional_parameter_defaults": "Missing numeric parameters default to zero.",
        "accessories": {key: {"label": label, "default": False, "author": "Amane",
                             "source": "Original procedural geometry", "attachment": "Vivi humanoid head",
                             "base_sha256": BASE_SHA256, "textures": 0}
                        for key, label in ACCESSORIES.items()},
        "makeup": {key: {"label": label, "minimum": 0, "maximum": 1, "default": 0}
                   for key, label in MAKEUP.items()},
        "styles": {key: {"id": identifier, "label": label, "compatible_base": BASE_SHA256,
                         "source": "Original local shaping of pixiv Vivi geometry",
                         "author": "Amane", "base_license": "CC0", "additional_textures": 0,
                         "skinning": "Existing Vivi skin weights and inverse binds"}
                   for key, (identifier, label) in STYLES.items()},
        "body": {
            "leg_length": {"label": "Leg length", "minimum": -1, "maximum": 1,
                           "default": 0, "maximum_metres": .05},
            "torso_length": {"label": "Torso length", "minimum": -1, "maximum": 1,
                             "default": 0, "maximum_metres": .025},
            "body_scale": {"label": "Overall scale", "minimum": -1, "maximum": 1,
                           "default": 0, "maximum_fraction": .08},
            "shoulder_width": {"label": "Shoulder width", "minimum": -1, "maximum": 1, "default": 0},
            "arm_length": {"label": "Arm length", "minimum": -1, "maximum": 1, "default": 0},
        },
    }


def parameters(values):
    if not isinstance(values, dict) or values.keys() - (
        CONTROLS.keys() | MATERIAL_TARGETS.keys() | MAKEUP.keys() | ACCESSORIES.keys()
        | STYLES.keys() | BODY_CONTROLS.keys()
    ):
        raise ValueError("Unknown or malformed Vivi appearance parameters")
    if all(values.get(key) for key in ACCESSORIES):
        raise ValueError("The hair clip attachment holds one accessory.")
    normalized = dict.fromkeys(CONTROLS, 0.0)
    for key, value in values.items():
        if key in STYLES:
            if value != STYLES[key][0]:
                raise ValueError(f"Unknown Vivi {key} selection.")
            normalized[key] = value
            continue
        if key in ACCESSORIES:
            if type(value) is not bool:
                raise ValueError(f"{ACCESSORIES[key]} requires an on or off setting.")
            if value:
                normalized[key] = True
            continue
        if key in MAKEUP:
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"{MAKEUP[key]} requires an intensity between zero and one.")
            if value:
                normalized[key] = float(value)
            continue
        if key in MATERIAL_TARGETS:
            if not isinstance(value, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
                raise ValueError(f"{key} requires an RGB colour.")
            if value.lower() != "#ffffff":
                normalized[key] = value.lower()
            continue
        if type(value) not in (int, float) or not -1 <= value <= 1 or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number between -1 and 1")
        if key in BODY_CONTROLS and value == 0:
            continue
        normalized[key] = float(value)
    return normalized


def _smooth(low, high, value):
    ramp = np.clip((value - low) / (high - low), 0, 1)
    return ramp * ramp * (3 - 2 * ramp)


def _field(points, values):
    x, y, z = points.T
    # The face faces -Z in mesh-local coordinates, before the scene-root rotation.
    # Restrict the field to the lower front face. All material primitives share
    # this field so coordinates duplicated across a material boundary stay joined.
    front = 1 - _smooth(-0.064, -0.035, z)
    lower = _smooth(1.164, 1.183, y)
    cheek = 1 - _smooth(1.217, 1.242, y)
    jaw = 1 - _smooth(1.190, 1.211, y)
    chin = (1 - _smooth(1.171, 1.193, y)) * (1 - _smooth(0.009, 0.038, np.abs(x)))
    dx = x * front * lower * (
        CONTROLS["face_width"].magnitude * values["face_width"] * cheek
        + CONTROLS["jaw_width"].magnitude * values["jaw_width"] * jaw
    )
    dy = -CONTROLS["chin_shape"].magnitude * values["chin_shape"] * front * lower * chin
    if values["eye_size"] or values["eye_spacing"]:
        sign = np.sign(x)
        eye_x, eye_y = x - sign * .041, y - 1.249
        radius = np.sqrt((eye_x / .035)**2 + (eye_y / .030)**2)
        eye_mask = ((1 - _smooth(.82, 1.60, radius)) * _smooth(.012, .032, -z)
                    * _smooth(.007, .022, np.abs(x)))
        eye_scale = CONTROLS["eye_size"].magnitude * values["eye_size"]
        dx += eye_mask * (eye_scale * eye_x + sign * _eye_shift(values))
        dy += eye_mask * eye_scale * eye_y
    if values["mouth_width"]:
        mouth = ((1 - _smooth(.018, .039, np.abs(x)))
                 * (1 - _smooth(.011, .023, np.abs(y - 1.198))))
        dx += x * front * mouth * CONTROLS["mouth_width"].magnitude * values["mouth_width"]
    # Each field falls to zero before the next feature and applies to the
    # posed endpoints as well as the neutral mesh, including shared seams.
    if values["cheek_width"]:
        cheek_region = (_smooth(.029, .046, np.abs(x))
                        * _smooth(1.203, 1.217, y) * (1 - _smooth(1.227, 1.242, y)))
        dx += x * front * cheek_region * CONTROLS["cheek_width"].magnitude * values["cheek_width"]
    if values["chin_width"]:
        chin_region = lower * chin
        dx += x * front * chin_region * CONTROLS["chin_width"].magnitude * values["chin_width"]
    if values["nose_width"] or values["nose_height"]:
        nose = ((1 - _smooth(.008, .019, np.abs(x)))
                * (1 - _smooth(.008, .021, np.abs(y - 1.223))) * front)
        dx += x * nose * CONTROLS["nose_width"].magnitude * values["nose_width"]
        dy += nose * CONTROLS["nose_height"].magnitude * values["nose_height"]
    dz = np.zeros(len(points))
    if values["brow_height"]:
        brow = (_smooth(.016, .032, np.abs(x)) * (1 - _smooth(.068, .086, np.abs(x)))
                * _smooth(1.263, 1.278, y) * (1 - _smooth(1.302, 1.320, y))
                * _smooth(.046, .066, -z))
        lift = brow * CONTROLS["brow_height"].magnitude * values["brow_height"]
        dy += lift
        dz -= .18 * lift
    return points + np.column_stack((dx, dy, dz))


def _eye_shift(values):
    return CONTROLS["eye_spacing"].magnitude * values["eye_spacing"]


def _move_eye_pivots(document, binary, shift):
    # The exact checksum-pinned rig has identity joint rotations in bind space.
    # Both the lids/eye white and the gaze joint are descendants of each EyeSet.
    translations = {21: -shift, 22: -shift, 23: shift, 24: shift}
    for index in (21, 23):
        document["nodes"][index]["translation"][0] += translations[index]
    adjusted = set()
    for skin in document["skins"]:
        index = skin["inverseBindMatrices"]
        accessor = document["accessors"][index]
        view = document["bufferViews"][accessor["bufferView"]]
        offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        matrices = np.frombuffer(binary, "<f4", offset=offset,
                                 count=accessor["count"] * 16).reshape(-1, 16)
        for row, joint in enumerate(skin["joints"]):
            if joint in translations and (index, row) not in adjusted:
                matrices[row, 12] -= translations[joint]
                adjusted.add((index, row))
        if any(joint in translations for joint in skin["joints"]):
            for key in ("min", "max"):
                accessor.pop(key, None)


def _normal_field(points, normals, values):
    step = 1e-5
    axes = np.eye(3) * step
    jacobian = np.stack([(_field(points + axis, values) - _field(points - axis, values)) / (2 * step)
                         for axis in axes], axis=-1)
    a, b, c = (jacobian[:, :, i] for i in range(3))
    cofactors = np.stack((np.cross(b, c), np.cross(c, a), np.cross(a, b)), axis=-1)
    if np.any(np.sum(a * cofactors[:, :, 0], axis=1) < 0.25):
        raise ValueError("Appearance would fold the facial deformation field")
    # The positive determinant cancels when normalizing the transformed normal.
    moved = np.sum(cofactors * normals[:, None, :], axis=2)
    length = np.linalg.norm(moved, axis=1, keepdims=True)
    return moved / np.maximum(length, 1e-12)


def _style_geometry(positions, normals, style):
    """Reshape a pinned mesh in bind space and transform its normals."""
    x, y, z = positions.T
    low, high, lift, flare = (
        (1.155, 1.277, .046, -.08) if style == "cropped_bob" else (.52, .84, .083, .34)
    )
    weight = 1 - _smooth(low, high, y)
    ramp = np.clip((y - low) / (high - low), 0, 1)
    derivative = -6 * ramp * (1 - ramp) / (high - low)
    scale = 1 + flare * weight
    ny = (normals[:, 1] - flare * derivative * (x * normals[:, 0] + z * normals[:, 2]) / scale)
    ny /= 1 + lift * derivative
    moved_normals = np.column_stack((normals[:, 0] / scale, ny, normals[:, 2] / scale))
    moved_normals /= np.maximum(np.linalg.norm(moved_normals, axis=1, keepdims=True), 1e-12)
    return np.column_stack((x * scale, y + lift * weight, z * scale)), moved_normals


def _vertical_proportions(document, binary, low, high, amount, array, write):
    """Move the pinned bind pose together with the skin and garment surfaces."""
    nodes = document["nodes"]
    hips = document["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"]["hips"]["node"]
    offsets = {}

    def move_joint(index, parent_y, parent_offset, upright):
        node = nodes[index]
        translation = node.get("translation", [0, 0, 0])
        y = parent_y + translation[1]
        offset = float(amount * _smooth(low, high, y))
        local_shift = offset - parent_offset
        if abs(local_shift) > 1e-10:
            if not upright:
                raise ValueError("Vivi vertical proportions require an upright bind frame.")
            node["translation"] = [translation[0], translation[1] + local_shift, translation[2]]
        offsets[index] = offset
        rotation = node.get("rotation", [0, 0, 0, 1])
        for child in node.get("children", ()):
            move_joint(child, y, offset, upright and abs(rotation[0]) + abs(rotation[2]) < 1e-8)

    move_joint(hips, 0, 0, True)
    for skin in document["skins"]:
        accessor = document["accessors"][skin["inverseBindMatrices"]]
        view = document["bufferViews"][accessor["bufferView"]]
        offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        matrices = np.frombuffer(binary, "<f4", offset=offset, count=accessor["count"] * 16).reshape(-1, 16)
        shifts = np.array([offsets.get(joint, 0) for joint in skin["joints"]])
        matrices[:, 12:15] -= matrices[:, 4:7] * shifts[:, None]
        accessor.pop("min", None)
        accessor.pop("max", None)

    for mesh in document["meshes"]:
        for primitive in mesh["primitives"]:
            position, normal = (primitive["attributes"][key] for key in ("POSITION", "NORMAL"))
            points = array(position).copy()
            y = points[:, 1]
            affected = np.any(y < high)
            if affected:
                if primitive.get("targets") or "TANGENT" in primitive["attributes"]:
                    raise ValueError("Unsupported morph or tangent in the Vivi vertical deformation region.")
                normals = array(normal).copy()
                ramp = np.clip((y - low) / (high - low), 0, 1)
                normals[:, 1] /= 1 + amount * (6 * ramp * (1 - ramp) / (high - low))
                normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
                write(normal, normals)
            points[:, 1] += amount * _smooth(low, high, y)
            write(position, points)


def _upper_body(document, binary, shoulders, arms, array, write):
    """Apply the same bind-space displacement to sleeves and arm joints."""
    def shift(x, y):
        mask = _smooth(.96, 1.03, y) * (1 - _smooth(1.12, 1.16, y))
        side = np.abs(x)
        return np.sign(x) * mask * (
            .012 * shoulders * _smooth(.018, .090, side)
            + .028 * arms * _smooth(.096, .450, side)
        )

    nodes = document["nodes"]
    offsets = {}

    def visit(index, parent_x, parent_y, parent_shift, upright):
        node = nodes[index]
        tx, ty, tz = node.get("translation", (0, 0, 0))
        x, y = parent_x + tx, parent_y + ty
        offset = float(shift(x, y))
        delta = offset - parent_shift
        if abs(delta) > 1e-10:
            if not upright:
                raise ValueError("Vivi upper-body controls require unrotated bind axes.")
            node["translation"] = [tx + delta, ty, tz]
        offsets[index] = offset
        rotation = node.get("rotation", (0, 0, 0, 1))
        for child in node.get("children", ()):
            visit(child, x, y, offset, upright and sum(map(abs, rotation[:3])) < 1e-8)

    hips = document["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"]["hips"]["node"]
    visit(hips, 0, 0, 0, True)
    for skin in document["skins"]:
        accessor = document["accessors"][skin["inverseBindMatrices"]]
        view = document["bufferViews"][accessor["bufferView"]]
        begin = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        matrices = np.frombuffer(binary, "<f4", offset=begin, count=accessor["count"] * 16).reshape(-1, 16)
        delta = np.array([offsets.get(joint, 0) for joint in skin["joints"]])
        matrices[:, 12:15] -= matrices[:, :3] * delta[:, None]
        accessor.pop("min", None)
        accessor.pop("max", None)

    for primitive in document["meshes"][1]["primitives"]:
        pos, normal = (primitive["attributes"][key] for key in ("POSITION", "NORMAL"))
        points = array(pos).copy()
        x, y = points[:, 0].copy(), points[:, 1]
        movement = shift(x, y)
        if not np.any(movement):
            continue
        if primitive.get("targets") or "TANGENT" in primitive["attributes"]:
            raise ValueError("Unsupported morph or tangent in the Vivi shoulder region.")
        step = 1e-5
        x_scale = 1 + (shift(x + step, y) - shift(x - step, y)) / (2 * step)
        shear = (shift(x, y + step) - shift(x, y - step)) / (2 * step)
        normals = array(normal).copy()
        normals[:, 0] /= x_scale
        normals[:, 1] -= shear * normals[:, 0]
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        points[:, 0] += movement
        write(pos, points)
        write(normal, normals)


def _attach_hair_pin(document, binary, key):
    # The exact Vivi bind pose has the head at y=1.19186, z=.00579
    # before the VRM scene's forward-axis rotation.
    head = document["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"]["head"]["node"]
    if key == HAIR_PIN:
        angles = np.linspace(-np.pi / 2, 3 * np.pi / 2, 10, endpoint=False)
        radii = np.tile([.018, .008], 5)
        outline = np.column_stack((radii * np.cos(angles), radii * np.sin(angles), np.zeros(10)))
        tip, colour, material_name = -.002, [1, .53, .07, 1], "Gold hair pin"
    else:
        outline = [[.012, 0, 0], [0, .022, 0], [-.012, 0, 0], [0, -.022, 0]]
        tip, colour, material_name = -.005, [.04, .28, .85, 1], "Sapphire hair clip"
    count = len(outline)
    positions = np.vstack(([0, 0, tip], outline)).astype("<f4")
    indices = np.array([[0, (i + 1) % count + 1, i + 1] for i in range(count)], dtype="<u2").ravel()

    def append_accessor(data, kind, component, target):
        view = len(document["bufferViews"])
        document["bufferViews"].append({
            "buffer": 0, "byteOffset": len(binary), "byteLength": data.nbytes, "target": target,
        })
        binary.extend(data.tobytes())
        accessor = len(document["accessors"])
        document["accessors"].append({
            "bufferView": view, "componentType": component, "count": len(data), "type": kind,
            "min": np.atleast_1d(data.min(axis=0)).tolist(), "max": np.atleast_1d(data.max(axis=0)).tolist(),
        })
        return accessor

    position = append_accessor(positions, "VEC3", 5126, 34962)
    normals = np.tile(np.array([0, 0, -1], dtype="<f4"), (len(positions), 1))
    normal = append_accessor(normals, "VEC3", 5126, 34962)
    index = append_accessor(indices, "SCALAR", 5123, 34963)
    material = len(document["materials"])
    document["materials"].append({
        "name": material_name, "doubleSided": True,
        "pbrMetallicRoughness": {"baseColorFactor": colour, "metallicFactor": .15,
                                 "roughnessFactor": .49},
    })
    mesh = len(document["meshes"])
    document["meshes"].append({"primitives": [{
        "attributes": {"POSITION": position, "NORMAL": normal}, "indices": index, "material": material,
    }]})
    document["nodes"][head]["children"].append(len(document["nodes"]))
    document["nodes"].append({"name": ACCESSORIES[key], "mesh": mesh,
                              "translation": [-.054, .137, -.107]})
    document["buffers"][0]["byteLength"] = len(binary)


def _paint_makeup(document, binary, values):
    from PySide6.QtCore import QBuffer, QIODevice
    from PySide6.QtGui import QImage

    # Both lighting textures reference this same facial atlas in the pinned
    # base. UV centres come from the left and right cheek vertices.
    view = document["bufferViews"][document["images"][8]["bufferView"]]
    start = view["byteOffset"]
    size = view["byteLength"]
    image = QImage.fromData(bytes(binary[start:start + size]), "PNG")
    if (image.width(), image.height()) != (1024, 1024):
        raise ValueError("The Vivi face atlas has unexpected dimensions.")
    image.convertTo(QImage.Format.Format_RGBA8888)
    # Qt otherwise writes the active screen's DPI into the PNG. Derivative
    # checksums must be identical during import and startup restoration.
    image.setDotsPerMeterX(3780)
    image.setDotsPerMeterY(3780)
    pixels = np.frombuffer(image.bits(), dtype=np.uint8).reshape((1024, 1024, 4))
    masks = {
        BLUSH: ((.332, .668), .645, 48, 34, (230, 104, 132), .54),
        "lipstick": ((.5,), .752, 41, 19, (168, 60, 91), .75),
        "eyeshadow": ((.354, .646), .477, 44, 18, (130, 79, 133), .60),
    }
    for key, (centres, v, rx, ry, colour, opacity) in masks.items():
        strength = values.get(key, 0)
        if not strength:
            continue
        tint = np.array(colour, dtype=np.float32)
        yy, xx = np.ogrid[-ry:ry+1, -rx:rx+1]
        radius_squared = (xx / rx)**2 + (yy / ry)**2
        alpha = (np.maximum(0, 1 - radius_squared)**2 * strength * opacity)[..., None]
        y = round(v * 1024)
        for u in centres:
            x = round(u * 1024)
            patch = pixels[y-ry:y+ry+1, x-rx:x+rx+1, :3]
            patch[:] = np.rint(patch + alpha * (tint - patch)).astype(np.uint8)
    output = QBuffer()
    # Qt's PNG quality controls lossless compression effort. This setting
    # keeps the atlas inside the model budget without a multi-second encode.
    if not output.open(QIODevice.OpenModeFlag.WriteOnly) or not image.save(output, "PNG", 60):
        raise ValueError("The derived face atlas could not be encoded.")
    encoded = bytes(output.data())
    # Preserve the old atlas bytes and every existing buffer view. The image
    # now resolves to exactly one atlas, so decoded texture usage is unchanged.
    document["images"][8]["bufferView"] = len(document["bufferViews"])
    document["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(encoded)})
    binary.extend(encoded)
    binary.extend(b"\x00" * (-len(encoded) % 4))
    document["buffers"][0]["byteLength"] = len(binary)


def deform_vivi(source, values):
    """Return derived GLB bytes suitable for unchanged VRM validation."""
    values = parameters(values)
    if hashlib.sha256(source).hexdigest() != BASE_SHA256:
        raise ValueError("Unsupported Vivi base checksum")
    if not any(values.values()):
        return source

    magic, version, length, json_size, json_tag = struct.unpack_from("<4sIII4s", source)
    end = 20 + json_size
    binary_size, binary_tag = struct.unpack_from("<I4s", source, end)
    document = json.loads(source[20:end])
    original_binary = memoryview(source)[end + 8:]
    geometry_edit = any(values[key] for key in CONTROLS)
    hair_pin = next((key for key in ACCESSORIES if values.get(key)), None)
    makeup = any(values.get(key) for key in MAKEUP)
    has_style = any(key in values for key in STYLES)
    leg_length = values.get("leg_length")
    torso_length = values.get("torso_length")
    shoulders, arms = (values.get(key, 0) for key in ("shoulder_width", "arm_length"))
    body_edit = leg_length or torso_length or shoulders or arms
    binary = bytearray(original_binary) if geometry_edit or hair_pin or makeup or has_style or body_edit else original_binary
    for key, (_, targets) in MATERIAL_TARGETS.items():
        if key not in values:
            continue
        colour = [int(values[key][offset:offset + 2], 16) / 255 for offset in (1, 3, 5)]
        tint = [value / 12.92 if value <= .04045 else ((value + .055) / 1.055) ** 2.4 for value in colour]
        for index in targets:
            material = document["materials"][index]
            pbr = material["pbrMetallicRoughness"]
            rgb = pbr["baseColorFactor"]
            pbr["baseColorFactor"] = [a*b for a, b in zip(rgb[:3], tint, strict=True)] + [rgb[3]]
            mtoon = material["extensions"]["VRMC_materials_mtoon"]
            mtoon["shadeColorFactor"] = [a*b for a, b in zip(mtoon["shadeColorFactor"], tint, strict=True)]

    def array(index):
        accessor = document["accessors"][index]
        view = document["bufferViews"][accessor["bufferView"]]
        if accessor["type"] != "VEC3" or accessor["componentType"] != 5126 or "byteStride" in view:
            raise ValueError("Unsupported Vivi face accessor")
        offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        return np.frombuffer(binary, "<f4", offset=offset, count=accessor["count"] * 3).reshape(-1, 3)

    def write(index, values):
        data = array(index)
        data[:] = values
        accessor = document["accessors"][index]
        accessor["min"] = data.min(axis=0).tolist()
        accessor["max"] = data.max(axis=0).tolist()

    if values["eye_spacing"]:
        _move_eye_pivots(document, binary, _eye_shift(values))
    primitives = document["meshes"][0]["primitives"] if geometry_edit else ()
    for primitive in primitives:
        attrs = primitive["attributes"]
        if "TANGENT" in attrs or any("TANGENT" in target for target in primitive["targets"]):
            raise ValueError("Vivi face tangent deformation is unsupported")
        positions = array(attrs["POSITION"]).astype(np.float64)
        normals = array(attrs["NORMAL"]).astype(np.float64)
        moved = _field(positions, values)
        moved_normals = _normal_field(positions, normals, values)
        # Zero expression streams can share an accessor across targets.
        # Read the source deltas before updating any backing arrays.
        targets = [(target, array(target["POSITION"]).astype(np.float64),
                    array(target["NORMAL"]).astype(np.float64)) for target in primitive["targets"]]
        for target, delta, normal_delta in targets:
            posed = positions + delta
            write(target["POSITION"], _field(posed, values) - moved)
            write(target["NORMAL"], _normal_field(posed, normals + normal_delta, values) - moved_normals)
        write(attrs["POSITION"], moved)
        write(attrs["NORMAL"], moved_normals)
    for key, mesh, material in (("hair_style", 2, None), ("outfit", 1, 10)):
        if key not in values:
            continue
        for primitive in document["meshes"][mesh]["primitives"]:
            if material is not None and primitive["material"] != material:
                continue
            attrs = primitive["attributes"]
            if "TANGENT" in attrs or primitive.get("targets"):
                raise ValueError("Unsupported Vivi hairstyle or outfit mesh.")
            position, normal = attrs["POSITION"], attrs["NORMAL"]
            moved, moved_normals = _style_geometry(array(position), array(normal), values[key])
            write(position, moved)
            write(normal, moved_normals)
    if shoulders or arms:
        _upper_body(document, binary, shoulders, arms, array, write)
    if leg_length:
        _vertical_proportions(document, binary, .14, .77, .05 * leg_length, array, write)
    if torso_length:
        shift = .05 * (leg_length or 0)
        _vertical_proportions(document, binary, .79 + shift, 1.13 + shift, .025 * torso_length, array, write)
    if "body_scale" in values:
        scene = document["scenes"][document.get("scene", 0)]
        root, = scene["nodes"]
        document["nodes"][root]["scale"] = [1 + .08 * values["body_scale"]] * 3
    if makeup:
        _paint_makeup(document, binary, values)
    if hair_pin:
        _attach_hair_pin(document, binary, hair_pin)
    binary_size = len(binary)

    encoded = json.dumps(document, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    encoded += b" " * (-len(encoded) % 4)
    return b"".join((struct.pack("<4sIII4s", magic, version, len(encoded) + len(binary) + 28,
                                 len(encoded), json_tag),
                     encoded, struct.pack("<I4s", binary_size, binary_tag), binary))
