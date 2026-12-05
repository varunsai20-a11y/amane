"""Bounded, self-contained VRM 1.0 assets for the desktop renderer."""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct

MAX_FILE = 24 * 1024 * 1024
SEED_SHA256 = "624d0d554bc205bbdc33e22a68a2c3c20edebb3e573011ead8878a65e5329b23"
SUPPORTED = {
    "VRMC_vrm", "VRMC_springBone", "VRMC_materials_mtoon", "VRMC_node_constraint",
    "KHR_materials_unlit", "KHR_texture_transform", "KHR_materials_emissive_strength",
}
REQUIRED_BONES = {
    "hips", "spine", "head",
    *(side + limb for side in ("left", "right") for limb in
      ("UpperLeg", "LowerLeg", "Foot", "UpperArm", "LowerArm", "Hand")),
}
COMPONENTS = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
SHAPES = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


@dataclass(frozen=True)
class ValidatedModel:
    data: bytes
    sha256: str
    metadata: dict
    capabilities: dict
    complexity: dict

    def thumbnail(self) -> bytes | None:
        index = self.metadata.get("thumbnailImage")
        if index is None:
            return None
        end = 20 + struct.unpack_from("<I", self.data, 12)[0]
        doc = json.loads(self.data[20:end])
        view = doc["bufferViews"][doc["images"][index]["bufferView"]]
        start = end + 8 + view.get("byteOffset", 0)
        return self.data[start:start + view["byteLength"]]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, low, high):
    require(type(value) is int and low <= value <= high, "Invalid VRM integer or resource limit exceeded.")
    return value


def item(values, index):
    return values[integer(index, 0, len(values) - 1)]


def scan_document(document):
    pending = [(document, 0)]
    while pending:
        obj, depth = pending.pop()
        require(depth <= 48, "VRM document is too deeply nested.")
        if isinstance(obj, dict):
            require("uri" not in obj, "External or inline URI resources are unsupported.")
            require(not obj.keys() & {"__proto__", "constructor", "prototype"},
                    "Unsafe property name in VRM JSON.")
            if "extensions" in obj:
                require(isinstance(obj["extensions"], dict) and obj["extensions"].keys() <= SUPPORTED,
                        "Unsupported VRM extension.")
            pending.extend((value, depth + 1) for value in obj.values())
        elif isinstance(obj, list):
            pending.extend((value, depth + 1) for value in obj)
        elif isinstance(obj, float):
            require(math.isfinite(obj), "Non-finite VRM JSON number.")


def image_dimensions(payload, mime="image/png", remaining_pixels=16 * 1024 * 1024):
    from PySide6.QtCore import QBuffer, QIODevice
    from PySide6.QtGui import QImageReader

    if mime == "image/png":
        require(len(payload) >= 33 and payload[:16] == b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR",
                "Invalid embedded PNG header.")
        format_name = b"png"
    else:
        require(mime == "image/jpeg", "Only embedded PNG and JPEG textures are supported.")
        require(payload.startswith(b"\xff\xd8\xff"), "Invalid embedded JPEG header.")
        format_name = b"jpeg"
    buffer = QBuffer()
    buffer.setData(payload)
    buffer.open(QIODevice.OpenModeFlag.ReadOnly)
    reader = QImageReader(buffer, format_name)
    reader.setAutoDetectImageFormat(False)
    size = reader.size()
    width, height = integer(size.width(), 1, 2048), integer(size.height(), 1, 2048)
    require(width * height <= remaining_pixels, "Decoded texture pixel budget exceeded.")
    image = reader.read()
    require(not image.isNull() and image.size() == size, "Invalid embedded texture data.")
    return width, height


def read_model(path: Path, *, expected_sha256: str | None = None) -> ValidatedModel:
    """Read at most one bounded file, then validate the exact bytes that will be served."""
    if path.suffix.lower() != ".vrm":
        raise ValueError("Expected a .vrm file.")
    with path.open("rb") as source:
        data = source.read(MAX_FILE + 1)
    if expected_sha256 is not None:
        require(hashlib.sha256(data).hexdigest() == expected_sha256, "The approved VRM checksum does not match.")
    try:
        return validate_model(data)
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError, OSError,
            SyntaxError, struct.error, RecursionError) as exc:
        raise ValueError("Malformed VRM or embedded texture.") from exc


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def check_texture_references(material, textures):
    for key, value in material.items():
        if not isinstance(value, dict):
            continue
        if key.endswith("Texture"):
            item(textures, value["index"])
            integer(value.get("texCoord", 0), 0, 3)
        check_texture_references(value, textures)


def check_rig_extensions(doc, nodes):
    constraints = {}
    for index, node in enumerate(nodes):
        extension = node.get("extensions", {}).get("VRMC_node_constraint")
        if extension is None:
            continue
        constraint = extension["constraint"]
        require(extension["specVersion"] == "1.0" and len(constraint) == 1
                and constraint.keys() <= {"roll", "aim", "rotation"}, "Unsupported node constraint.")
        binding = next(iter(constraint.values()))
        constraints[index] = integer(binding["source"], 0, len(nodes) - 1)
        weight = binding.get("weight", 1)
        require(type(weight) in (int, float) and 0 <= weight <= 1, "Invalid constraint weight.")
    for node in constraints:
        seen = set()
        while node in constraints:
            require(node not in seen, "Cyclic VRM node constraints.")
            seen.add(node)
            node = constraints[node]
    spring = doc["extensions"].get("VRMC_springBone")
    if spring is None:
        return
    require(spring["specVersion"] == "1.0", "Unsupported spring-bone version.")
    colliders, groups = spring.get("colliders", []), spring.get("colliderGroups", [])
    chains = spring.get("springs", [])
    for array in (colliders, groups, chains):
        integer(len(array), 0, 128)
    for collider in colliders:
        item(nodes, collider["node"])
        require(len(collider["shape"]) == 1 and collider["shape"].keys() <= {"sphere", "capsule"},
                "Unsupported spring collider.")
    for group in groups:
        integer(len(group["colliders"]), 1, 128)
        for index in group["colliders"]:
            item(colliders, index)
    joint_count = 0
    for chain in chains:
        joints = chain["joints"]
        joint_count += len(joints)
        integer(joint_count, 1, 512)
        require(bool(joints) and len({joint["node"] for joint in joints}) == len(joints),
                "Invalid spring joints.")
        for joint in joints:
            item(nodes, joint["node"])
        for index in chain.get("colliderGroups", []):
            item(groups, index)
        if "center" in chain:
            item(nodes, chain["center"])


def validate_model(data: bytes) -> ValidatedModel:
    try:
        return _validate_model(data)
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError,
            SyntaxError, struct.error, RecursionError) as exc:
        raise ValueError("Malformed VRM structure or embedded texture.") from exc


def _validate_model(data: bytes) -> ValidatedModel:
    require(28 <= len(data) <= MAX_FILE, "VRM file exceeds the size limit or is truncated.")
    magic, version, length, json_size, json_tag = struct.unpack_from("<4sIII4s", data)
    require((magic, version, length, json_tag) == (b"glTF", 2, len(data), b"JSON"),
            "Invalid GLB 2.0 header.")
    end = 20 + integer(json_size, 4, min(len(data) - 28, 2 * 1024 * 1024))
    binary_size, binary_tag = struct.unpack_from("<I4s", data, end)
    require(json_size % 4 == binary_size % 4 == 0 and binary_tag == b"BIN\0"
            and end + 8 + binary_size == len(data), "Invalid GLB chunk layout.")
    doc = json.loads(data[20:end].decode("utf-8"), object_pairs_hook=unique_object,
                     parse_constant=lambda value: float("nan"))
    scan_document(doc)
    require(doc["asset"]["version"] == "2.0", "Expected glTF 2.0.")
    require(set(doc.get("extensionsUsed", [])) <= SUPPORTED
            and set(doc.get("extensionsRequired", [])) <= SUPPORTED, "Unsupported glTF extension.")
    require("VRMC_vrm" in doc.get("extensions", {}), "Only VRM 1.0 is supported.")
    vrm = doc["extensions"]["VRMC_vrm"]
    require(vrm["specVersion"] == "1.0", "Only VRM 1.0 is supported.")
    metadata = vrm["meta"]
    require(isinstance(metadata["name"], str) and 0 < len(metadata["name"]) <= 200
            and isinstance(metadata["authors"], list) and 0 < len(metadata["authors"]) <= 16
            and all(isinstance(author, str) and 0 < len(author) <= 200 for author in metadata["authors"]),
            "Invalid VRM attribution metadata.")
    require(isinstance(metadata.get("licenseUrl"), str) and 0 < len(metadata["licenseUrl"]) <= 2048,
            "Invalid VRM license metadata.")
    if "thumbnailImage" in metadata:
        item(doc.get("images", []), metadata["thumbnailImage"])
    require(len(doc["buffers"]) == 1, "Only one embedded GLB buffer is supported.")
    logical_size = integer(doc["buffers"][0]["byteLength"], max(1, binary_size - 3), binary_size)
    binary = memoryview(data)[end + 8:end + 8 + logical_size]
    views = doc.get("bufferViews", [])
    integer(len(views), 1, 2048)
    for view in views:
        integer(view["buffer"], 0, 0)
        offset = integer(view.get("byteOffset", 0), 0, logical_size)
        integer(view["byteLength"], 1, logical_size - offset)

    accessors = doc.get("accessors", [])
    integer(len(accessors), 1, 2048)
    total_elements = 0
    for accessor in accessors:
        count = integer(accessor["count"], 1, 900_000)
        component = COMPONENTS[accessor["componentType"]]
        element = component * SHAPES[accessor["type"]]
        total_elements += count * element
        if "bufferView" in accessor:
            view = item(views, accessor["bufferView"])
            offset = integer(accessor.get("byteOffset", 0), 0, view["byteLength"])
            stride = integer(view.get("byteStride", element), element, 252)
            require(stride % component == 0 and (view.get("byteOffset", 0) + offset) % component == 0
                    and offset + (count - 1) * stride + element <= view["byteLength"],
                    "Accessor exceeds its buffer view or is misaligned.")
        else:
            require("sparse" in accessor and not accessor.get("byteOffset"), "Accessor has no buffer.")
        if "sparse" in accessor:
            sparse = accessor["sparse"]
            require(accessor["type"] == "VEC3" and accessor["componentType"] == 5126,
                    "Only sparse floating-point VEC3 accessors are supported.")
            size = integer(sparse["count"], 1, count)
            formats = {5121: "<B", 5123: "<H", 5125: "<I"}
            fmt = formats[sparse["indices"]["componentType"]]
            width = struct.calcsize(fmt)
            offsets = []
            for binding, unit, alignment in ((sparse["indices"], width, width),
                                              (sparse["values"], element, component)):
                view = item(views, binding["bufferView"])
                offset = integer(binding.get("byteOffset", 0), 0, view["byteLength"] - size * unit)
                start = view.get("byteOffset", 0) + offset
                require("byteStride" not in view and start % alignment == 0, "Invalid sparse buffer view.")
                offsets.append(start)
            previous = -1
            for (index,) in struct.iter_unpack(fmt, binary[offsets[0]:offsets[0] + size * width]):
                require(previous < index < count, "Invalid sparse accessor index order or range.")
                previous = index
    integer(total_elements, 1, 96 * 1024 * 1024)

    nodes, meshes = doc["nodes"], doc["meshes"]
    integer(len(nodes), 1, 384)
    check_rig_extensions(doc, nodes)
    integer(len(meshes), 1, 96)
    scenes = doc["scenes"]
    require(len(scenes) == 1, "Expected one character scene.")
    integer(doc.get("scene", 0), 0, 0)
    parents = {}
    for parent, node in enumerate(nodes):
        for key, dimension in (("translation", 3), ("rotation", 4), ("scale", 3), ("matrix", 16)):
            if key in node:
                values = node[key]
                require(isinstance(values, list) and len(values) == dimension and all(
                    type(value) in (int, float) and abs(value) <= 10_000 for value in values
                ), "Invalid node transform.")
        require("matrix" not in node or not node.keys() & {"translation", "rotation", "scale"},
                "Node matrix and decomposed transforms cannot coexist.")
        for child in node.get("children", []):
            integer(child, 0, len(nodes) - 1)
            require(child not in parents, "GLB node has multiple parents.")
            parents[child] = parent
    for node in parents:
        seen = set()
        while node in parents:
            require(node not in seen, "GLB node hierarchy contains a cycle.")
            seen.add(node)
            node = parents[node]
    roots = scenes[0]["nodes"]
    require(len(roots) == len(set(roots)), "Duplicate scene roots.")
    require(all(integer(root, 0, len(nodes) - 1) not in parents for root in roots),
            "Scene root has a parent.")
    bones = vrm["humanoid"]["humanBones"]
    require(REQUIRED_BONES <= bones.keys(), "Required VRM humanoid bones are missing.")
    bone_indices = [integer(bone["node"], 0, len(nodes) - 1) for bone in bones.values()]
    require(len(set(bone_indices)) == len(bone_indices), "VRM humanoid bone nodes overlap.")
    skins = doc["skins"]
    integer(len(skins), 1, 24)
    for skin in skins:
        joints = skin["joints"]
        integer(len(joints), 1, 256)
        require(len(set(joints)) == len(joints), "Duplicate skin joint.")
        for joint in joints:
            item(nodes, joint)
        if "skeleton" in skin:
            item(nodes, skin["skeleton"])
        if "inverseBindMatrices" in skin:
            matrices = item(accessors, skin["inverseBindMatrices"])
            require(matrices["type"] == "MAT4" and matrices["componentType"] == 5126
                    and matrices["count"] == len(joints), "Invalid inverse bind matrices.")
    skinned = [node for node in nodes if "skin" in node]
    require(bool(skinned), "No skinned humanoid mesh.")
    for node in skinned:
        item(skins, node["skin"])
        item(meshes, node["mesh"])
    instances = [integer(node["mesh"], 0, len(meshes) - 1) for node in nodes if "mesh" in node]
    integer(len(instances), 1, 96)
    vertices = triangles = primitives = 0
    morph_values = 0
    morphs = []
    materials = doc.get("materials", [])
    integer(len(materials), 0, 48)
    for mesh_index in instances:
        mesh = meshes[mesh_index]
        for primitive in mesh["primitives"]:
            require(primitive.get("mode", 4) == 4, "Only triangle meshes are supported.")
            primitives += 1
            integer(primitives, 1, 128)
            position = item(accessors, primitive["attributes"]["POSITION"])
            require(position["type"] == "VEC3" and position["componentType"] == 5126,
                    "Invalid position accessor.")
            count = position["count"]
            vertices += count
            integer(vertices, 1, 150_000)
            indices = count
            if "indices" in primitive:
                index = item(accessors, primitive["indices"])
                require(index["type"] == "SCALAR" and index["componentType"] in (5121, 5123, 5125),
                        "Invalid indices accessor.")
                view = item(views, index["bufferView"])
                width = COMPONENTS[index["componentType"]]
                require("byteStride" not in view, "Strided indices are unsupported.")
                start = view.get("byteOffset", 0) + index.get("byteOffset", 0)
                indices = index["count"]
                integer(triangles + indices // 3, 0, 200_000)
                values = binary[start:start + indices * width]
                require(all(value < count for (value,) in struct.iter_unpack({1: "<B", 2: "<H", 4: "<I"}[width], values)),
                        "Index exceeds vertex count.")
            require(indices % 3 == 0, "Incomplete mesh triangle.")
            triangles += indices // 3
            integer(triangles, 0, 200_000)
            if "material" in primitive:
                item(materials, primitive["material"])
            targets = primitive.get("targets", [])
            integer(len(targets), 0, 96)
            morph_values += count * sum(len(target) for target in targets)
            integer(morph_values, 0, 8_000_000)
            for target in targets:
                require(target.keys() <= {"POSITION", "NORMAL", "TANGENT"}, "Unsupported morph attribute.")
                for index in target.values():
                    accessor = item(accessors, index)
                    require(accessor["type"] == "VEC3" and accessor["componentType"] == 5126,
                            "Invalid morph accessor.")
            attributes = [primitive["attributes"], *targets]
            for semantic, accessor_index in primitive["attributes"].items():
                attribute = item(accessors, accessor_index)
                if semantic.startswith("JOINTS_"):
                    require(attribute["type"] == "VEC4" and attribute["componentType"] in (5121, 5123)
                            and not attribute.get("normalized", False)
                            and "WEIGHTS_" + semantic[7:] in primitive["attributes"],
                            "Invalid skin joint attribute.")
                elif semantic.startswith("WEIGHTS_"):
                    require(attribute["type"] == "VEC4"
                            and (attribute["componentType"] == 5126 or (
                                attribute["componentType"] in (5121, 5123) and attribute.get("normalized") is True
                            )) and "JOINTS_" + semantic[8:] in primitive["attributes"],
                            "Invalid skin weight attribute.")
            require(all(item(accessors, index)["count"] == count
                        for group in attributes for index in group.values()), "Vertex attribute count mismatch.")
            if targets:
                morphs.append({"mesh": mesh_index, "count": len(targets)})
    integer(vertices, 1, 150_000)
    integer(triangles, 1, 200_000)
    images = doc.get("images", [])
    integer(len(images), 0, 24)
    dimensions = []
    remaining = 16 * 1024 * 1024
    for image in images:
        require(image["mimeType"] in ("image/png", "image/jpeg"), "Only embedded PNG and JPEG textures are supported.")
        view = item(views, image["bufferView"])
        start = view.get("byteOffset", 0)
        size = integer(view["byteLength"], 1, 5 * 1024 * 1024)
        width, height = image_dimensions(bytes(binary[start:start + size]), image["mimeType"], remaining)
        dimensions.append((width, height))
        remaining -= width * height
    textures = doc.get("textures", [])
    integer(len(textures), 0, 32)
    for texture in textures:
        item(images, texture["source"])
        if "sampler" in texture:
            item(doc.get("samplers", []), texture["sampler"])
    for material in materials:
        check_texture_references(material, textures)
    require(not doc.get("animations"), "Embedded animations are outside the initial VRM runtime.")
    expressions = vrm.get("expressions", {})
    for group in ("preset", "custom"):
        entries = expressions.get(group, {})
        integer(len(entries), 0, 128)
        for expression in entries.values():
            for binding in expression.get("morphTargetBinds", []):
                mesh = item(meshes, item(nodes, binding["node"])["mesh"])
                require(any(integer(binding["index"], 0, 95) < len(p.get("targets", []))
                            for p in mesh["primitives"]), "Invalid expression morph binding.")
                weight = binding["weight"]
                require(type(weight) in (float, int) and 0 <= weight <= 1, "Invalid expression weight.")
            for key in ("materialColorBinds", "textureTransformBinds"):
                for binding in expression.get(key, []):
                    item(materials, binding["material"])
    presets = sorted(expressions.get("preset", {}))
    capabilities = {
        "humanoid_bones": sorted(bones),
        "expression_presets": presets,
        "custom_expressions": sorted(expressions.get("custom", {})),
        "morph_targets": morphs,
        "blink": sorted(set(presets) & {"blink", "blinkLeft", "blinkRight"}),
        "mouth": sorted(set(presets) & {"aa", "ih", "ou", "ee", "oh"}),
        "materials": [{"name": m.get("name"), "properties": sorted(m),
                       "mtoon": sorted(m.get("extensions", {}).get("VRMC_materials_mtoon", {}))}
                      for m in materials],
        "texture_sources": [texture["source"] for texture in textures],
        "spring_bones": "VRMC_springBone" in doc["extensions"],
        "constraints": sum("VRMC_node_constraint" in node.get("extensions", {}) for node in nodes),
        "appearance_controls": {},
    }
    complexity = {"vertices": vertices, "triangles": triangles, "materials": len(materials),
                  "textures": len(textures), "image_dimensions": dimensions, "bytes": len(data)}
    return ValidatedModel(data, hashlib.sha256(data).hexdigest(), metadata, capabilities, complexity)
