"""Migrate the inspected Vivi legacy asset to an Amane VRM 1.0 candidate."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

from PIL import Image

from compact_vrm_geometry import compact, pack_glb, require, unpack_glb


VIVI_SHA256 = "aea824cc43a95dd022a57d460ed901534a45fc2ac195f26ffc4d0d5beb0d7911"
PRESETS = dict(a="aa", i="ih", u="ou", e="ee", o="oh", blink_l="blinkLeft",
               blink_r="blinkRight", joy="happy", fun="relaxed", sorrow="sad",
               angry="angry", neutral="neutral", blink="blink")
RANGES = ("HorizontalInner", "HorizontalOuter", "VerticalDown", "VerticalUp")


def vec(value):
    return [value[axis] for axis in "xyz"]


def springs(old, nodes):
    colliders, groups, chains = [], [], []
    for group in old["colliderGroups"]:
        ids = []
        for collider in group["colliders"]:
            ids.append(len(colliders))
            colliders.append({"node": group["node"], "shape": {"sphere": {
                "offset": vec(collider["offset"]), "radius": collider["radius"],
            }}})
        require(ids, "Empty legacy collider group")
        groups.append({"colliders": ids})

    def paths(index):
        children = nodes[index].get("children", [])
        if not children:
            yield [index]
        for child in children:
            for tail in paths(child):
                yield [index, *tail]

    for group in old["boneGroups"]:
        for root in group["bones"]:
            for path in paths(root):
                settings = {"hitRadius": group["hitRadius"], "stiffness": group["stiffiness"],
                            "gravityPower": group["gravityPower"], "gravityDir": vec(group["gravityDir"]),
                            "dragForce": group["dragForce"]}
                chain = {"name": group.get("comment", ""), "colliderGroups": group["colliderGroups"],
                         "joints": [dict(settings, node=index) for index in path]}
                if group["center"] >= 0:
                    chain["center"] = group["center"]
                chains.append(chain)
    return {"specVersion": "1.0", "colliders": colliders, "colliderGroups": groups, "springs": chains}


def translate_material(material, legacy):
    require(legacy["shader"] == "VRM/MToon", "Unsupported shader")
    material.pop("extensions", None)
    floats, vectors, textures = (legacy[k] for k in ("floatProperties", "vectorProperties", "textureProperties"))
    shade_shift = floats["_ShadeShift"]
    shade_toony = floats["_ShadeToony"]
    lo, hi = shade_shift, 1 - shade_toony * (1 - shade_shift)
    mtoon = {"specVersion": "1.0",
             "shadeColorFactor": vectors["_ShadeColor"][:3],
             "shadeMultiplyTexture": {"index": textures["_ShadeTexture"]},
             "shadingShiftFactor": -(hi + lo) / 2,
             "shadingToonyFactor": (2 - (hi - lo)) / 2,
             "giEqualizationFactor": floats["_IndirectLightIntensity"]}
    if floats["_OutlineWidthMode"] == 1:
        mtoon.update(outlineWidthMode="worldCoordinates", outlineWidthFactor=floats["_OutlineWidth"] * 0.01,
                     outlineColorFactor=vectors["_OutlineColor"][:3],
                     outlineLightingMixFactor=floats["_OutlineLightingMix"])
        if "_OutlineWidthTexture" in textures:
            mtoon["outlineWidthMultiplyTexture"] = {"index": textures["_OutlineWidthTexture"]}
    if textures["_SphereAdd"] != 2:
        mtoon["matcapTexture"] = {"index": textures["_SphereAdd"]}
    material["extensions"] = {"VRMC_materials_mtoon": mtoon}
    if material.get("emissiveTexture", {}).get("index") == 2:
        material["emissiveFactor"] = [0, 0, 0]
    if material.get("emissiveFactor") == [0, 0, 0]:
        material.pop("emissiveTexture", None)
    if material.get("normalTexture", {}).get("index") == 1:
        material.pop("normalTexture")
    if material.get("alphaMode", "OPAQUE") not in ("OPAQUE", "MASK", "BLEND"):
        raise ValueError("Unsupported alpha mode")


def migrate_textures(doc, materials, data, binary):
    all_textures = doc["textures"]
    all_images = doc["images"]
    used = set()
    def collect(obj):
        for key, value in obj.items():
            if isinstance(value, dict):
                if key.endswith("Texture"):
                    used.add(value["index"])
                collect(value)
    for material in materials:
        collect(material)

    # Repack all retained images. Original texture data remains in the source file.
    image_map = {}
    images = []
    for index in sorted({all_textures[i]["source"] for i in used}):
        old = all_images[index]
        view = doc["bufferViews"][old["bufferView"]]
        start = view.get("byteOffset", 0)
        with Image.open(BytesIO(data[start:start + view["byteLength"]])) as image:
            require(image.format == "PNG" and max(image.size) <= 2048, "Unexpected Vivi texture")
            if max(image.size) > 1024:
                image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
                result = BytesIO()
                image.save(result, format="PNG")
                payload = result.getvalue()
                binary.extend(b"\0" * (-len(binary) % 4))
                doc["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(payload)})
                binary.extend(payload)
                old = dict(old, bufferView=len(doc["bufferViews"]) - 1)
        image_map[index] = len(images)
        images.append(old)

    indices = {index: j for j, index in enumerate(sorted(used))}
    doc["images"] = images
    doc["textures"] = [dict(all_textures[i], source=image_map[all_textures[i]["source"]]) for i in sorted(used)]

    def remap(obj):
        for key, value in obj.items():
            if isinstance(value, dict):
                if key.endswith("Texture"):
                    value["index"] = indices[value["index"]]
                remap(value)
    for material in materials:
        remap(material)



def migrate(source):
    require(hashlib.sha256(source).hexdigest() == VIVI_SHA256, "Vivi checksum mismatch")
    compacted, stats = compact(source)
    doc, data = unpack_glb(compacted)
    binary = bytearray(data)
    legacy = doc["extensions"]["VRM"]
    bones = {}
    for bone in legacy["humanoid"]["humanBones"]:
        name = bone["bone"].replace("ThumbProximal", "ThumbMetacarpal").replace("ThumbIntermediate", "ThumbProximal")
        bones[name] = {"node": bone["node"]}
    presets, custom = {}, {}
    for group in legacy["blendShapeMaster"]["blendShapeGroups"]:
        require(not group["materialValues"], "Legacy material expression requires migration")
        preset = PRESETS.get(group["presetName"])
        if group["name"] == "Surprised":
            preset = "surprised"
        expression = {"isBinary": group.get("isBinary", False), "morphTargetBinds": [
            {"node": i, "index": bind["index"], "weight": bind["weight"] / 100}
            for bind in group["binds"] for i, node in enumerate(doc["nodes"]) if node.get("mesh") == bind["mesh"]
        ]}
        (presets if preset else custom)[preset or group["name"]] = expression
    first = legacy["firstPerson"]
    require(first["lookAtTypeName"] == "Bone" and first["firstPersonBone"] == bones["head"]["node"]
            and not first["meshAnnotations"], "Unsupported Vivi first-person configuration")
    look = {"type": "bone", "offsetFromHeadBone": vec(first["firstPersonBoneOffset"])}
    for key in RANGES:
        old = first["lookAt" + key]
        look["rangeMap" + key] = {"inputMaxValue": old["xRange"], "outputScale": old["yRange"]}
    for material, old in zip(doc["materials"], legacy["materialProperties"], strict=True):
        translate_material(material, old)
    migrate_textures(doc, doc["materials"], data, binary)
    doc["extensions"] = {
        "VRMC_vrm": {"specVersion": "1.0", "meta": {
            "name": "Vivi (Amane migration candidate)", "authors": ["pixiv Inc. (VRoid Project)"],
            "licenseUrl": "https://vrm.dev/licenses/1.0/",

            "avatarPermission": "everyone", "commercialUsage": "corporation", "creditNotation": "unnecessary",
            "allowRedistribution": True, "modification": "allowModificationRedistribution",
            "allowExcessivelyViolentUsage": True, "allowExcessivelySexualUsage": True,

            "references": ["https://hub.vroid.com/en/characters/945152946522067123/models/1622417912888236740", "https://vroid.pixiv.help/hc/en-us/articles/360014900273"],
        }, "humanoid": {"humanBones": bones}, "lookAt": look,
            "expressions": {"preset": presets, "custom": custom}},
        "VRMC_springBone": springs(legacy["secondaryAnimation"], doc["nodes"]),
    }
    # Rotate the entire skinned hierarchy together. Local geometry and IBMs stay in their original bases.
    roots = doc["scenes"][0]["nodes"]
    doc["scenes"][0]["nodes"] = [len(doc["nodes"])]
    doc["nodes"].append({"name": "VRM 1.0 forward axis", "rotation": [0, 1, 0, 0], "children": roots})
    doc["extensionsUsed"] = ["VRMC_vrm", "VRMC_materials_mtoon", "VRMC_springBone"]
    doc["extensionsRequired"] = ["VRMC_vrm"]
    doc["buffers"][0]["byteLength"] = len(binary)
    return pack_glb(doc, binary), stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.input.open("rb") as stream:
        result, stats = migrate(stream.read(24 * 1024**2 + 1))
    from amane.avatar.vrm_model import validate_model
    validated = validate_model(result)
    with args.output.open("xb") as stream:
        stream.write(result)
    print(json.dumps({"geometry": stats, "sha256": validated.sha256, "complexity": validated.complexity}))


if __name__ == "__main__":
    main()



