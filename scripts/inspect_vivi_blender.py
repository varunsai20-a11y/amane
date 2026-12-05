"""Inspect a locally validated Vivi GLB in Blender without re-exporting VRM."""

import json
from pathlib import Path
import sys

import bpy


def main():
    arguments = sys.argv[sys.argv.index("--") + 1:]
    source, target = map(Path, arguments)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(source))
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    rigs = [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]
    if not meshes or not rigs or not any(obj.find_armature() for obj in meshes):
        raise RuntimeError("Blender did not import the pinned character skin and rig.")
    data = {
        "source": source.name,
        "meshes": [
            {"name": obj.name, "vertices": len(obj.data.vertices), "materials": len(obj.data.materials),
             "skin": obj.find_armature() is not None}
            for obj in meshes
        ],
        "rigs": [{"name": rig.name, "bones": len(rig.data.bones)} for rig in rigs],
    }
    with target.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)


if __name__ == "__main__":
    main()
