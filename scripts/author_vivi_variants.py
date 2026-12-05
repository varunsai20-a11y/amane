"""Build review candidates from the immutable Vivi base in the Amane environment."""

import argparse
import json
from pathlib import Path
import struct

from amane.avatar.vivi_appearance import deform_vivi, manifest
from amane.avatar.vrm_model import validate_model


VARIANTS = {
    "cropped-bob": {"hair_style": "cropped_bob"},
    "flared-dress": {"outfit": "flared_dress"},
    "combined": {
        "hair_style": "cropped_bob",
        "outfit": "flared_dress",
        "gem_hair_pin": True,
        "brow_height": .8,
        "leg_length": .75,
        "blush": .35,
        "lipstick": .8,
        "eyeshadow": .7,
    },
}


def inspection_glb(model):
    """Build a disposable generic glTF view while keeping the VRM intact."""
    size = struct.unpack_from("<I", model, 12)[0]
    document = json.loads(model[20:20 + size])

    def remove_vrm_extensions(value):
        if isinstance(value, dict):
            if "extensions" in value:
                value["extensions"] = {key: ext for key, ext in value["extensions"].items()
                                       if not key.startswith("VRMC_")}
            for child in value.values():
                remove_vrm_extensions(child)
        elif isinstance(value, list):
            for child in value:
                remove_vrm_extensions(child)

    remove_vrm_extensions(document)
    for key in ("extensionsUsed", "extensionsRequired"):
        document[key] = [ext for ext in document.get(key, ()) if not ext.startswith("VRMC_")]
    encoded = json.dumps(document, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 4)
    rest = memoryview(model)[20 + size:]
    return b"".join((struct.pack("<4sIII4s", b"glTF", 2, 20 + len(encoded) + len(rest), len(encoded), b"JSON"),
                     encoded, rest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    base = args.base.read_bytes()
    args.output.mkdir()
    records = {}
    for name, appearance in VARIANTS.items():
        model = validate_model(deform_vivi(base, appearance))
        path = args.output / f"{name}.vrm"
        with path.open("xb") as stream:
            stream.write(model.data)
        if name == "combined":
            with (args.output / "combined-inspection.glb").open("xb") as stream:
                stream.write(inspection_glb(model.data))
        records[name] = {
            "file": path.name, "sha256": model.sha256, "appearance": appearance,
            "resources": model.complexity,
        }
    (args.output / "manifest.json").write_text(
        json.dumps({"capabilities": manifest(), "variants": records}, indent=2), encoding="utf-8",
    )


if __name__ == "__main__":
    main()
