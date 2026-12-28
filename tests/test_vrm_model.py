"""VRM validator and local profile tests. All profile writes use temporary data."""
import hashlib
import json
import struct

import pytest

from amane.avatar import character_store, vrm_model


def glb(document, payload):
    encoded = json.dumps(document).encode()
    encoded += b" " * (-len(encoded) % 4)
    payload += b"\0" * (-len(payload) % 4)
    return (struct.pack("<4sIII4s", b"glTF", 2, 28 + len(encoded) + len(payload), len(encoded), b"JSON")
            + encoded + struct.pack("<I4s", len(payload), b"BIN\0") + payload)


@pytest.fixture
def character():
    bones = sorted(vrm_model.REQUIRED_BONES)
    document = {
        "asset": {"version": "2.0"},
        "extensionsUsed": ["VRMC_vrm"],
        "extensions": {"VRMC_vrm": {
            "specVersion": "1.0",
            "meta": {"name": "Fixture", "authors": ["Tests"], "avatarPermission": "everyone",
                     "licenseUrl": "https://vrm.dev/licenses/1.0/"},
            "humanoid": {"humanBones": {bone: {"node": n} for n, bone in enumerate(bones)}},
            "expressions": {"preset": {"blink": {}, "aa": {}}, "custom": {"smile": {}}},
        }},
        "scenes": [{"nodes": list(range(len(bones) + 1))}],
        "nodes": [{} for bone in bones] + [{"mesh": 0, "skin": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "skins": [{"joints": list(range(len(bones)))}],
        "buffers": [{"byteLength": 42}],
        "bufferViews": [{"buffer": 0, "byteLength": 36},
                        {"buffer": 0, "byteOffset": 36, "byteLength": 6}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "type": "VEC3", "count": 3},
                      {"bufferView": 1, "componentType": 5123, "type": "SCALAR", "count": 3}],
    }
    return document, bytes(36) + struct.pack("<3H", 0, 1, 2)


def test_model_layout_and_capability_description(character):
    original = glb(*character)
    model = vrm_model.validate_model(original)
    assert model.data is original
    assert model.complexity["triangles"] == 1
    assert model.capabilities["blink"] == ["blink"]
    assert model.capabilities["mouth"] == ["aa"]
    assert model.capabilities["custom_expressions"] == ["smile"]
    assert model.capabilities["appearance_controls"] == {}


@pytest.mark.parametrize(("change", "error"), [
    (lambda d: d["buffers"][0].update(uri="https://example.invalid/a"), "URI"),
    (lambda d: d.update(extensionsUsed=["KHR_draco_mesh_compression"]), "extension"),
    (lambda d: d["extensions"]["VRMC_vrm"].update(specVersion="0.0"), "VRM 1.0"),
    (lambda d: d["bufferViews"][1].update(byteOffset=39), "resource limit"),
    (lambda d: d["accessors"][0].update(count=900001), "resource limit"),
    (lambda d: d["accessors"][0].update(count=4), "exceeds"),
    (lambda d: d["nodes"][0].update(children=[0]), "cycle"),
    (lambda d: d["extensions"]["VRMC_vrm"]["humanoid"].update(humanBones={}), "bones"),
    (lambda d: d.update(images=[{"bufferView": 0, "mimeType": "image/png"}]), "PNG header"),
    (lambda d: d.update(images=[{"uri": "data:image/png;base64,x"}]), "URI"),
    (lambda d: d["meshes"][0]["primitives"][0].update(mode=5), "triangle meshes"),
])
def test_rejects_unsupported_assets(character, change, error):
    change(character[0])
    with pytest.raises(ValueError, match=error):
        vrm_model.validate_model(glb(*character))


def test_rejects_corrupt_container_and_indices(character):
    original = glb(*character)
    with pytest.raises(ValueError, match="header"):
        vrm_model.validate_model(original[:-1])
    with pytest.raises(ValueError, match="Index exceeds"):
        vrm_model.validate_model(glb(character[0], bytes(36) + struct.pack("<3H", 0, 1, 3)))


def test_pixel_limit_checked_before_image_decode():
    payload = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + struct.pack(">II", 2049, 2048) + bytes(9)
    with pytest.raises(ValueError, match="resource limit"):
        vrm_model.image_dimensions(payload)


def test_local_record_is_create_only_and_checksum_bound(character, tmp_path, monkeypatch):
    source = tmp_path / "input.vrm"
    original = glb(*character)
    source.write_bytes(original)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr(character_store, "SEED_SHA256", hashlib.sha256(original).hexdigest())
    location = character_store.install_seed_character(source)
    record = location / "character.json"
    stored = json.loads(record.read_bytes())
    assert stored["schema_version"] == 1 and stored["reference_image"] is None
    assert stored["appearance_parameters"] == {}
    assert character_store.load_seed_character().data == original
    previous = record.read_bytes()
    assert character_store.install_seed_character(source) == location
    assert record.read_bytes() == previous
    assert source.read_bytes() == original
    stored["model_location"] = "../input.vrm"
    record.write_text(json.dumps(stored))
    with pytest.raises(ValueError, match="Invalid Seed-san"):
        character_store.load_seed_character()
    record.write_bytes(previous)
    (location / "assets" / "model.vrm").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        character_store.load_seed_character()


def test_user_import_rename_duplicate_and_remove_preserve_original(character, tmp_path):
    source = tmp_path / "external.vrm"
    character[0]["extensions"]["VRMC_vrm"]["meta"]["allowRedistribution"] = True
    original = glb(*character)
    source.write_bytes(original)
    store = character_store.CharacterStore(tmp_path / "managed")
    model = store.inspect(source)
    record = store.add(model, source_name=source.name)
    first = record["id"]
    with pytest.raises(ValueError, match="already in the library"):
        store.add(model, source_name=source.name)
    store.rename(first, "Local portrait")
    assert store.record(first)["display_name"] == "Local portrait"
    assert store.load(first).data == original
    clone = store.duplicate(first)
    assert clone["id"] != first and clone["model_sha256"] == record["model_sha256"]
    store.remove(first)
    assert [item["id"] for item in store.list_records()] == [clone["id"]]
    assert source.read_bytes() == original
    assert store.load(clone["id"]).data == original


def test_import_requires_explicit_avatar_rights_and_limits_duplication(character, tmp_path):
    source = tmp_path / "external.vrm"
    meta = character[0]["extensions"]["VRMC_vrm"]["meta"]
    meta["avatarPermission"] = "onlyAuthor"
    source.write_bytes(glb(*character))
    store = character_store.CharacterStore(tmp_path / "managed")
    with pytest.raises(ValueError, match="permission"):
        store.inspect(source)
    meta["avatarPermission"] = "everyone"
    source.write_bytes(glb(*character))
    record = store.add(store.inspect(source), source_name=source.name)
    with pytest.raises(ValueError, match="redistribution"):
        store.duplicate(record["id"])
    assert len(store.list_records()) == 1


def test_general_validator_rejects_missing_expression_references(character):
    expressions = character[0]["extensions"]["VRMC_vrm"]["expressions"]
    expressions["preset"]["blink"]["morphTargetBinds"] = [{"node": 0, "index": 0, "weight": 1}]
    with pytest.raises(ValueError, match="Malformed VRM"):
        vrm_model.validate_model(glb(*character))


def test_embedded_jpeg_header_and_pixel_budget():
    from PySide6.QtCore import QBuffer, QIODevice
    from PySide6.QtGui import QImage

    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    image = QImage(64, 32, QImage.Format.Format_RGB32)
    image.fill(0x123456)
    assert image.save(buffer, "JPEG")
    payload = bytes(buffer.data())
    assert vrm_model.image_dimensions(payload, "image/jpeg") == (64, 32)
    with pytest.raises(ValueError, match="pixel budget"):
        vrm_model.image_dimensions(payload, "image/jpeg", 1000)


def test_managed_character_rejects_redirected_asset_directory(character, tmp_path):
    import subprocess

    source = tmp_path / "original.vrm"
    source.write_bytes(glb(*character))
    store = character_store.CharacterStore(tmp_path / "managed")
    record = store.add(store.inspect(source), source_name=source.name)
    profile = store.directory(record["id"])
    original_assets = profile / "assets"
    displaced = tmp_path / "outside"
    original_assets.rename(displaced)
    import sys
    if sys.platform == "linux":
        original_assets.symlink_to(displaced, target_is_directory=True)
    else:
        result = subprocess.run(
            ["cmd.exe", "/d", "/c", "mklink", "/J", str(original_assets), str(displaced)],
            capture_output=True,
        )
        if result.returncode:
            pytest.skip("Windows junction creation unavailable.")
    try:
        with pytest.raises((OSError, ValueError)):
            store.load(record["id"])
        with pytest.raises((OSError, ValueError)):
            store.remove(record["id"])
        assert (displaced / "model.vrm").read_bytes() == source.read_bytes()
        assert (profile / "character.json").is_file()
    finally:
        original_assets.unlink() if original_assets.is_symlink() else original_assets.rmdir()
