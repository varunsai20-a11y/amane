"""Offline compaction of dense, indexed glTF 2.0 triangle primitives."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import struct

import numpy as np


DTYPES = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def unpack_glb(data):
    require(28 <= len(data) <= 24 * 1024**2, "Unsupported GLB size")
    magic, version, size, length, tag = struct.unpack_from("<4sIII4s", data)
    require((magic, version, size, tag) == (b"glTF", 2, len(data), b"JSON")
            and length % 4 == 0 and 20 + length + 8 <= size, "Invalid GLB header")
    end = 20 + length
    binary_size, tag = struct.unpack_from("<I4s", data, end)
    require(tag == b"BIN\0" and binary_size % 4 == 0 and end + 8 + binary_size == size,
            "Invalid GLB binary chunk")
    doc = json.loads(data[20:end])
    buffers = doc["buffers"]
    require(len(buffers) == 1 and "uri" not in buffers[0], "Expected one embedded buffer")
    logical_size = buffers[0]["byteLength"]
    require(binary_size - 3 <= logical_size <= binary_size, "Invalid logical buffer size")
    return doc, memoryview(data)[end + 8:end + 8 + logical_size]


def pack_glb(doc, binary):
    encoded = json.dumps(doc, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    encoded += b" " * (-len(encoded) % 4)
    binary = bytes(binary) + b"\0" * (-len(binary) % 4)
    return (struct.pack("<4sIII4s", b"glTF", 2, 28 + len(encoded) + len(binary), len(encoded), b"JSON")
            + encoded + struct.pack("<I4s", len(binary), b"BIN\0") + binary)


def item(items, index):
    require(type(index) is int and 0 <= index < len(items), "Reference out of bounds")
    return items[index]


def read_accessor(doc, binary, index, *, indices=False):
    accessor = item(doc["accessors"], index)
    require("sparse" not in accessor and "extensions" not in accessor
            and accessor["type"] in WIDTHS and accessor["componentType"] in DTYPES,
            "Unsupported vertex or index accessor")
    view = item(doc["bufferViews"], accessor["bufferView"])
    dtype = np.dtype(DTYPES[accessor["componentType"]])
    width = WIDTHS[accessor["type"]]
    element = dtype.itemsize * width
    if indices:
        require(width == 1 and dtype.kind == "u" and not accessor.get("normalized", False)
                and "byteStride" not in view, "Invalid index accessor")
    start = view.get("byteOffset", 0)
    offset = accessor.get("byteOffset", 0)
    stride = view.get("byteStride", element)
    count = accessor["count"]
    length = view["byteLength"]
    require(view["buffer"] == 0 and all(type(v) is int for v in (start, offset, stride, count, length))
            and start >= 0 and offset >= 0 and count > 0 and element <= stride <= 252
            and stride % dtype.itemsize == 0 and (start + offset) % dtype.itemsize == 0
            and offset + (count - 1) * stride + element <= length <= len(binary) - start,
            "Accessor is misaligned or outside its view")
    return np.ndarray((count, width), dtype, buffer=binary, offset=start + offset,
                      strides=(stride, dtype.itemsize))


def compact(data):
    original, source = unpack_glb(data)
    output = deepcopy(original)
    # Preserve original non-primitive references, including image views and inverse bind matrices.
    binary = bytearray(source)
    vertices = triangles = 0

    def append(values, template, target):
        require(values.dtype.kind != "f" or np.isfinite(values).all(), "Nonfinite vertex value")
        binary.extend(b"\0" * (-len(binary) % 4))
        position = len(binary)
        element = values.dtype.itemsize * values.shape[1]
        stride = element + (-element % 4) if target == 34962 else element
        if stride == element:
            binary.extend(values.tobytes(order="C"))
        else:
            padded = np.zeros((len(values), stride), dtype=np.uint8)
            padded[:, :element] = np.ascontiguousarray(values).view(np.uint8)
            binary.extend(padded.tobytes(order="C"))
        require(len(binary) <= 24 * 1024**2, "Compacted buffer exceeds size budget")
        view = len(output["bufferViews"])
        view_record = dict(buffer=0, byteOffset=position, byteLength=len(binary) - position, target=target)
        if stride != element:
            view_record["byteStride"] = stride
        output["bufferViews"].append(view_record)
        accessor = {key: template[key] for key in ("componentType", "type", "normalized", "name")
                    if key in template}
        accessor.update(bufferView=view, count=len(values), min=values.min(axis=0).tolist(),
                        max=values.max(axis=0).tolist())
        output["accessors"].append(accessor)
        return len(output["accessors"]) - 1

    for old_mesh, new_mesh in zip(original["meshes"], output["meshes"], strict=True):
        for old, new in zip(old_mesh["primitives"], new_mesh["primitives"], strict=True):
            require(old.get("mode", 4) == 4 and "indices" in old and "extensions" not in old,
                    "Expected a dense indexed triangle primitive")
            index = read_accessor(original, source, old["indices"], indices=True).ravel()
            positions = read_accessor(original, source, old["attributes"]["POSITION"])
            require(len(index) % 3 == 0 and int(index.max()) < len(positions),
                    "Incomplete triangle or out-of-range index")
            referenced, remapped = np.unique(index, return_inverse=True)
            remapped = remapped.astype(index.dtype).reshape(-1, 1)
            require(np.array_equal(referenced[remapped.ravel()], index), "Index remapping lost topology")
            new["indices"] = append(remapped, original["accessors"][old["indices"]], 34963)
            vertices += len(referenced)
            triangles += len(index) // 3
            remapped_accessors = {}
            for before, after in zip([old["attributes"], *old.get("targets", [])],
                                     [new["attributes"], *new.get("targets", [])], strict=True):
                for semantic, accessor_index in before.items():
                    if accessor_index not in remapped_accessors:
                        attribute = read_accessor(original, source, accessor_index)
                        require(len(attribute) == len(positions), "Vertex attribute count mismatch")
                        selected = attribute[referenced]
                        require(selected[remapped.ravel()].tobytes() == attribute[index].tobytes(),
                                "Indexed attribute values changed")
                        remapped_accessors[accessor_index] = append(
                            selected, original["accessors"][accessor_index], 34962)
                    after[semantic] = remapped_accessors[accessor_index]

    output["buffers"][0]["byteLength"] = len(binary)
    return pack_glb(output, binary), {"vertices": vertices, "triangles": triangles}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.input.open("rb") as source:
        result, stats = compact(source.read(24 * 1024**2 + 1))
    with args.output.open("xb") as destination:
        destination.write(result)
    print(json.dumps({**stats, "bytes": len(result)}))


if __name__ == "__main__":
    main()
