"""Versioned local VRM profiles alongside Amane's existing 2D avatar library."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
import threading
from functools import wraps
from uuid import uuid4

from amane.paths import data_dir
from amane.agent.file_access import AgentFileAccess, _absolute_path
from amane.avatar.vrm_model import MAX_FILE, SEED_SHA256, ValidatedModel, validate_model

SEED_ID = "seed-san-virtualcast"
SEED_REVISION = "94e82dd346fa6cf0337c4421728640e5252dd38e"
SEED_SOURCE = (
    f"https://raw.githubusercontent.com/vrm-c/vrm-specification/{SEED_REVISION}"
    "/samples/Seed-san/vrm/Seed-san.vrm"
)
MODEL_PATH = "assets/model.vrm"
VIVI_MODEL_PATH = "shared/vivi-v1.vrm"
MAX_RECORD = 512 * 1024


def _character_id(value):
    if not isinstance(value, str) or not (value == SEED_ID or re.fullmatch(r"[0-9a-f]{32}", value)):
        raise ValueError("Invalid managed character ID.")
    return value


def _now():
    return datetime.now(timezone.utc).isoformat()


def _display_name(value):
    if not isinstance(value, str) or not 0 < len(value.strip()) <= 100 or not value.strip().isprintable():
        raise ValueError("Enter a printable character name between 1 and 100 characters.")
    return value.strip()


@contextmanager
def _directory(path, *, create=False):
    # Windows directory handles deny rename and deletion while this operation
    # runs. Relative opens also reject junctions and other reparse points.
    path = _absolute_path(str(path))
    if create and not path.exists():
        with _directory(path.parent, create=True) as (files, parent):
            if sys.platform == "linux":
                try:
                    os.mkdir(path.name, 0o700, dir_fd=parent)
                except FileExistsError:
                    pass
                files.canonical(parent, path.parent, directory=True)
            else:
                path.mkdir(exist_ok=True)
    with AgentFileAccess()._directory(_absolute_path(str(path)), share=3) as opened:
        yield opened


def _read(path, limit):
    path = _absolute_path(str(path))
    with _directory(path.parent) as (files, parent):
        handle = files.child(parent, path.name, directory=False)
        try:
            files.canonical(handle, path, directory=False)
            if sys.platform == "win32":
                import msvcrt
                fd = msvcrt.open_osfhandle(handle, os.O_BINARY | os.O_RDONLY)
            else:
                fd = handle
        except BaseException:
            files.close(handle)
            raise
        with os.fdopen(fd, "rb") as source:
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("Use a regular local file with a single link.")
            payload = source.read(limit + 1)
    if len(payload) > limit:
        raise ValueError("File exceeds the character library size limit.")
    return payload


def _publish_linux(path, payload, *, replace=False):
    path = _absolute_path(str(path))
    with _directory(path.parent, create=True) as (files, parent):
        # Create the private draft within the opened directory, never by a
        # path that might be redirected after validation.
        name = ".amane-" + uuid4().hex + ".tmp"
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                     0o600, dir_fd=parent)
        try:
            with os.fdopen(fd, "wb") as draft:
                draft.write(payload)
                draft.flush()
                os.fsync(draft.fileno())
                info = os.fstat(draft.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise ValueError("Invalid publication draft.")
            files.canonical(parent, path.parent, directory=True)
            if replace:
                # Refuse links and special files; replacement is for existing
                # metadata only, never a path supplied by that metadata.
                old = files.child(parent, path.name, directory=False)
                try:
                    files.canonical(old, path, directory=False)
                    if os.fstat(old).st_nlink != 1:
                        raise ValueError("Hard-linked metadata is prohibited.")
                finally:
                    files.close(old)
                os.replace(name, path.name, src_dir_fd=parent, dst_dir_fd=parent)
            else:
                # link is atomic and fails if destination exists, unlike rename.
                os.link(name, path.name, src_dir_fd=parent, dst_dir_fd=parent,
                        follow_symlinks=False)
            files.canonical(parent, path.parent, directory=True)
        finally:
            try:
                os.unlink(name, dir_fd=parent)
            except FileNotFoundError:
                pass


def _publish(path, payload, *, replace=False):
    if sys.platform == "linux":
        return _publish_linux(path, payload, replace=replace)
    with _directory(path.parent, create=True):
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as draft:
            temporary = Path(draft.name)
            draft.write(payload)
            draft.flush()
            os.fsync(draft.fileno())
        try:
            if replace:
                os.replace(temporary, path)
            else:
                # Windows rename fails if the destination already exists.
                temporary.rename(path)
        finally:
            temporary.unlink(missing_ok=True)


# Linux supports cooperative serialization of mutations by Amane processes.
# A process with the same UID can bypass advisory locks; see the threat model.
_mutation_mutex = threading.RLock()
_mutation_local = threading.local()


def _serialized_mutation(method):
    @wraps(method)
    def guarded(self, *args, **kwargs):
        if sys.platform != "linux":
            return method(self, *args, **kwargs)
        import fcntl
        root = _absolute_path(str(self.root))
        key = str(root)
        with _mutation_mutex:
            held = getattr(_mutation_local, "held", None)
            if held is None:
                held = _mutation_local.held = {}
            if key in held:
                return method(self, *args, **kwargs)
            with _directory(root, create=True) as (files, parent):
                root_info = os.fstat(parent)
                if root_info.st_uid != os.geteuid() or root_info.st_mode & 0o022:
                    raise ValueError("Character store root must be owned and not writable by other users.")
                fd = os.open(".amane-write.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC,
                             0o600, dir_fd=parent)
                try:
                    info = os.fstat(fd)
                    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_nlink != 1:
                        raise ValueError("Invalid character store mutation lock.")
                    fcntl.flock(fd, fcntl.LOCK_EX)
                    files.canonical(parent, root, directory=True)
                    held[key] = True
                    try:
                        return method(self, *args, **kwargs)
                    finally:
                        held.pop(key, None)
                        fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    os.close(fd)
    return guarded


class CharacterStore:
    """Manages VRM records and original assets. The image library remains unchanged."""

    def __init__(self, root=None):
        self.root = Path(root) if root is not None else (
            data_dir(windows_default="Amane") / "characters"
        )

    def directory(self, character_id):
        return self.root / _character_id(character_id)

    def record(self, character_id):
        path = self.directory(character_id) / "character.json"
        record = json.loads(_read(path, MAX_RECORD))
        if not isinstance(record, dict) or (
            record.get("id"), record.get("model_format"),
        ) != (character_id, "VRM 1.0"):
            raise ValueError("Invalid managed character record or model location.")
        if record.get("schema_version") == 2:
            from amane.avatar.vivi_appearance import BASE_SHA256, SCHEMA_VERSION, parameters

            if (character_id == SEED_ID or record.get("model_location") != VIVI_MODEL_PATH
                    or record.get("base_sha256") != BASE_SHA256
                    or record.get("appearance_version") != SCHEMA_VERSION):
                raise ValueError("Invalid Vivi creator record.")
            parameters(record.get("appearance_parameters"))
        elif record.get("schema_version") != 1 or record.get("model_location") != MODEL_PATH:
            raise ValueError("Invalid managed character record or model location.")
        _display_name(record.get("display_name"))
        checksum = record.get("model_sha256")
        if not isinstance(checksum, str) or not re.fullmatch(r"[a-f0-9]{64}", checksum):
            raise ValueError("Invalid character checksum.")
        if (
            any(not isinstance(record.get(key), dict)
                for key in ("license", "provenance", "complexity", "capabilities"))
            or not isinstance(record.get("creator_attribution"), list)
            or not all(isinstance(author, str) for author in record["creator_attribution"])
        ):
            raise ValueError("Invalid character details.")
        complexity = record["complexity"]
        images = complexity.get("image_dimensions", [])
        if (
            any(type(complexity.get(key)) is not int or complexity[key] < 0
                for key in ("vertices", "triangles", "materials", "textures"))
            or not isinstance(images, list)
            or len(images) > 24
            or any(not isinstance(shape, list) or len(shape) != 2 or any(
                type(side) is not int or not 1 <= side <= 2048 for side in shape
            ) for shape in images)
            or any(not isinstance(record["capabilities"].get(key, []), list)
                   for key in ("humanoid_bones", "expression_presets"))
            or not isinstance(record["provenance"].get("source_filename", ""), str)
        ):
            raise ValueError("Invalid character resource details.")
        return record

    def list_records(self):
        profiles = []
        if not self.root.exists():
            return profiles
        with _directory(self.root) as (files, directory):
            ids = [name for name, is_dir, _ in files.entries(directory)
                   if is_dir and (name == SEED_ID or re.fullmatch(r"[0-9a-f]{32}", name))]
        for character_id in ids:
            try:
                profiles.append(self.record(character_id))
            except FileNotFoundError:
                continue
            except (OSError, ValueError):
                profiles.append({"id": character_id, "display_name": character_id,
                                 "compatibility": "Invalid or unavailable record"})
        return sorted(profiles, key=lambda record: (record["display_name"].casefold(), record["id"]))

    @staticmethod
    def inspect(source):
        source = _absolute_path(str(source))
        if source.suffix.lower() != ".vrm":
            raise ValueError("Choose a local VRM 1.0 .vrm file.")
        return CharacterStore._licensed(validate_model(_read(source, MAX_FILE)))

    @staticmethod
    def _licensed(model):
        if model.metadata.get("avatarPermission") != "everyone":
            raise ValueError("Import requires embedded avatar permission for everyone.")
        if model.metadata["licenseUrl"].rstrip("/") not in (
            "https://vrm.dev/licenses/1.0", "https://vrm.dev/en/licenses/1.0/index",
        ):
            raise ValueError("Import requires a recognized VRM Public License 1.0 URL.")
        if model.metadata.get("otherLicenseUrl"):
            raise ValueError("The model specifies additional terms that this importer cannot verify.")
        return model

    def load(self, character_id) -> ValidatedModel:
        record = self.record(character_id)
        if record["schema_version"] == 2:
            from amane.avatar.vivi_appearance import deform_vivi

            source = _read(self.root / VIVI_MODEL_PATH, MAX_FILE)
            payload = deform_vivi(source, record["appearance_parameters"])
        else:
            payload = _read(self.directory(character_id) / MODEL_PATH, MAX_FILE)
        digest = hashlib.sha256(payload).hexdigest()
        if digest != record["model_sha256"] or (character_id == SEED_ID and digest != SEED_SHA256):
            raise ValueError("The managed model checksum does not match its character record.")
        return self._licensed(validate_model(payload))

    def _publish_vivi_base(self, source):
        from amane.avatar.vivi_appearance import BASE_SHA256

        if hashlib.sha256(source).hexdigest() != BASE_SHA256:
            raise ValueError("The shared Vivi base checksum does not match.")
        path = self.root / VIVI_MODEL_PATH
        try:
            _publish(path, source)
        except FileExistsError:
            if hashlib.sha256(_read(path, MAX_FILE)).hexdigest() != BASE_SHA256:
                raise ValueError("The shared Vivi base checksum does not match.") from None
        return path

    @_serialized_mutation
    def install_vivi_base(self, source_path):
        """Install the verified creator base without selecting or creating a profile."""
        source = self.read_vivi_base(source_path)
        self._licensed(validate_model(source))
        return self._publish_vivi_base(source)

    @_serialized_mutation
    def add_vivi(self, source, values, name, *, from_portrait=False):
        from amane.avatar.vivi_appearance import BASE_SHA256, SCHEMA_VERSION, deform_vivi, parameters

        values = parameters(values)
        model = self._licensed(validate_model(deform_vivi(source, values)))
        self._publish_vivi_base(source)
        creator = {"schema_version": 2, "model_location": VIVI_MODEL_PATH,
                   "base_sha256": BASE_SHA256, "appearance_version": SCHEMA_VERSION,
                   "appearance_parameters": values,
                   "creation_method": "reference_creator" if from_portrait else "manual_creator"}
        return self._add(model, source_name=Path(VIVI_MODEL_PATH).name, name=name, creator=creator)

    def read_vivi_base(self, source=None):
        path = _absolute_path(str(source)) if source is not None else self.root / VIVI_MODEL_PATH
        return _read(path, MAX_FILE)

    def add(self, model, *, source_name, name=None, character_id=None, duplicate_of=None):
        return self._add(model, source_name=source_name, name=name, character_id=character_id,
                         duplicate_of=duplicate_of)

    @_serialized_mutation
    def _add(self, model, *, source_name, name=None, character_id=None, duplicate_of=None, creator=None):
        if creator is None and character_id is None and duplicate_of is None and any(
            r.get("model_sha256") == model.sha256 for r in self.list_records()
        ):
            raise ValueError("This exact model is already in the library. Select its existing profile.")
        character_id = character_id or uuid4().hex
        directory = self.directory(character_id)
        now = _now()
        provenance = {"source_filename": Path(source_name).name}
        if character_id == SEED_ID:
            provenance.update(source_url=SEED_SOURCE, revision=SEED_REVISION)
        if duplicate_of:
            provenance["duplicate_of"] = duplicate_of
        record = {
            "schema_version": 1, "id": character_id,
            "display_name": _display_name(name if name is not None else model.metadata["name"][:100]),
            "character_type": "rigged_3d", "model_format": "VRM 1.0", "model_location": MODEL_PATH,
            "model_sha256": model.sha256, "creator_attribution": model.metadata["authors"],
            "provenance": provenance, "license": model.metadata, "creation_method": "imported_vrm",
            "reference_image": None, "appearance_parameters": {},
            "capabilities": model.capabilities, "complexity": model.complexity,
            "compatibility": "Validated VRM 1.0",
            "thumbnail": {"embedded_image": model.metadata["thumbnailImage"]}
                         if "thumbnailImage" in model.metadata else None,
            "created_at": now, "modified_at": now,
        }
        with _directory(self.root, create=True) as (files, parent):
            if sys.platform == "linux":
                os.mkdir(directory.name, 0o700, dir_fd=parent)
                files.canonical(parent, self.root, directory=True)
            else:
                directory.mkdir()
        if creator is None:
            _publish(directory / MODEL_PATH, model.data)
        else:
            record.update(creator)
        self._save(record)
        return record

    def _save(self, record, *, replace=False):
        data = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
        if len(data) > MAX_RECORD:
            raise ValueError("Character metadata exceeds the record limit.")
        _publish(self.directory(record["id"]) / "character.json", data, replace=replace)

    @_serialized_mutation
    def rename(self, character_id, name):
        record = self.record(character_id)
        record.update(display_name=_display_name(name), modified_at=_now())
        self._save(record, replace=True)

    def duplicate(self, character_id):
        record = self.record(character_id)
        if record["schema_version"] == 2:
            source = _read(self.root / VIVI_MODEL_PATH, MAX_FILE)
            return self.add_vivi(source, record["appearance_parameters"],
                                 record["display_name"][:93] + " (copy)",
                                 from_portrait=record["creation_method"] == "reference_creator")
        model = self.load(character_id)
        if model.metadata.get("allowRedistribution") is not True:
            raise ValueError("Independent copies require an explicit redistribution grant in the model metadata.")
        return self.add(model, source_name=Path(MODEL_PATH).name,
                        name=record["display_name"][:93] + " (copy)", duplicate_of=character_id)

    @_serialized_mutation
    def remove(self, character_id):
        record = self.record(character_id)
        directory = self.directory(character_id)
        if record["schema_version"] == 2:
            # Shared bases are immutable and remain available to the creator.
            with _directory(directory) as (files, parent):
                handle = files.child(parent, "character.json", directory=False, delete=True)
                try:
                    files.canonical(handle, directory / "character.json", directory=False)
                    if sys.platform == "linux":
                        files.delete_entry(parent, "character.json", handle)
                    else:
                        files.delete(handle)
                finally:
                    files.close(handle)
            return
        # Only these two files belong to this profile. Never recursively delete
        # a directory or follow a metadata-supplied path.
        with _directory(directory):
            with _directory(directory / "assets") as (assets, asset_parent):
                handle = assets.child(asset_parent, "model.vrm", directory=False, delete=True)
                try:
                    assets.canonical(handle, directory / MODEL_PATH, directory=False)
                    with _directory(directory) as (files, parent):
                        meta = files.child(parent, "character.json", directory=False, delete=True)
                        try:
                            files.canonical(meta, directory / "character.json", directory=False)
                            if sys.platform == "linux":
                                files.delete_entry(parent, "character.json", meta)
                            else:
                                files.delete(meta)
                        finally:
                            files.close(meta)
                    if sys.platform == "linux":
                        assets.delete_entry(asset_parent, "model.vrm", handle)
                    else:
                        assets.delete(handle)
                finally:
                    assets.close(handle)


def character_directory() -> Path:
    return CharacterStore().directory(SEED_ID)


def load_seed_character():
    try:
        return CharacterStore().load(SEED_ID)
    except FileNotFoundError as exc:
        raise ValueError("Seed-san is missing. Import a VRM from Appearance Settings.") from exc
    except ValueError as exc:
        if "checksum" in str(exc).lower():
            raise
        raise ValueError(f"Invalid Seed-san character record. {exc}") from exc


def install_seed_character(source: Path) -> Path:
    store = CharacterStore()
    model = store.inspect(source)
    if model.sha256 != SEED_SHA256:
        raise ValueError("The file is not the approved Seed-san model.")
    directory = store.directory(SEED_ID)
    if directory.exists():
        store.load(SEED_ID)
    else:
        store.add(model, source_name=source.name, character_id=SEED_ID)
    return directory


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Install the approved local Seed-san verification asset.")
    parser.add_argument("source", type=Path)
    print(install_seed_character(parser.parse_args().source))
