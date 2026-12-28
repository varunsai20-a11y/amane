"""Local file access anchored to directory handles."""

from contextlib import ExitStack, contextmanager
import ctypes
from ctypes import wintypes
from fnmatch import fnmatch
import os
from pathlib import Path, PureWindowsPath
import struct
import sys
from typing import Callable
import unicodedata


class FileAccessError(ValueError):
    """A file request could not be performed within its authorised boundary."""


_ASCII_CASE_TABLE = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def _path_case(value: str) -> str:
    # Limit folding to ASCII. Other case aliases fail closed.
    return value.translate(_ASCII_CASE_TABLE)


class _UnicodeString(ctypes.Structure):
    _fields_ = [
        ("length", wintypes.USHORT), ("capacity", wintypes.USHORT),
        ("buffer", ctypes.c_void_p),
    ]


class _ObjectAttributes(ctypes.Structure):
    _fields_ = [
        ("length", wintypes.ULONG), ("root", wintypes.HANDLE),
        ("name", ctypes.POINTER(_UnicodeString)), ("attributes", wintypes.ULONG),
        ("security", ctypes.c_void_p), ("quality", ctypes.c_void_p),
    ]


class _IoStatus(ctypes.Structure):
    _fields_ = [("status", ctypes.c_void_p), ("information", ctypes.c_size_t)]


def _absolute_path(value: str) -> Path:
    if sys.platform == "linux":
        raw = Path(value)
        if (not value.strip() or value.startswith("//") or "\\" in value or ".." in raw.parts
                or any(unicodedata.category(c).startswith("C") for c in value)):
            raise FileAccessError("Use a local path without traversal or control characters.")
        return Path(os.path.abspath(raw))
    raw = PureWindowsPath(value)
    if (not value.strip() or raw.drive and not raw.is_absolute()
            or raw.root and not raw.drive or raw.drive.startswith("\\")):
        raise FileAccessError("Use a local drive path or an unambiguous relative path.")
    for part in raw.parts[int(bool(raw.anchor)):]:
        if (part == ".." or part.endswith((".", " ")) or PureWindowsPath(part).is_reserved()
                or any(unicodedata.category(c).startswith("C") or c in ':<>|?*"' for c in part)
                or len(part.encode("utf-16-le")) > 510):
            raise FileAccessError("Traversal, device names, streams, and ambiguous path components are prohibited.")
    return Path(os.path.abspath(raw))


class _WindowsFiles:
    def __init__(self):
        if sys.platform != "win32":
            raise FileAccessError("Secure agent file operations require native Windows.")
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.nt = ctypes.WinDLL("ntdll")
        self.kernel.CreateFileW.argtypes = [
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
        ]
        self.kernel.CreateFileW.restype = wintypes.HANDLE
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.kernel.GetDriveTypeW.argtypes = [wintypes.LPCWSTR]
        self.kernel.GetFileInformationByHandleEx.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
        ]
        self.kernel.GetFinalPathNameByHandleW.argtypes = [
            wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD,
        ]
        self.kernel.SetFileInformationByHandle.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
        ]
        self.nt.NtCreateFile.argtypes = [
            ctypes.POINTER(wintypes.HANDLE), wintypes.ULONG,
            ctypes.POINTER(_ObjectAttributes), ctypes.POINTER(_IoStatus),
            ctypes.c_void_p, wintypes.ULONG, wintypes.ULONG, wintypes.ULONG,
            wintypes.ULONG, ctypes.c_void_p, wintypes.ULONG,
        ]
        self.nt.NtCreateFile.restype = ctypes.c_long
        self.nt.RtlNtStatusToDosError.argtypes = [ctypes.c_long]

    def root(self, path: str) -> int:
        if self.kernel.GetDriveTypeW(path) != 3:  # DRIVE_FIXED
            raise FileAccessError("Agent file operations require a local fixed drive.")
        handle = self.kernel.CreateFileW(path, 0x100081, 1, None, 3, 0x02200000, None)
        if handle == ctypes.c_void_p(-1).value or handle is None:
            raise ctypes.WinError(ctypes.get_last_error())
        final = ctypes.create_unicode_buffer(32768)
        length = self.kernel.GetFinalPathNameByHandleW(handle, final, len(final), 0)
        expected = chr(92) * 2 + "?" + chr(92) + path
        if not 0 < length < len(final) or final.value.casefold() != expected.casefold():
            self.close(handle)
            raise FileAccessError("Drive aliases and redirected roots are prohibited.")
        return handle

    def close(self, handle: int) -> None:
        self.kernel.CloseHandle(handle)

    def canonical(self, handle: int, expected: Path, *, directory: bool) -> str:
        flags = (wintypes.DWORD * 2)()
        if (not self.kernel.GetFileInformationByHandleEx(handle, 9, flags, ctypes.sizeof(flags))
                or flags[0] & 0x400):
            raise FileAccessError("Reparse points and unverifiable filesystem objects are prohibited.")
        if directory:
            case = wintypes.DWORD()
            if (not self.kernel.GetFileInformationByHandleEx(handle, 23, ctypes.byref(case), ctypes.sizeof(case))
                    or case.value):
                raise FileAccessError("Case-sensitive or unverifiable directories are prohibited.")
        final = ctypes.create_unicode_buffer(32768)
        length = self.kernel.GetFinalPathNameByHandleW(handle, final, len(final), 0)
        prefix = chr(92) * 2 + "?" + chr(92)
        if (not 0 < length < len(final) or not final.value.startswith(prefix)
                or _path_case(final.value[4:]) != _path_case(str(expected))):
            raise FileAccessError("Filesystem aliases and redirected paths are prohibited.")
        return final.value[4:]

    def child(self, parent: int, name: str, *, directory: bool, create: bool = False,
              delete: bool = False, share: int = 1) -> int:
        encoded = name.encode("utf-16-le")
        buffer = ctypes.create_string_buffer(encoded)
        component = _UnicodeString(len(encoded), len(encoded), ctypes.addressof(buffer))
        # OBJ_CASE_INSENSITIVE | OBJ_DONT_REPARSE
        attrs = _ObjectAttributes(ctypes.sizeof(_ObjectAttributes), parent, ctypes.pointer(component), 0x1040)
        handle = wintypes.HANDLE()
        io_status = _IoStatus()
        access = 0x100082 if create and not directory else 0x100081
        if delete:
            access |= 0x10000  # DELETE
        # Synchronous I/O and explicit directory/file type, with exclusive creation when requested.
        options = 0x20 | (1 if directory else 0x40)
        status = self.nt.NtCreateFile(
            ctypes.byref(handle), access, ctypes.byref(attrs), ctypes.byref(io_status),
            None, 0, share, 2 if create else 1, options, None, 0,
        )
        if status < 0:
            raise ctypes.WinError(self.nt.RtlNtStatusToDosError(status))
        return handle.value

    def delete(self, handle: int) -> None:
        disposition = ctypes.c_ubyte(1)  # FILE_DISPOSITION_INFO.DeleteFile
        if not self.kernel.SetFileInformationByHandle(handle, 4, ctypes.byref(disposition), ctypes.sizeof(disposition)):
            raise ctypes.WinError(ctypes.get_last_error())

    def entries(self, handle: int):
        buffer = ctypes.create_string_buffer(65536)
        while self.kernel.GetFileInformationByHandleEx(handle, 19, buffer, len(buffer)):
            offset = 0
            while True:
                following = struct.unpack_from("<I", buffer, offset)[0]
                size = struct.unpack_from("<q", buffer, offset + 40)[0]
                attrs, name_length = struct.unpack_from("<II", buffer, offset + 56)
                name = buffer[offset + 88:offset + 88 + name_length].decode("utf-16-le")
                if name not in (".", "..") and not attrs & 0x400:  # FILE_ATTRIBUTE_REPARSE_POINT
                    is_dir = bool(attrs & 0x10)
                    yield name, is_dir, None if is_dir else size
                if following == 0:
                    break
                offset += following
        error = ctypes.get_last_error()
        if error not in (2, 18):  # Empty directory or enumeration complete.
            raise ctypes.WinError(error)


class AgentFileAccess:
    """Empty by default. A one-off callback is supplied only by the synchronous CLI."""

    def __init__(self, roots: tuple[str, ...] = (), confirm_file: Callable[[str, str], bool] | None = None):
        path_type = Path if sys.platform == "linux" else PureWindowsPath
        if any(not path_type(root).is_absolute() for root in roots):
            raise FileAccessError("AMANE_AGENT_FILE_ROOTS must contain absolute local directory paths.")
        self.roots = tuple(_absolute_path(root) for root in roots)
        self.confirm_file = confirm_file

    def _approved(self, path: Path) -> bool:
        if sys.platform == "linux":
            return any(path.is_relative_to(root) for root in self.roots)
        parts = tuple(map(_path_case, path.parts))
        return any(parts[:len(root.parts)] == tuple(map(_path_case, root.parts)) for root in self.roots)

    @contextmanager
    def _directory(self, path: Path, *, share: int = 1):
        if sys.platform == "linux":
            from amane.agent.linux_files import LinuxFiles

            files = LinuxFiles()
        else:
            files = _WindowsFiles()
        with ExitStack() as stack:
            handle = files.root(path.anchor)
            stack.callback(files.close, handle)
            current = Path(path.anchor)
            files.canonical(handle, current, directory=True)
            for component in path.parts[1:]:
                handle = files.child(handle, component, directory=True, share=share)
                stack.callback(files.close, handle)
                current /= component
                files.canonical(handle, current, directory=True)
            yield files, handle

    def file(
        self, value: str, *, content: str | None = None,
        max_read_bytes: int | None = None, binary: bool = False,
    ):
        if binary and (max_read_bytes is None or content is not None):
            raise FileAccessError("Binary file access requires a bounded read.")
        path = _absolute_path(value)
        create = content is not None
        tool = "write_draft_file" if create else "read_file"
        payload = content.encode("utf-8") if create else None
        try:
            if not self._approved(path) and self.confirm_file is None:
                raise FileAccessError("Configure AMANE_AGENT_FILE_ROOTS to authorise this file.")
            with self._directory(path.parent) as (files, parent):
                needs_confirmation = not self._approved(path)
                if create and needs_confirmation:
                    parent_name = files.canonical(parent, path.parent, directory=True)
                    if not self.confirm_file(tool, str(Path(parent_name) / path.name)):
                        raise FileAccessError("One-off file authorisation was denied.")
                handle = files.child(parent, path.name, directory=False, create=create)
                try:
                    if not create:
                        canonical = files.canonical(handle, path, directory=False)
                        if needs_confirmation and not self.confirm_file(tool, canonical):
                            raise FileAccessError("One-off file authorisation was denied.")
                    if sys.platform == "win32":
                        import msvcrt

                        fd = msvcrt.open_osfhandle(handle, os.O_BINARY | (os.O_WRONLY if create else os.O_RDONLY))
                    else:
                        fd = handle
                except BaseException:
                    files.close(handle)
                    raise
                with os.fdopen(fd, "wb" if create else "rb") as stream:
                    if create:
                        count = stream.write(payload)
                        return {"status": "SUCCESS", "file_path": str(path), "bytes_written": count}
                    if os.fstat(stream.fileno()).st_nlink != 1:
                        raise FileAccessError("Reading hard-linked files is prohibited.")
                    if max_read_bytes is None:
                        return stream.read().decode("utf-8", errors="replace")
                    if max_read_bytes < 1:
                        raise FileAccessError("The read limit must be positive.")
                    raw = stream.read(max_read_bytes + 1)
                    if len(raw) > max_read_bytes:
                        raise FileAccessError(f"The authorized file exceeds the {max_read_bytes}-byte read limit.")
                    return raw if binary else raw.decode("utf-8", errors="replace")
        except FileExistsError as exc:
            raise FileAccessError("Draft already exists. Choose a new filename. The existing file was preserved.") from exc
        except OSError as exc:
            raise FileAccessError(f"{tool} was blocked for {path}: {exc}") from exc

    def mkdir(self, value: str) -> dict:
        path = _absolute_path(value)
        if not self._approved(path):
            raise FileAccessError("Configure AMANE_AGENT_FILE_ROOTS to authorise this directory.")
        try:
            with self._directory(path.parent) as (files, parent):
                try:
                    handle = files.child(parent, path.name, directory=True, create=True)
                except FileExistsError:
                    handle = files.child(parent, path.name, directory=True)
                files.close(handle)
        except OSError as exc:
            raise FileAccessError(f"Could not securely create directory {path}: {exc}") from exc
        return {"status": "SUCCESS", "directory_path": str(path)}

    def delete(self, value: str) -> dict:
        path = _absolute_path(value)
        if not self._approved(path):
            raise FileAccessError("Configure AMANE_AGENT_FILE_ROOTS before requesting deletion in this directory.")
        try:
            with self._directory(path.parent) as (files, parent):
                handle = files.child(parent, path.name, directory=False, delete=True)
                try:
                    canonical = files.canonical(handle, path, directory=False)
                    if sys.platform == "linux":
                        files.delete_entry(parent, path.name, handle)
                    else:
                        files.delete(handle)
                finally:
                    files.close(handle)
        except OSError as exc:
            raise FileAccessError(f"Could not securely delete {path}: {exc}") from exc
        return {"status": "SUCCESS", "deleted_file": canonical}

    def listing(self, value: str, pattern: str | None = None, limit: int = 20) -> list[dict]:
        path = _absolute_path(value)
        if not self._approved(path):
            raise FileAccessError("Configure AMANE_AGENT_FILE_ROOTS to authorise enumeration or search.")
        if pattern is not None and (not pattern or any(c in pattern for c in "/\\:")):
            raise FileAccessError("Use a filename glob such as '*.txt' without path components.")
        results = []

        def collect(files, directory, handle):
            for name, is_dir, size in sorted(files.entries(handle)):
                item = directory / name
                if pattern is None or fnmatch(name, pattern):
                    entry = {"name": name, "is_dir": is_dir, "size_bytes": size}
                    if pattern is not None:
                        entry["path"] = str(item)
                    results.append(entry)
                    if pattern is not None and len(results) >= limit:
                        return
                if pattern is not None and is_dir and name.casefold() not in {".git", ".pixi", "__pycache__"}:
                    try:
                        child = files.child(handle, name, directory=True)
                    except OSError:
                        continue
                    try:
                        files.canonical(child, item, directory=True)
                        collect(files, item, child)
                    except (FileAccessError, OSError):
                        continue
                    finally:
                        files.close(child)
                    if len(results) >= limit:
                        return

        try:
            with self._directory(path) as (files, directory):
                if pattern is None or limit > 0:
                    collect(files, path, directory)
        except OSError as exc:
            raise FileAccessError(f"Could not securely enumerate {path}: {exc}") from exc
        return results
