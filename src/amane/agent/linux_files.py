"""Directory-descriptor implementation for allowlisted Linux file operations."""

import os
from pathlib import Path
import stat


class LinuxFiles:
    def root(self, path: str) -> int:
        return os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)

    close = staticmethod(os.close)

    def canonical(self, handle: int, expected: Path, *, directory: bool) -> str:
        target = os.readlink(f"/proc/self/fd/{handle}")
        metadata = os.fstat(handle)
        kind_matches = stat.S_ISDIR(metadata.st_mode) if directory else stat.S_ISREG(metadata.st_mode)
        if target != str(expected) or not kind_matches:
            raise OSError("The file or directory changed while being opened.")
        return target

    def child(self, parent: int, name: str, *, directory: bool, create: bool = False,
              delete: bool = False, share: int = 1) -> int:
        flags = os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
        if directory:
            if create:
                os.mkdir(name, mode=0o700, dir_fd=parent)
            flags |= os.O_DIRECTORY
        elif create:
            flags |= os.O_WRONLY | os.O_CREAT | os.O_EXCL
        return os.open(name, flags, mode=0o600, dir_fd=parent)

    def delete_entry(self, parent: int, name: str, handle: int) -> None:
        current = os.stat(name, dir_fd=parent, follow_symlinks=False)
        opened = os.fstat(handle)
        if not os.path.samestat(current, opened) or current.st_nlink != 1:
            raise OSError("The target changed or is hard linked.")
        os.unlink(name, dir_fd=parent)

    def entries(self, handle: int):
        with os.scandir(handle) as entries:
            for entry in entries:
                try:
                    metadata = entry.stat(follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if stat.S_ISDIR(metadata.st_mode):
                    yield entry.name, True, None
                elif stat.S_ISREG(metadata.st_mode) and metadata.st_nlink == 1:
                    yield entry.name, False, metadata.st_size
