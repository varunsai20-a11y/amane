"""Minimal Linux memfd constants for Python builds missing os/fcntl wrappers."""
import ctypes
import os
import sys

F_ADD_SEALS = 1033
F_GET_SEALS = 1034
F_SEAL_SEAL = 0x0001
F_SEAL_SHRINK = 0x0002
F_SEAL_GROW = 0x0004
F_SEAL_WRITE = 0x0008
REQUIRED_SEALS = F_SEAL_WRITE | F_SEAL_SHRINK | F_SEAL_GROW


def create_sealable(name: str) -> int:
    if sys.platform != 'linux':
        raise OSError('Anonymous renderer model transfer requires Linux')
    libc = ctypes.CDLL(None, use_errno=True)
    try:
        function = libc.memfd_create
    except AttributeError as exc:
        raise OSError('Linux memfd_create is unavailable') from exc
    function.argtypes = [ctypes.c_char_p, ctypes.c_uint]
    function.restype = ctypes.c_int
    fd = function(name.encode('ascii'), 0x0001 | 0x0002)  # CLOEXEC | ALLOW_SEALING
    if fd < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return fd
