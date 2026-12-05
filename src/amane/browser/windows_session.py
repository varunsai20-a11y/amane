"""Amane Browser Foundation - Windows Job Object Contained Browser Session.

Provides a robust, reusable context manager for launching Chrome under a Windows
Job Object with KILL_ON_JOB_CLOSE, loopback-only CDP discovery and validation,
and Playwright connection.
"""

from __future__ import annotations

import asyncio
import ctypes
from ctypes import wintypes
import os
import shutil
import socket
import tempfile
import time
from typing import Any, NamedTuple

from playwright.async_api import Browser, BrowserContext, Page, async_playwright

# -----------------------------------------------------------------------------
# Win32 Constants
# -----------------------------------------------------------------------------
CREATE_SUSPENDED = 0x00000004
NORMAL_PRIORITY_CLASS = 0x00000020

JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
JobObjectBasicProcessIdList = 3
JobObjectExtendedLimitInformation = 9

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
SYNCHRONIZE = 0x00100000

WAIT_OBJECT_0 = 0x00000000
WAIT_TIMEOUT = 0x00000102

ERROR_MORE_DATA = 234
ERROR_INSUFFICIENT_BUFFER = 122
FILE_ATTRIBUTE_REPARSE_POINT = 0x00000400

TCP_TABLE_OWNER_PID_ALL = 5
AF_INET = 2


# -----------------------------------------------------------------------------
# Win32 Structures
# -----------------------------------------------------------------------------
class IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_ulonglong),
        ("WriteOperationCount", ctypes.c_ulonglong),
        ("OtherOperationCount", ctypes.c_ulonglong),
        ("ReadTransferCount", ctypes.c_ulonglong),
        ("WriteTransferCount", ctypes.c_ulonglong),
        ("OtherTransferCount", ctypes.c_ulonglong),
    ]


class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", wintypes.LARGE_INTEGER),
        ("PerJobUserTimeLimit", wintypes.LARGE_INTEGER),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryLimit", ctypes.c_size_t),
        ("PeakJobMemoryLimit", ctypes.c_size_t),
    ]


class STARTUPINFOW(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("lpReserved", wintypes.LPWSTR),
        ("lpDesktop", wintypes.LPWSTR),
        ("lpTitle", wintypes.LPWSTR),
        ("dwX", wintypes.DWORD),
        ("dwY", wintypes.DWORD),
        ("dwXSize", wintypes.DWORD),
        ("dwYSize", wintypes.DWORD),
        ("dwXCountChars", wintypes.DWORD),
        ("dwYCountChars", wintypes.DWORD),
        ("dwFillAttribute", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("wShowWindow", wintypes.WORD),
        ("cbReserved2", wintypes.WORD),
        ("lpReserved2", ctypes.c_void_p),
        ("hStdInput", wintypes.HANDLE),
        ("hStdOutput", wintypes.HANDLE),
        ("hStdError", wintypes.HANDLE),
    ]


class PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("hProcess", wintypes.HANDLE),
        ("hThread", wintypes.HANDLE),
        ("dwProcessId", wintypes.DWORD),
        ("dwThreadId", wintypes.DWORD),
    ]


class MIB_TCPROW_OWNER_PID(ctypes.Structure):
    _fields_ = [
        ("dwState", wintypes.DWORD),
        ("dwLocalAddr", wintypes.DWORD),
        ("dwLocalPort", wintypes.DWORD),
        ("dwRemoteAddr", wintypes.DWORD),
        ("dwRemotePort", wintypes.DWORD),
        ("dwOwningPid", wintypes.DWORD),
    ]


# -----------------------------------------------------------------------------
# Win32 Function Bindings
# -----------------------------------------------------------------------------
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
iphlpapi = ctypes.WinDLL("iphlpapi", use_last_error=True)

CreateJobObjectW = kernel32.CreateJobObjectW
CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
CreateJobObjectW.restype = wintypes.HANDLE

SetInformationJobObject = kernel32.SetInformationJobObject
SetInformationJobObject.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPCVOID, wintypes.DWORD]
SetInformationJobObject.restype = wintypes.BOOL

AssignProcessToJobObject = kernel32.AssignProcessToJobObject
AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
AssignProcessToJobObject.restype = wintypes.BOOL

IsProcessInJob = kernel32.IsProcessInJob
IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
IsProcessInJob.restype = wintypes.BOOL

QueryInformationJobObject = kernel32.QueryInformationJobObject
QueryInformationJobObject.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
QueryInformationJobObject.restype = wintypes.BOOL

CreateProcessW = kernel32.CreateProcessW
CreateProcessW.argtypes = [
    wintypes.LPCWSTR, wintypes.LPWSTR, ctypes.c_void_p, ctypes.c_void_p,
    wintypes.BOOL, wintypes.DWORD, ctypes.c_void_p, wintypes.LPCWSTR,
    ctypes.POINTER(STARTUPINFOW), ctypes.POINTER(PROCESS_INFORMATION),
]
CreateProcessW.restype = wintypes.BOOL

ResumeThread = kernel32.ResumeThread
ResumeThread.argtypes = [wintypes.HANDLE]
ResumeThread.restype = wintypes.DWORD

CloseHandle = kernel32.CloseHandle
CloseHandle.argtypes = [wintypes.HANDLE]
CloseHandle.restype = wintypes.BOOL

TerminateProcess = kernel32.TerminateProcess
TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
TerminateProcess.restype = wintypes.BOOL

OpenProcess = kernel32.OpenProcess
OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
OpenProcess.restype = wintypes.HANDLE

WaitForSingleObject = kernel32.WaitForSingleObject
WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
WaitForSingleObject.restype = wintypes.DWORD

GetExitCodeProcess = kernel32.GetExitCodeProcess
GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
GetExitCodeProcess.restype = wintypes.BOOL

GetProcessTimes = kernel32.GetProcessTimes
GetProcessTimes.argtypes = [
    wintypes.HANDLE,
    ctypes.POINTER(wintypes.FILETIME),
    ctypes.POINTER(wintypes.FILETIME),
    ctypes.POINTER(wintypes.FILETIME),
    ctypes.POINTER(wintypes.FILETIME),
]
GetProcessTimes.restype = wintypes.BOOL

QueryFullProcessImageNameW = kernel32.QueryFullProcessImageNameW
QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
QueryFullProcessImageNameW.restype = wintypes.BOOL

GetFileAttributesW = kernel32.GetFileAttributesW
GetFileAttributesW.argtypes = [wintypes.LPCWSTR]
GetFileAttributesW.restype = wintypes.DWORD

GetExtendedTcpTable = iphlpapi.GetExtendedTcpTable
GetExtendedTcpTable.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD), wintypes.BOOL, wintypes.ULONG, wintypes.DWORD, wintypes.DWORD]
GetExtendedTcpTable.restype = wintypes.DWORD


# -----------------------------------------------------------------------------
# Helper Utilities
# -----------------------------------------------------------------------------
def find_installed_browser() -> tuple[str, str]:
    candidates = [
        (r"C:\Program Files\Google\Chrome\Application\chrome.exe", "Google Chrome"),
        (r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe", "Google Chrome"),
        (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", "Microsoft Edge"),
        (r"C:\Program Files\Microsoft\Edge\Application\msedge.exe", "Microsoft Edge"),
    ]
    for path, name in candidates:
        if os.path.exists(path):
            return path, name
    raise FileNotFoundError("Neither Google Chrome nor Microsoft Edge was found in standard locations.")


def get_job_process_pids(job_handle: wintypes.HANDLE) -> list[int]:
    capacity = 32
    for _ in range(5):
        size_of_ulong_ptr = ctypes.sizeof(ctypes.c_size_t)
        buffer_size = (2 * ctypes.sizeof(wintypes.DWORD)) + (capacity * size_of_ulong_ptr)
        buffer = (ctypes.c_byte * buffer_size)()
        return_length = wintypes.DWORD(0)

        success = QueryInformationJobObject(
            job_handle,
            JobObjectBasicProcessIdList,
            ctypes.byref(buffer),
            buffer_size,
            ctypes.byref(return_length),
        )
        if not success:
            err = ctypes.get_last_error()
            if err == ERROR_MORE_DATA:
                num_assigned = ctypes.cast(buffer, ctypes.POINTER(wintypes.DWORD))[0]
                capacity = max(capacity * 2, num_assigned + 16)
                continue
            raise ctypes.WinError(err)

        num_assigned = ctypes.cast(buffer, ctypes.POINTER(wintypes.DWORD))[0]
        num_in_list = ctypes.cast(buffer, ctypes.POINTER(wintypes.DWORD))[1]
        if num_assigned > num_in_list:
            capacity = num_assigned + 16
            continue

        offset = 2 * ctypes.sizeof(wintypes.DWORD)
        pid_array_type = ctypes.c_size_t * num_in_list
        pid_array = pid_array_type.from_buffer(buffer, offset)
        return [int(pid) for pid in pid_array]

    raise RuntimeError("Failed to retrieve complete Job Object process inventory.")


def get_process_metadata(pid: int) -> tuple[wintypes.HANDLE | None, str, int]:
    h_proc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, False, pid)
    if not h_proc:
        return None, "UNKNOWN_OR_EXITED", 0

    buf = ctypes.create_unicode_buffer(1024)
    buf_size = wintypes.DWORD(1024)
    image_name = buf.value if QueryFullProcessImageNameW(h_proc, 0, buf, ctypes.byref(buf_size)) else "UNKNOWN"

    ft_create = wintypes.FILETIME()
    ft_exit = wintypes.FILETIME()
    ft_kernel = wintypes.FILETIME()
    ft_user = wintypes.FILETIME()
    if GetProcessTimes(h_proc, ctypes.byref(ft_create), ctypes.byref(ft_exit), ctypes.byref(ft_kernel), ctypes.byref(ft_user)):
        creation_time = (ft_create.dwHighDateTime << 32) | ft_create.dwLowDateTime
    else:
        creation_time = 0

    return h_proc, image_name, creation_time


def check_for_reparse_points(path: str) -> bool:
    attrs = GetFileAttributesW(path)
    if attrs != 0xFFFFFFFF and (attrs & FILE_ATTRIBUTE_REPARSE_POINT):
        return True

    for root, dirs, files in os.walk(path):
        for name in dirs:
            dir_path = os.path.join(root, name)
            d_attrs = GetFileAttributesW(dir_path)
            if d_attrs != 0xFFFFFFFF and (d_attrs & FILE_ATTRIBUTE_REPARSE_POINT):
                return True
        for name in files:
            file_path = os.path.join(root, name)
            f_attrs = GetFileAttributesW(file_path)
            if f_attrs != 0xFFFFFFFF and (f_attrs & FILE_ATTRIBUTE_REPARSE_POINT):
                return True
    return False


def get_tcp_listener_for_port(target_port: int) -> tuple[int | None, str | None]:
    size = wintypes.DWORD(0)
    res = GetExtendedTcpTable(None, ctypes.byref(size), False, AF_INET, TCP_TABLE_OWNER_PID_ALL, 0)
    if res != ERROR_INSUFFICIENT_BUFFER and res != 0:
        return None, None

    buffer = (ctypes.c_byte * size.value)()
    if GetExtendedTcpTable(ctypes.byref(buffer), ctypes.byref(size), False, AF_INET, TCP_TABLE_OWNER_PID_ALL, 0) != 0:
        return None, None

    num_entries = ctypes.cast(buffer, ctypes.POINTER(wintypes.DWORD))[0]
    row_size = ctypes.sizeof(MIB_TCPROW_OWNER_PID)
    offset = ctypes.sizeof(wintypes.DWORD)

    for i in range(num_entries):
        row = MIB_TCPROW_OWNER_PID.from_buffer(buffer, offset + (i * row_size))
        port = socket.ntohs(row.dwLocalPort)
        if port == target_port:
            ip = socket.inet_ntoa(ctypes.c_uint32(row.dwLocalAddr).value.to_bytes(4, byteorder="little"))
            return row.dwOwningPid, ip

    return None, None


# -----------------------------------------------------------------------------
# Contained Browser Session (Async Compatible)
# -----------------------------------------------------------------------------
class ContainedBrowserSession:
    """Manages an isolated, Windows Job Object contained Chrome process attached to Playwright."""

    def __init__(self, browser_path: str | None = None) -> None:
        self.browser_path, self.browser_name = (
            (browser_path, "Custom") if browser_path else find_installed_browser()
        )
        self.temp_profile_dir: str | None = None
        self.job_handle: wintypes.HANDLE | None = None
        self.proc_info = PROCESS_INFORMATION()
        self.root_pid: int = 0
        self.root_creation_time: int = 0
        self.cdp_port: int = 0
        self._playwright_mgr: Any = None
        self.playwright: Any = None
        self.browser: Browser | None = None
        self.context: BrowserContext | None = None
        self.page: Page | None = None

    async def start(self) -> Page:
        self.temp_profile_dir = tempfile.mkdtemp(prefix="amane_browser_profile_")

        # 1. Create Job Object & Configure Kill on Close
        self.job_handle = CreateJobObjectW(None, None)
        if not self.job_handle:
            raise ctypes.WinError(ctypes.get_last_error())

        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not SetInformationJobObject(
            self.job_handle, JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info)
        ):
            raise ctypes.WinError(ctypes.get_last_error())

        # 2. Spawn Chrome Suspended with ephemeral remote debugging port
        cmd_line = (
            f'"{self.browser_path}" '
            f'--remote-debugging-port=0 '
            f'--user-data-dir="{self.temp_profile_dir}" '
            f'--no-first-run '
            f'--no-default-browser-check '
            f'about:blank'
        )
        startup_info = STARTUPINFOW()
        startup_info.cb = ctypes.sizeof(STARTUPINFOW)
        cmd_buffer = ctypes.create_unicode_buffer(cmd_line)

        created = CreateProcessW(
            None,
            cmd_buffer,
            None,
            None,
            False,
            CREATE_SUSPENDED | NORMAL_PRIORITY_CLASS,
            None,
            None,
            ctypes.byref(startup_info),
            ctypes.byref(self.proc_info),
        )
        if not created:
            raise ctypes.WinError(ctypes.get_last_error())

        self.root_pid = self.proc_info.dwProcessId

        # 3. Assign process to Job Object before resuming
        if not AssignProcessToJobObject(self.job_handle, self.proc_info.hProcess):
            err = ctypes.get_last_error()
            TerminateProcess(self.proc_info.hProcess, 1)
            raise ctypes.WinError(err)

        in_job = wintypes.BOOL(False)
        if not IsProcessInJob(self.proc_info.hProcess, self.job_handle, ctypes.byref(in_job)) or not in_job.value:
            TerminateProcess(self.proc_info.hProcess, 1)
            raise RuntimeError("Process containment verification failed before thread resume.")

        _, _, self.root_creation_time = get_process_metadata(self.root_pid)

        # 4. Resume Thread
        resumed = ResumeThread(self.proc_info.hThread)
        if resumed == 0xFFFFFFFF:
            raise ctypes.WinError(ctypes.get_last_error())

        # 5. Bounded Polling for DevToolsActivePort
        active_port_file = os.path.join(self.temp_profile_dir, "DevToolsActivePort")
        deadline = time.monotonic() + 10.0
        cdp_port = None

        while time.monotonic() < deadline:
            if os.path.exists(active_port_file):
                try:
                    with open(active_port_file, "r", encoding="utf-8") as f:
                        lines = [line.strip() for line in f.readlines()]
                    if len(lines) >= 1 and lines[0].isdigit():
                        cdp_port = int(lines[0])
                        break
                except (OSError, ValueError):
                    pass
            if WaitForSingleObject(self.proc_info.hProcess, 0) == 0:
                exit_code = wintypes.DWORD()
                if not GetExitCodeProcess(self.proc_info.hProcess, ctypes.byref(exit_code)):
                    raise ctypes.WinError(ctypes.get_last_error())
                raise RuntimeError(
                    f"{self.browser_name} exited before creating DevToolsActivePort "
                    f"(Windows exit code 0x{exit_code.value:08X})."
                )
            await asyncio.sleep(0.2)

        if not cdp_port:
            raise TimeoutError("DevToolsActivePort was not created by browser within timeout.")
        self.cdp_port = cdp_port

        # 6. Validate Endpoint Ownership and Network Binding
        owning_pid, local_ip = get_tcp_listener_for_port(self.cdp_port)
        if local_ip != "127.0.0.1":
            raise PermissionError(f"CDP listener bound to non-loopback interface: {local_ip}")
        if owning_pid != self.root_pid:
            raise PermissionError(f"CDP listener PID ({owning_pid}) does not match root process ({self.root_pid})")

        _, _, verify_creation_time = get_process_metadata(owning_pid)
        if verify_creation_time != self.root_creation_time:
            raise PermissionError("CDP listener creation time does not match root browser process.")

        # 7. Connect Playwright over CDP (Async)
        self._playwright_mgr = async_playwright()
        self.playwright = await self._playwright_mgr.start()
        self.browser = await self.playwright.chromium.connect_over_cdp(f"http://127.0.0.1:{self.cdp_port}")
        self.context = self.browser.contexts[0] if self.browser.contexts else await self.browser.new_context()
        self.page = self.context.pages[0] if self.context.pages else await self.context.new_page()

        return self.page

    async def stop(self) -> None:
        """Disconnects Playwright and cleanly terminates the contained process tree."""
        inventory_handles: list[wintypes.HANDLE] = []

        try:
            # 1. Disconnect Playwright
            if self.browser:
                try:
                    await self.browser.close()
                except Exception:
                    pass
                self.browser = None

            if self.playwright:
                try:
                    await self.playwright.stop()
                except Exception:
                    pass
                self.playwright = None

            self._playwright_mgr = None

            # 2. Capture and retain process handles before closing Job Object
            if self.job_handle:
                try:
                    final_pids = get_job_process_pids(self.job_handle)
                    for pid in final_pids:
                        h_proc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, False, pid)
                        if h_proc:
                            inventory_handles.append(h_proc)
                except Exception:
                    pass

                # Close Job Object handle to terminate entire tree
                CloseHandle(self.job_handle)
                self.job_handle = None

            # 3. Wait for all processes to exit
            for h in inventory_handles:
                WaitForSingleObject(h, 5000)
                CloseHandle(h)

            if self.proc_info.hThread:
                CloseHandle(self.proc_info.hThread)
                self.proc_info.hThread = None
            if self.proc_info.hProcess:
                CloseHandle(self.proc_info.hProcess)
                self.proc_info.hProcess = None

        finally:
            # 4. Safely delete temporary profile without following reparse points
            if self.temp_profile_dir and os.path.exists(self.temp_profile_dir):
                if not check_for_reparse_points(self.temp_profile_dir):
                    for _ in range(5):
                        try:
                            shutil.rmtree(self.temp_profile_dir)
                            break
                        except OSError:
                            await asyncio.sleep(0.3)
                self.temp_profile_dir = None

    async def __aenter__(self) -> Page:
        return await self.start()

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        await self.stop()
