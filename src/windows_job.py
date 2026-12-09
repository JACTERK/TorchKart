"""Own a Windows worker and its descendants without touching other emulators.

The parent keeps the only persistent job handle. Workers attach themselves before
importing training code, then close their temporary handle. Windows kills the
whole job if the manager exits, even when normal Python cleanup cannot run.
"""

import ctypes
import os
import time
from uuid import uuid4


DWORD = ctypes.c_uint32
HANDLE = ctypes.c_void_p
SIZE_T = ctypes.c_size_t
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
JOB_OBJECT_ASSIGN_PROCESS = 0x0001


class BasicLimits(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", DWORD),
        ("MinimumWorkingSetSize", SIZE_T), ("MaximumWorkingSetSize", SIZE_T),
        ("ActiveProcessLimit", DWORD), ("Affinity", SIZE_T),
        ("PriorityClass", DWORD), ("SchedulingClass", DWORD),
    ]


class IOCounters(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in (
        "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
        "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
    )]


class ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", BasicLimits), ("IoInfo", IOCounters),
        ("ProcessMemoryLimit", SIZE_T), ("JobMemoryLimit", SIZE_T),
        ("PeakProcessMemoryUsed", SIZE_T), ("PeakJobMemoryUsed", SIZE_T),
    ]


class Accounting(ctypes.Structure):
    _fields_ = [
        ("TotalUserTime", ctypes.c_int64), ("TotalKernelTime", ctypes.c_int64),
        ("ThisPeriodTotalUserTime", ctypes.c_int64),
        ("ThisPeriodTotalKernelTime", ctypes.c_int64),
        ("TotalPageFaultCount", DWORD), ("TotalProcesses", DWORD),
        ("ActiveProcesses", DWORD), ("TotalTerminatedProcesses", DWORD),
    ]


def _kernel32():
    if os.name != "nt":
        raise OSError("Managed emulator runs require native Windows Python.")
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    signatures = {
        "CreateJobObjectW": ([ctypes.c_void_p, ctypes.c_wchar_p], HANDLE),
        "OpenJobObjectW": ([DWORD, ctypes.c_int, ctypes.c_wchar_p], HANDLE),
        "GetCurrentProcess": ([], HANDLE),
        "AssignProcessToJobObject": ([HANDLE, HANDLE], ctypes.c_int),
        "SetInformationJobObject": ([HANDLE, ctypes.c_int, ctypes.c_void_p, DWORD], ctypes.c_int),
        "QueryInformationJobObject": ([HANDLE, ctypes.c_int, ctypes.c_void_p, DWORD, ctypes.c_void_p], ctypes.c_int),
        "TerminateJobObject": ([HANDLE, ctypes.c_uint], ctypes.c_int),
        "CloseHandle": ([HANDLE], ctypes.c_int),
    }
    for name, (argtypes, restype) in signatures.items():
        function = getattr(api, name)
        function.argtypes = argtypes
        function.restype = restype
    return api


def _check(result):
    if not result:
        raise ctypes.WinError(ctypes.get_last_error())
    return result


class WindowsJob:
    def __init__(self):
        self.api = _kernel32()
        self.name = "Local\\TorchKart-" + uuid4().hex
        self.handle = _check(self.api.CreateJobObjectW(None, self.name))
        try:
            limits = ExtendedLimits()
            limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            _check(self.api.SetInformationJobObject(
                self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits),
            ))
        except BaseException:
            self.close()
            raise

    def terminate_and_wait(self, timeout=10):
        """Verify the job is empty before another run can bind the same port."""
        _check(self.api.TerminateJobObject(self.handle, 1))
        deadline = time.monotonic() + timeout
        while True:
            accounting = Accounting()
            _check(self.api.QueryInformationJobObject(
                self.handle, 1, ctypes.byref(accounting), ctypes.sizeof(accounting), None,
            ))
            if accounting.ActiveProcesses == 0:
                return
            if time.monotonic() >= deadline:
                raise TimeoutError("Emulator job still contains active processes after cleanup.")
            time.sleep(0.05)

    def close(self):
        if self.handle is not None:
            handle, self.handle = self.handle, None
            _check(self.api.CloseHandle(handle))


def join_job(name):
    """Attach this worker; all future emulator launches inherit its membership."""
    api = _kernel32()
    handle = _check(api.OpenJobObjectW(JOB_OBJECT_ASSIGN_PROCESS, False, name))
    try:
        _check(api.AssignProcessToJobObject(handle, api.GetCurrentProcess()))
    finally:
        _check(api.CloseHandle(handle))
