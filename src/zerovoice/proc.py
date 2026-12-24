"""Process-tree lifetime control on Windows via Job Objects (ctypes, standard library only).

Two layers keep forced terminations and crashes from leaving GPU processes behind:
- App side: the worker client puts the worker it launches into a kill-on-close job. Hard cancel = TerminateJobObject.
  If the app itself crashes, Windows closes the job handle and the worker tree dies with it.
- Worker side: the worker puts itself into its own kill-on-close job (contain_self), so children it starts later
  (Whisper transcription) die if the worker is killed or crashes.
Nested jobs need Windows 8+ (verified on this machine). Elsewhere these helpers do nothing.
"""
from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes

IS_WIN = sys.platform == "win32"
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_KILL_ON_JOB_CLOSE = 0x2000
_PROCESS_SET_QUOTA, _PROCESS_TERMINATE, _PROCESS_QUERY_LIMITED = 0x0100, 0x0001, 0x1000


class _IoCounters(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong) for n in ("r_ops", "w_ops", "o_ops", "r_bytes", "w_bytes", "o_bytes")]


class _BasicLimit(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]


class _ExtendedLimit(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", _BasicLimit), ("IoInfo", _IoCounters), ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t)]


if IS_WIN:
    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.CreateJobObjectW.restype = wintypes.HANDLE
    _k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    _k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    _k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]
    _k32.GetCurrentProcess.restype = wintypes.HANDLE


class KillOnCloseJob:
    """A job object whose processes are all terminated when it is terminated or its last handle closes."""

    def __init__(self):
        self.handle = None
        if not IS_WIN:
            return
        h = _k32.CreateJobObjectW(None, None)
        if not h:
            raise OSError(ctypes.get_last_error(), "CreateJobObject failed")
        info = _ExtendedLimit()
        info.BasicLimitInformation.LimitFlags = _KILL_ON_JOB_CLOSE
        if not _k32.SetInformationJobObject(h, _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, ctypes.byref(info), ctypes.sizeof(info)):
            err = ctypes.get_last_error()
            _k32.CloseHandle(h)
            raise OSError(err, "SetInformationJobObject failed")
        self.handle = h

    def assign_pid(self, pid: int) -> bool:
        if not self.handle:
            return False
        ph = _k32.OpenProcess(_PROCESS_SET_QUOTA | _PROCESS_TERMINATE | _PROCESS_QUERY_LIMITED, False, pid)
        if not ph:
            return False
        try:
            return bool(_k32.AssignProcessToJobObject(self.handle, ph))
        finally:
            _k32.CloseHandle(ph)

    def assign_current(self) -> bool:
        return bool(self.handle) and bool(_k32.AssignProcessToJobObject(self.handle, _k32.GetCurrentProcess()))

    def terminate(self, exit_code: int = 1) -> bool:
        return bool(self.handle) and bool(_k32.TerminateJobObject(self.handle, exit_code))

    def close(self):
        if self.handle:
            _k32.CloseHandle(self.handle)  # kill-on-close: any remaining member processes end here
            self.handle = None


CREATE_SUSPENDED = 0x00000004
CREATE_NO_WINDOW = 0x08000000


def resume_process(process_handle) -> bool:
    """Resume a process started with CREATE_SUSPENDED (subprocess closes the thread handle, so use NtResumeProcess).

    Starting suspended -> assign to job -> resume guarantees the process is in the job before it can spawn children.
    """
    if not IS_WIN:
        return False
    nt = ctypes.WinDLL("ntdll")
    nt.NtResumeProcess.argtypes = [wintypes.HANDLE]
    return nt.NtResumeProcess(wintypes.HANDLE(int(process_handle))) == 0


_SELF_JOB: KillOnCloseJob | None = None


def contain_self() -> bool:
    """Put this process (and all children it creates afterwards) in a kill-on-close job held for its lifetime."""
    global _SELF_JOB
    if not IS_WIN or _SELF_JOB is not None:
        return _SELF_JOB is not None
    job = KillOnCloseJob()
    if job.assign_current():
        _SELF_JOB = job  # never closed explicitly: the handle closes when this process ends
        return True
    job.close()
    return False
