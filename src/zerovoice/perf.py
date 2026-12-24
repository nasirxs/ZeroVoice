"""Per-process performance helpers (Phase 3E). Nothing here changes system-wide settings.

Windows 11 may apply power throttling (EcoQoS) to processes without a visible window, e.g. a background generation
worker. Generation is single-thread CPU-bound (kernel launches), so a throttled core slows it directly. A process
may opt *itself* out via SetProcessInformation(ProcessPowerThrottling); the effect ends when the process exits.
"""
from __future__ import annotations

import ctypes
import sys

_PROCESS_POWER_THROTTLING = 4           # PROCESS_INFORMATION_CLASS.ProcessPowerThrottling
_THROTTLING_EXECUTION_SPEED = 0x1
_THROTTLING_CURRENT_VERSION = 1


class _PowerThrottlingState(ctypes.Structure):
    _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]


def disable_power_throttling() -> bool:
    """Ask Windows not to run this process in efficiency mode. Returns True on success; no-op elsewhere."""
    if sys.platform != "win32":
        return False
    st = _PowerThrottlingState(_THROTTLING_CURRENT_VERSION, _THROTTLING_EXECUTION_SPEED, 0)  # control on, state off
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    return bool(k32.SetProcessInformation(k32.GetCurrentProcess(), _PROCESS_POWER_THROTTLING,
                                          ctypes.byref(st), ctypes.sizeof(st)))
