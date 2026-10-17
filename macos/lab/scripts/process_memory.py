"""Optional PID-based macOS footprint observation; never a replacement for guards.

The public rusage_info_v4 layout is defined in Apple's <sys/resource.h>:
https://github.com/apple/darwin-xnu/blob/main/bsd/sys/resource.h
Footprint is kernel ledger accounting, not all resident file-backed model pages.
Do not add it to RSS or infer compressed bytes by subtracting the two.
"""

import ctypes
from collections.abc import Callable
from functools import cache
import sys
from typing import TypedDict, cast

COMPRESSION_NOTE = "Per-process compressed bytes are not exposed by proc_pid_rusage; no privileged task port requested."


class ProcessMemory(TypedDict):
    pid: int
    source: str
    status: str
    footprint_bytes: int | None
    lifetime_peak_footprint_bytes: int | None
    compressed_bytes: None
    compression_note: str
    error: str | None


class RUsageInfoV4(ctypes.Structure):
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64)
        for name in (
            "ri_user_time ri_system_time ri_pkg_idle_wkups ri_interrupt_wkups ri_pageins ri_wired_size "
            "ri_resident_size ri_phys_footprint ri_proc_start_abstime ri_proc_exit_abstime "
            "ri_child_user_time ri_child_system_time ri_child_pkg_idle_wkups ri_child_interrupt_wkups "
            "ri_child_pageins ri_child_elapsed_abstime ri_diskio_bytesread ri_diskio_byteswritten "
            "ri_cpu_time_qos_default ri_cpu_time_qos_maintenance ri_cpu_time_qos_background "
            "ri_cpu_time_qos_utility ri_cpu_time_qos_legacy ri_cpu_time_qos_user_initiated "
            "ri_cpu_time_qos_user_interactive ri_billed_system_time ri_serviced_system_time "
            "ri_logical_writes ri_lifetime_max_phys_footprint ri_instructions ri_cycles ri_billed_energy "
            "ri_serviced_energy ri_interval_max_phys_footprint ri_runnable_time"
        ).split()
    ]
    ri_phys_footprint: int
    ri_lifetime_max_phys_footprint: int


type RUsageQuery = Callable[[int, int, object], int]


@cache
def rusage_query() -> RUsageQuery:
    if sys.platform != "darwin":
        raise OSError("PID footprint requires macOS")
    library = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    query = library.proc_pid_rusage
    query.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    query.restype = ctypes.c_int
    return cast(RUsageQuery, query)


def unavailable(pid: int, error: str | None) -> ProcessMemory:
    return {
        "pid": pid,
        "source": "proc_pid_rusage/RUSAGE_INFO_V4",
        "status": "unavailable",
        "footprint_bytes": None,
        "lifetime_peak_footprint_bytes": None,
        "compressed_bytes": None,
        "compression_note": COMPRESSION_NOTE,
        "error": error,
    }


def read_process_memory(pid: int) -> ProcessMemory:
    result = unavailable(pid, None)
    if type(pid) is not int or not 0 < pid < 2**31:
        result["error"] = "Expected a positive native PID within int32 range"
        return result
    try:
        usage = RUsageInfoV4()
        if rusage_query()(pid, 4, ctypes.byref(usage)) != 0:
            raise OSError(ctypes.get_errno(), "proc_pid_rusage failed")
        result["status"] = "available"
        result["footprint_bytes"] = usage.ri_phys_footprint
        result["lifetime_peak_footprint_bytes"] = usage.ri_lifetime_max_phys_footprint
    except (OSError, AttributeError) as error:
        result["error"] = f"{type(error).__name__}: {error}"
    return result
