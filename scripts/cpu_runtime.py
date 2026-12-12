"""CPU affinity and native thread pool reporting for experiment runs."""

import ctypes
from ctypes import wintypes
import os


def windows_process():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.argtypes = ()
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    return kernel, kernel.GetCurrentProcess()


def cpu_ids():
    if os.name != "nt":
        return sorted(os.sched_getaffinity(0))

    kernel, process = windows_process()
    pointer = ctypes.POINTER(ctypes.c_size_t)
    kernel.GetProcessAffinityMask.argtypes = (wintypes.HANDLE, pointer, pointer)
    kernel.GetProcessAffinityMask.restype = wintypes.BOOL
    current, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not kernel.GetProcessAffinityMask(process, ctypes.byref(current), ctypes.byref(system)):
        raise ctypes.WinError(ctypes.get_last_error())
    return [index for index in range(current.value.bit_length()) if current.value & (1 << index)]


def restrict_cpu_ids(requested):
    selected = set(requested)
    if not selected or len(selected) != len(requested) or not selected.issubset(cpu_ids()):
        raise ValueError("CPU IDs must be distinct and inside the process's available affinity")

    if os.name == "nt":
        kernel, process = windows_process()
        kernel.SetProcessAffinityMask.argtypes = (wintypes.HANDLE, ctypes.c_size_t)
        kernel.SetProcessAffinityMask.restype = wintypes.BOOL
        mask = sum(1 << index for index in selected)
        if not kernel.SetProcessAffinityMask(process, mask):
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        os.sched_setaffinity(0, selected)

    if cpu_ids() != sorted(selected):
        raise RuntimeError("CPU affinity did not match the selected IDs")


def thread_pools():
    from threadpoolctl import threadpool_info

    pools = threadpool_info()
    if os.name == "nt" and not any(pool["internal_api"] == "openblas" for pool in pools):
        pool = windows_openblas_pool()
        if pool is not None:
            pools.append(pool)
    return pools


def windows_openblas_pool():
    import numpy as np

    # Conda's Windows BLAS shim loads openblas.dll, a name threadpoolctl 3.6 misses.
    matrix = np.ones((32, 32))
    np.matmul(matrix, matrix)
    kernel, _ = windows_process()
    kernel.GetModuleHandleW.argtypes = (wintypes.LPCWSTR,)
    kernel.GetModuleHandleW.restype = wintypes.HMODULE
    module = kernel.GetModuleHandleW("openblas.dll")
    if not module:
        return None

    kernel.GetModuleFileNameW.argtypes = (wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD)
    kernel.GetModuleFileNameW.restype = wintypes.DWORD
    path = ctypes.create_unicode_buffer(32768)
    length = kernel.GetModuleFileNameW(module, path, len(path))
    if not 0 < length < len(path):
        raise ctypes.WinError(ctypes.get_last_error())

    dll = ctypes.CDLL("openblas.dll", handle=module)
    dll.openblas_get_num_threads.argtypes = ()
    dll.openblas_get_num_threads.restype = ctypes.c_int
    dll.openblas_get_config.argtypes = ()
    dll.openblas_get_config.restype = ctypes.c_char_p
    dll.openblas_get_parallel.argtypes = ()
    dll.openblas_get_parallel.restype = ctypes.c_int
    configuration = dll.openblas_get_config().decode("ascii")
    return {
        "user_api": "blas", "internal_api": "openblas", "prefix": "openblas",
        "filepath": path.value, "num_threads": dll.openblas_get_num_threads(),
        "version": configuration.split()[1], "configuration": configuration,
        "threading_layer": {0: "disabled", 1: "pthreads", 2: "openmp"}.get(dll.openblas_get_parallel(), "unknown"),
    }
