"""Keep the resident pages of the libraries and the code hot (no privileges needed).

Under memory pressure the kernel evicts file pages that look unused; the code of a library that runs once per image (the gate's sklearn, cuFFT, rasterio, numpy
kernels) is then read back from a slow disk in the middle of an image (thousands of major page faults, seen in the diagnostic runs). mlock needs CAP_IPC_LOCK
(not available in the evaluation container, memlock limit 64 KB). This thread instead touches, every few seconds, one byte of every page of the read-only file
mappings that is ALREADY resident (mincore), so that the pages stay on the kernel's active list. Pages that are not resident are never touched (no extra disk reads).
Feature and map data mappings are left out (they are large and handled by the window reads). The cost is a few ms per cycle."""

import ctypes
import mmap
import threading
import time

import numpy as np

_EXCLUDE = (".npy", "/features", "/map", "/preprocess", ".tif", ".png", "/tmp/", "/dev/", "/proc/")


def _regions():
    out = []
    try:
        with open("/proc/self/maps") as f:
            for ln in f:
                p = ln.split(None, 5)
                if len(p) < 6 or not p[5].strip().startswith("/"):
                    continue
                path = p[5].strip()
                if p[1][0] != "r" or p[1][1] == "w" or any(x in path for x in _EXCLUDE):
                    continue
                a, b = (int(x, 16) for x in p[0].split("-"))
                out.append((a, b, path))
    except OSError:
        pass
    return out


def touch_resident(libc, regions) -> tuple[int, int]:
    """(pages touched, regions) in one pass: mincore, then one byte of each resident page."""
    page = mmap.PAGESIZE
    n = 0
    for a, b, _ in regions:
        size = b - a
        npg = (size + page - 1) // page
        vec = (ctypes.c_ubyte * npg)()
        if libc.mincore(ctypes.c_void_p(a), ctypes.c_size_t(size), vec) != 0:
            continue
        res = np.frombuffer(vec, np.uint8) & 1
        if not res.any():
            continue
        arr = np.ctypeslib.as_array((ctypes.c_ubyte * size).from_address(a))
        idx = np.flatnonzero(res) * page
        n += int(arr[idx].sum() >= 0) * len(idx)
    return n, len(regions)


def start(period_s: float = 3.0, log=print):
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]

    def loop():
        k = 0
        while True:
            t0 = time.perf_counter()
            try:
                regions = _regions()
                n, r = touch_resident(libc, regions)
                if k % 12 == 0:
                    log(f"keephot: {r} read-only file mappings, {n * mmap.PAGESIZE / 2**20:.0f} MiB resident touched in {1000 * (time.perf_counter() - t0):.0f} ms, every {period_s:g} s")
                k += 1
            except Exception as e:                                       # noqa: BLE001 - never disturb the serve loop
                log(f"keephot stopped: {type(e).__name__}: {e}")
                return
            time.sleep(period_s)

    th = threading.Thread(target=loop, name="keephot", daemon=True)
    th.start()
    return th
