"""geoloc.serve.determinism (same inputs, same answer), geoloc.serve.memory (housekeeping that must never raise), geoloc.serve.keephot (resident-page toucher)."""
import ctypes
import os
import random
import sys
import threading
import time
import types

import numpy as np
import pytest

from geoloc.serve import determinism as D
from geoloc.serve import keephot as K
from geoloc.serve import memory as M
from geoloc.verify.budget import HardTimeout


# ---- determinism ------------------------------------------------------------------------------------------------------------------

def draws():
    return (random.random(), float(np.random.rand()), float(__import__("torch").rand(1)))


def test_reseed_makes_every_global_generator_repeat():
    D.reseed()
    a = draws()
    random.random(), np.random.rand(), __import__("torch").rand(3)         # consume
    D.reseed()
    assert draws() == a


def test_reseed_with_other_seeds_differs_and_repeats():
    D.reseed(1)
    a = draws()
    D.reseed(2)
    b = draws()
    D.reseed(1)
    assert a != b and draws() == a


def test_the_answer_cannot_depend_on_what_was_processed_before():
    """The serve answer function calls reseed() first; whatever a previous image drew must not change the next draw."""
    def frame():
        D.reseed()
        return draws()
    first = frame()
    for _ in range(3):
        np.random.rand(1000)
        random.random()
        assert frame() == first


def test_reseed_covers_opencv_when_present():
    cv2 = pytest.importorskip("cv2")
    def draw():
        D.reseed()
        a = np.zeros(5, np.float32)
        cv2.randu(a, 0, 1)                                  # cv2.randu draws from OpenCV's global generator
        return a.copy()
    first = draw()
    cv2.randu(np.zeros(50, np.float32), 0, 1)               # a previous image consumed random numbers
    assert np.array_equal(draw(), first) and first.std() > 0


def test_reseed_survives_missing_optional_libraries(monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)          # import cv2 -> ImportError
    monkeypatch.setitem(sys.modules, "torch", None)
    D.reseed()


def test_reseed_does_not_depend_on_a_file_name_or_a_clock():
    D.reseed()
    a = np.random.rand()
    time.sleep(0.01)
    D.reseed()
    assert np.random.rand() == a


def test_prepare_environment_sets_defaults_but_never_overrides_the_user(monkeypatch):
    for k in ("CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "PYTHONHASHSEED"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    D.prepare_environment()
    assert os.environ["OMP_NUM_THREADS"] == "2" and os.environ["MKL_NUM_THREADS"] == "2"
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == D.CUBLAS and os.environ["PYTHONHASHSEED"] == str(D.SEED)


def test_prepare_environment_defaults_to_four_threads(monkeypatch):
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    D.prepare_environment()
    assert os.environ["OMP_NUM_THREADS"] == "4"


def test_fix_threads_overrides_every_thread_variable(monkeypatch):
    for k in D.THREAD_VARS:
        monkeypatch.setenv(k, "16")
    logs = []
    out = D.fix_threads(3, logs.append)
    assert all(os.environ[k] == "3" for k in D.THREAD_VARS) and out["threads"] == 3 and logs and "fixed to 3" in logs[0]


def test_fix_threads_applies_to_loaded_torch(monkeypatch):
    import torch
    before = torch.get_num_threads()
    try:
        out = D.fix_threads(2)
        assert torch.get_num_threads() == 2 and "torch" in out["applied"]
    finally:
        torch.set_num_threads(before)


def test_one_thread_context_manager_runs_and_restores():
    with D.one_thread():
        x = np.ones((50, 50)) @ np.ones((50, 50))
    assert x[0, 0] == 50


def test_one_thread_without_threadpoolctl_is_a_noop_context(monkeypatch):
    monkeypatch.setitem(sys.modules, "threadpoolctl", None)
    with D.one_thread():
        pass


def test_configure_torch_sets_deterministic_flags_and_reports_them():
    import torch
    logs = []
    state = D.configure_torch(logs.append)
    assert torch.backends.cudnn.benchmark is False and torch.backends.cudnn.deterministic is True
    assert state["deterministic_algorithms"] == "warn_only" and logs and "cudnn_deterministic" in logs[0]


# ---- memory -----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("msg,expect", [("NVML_SUCCESS == r INTERNAL ASSERT FAILED", True), ("CUDA out of memory. Tried to allocate", True),
                                        ("CUDA OUT OF MEMORY", True), ("illegal memory access", False), ("", False), ("nvml_success", False)])
def test_gpu_allocation_errors_are_recognised_from_the_message(msg, expect):
    assert M.is_gpu_alloc_error(RuntimeError(msg)) is expect


def test_is_gpu_alloc_error_on_exceptions_without_a_message():
    assert M.is_gpu_alloc_error(MemoryError()) is False and M.is_gpu_alloc_error(KeyboardInterrupt()) is False


def test_enabled_switch(monkeypatch):
    monkeypatch.delenv("UAVLOC_RELEASE_MEM", raising=False)
    assert M.enabled()
    monkeypatch.setenv("UAVLOC_RELEASE_MEM", "0")
    assert not M.enabled()
    monkeypatch.setenv("UAVLOC_RELEASE_MEM", "1")
    assert M.enabled()


def test_release_runs_and_never_raises():
    M.release()
    M.release()


def test_release_swallows_exceptions_from_the_collector(monkeypatch):
    monkeypatch.setattr(M.gc, "collect", lambda: (_ for _ in ()).throw(RuntimeError("gc broke")))
    M.release()


def test_release_swallows_a_hard_timeout_arriving_in_the_cleanup(monkeypatch):
    """An answer already made must not be lost because the 27.5 s alarm fired in the clean-up (seen on the Nano)."""
    monkeypatch.setattr(M.gc, "collect", lambda: (_ for _ in ()).throw(HardTimeout()))
    M.release()


@pytest.mark.parametrize("exc", [KeyboardInterrupt, SystemExit])
def test_release_does_not_swallow_other_baseexceptions(monkeypatch, exc):
    monkeypatch.setattr(M.gc, "collect", lambda: (_ for _ in ()).throw(exc()))
    with pytest.raises(exc):
        M.release()


def test_release_empties_the_cuda_cache_only_when_cuda_is_initialised(monkeypatch):
    calls = []
    cuda = types.SimpleNamespace(is_available=lambda: True, is_initialized=lambda: False, empty_cache=lambda: calls.append(1))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    M.release()
    assert calls == []
    cuda.is_initialized = lambda: True
    M.release()
    assert calls == [1]


def test_release_does_not_import_torch(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    M.release()
    assert "torch" not in sys.modules


# ---- keephot ----------------------------------------------------------------------------------------------------------------------

def test_regions_are_read_only_file_mappings_outside_the_excluded_data_paths():
    regs = K._regions()
    assert regs, "a Python process always has read-only file mappings"
    for a, b, path in regs:
        assert b > a and path.startswith("/") and not any(x in path for x in K._EXCLUDE)


def test_regions_only_return_non_writable_mappings():
    perms = {}
    for ln in open("/proc/self/maps"):
        p = ln.split(None, 5)
        if len(p) >= 6:
            perms[(int(p[0].split("-")[0], 16))] = p[1]
    for a, b, path in K._regions():
        if a in perms:
            assert perms[a][0] == "r" and perms[a][1] != "w"


def test_regions_survive_an_unreadable_maps_file(monkeypatch):
    real = open

    def fake(path, *a, **k):
        if str(path) == "/proc/self/maps":
            raise OSError("no maps")
        return real(path, *a, **k)
    monkeypatch.setattr("builtins.open", fake)
    assert K._regions() == []


def test_touch_resident_counts_pages_and_skips_regions_mincore_rejects():
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    regs = K._regions()[:20]
    n, r = K.touch_resident(libc, regs)
    assert r == len(regs) and n >= 0

    class Fail:
        @staticmethod
        def mincore(*a):
            return -1
    assert K.touch_resident(Fail, regs) == (0, len(regs))


def test_touch_resident_never_touches_a_page_that_is_not_resident():
    class NoneResident:
        @staticmethod
        def mincore(addr, size, vec):
            return 0                                          # the vector stays all zero: nothing is resident
    assert K.touch_resident(NoneResident, K._regions()[:10])[0] == 0


def test_start_runs_a_daemon_thread_and_logs():
    logs = []
    th = K.start(0.05, logs.append)
    deadline = time.time() + 30                              # the first pass over a process with torch loaded touches a lot of pages
    while time.time() < deadline and not logs:
        time.sleep(0.05)
    assert th.is_alive() and th.daemon and any("keephot:" in l and "MiB resident touched" in l for l in logs)


def test_the_thread_logs_and_ends_when_a_cycle_fails_it_never_raises_into_the_server(monkeypatch):
    monkeypatch.setattr(K, "_regions", lambda: (_ for _ in ()).throw(RuntimeError("maps broke")))
    logs = []
    th = K.start(0.01, logs.append)
    th.join(timeout=3)
    assert not th.is_alive() and any("keephot stopped: RuntimeError" in l for l in logs)


def test_the_cost_of_one_pass_is_small():
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    K.touch_resident(libc, K._regions())
    t0 = time.perf_counter()
    K.touch_resident(libc, K._regions())
    assert time.perf_counter() - t0 < 1.5
