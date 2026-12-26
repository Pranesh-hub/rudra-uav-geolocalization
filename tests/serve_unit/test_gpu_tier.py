"""GPU tier (marker `gpu`, skipped without CUDA): the same invariants as the CPU tests, with real CUDA memory and streams. Run on the Jetson when the GPU is idle:
    scripts/run_unit_tests.sh gpu
It is short (seconds) and allocates a few MiB."""
import sys
import time

import pytest

torch = pytest.importorskip("torch")
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU")]

from geoloc.accel import trt_shared as T
from geoloc.serve import server as S


class Ctx:
    def __init__(self):
        self.calls = []

    def set_device_memory(self, ptr, size):
        self.calls.append((ptr, size))


class Engine:
    def __init__(self, need):
        self.device_memory_size_v2 = need

    def create_execution_context(self, strategy=None):
        return Ctx()


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    for name, val in (("_pool", None), ("_contexts", []), ("_lane_pools", {}), ("_lane_ctx", {}), ("_workers", None)):
        monkeypatch.setattr(T, name, val)
    yield


def test_the_real_device_synchronize_waits_for_queued_work():
    x = torch.randn(2048, 2048, device="cuda")
    for _ in range(30):
        x = x @ x / 60
    assert S._device_sync() is True
    assert torch.cuda.current_stream().query()


def test_the_synchronize_waits_for_work_on_another_stream_too():
    """The guard must cover a side stream that the interrupted engine call used (device-wide, not current-stream)."""
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        x = torch.randn(2048, 2048, device="cuda")
        for _ in range(30):
            x = x @ x / 60
    assert S._device_sync() is True and side.query()


def test_the_shared_buffer_is_real_cuda_memory_aligned_and_grows_once_per_size_step():
    c1 = T.make_context(Engine(3 * 1024 ** 2))
    p1 = T._pool
    assert p1.is_cuda and p1.dtype == torch.uint8 and p1.numel() == 3 * 1024 ** 2 + (1 << 20)
    assert p1.data_ptr() % 256 == 0 and c1.calls[-1] == (p1.data_ptr(), p1.numel())
    c2 = T.make_context(Engine(1024))
    assert T._pool is p1 and c2.calls[-1][0] == p1.data_ptr()
    c3 = T.make_context(Engine(9 * 1024 ** 2))
    p3 = T._pool
    assert p3 is not p1 and p3.data_ptr() % 256 == 0 and c1.calls[-1][0] == c2.calls[-1][0] == c3.calls[-1][0] == p3.data_ptr()


def test_the_buffer_survives_a_cache_release_and_a_garbage_collection():
    from geoloc.serve import memory as M
    T.make_context(Engine(1024 ** 2))
    ptr = T._pool.data_ptr()
    M.release()
    torch.cuda.empty_cache()
    assert T._pool.data_ptr() == ptr
    T._pool.fill_(7)
    torch.cuda.synchronize()
    assert int(T._pool[0]) == 7


def test_lane_streams_are_independent_and_results_are_ordered(monkeypatch):
    monkeypatch.setenv("UAVLOC_LANES", "2")
    try:
        out = T.par_run([lambda: int(torch.ones(4, device="cuda").sum()), lambda: int(torch.full((4,), 2.0, device="cuda").sum())])
        assert out == [4, 8]
    finally:
        if T._workers is not None:
            T._workers.shutdown(wait=True)


def test_no_leak_of_cuda_memory_over_many_aborted_frames_with_the_guard(monkeypatch):
    from geoloc.verify.budget import HardTimeout
    import io
    from geoloc.serve.locator import Answer
    monkeypatch.setattr(S, "Answer", Answer, raising=False)

    def ans(row, dl):
        x = torch.randn(512, 512, device="cuda")
        _ = x @ x
        if row["filename"].startswith("h"):
            raise HardTimeout()
        return Answer("match", 1.0, 2.0, 0.5)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    rows = "".join(f"{'h' if i % 2 else 'o'}{i}.png,1,2,3\n" for i in range(100))
    out = io.StringIO()
    n = S.serve_loop(io.StringIO("filename,lat_sc,lon_sc,alt\n" + rows), out, ans, lambda l: None)
    assert n == 100 and len(out.getvalue().splitlines()) == 100
    import gc
    gc.collect()
    assert torch.cuda.memory_allocated() - before < 16 * 1024 ** 2
