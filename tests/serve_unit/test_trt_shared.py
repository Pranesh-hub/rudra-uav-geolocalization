"""geoloc.accel.trt_shared: ONE activation buffer for all TensorRT execution contexts, and the optional lanes. Tested with fake torch / tensorrt modules (no GPU):
the invariants are about bookkeeping (who points at which buffer, when it grows, what happens on failure), not about the kernels.
The static tests at the end guard the stream-ordering rule that makes sharing safe (every engine call is chained to the previous one)."""
import itertools
import re
import sys
import threading
import time
import types

import pytest

from geoloc.accel import trt_shared as T
from conftest import ROOT

MIB = 1 << 20
_ptr = itertools.count(1)


class FakeTensor:
    def __init__(self, n):
        self._n = n
        self._p = next(_ptr) * 4096

    def numel(self):
        return self._n

    def data_ptr(self):
        return self._p


class FakeCtx:
    def __init__(self):
        self.calls = []

    def set_device_memory(self, ptr, size):
        self.calls.append((ptr, size))

    @property
    def ptr(self):
        return self.calls[-1][0] if self.calls else None


class FakeEngine:
    def __init__(self, need, returns_none=False, drop_attr=False):
        if not drop_attr:
            self.device_memory_size_v2 = need
        self.returns_none, self.created = returns_none, []

    def create_execution_context(self, strategy=None):
        if self.returns_none:
            return None
        c = FakeCtx()
        c.strategy = strategy
        self.created.append(c)
        return c


@pytest.fixture
def fake(monkeypatch):
    """Fake torch + tensorrt in sys.modules, module state of trt_shared reset; returns a namespace with the allocation log."""
    alloc = []

    class Cuda:
        class Stream:
            pass
        set_streams = []

        @staticmethod
        def set_stream(s):
            Cuda.set_streams.append(s)

    def empty(n, dtype=None, device=None):
        if fake_ns.fail_next:
            fake_ns.fail_next = False
            raise RuntimeError("CUDA out of memory (fake)")
        t = FakeTensor(n)
        alloc.append(t)
        return t
    torch = types.SimpleNamespace(empty=empty, uint8="uint8", cuda=Cuda)
    trt = types.SimpleNamespace(ExecutionContextAllocationStrategy=types.SimpleNamespace(USER_MANAGED="USER_MANAGED"))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "tensorrt", trt)
    for name, val in (("_pool", None), ("_contexts", []), ("_lane_pools", {}), ("_lane_ctx", {}), ("_workers", None)):
        monkeypatch.setattr(T, name, val)
    fake_ns = types.SimpleNamespace(alloc=alloc, fail_next=False, torch=torch, trt=trt)
    yield fake_ns
    if T._workers is not None:
        T._workers.shutdown(wait=True)


# ---- make_context -----------------------------------------------------------------------------------------------------------------

def test_the_first_engine_allocates_its_size_plus_one_mib_and_points_its_context_there(fake):
    e = FakeEngine(1000)
    c = T.make_context(e)
    assert len(fake.alloc) == 1 and fake.alloc[0].numel() == 1000 + MIB
    assert c.calls == [(fake.alloc[0].data_ptr(), 1000 + MIB)] and c.strategy == "USER_MANAGED" and T._contexts == [c]


def test_a_smaller_engine_reuses_the_buffer_without_allocating(fake):
    c1 = T.make_context(FakeEngine(5000))
    c2 = T.make_context(FakeEngine(100))
    assert len(fake.alloc) == 1 and c1.ptr == c2.ptr == fake.alloc[0].data_ptr()


def test_an_engine_of_equal_size_does_not_reallocate(fake):
    T.make_context(FakeEngine(777))
    T.make_context(FakeEngine(777))
    assert len(fake.alloc) == 1


def test_a_larger_engine_grows_the_buffer_and_repoints_every_earlier_context(fake):
    c1, c2 = T.make_context(FakeEngine(100)), T.make_context(FakeEngine(200))
    before = c1.ptr
    c3 = T.make_context(FakeEngine(5 * MIB))                 # more than the first buffer (100 + 1 MiB): grows
    new = fake.alloc[-1]
    assert len(fake.alloc) == 2 and new.numel() == 5 * MIB + MIB and c1.ptr != before
    assert c1.ptr == c2.ptr == c3.ptr == new.data_ptr()
    assert all(c.calls[-1][1] == new.numel() for c in (c1, c2, c3))
    assert T._pool is new                                    # kept alive by the module: a freed buffer would be a use-after-free in the engines


def test_the_four_engine_sizes_of_the_serve_path_end_with_one_buffer_of_the_largest(fake):
    ctxs = [T.make_context(FakeEngine(int(g * 1024 ** 3))) for g in (1.0, 0.5, 0.7, 1.1)]
    assert len({c.ptr for c in ctxs}) == 1 and T._pool.numel() == int(1.1 * 1024 ** 3) + MIB
    assert sum(t.numel() for t in fake.alloc[-1:]) < 1.2 * 1024 ** 3


def test_growth_order_does_not_matter_for_the_final_state(fake):
    import random
    sizes = [100, 5 * MIB, 20, 9 * MIB, 7, 9 * MIB, 3, 2 * MIB]
    random.Random(1).shuffle(sizes)
    ctxs = [T.make_context(FakeEngine(s)) for s in sizes]
    assert len({c.ptr for c in ctxs}) == 1 and T._pool.numel() == 9 * MIB + MIB


def test_zero_size_engine_still_gets_the_one_mib_floor(fake):
    c = T.make_context(FakeEngine(0))
    assert c.calls[0][1] == MIB


def test_device_memory_size_may_be_numpy_like(fake):
    class Num:
        def __int__(self):
            return 4096
    c = T.make_context(FakeEngine(Num()))
    assert c.calls[0][1] == 4096 + MIB


def test_share_off_gives_each_context_its_own_default_memory(fake, monkeypatch):
    monkeypatch.setenv("UAVLOC_TRT_SHARE", "0")
    e = FakeEngine(1000)
    c = T.make_context(e)
    assert c.strategy is None and c.calls == [] and not fake.alloc and T._contexts == []


@pytest.mark.parametrize("val", ["1", "", "true", "yes", "2"])
def test_only_the_exact_value_0_switches_sharing_off(fake, monkeypatch, val):
    monkeypatch.setenv("UAVLOC_TRT_SHARE", val)
    c = T.make_context(FakeEngine(10))
    assert c.strategy == "USER_MANAGED"


def test_an_old_tensorrt_without_the_strategy_enum_falls_back_to_a_plain_context(fake):
    fake.trt.ExecutionContextAllocationStrategy = None       # attribute access on None -> AttributeError
    c = T.make_context(FakeEngine(10))
    assert c.strategy is None and not fake.alloc


def test_an_engine_without_device_memory_size_v2_falls_back_to_a_plain_context(fake):
    c = T.make_context(FakeEngine(10, drop_attr=True))
    assert c.strategy is None and not fake.alloc


def test_a_failed_context_creation_raises_and_leaves_the_buffer_alone(fake):
    T.make_context(FakeEngine(100))
    before = (T._pool, list(T._contexts), len(fake.alloc))
    with pytest.raises(RuntimeError, match="execution context"):
        T.make_context(FakeEngine(10 ** 7, returns_none=True))
    assert (T._pool, T._contexts, len(fake.alloc)) == (before[0], before[1], before[2])


def test_an_allocation_failure_while_growing_keeps_the_old_buffer_for_everyone(fake):
    c1 = T.make_context(FakeEngine(100))
    old_ptr = c1.ptr
    fake.fail_next = True
    with pytest.raises(RuntimeError, match="out of memory"):
        T.make_context(FakeEngine(10 ** 9))
    assert c1.ptr == old_ptr and T._pool.data_ptr() == old_ptr
    c3 = T.make_context(FakeEngine(50))                     # the process can still load a small engine afterwards
    assert c3.ptr == old_ptr


def test_a_thousand_contexts_one_buffer(fake):
    ctxs = [T.make_context(FakeEngine(i % 97 * 1000)) for i in range(1000)]
    assert len({c.ptr for c in ctxs}) == 1 and len(T._contexts) == 1000


# ---- lanes() / lane() / no_par() --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("val,expect", [(None, 1), ("1", 1), ("2", 2), ("8", 8), ("0", 1), ("-3", 1)])
def test_lanes_from_the_environment(monkeypatch, val, expect):
    if val is None:
        monkeypatch.delenv("UAVLOC_LANES", raising=False)
    else:
        monkeypatch.setenv("UAVLOC_LANES", val)
    assert T.lanes() == expect


@pytest.mark.parametrize("val", ["abc", "", "1.5", "two"])
def test_a_malformed_lanes_value_raises_valueerror_today(monkeypatch, val):
    """CURRENT BEHAVIOUR: not defaulted to 1. The evaluation never sets it; the test keeps the behaviour visible."""
    monkeypatch.setenv("UAVLOC_LANES", val)
    with pytest.raises(ValueError):
        T.lanes()


def test_the_calling_thread_is_lane_zero_and_lanes_are_thread_local():
    seen = {}
    T._tls.lane = 0

    def other():
        T._tls.lane = 5
        seen["o"] = T.lane()
    t = threading.Thread(target=other)
    t.start()
    t.join()
    assert T.lane() == 0 and seen["o"] == 5


def test_no_par_sets_and_restores_the_flag_also_nested_and_on_error():
    assert not getattr(T._tls, "nopar", False)
    with T.no_par():
        assert T._tls.nopar is True
        with T.no_par():
            assert T._tls.nopar is True
        assert T._tls.nopar is True
    assert T._tls.nopar is False
    with pytest.raises(ValueError):
        with T.no_par():
            raise ValueError()
    assert T._tls.nopar is False


# ---- par_run ----------------------------------------------------------------------------------------------------------------------

def test_without_lanes_par_run_is_sequential_in_the_calling_thread(fake, monkeypatch):
    monkeypatch.delenv("UAVLOC_LANES", raising=False)
    order, tids = [], set()

    def mk(i):
        return lambda: (order.append(i), tids.add(threading.get_ident()), i * 10)[2]
    assert T.par_run([mk(i) for i in range(5)]) == [0, 10, 20, 30, 40]
    assert order == [0, 1, 2, 3, 4] and tids == {threading.get_ident()} and T._workers is None


def test_sequential_mode_stops_at_the_first_exception(fake, monkeypatch):
    ran = []

    def boom():
        raise ValueError("first")
    with pytest.raises(ValueError):
        T.par_run([lambda: ran.append(1), boom, lambda: ran.append(3)])
    assert ran == [1]


@pytest.mark.parametrize("fns,expect", [([], []), ([lambda: 7], [7])])
def test_empty_and_single_lists(fake, monkeypatch, fns, expect):
    monkeypatch.setenv("UAVLOC_LANES", "4")
    assert T.par_run(fns) == expect and T._workers is None


def test_with_lanes_the_callables_really_run_at_the_same_time(fake, monkeypatch):
    monkeypatch.setenv("UAVLOC_LANES", "3")
    bar = threading.Barrier(3, timeout=5)
    out = T.par_run([lambda: (bar.wait(), "a")[1], lambda: (bar.wait(), "b")[1], lambda: (bar.wait(), "c")[1]])
    assert out == ["a", "b", "c"]


def test_the_first_callable_runs_in_the_calling_thread_the_others_in_distinct_worker_lanes(fake, monkeypatch):
    monkeypatch.setenv("UAVLOC_LANES", "3")
    bar = threading.Barrier(3, timeout=5)
    ids = T.par_run([lambda: (bar.wait(), (threading.get_ident(), T.lane()))[1]] * 3)
    assert ids[0] == (threading.get_ident(), 0)
    assert ids[1][0] != ids[0][0] and ids[2][0] != ids[0][0] and ids[1][1] != ids[2][1] and min(ids[1][1], ids[2][1]) >= 1


def test_each_worker_gets_its_own_cuda_stream(fake, monkeypatch):
    monkeypatch.setenv("UAVLOC_LANES", "3")
    fake.torch.cuda.set_streams.clear()
    bar = threading.Barrier(3, timeout=5)
    T.par_run([lambda: bar.wait()] * 3)
    assert len(fake.torch.cuda.set_streams) == 2


def test_concurrency_is_capped_at_the_number_of_lanes(fake, monkeypatch):
    monkeypatch.setenv("UAVLOC_LANES", "3")
    lock, cur, peak = threading.Lock(), [0], [0]

    def work():
        with lock:
            cur[0] += 1
            peak[0] = max(peak[0], cur[0])
        time.sleep(0.05)
        with lock:
            cur[0] -= 1
        return 1
    assert T.par_run([work] * 8) == [1] * 8 and 2 <= peak[0] <= 3


def test_results_keep_the_input_order_whatever_finishes_first(fake, monkeypatch):
    monkeypatch.setenv("UAVLOC_LANES", "4")
    out = T.par_run([(lambda i=i: (time.sleep(0.05 * (4 - i)), i)[1]) for i in range(4)])
    assert out == [0, 1, 2, 3]


def test_an_exception_in_a_worker_is_raised_only_after_all_the_others_finished(fake, monkeypatch):
    monkeypatch.setenv("UAVLOC_LANES", "3")
    done = []

    def slow_main():
        time.sleep(0.15)
        done.append("main")

    def bad():
        raise ValueError("worker failed")

    def slow_worker():
        time.sleep(0.15)
        done.append("w2")
    with pytest.raises(ValueError, match="worker failed"):
        T.par_run([slow_main, bad, slow_worker])
    assert sorted(done) == ["main", "w2"]                    # nothing is still running when par_run returns / raises


def test_a_hard_timeout_in_the_calling_thread_waits_for_the_workers_then_propagates(fake, monkeypatch):
    from geoloc.verify.budget import HardTimeout
    monkeypatch.setenv("UAVLOC_LANES", "2")
    finished = []

    def main_fn():
        raise HardTimeout()

    def worker():
        time.sleep(0.2)
        finished.append(1)
    with pytest.raises(HardTimeout):
        T.par_run([main_fn, worker])
    assert finished == [1]


def test_when_main_and_a_worker_both_fail_the_main_thread_error_wins(fake, monkeypatch):
    monkeypatch.setenv("UAVLOC_LANES", "2")

    def m():
        raise KeyError("main")

    def w():
        raise ValueError("worker")
    with pytest.raises(KeyError):
        T.par_run([m, w])


def test_inside_no_par_the_callables_run_one_after_the_other(fake, monkeypatch):
    monkeypatch.setenv("UAVLOC_LANES", "4")
    tids = set()
    with T.no_par():
        T.par_run([lambda: tids.add(threading.get_ident())] * 4)
    assert tids == {threading.get_ident()}


def test_the_pool_is_created_once_and_reused(fake, monkeypatch):
    monkeypatch.setenv("UAVLOC_LANES", "2")
    T.par_run([lambda: 1, lambda: 2])
    w = T._workers
    T.par_run([lambda: 1, lambda: 2])
    assert T._workers is w


# ---- make_lane_context ------------------------------------------------------------------------------------------------------------

def test_lane_buffers_are_separate_from_the_main_buffer_and_from_each_other(fake):
    main = T.make_context(FakeEngine(500))
    l1 = T.make_lane_context(FakeEngine(300), 1)
    l2 = T.make_lane_context(FakeEngine(300), 2)
    assert len({main.ptr, l1.ptr, l2.ptr}) == 3


def test_a_lane_buffer_grows_and_repoints_only_that_lanes_contexts(fake):
    main = T.make_context(FakeEngine(500))
    a1 = T.make_lane_context(FakeEngine(100), 1)
    b1 = T.make_lane_context(FakeEngine(100), 2)
    a_before, b_before = a1.ptr, b1.ptr
    a2 = T.make_lane_context(FakeEngine(5 * MIB), 1)
    assert a1.ptr == a2.ptr and a1.ptr != a_before and b1.ptr == b_before and a1.ptr != b1.ptr and main.ptr != a1.ptr


def test_lane_context_failure_modes(fake):
    with pytest.raises(RuntimeError, match="lane"):
        T.make_lane_context(FakeEngine(10, returns_none=True), 1)
    assert T._lane_ctx == {} and T._lane_pools == {}


# ---- static guards on the real code (the stream-ordering rule behind the sharing) ----------------------------------------------------

def _sources():
    return {p: p.read_text() for p in (ROOT / "geoloc").rglob("*.py")}


def test_only_trt_shared_creates_execution_contexts_with_a_strategy():
    offenders = [str(p.relative_to(ROOT)) for p, t in _sources().items() if "create_execution_context" in t and p.name != "trt_shared.py"]
    assert offenders == [], f"{offenders} create TensorRT contexts directly: they would own a private activation buffer or bypass the shared one"


def test_the_engine_wrappers_get_their_contexts_from_trt_shared():
    for name in ("trt_dinov2.py", "trt_xoftr.py"):
        assert "from geoloc.accel.trt_shared import make_context" in (ROOT / "geoloc/accel" / name).read_text()


@pytest.mark.parametrize("name", ["trt_dinov2.py", "trt_xoftr.py"])
def test_every_engine_call_is_chained_to_the_previous_work_by_stream_waits(name):
    """The shared buffer is safe only because each engine call waits for the caller's stream before it starts and the caller waits for it afterwards."""
    lines = (ROOT / "geoloc/accel" / name).read_text().splitlines()
    calls = [i for i, l in enumerate(lines) if "execute_async_v3" in l and not l.lstrip().startswith("#")]
    assert calls, "no engine call found: the test must be updated with the code"
    for i in calls:
        before, after = "\n".join(lines[max(0, i - 30):i]), "\n".join(lines[i + 1:i + 14])
        assert re.search(r"\.wait_stream\(", before), f"{name}:{i + 1} engine call without a wait_stream on the way in"
        assert re.search(r"\.wait_stream\(|synchronize\(", after), f"{name}:{i + 1} engine call without a wait or synchronize on the way out"


def test_the_serve_loop_synchronises_the_device_after_an_aborted_frame():
    src = (ROOT / "geoloc/serve/server.py").read_text()
    assert "_sync_after_abort(log, aborted)" in src and src.index("proto.write(line") < src.index("_sync_after_abort(log, aborted)")
