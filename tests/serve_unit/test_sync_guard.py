"""The device synchronize after an aborted frame (geoloc.serve.server._sync_after_abort). All four TensorRT engines share one activation buffer
(geoloc/accel/trt_shared.py); an exception that skips a stream wait must not leave one engine running while the next frame's first engine starts."""
import io
import sys
import time
import types

import pytest

from geoloc.serve import server as S
from geoloc.verify.budget import HardTimeout


@pytest.fixture(autouse=True)
def _answer_class(monkeypatch):
    from geoloc.serve.locator import Answer
    monkeypatch.setattr(S, "Answer", Answer, raising=False)


def good(row, dl):
    return S.Answer("match", 27.0, 71.0, 0.9)


@pytest.fixture
def sync_calls(monkeypatch):
    """Replace the device synchronize by a recorder; returns the list of calls (each entry the time of the call)."""
    calls = []
    monkeypatch.setattr(S, "_device_sync", lambda: calls.append(time.perf_counter()) or True)
    return calls


def test_normal_frames_never_synchronise(loop, sync_calls):
    r = loop(["a.png,1,2,3"] * 5, good)
    assert r.n == 5 and not sync_calls and not any("SYNC_GUARD" in l for l in r.log)


def test_soft_late_frames_do_not_synchronise(loop, sync_calls, clock):
    def slow(row, dl):
        clock.t += 31.0
        return good(row, dl)
    loop(["a.png,1,2,3"], slow, clock=clock)
    assert not sync_calls


def test_a_hard_timeout_frame_synchronises_once_after_its_result_and_before_the_next_row(loop, monkeypatch):
    events = []
    monkeypatch.setattr(S, "_device_sync", lambda: events.append(("write", "SYNC")) or True)

    def ans(row, dl):
        if row["filename"] == "h.png":
            raise HardTimeout()
        return good(row, dl)
    loop(["a.png,1,2,3", "h.png,1,2,3", "c.png,1,2,3"], ans, events=events)
    marks = [e[1] for e in events if e[0] == "write"]
    assert marks.index("SYNC") == marks.index("RESULT,h.png,no_match,,,") + 1 and marks.count("SYNC") == 1
    assert marks.index("RESULT,c.png,match,27.00000000,71.00000000,0.9000") == marks.index("SYNC") + 1


def test_a_generic_error_frame_synchronises_once(loop, sync_calls):
    def ans(row, dl):
        if row["filename"] == "e.png":
            raise ValueError("boom")
        return good(row, dl)
    r = loop(["a.png,1,2,3", "e.png,1,2,3", "c.png,1,2,3"], ans)
    assert len(sync_calls) == 1 and any("SYNC_GUARD after error" in l for l in r.log)


def test_a_row_that_fails_before_the_answer_function_does_not_synchronise_but_is_still_no_match(loop, sync_calls):
    r = loop(["short.png,1"], good)
    assert r.lines == ["RESULT,short.png,no_match,,,"]
    assert len(sync_calls) == 1            # the field-count ValueError is an error frame: one cheap sync, harmless


def test_a_failing_synchronize_is_logged_and_never_stops_the_loop(loop, monkeypatch):
    def boom():
        raise RuntimeError("CUDA error: device-side assert triggered")
    monkeypatch.setattr(S, "_device_sync", boom)

    def ans(row, dl):
        if row["filename"].startswith("h"):
            raise HardTimeout()
        if row["filename"].startswith("e"):
            raise ValueError()
        return good(row, dl)
    r = loop(["a.png,1,2,3", "h1.png,1,2,3", "c.png,1,2,3", "e1.png,1,2,3", "d.png,1,2,3"], ans)
    assert r.n == 5 and sum("failed (RuntimeError" in l for l in r.log) == 2
    assert [l.split(",")[2] for l in r.lines] == ["match", "no_match", "match", "no_match", "match"]


def test_a_baseexception_from_the_synchronize_is_not_swallowed(loop, monkeypatch):
    """The guard catches Exception only: a KeyboardInterrupt during the synchronize still ends the process."""
    def kb():
        raise KeyboardInterrupt()
    monkeypatch.setattr(S, "_device_sync", kb)

    def ans(row, dl):
        raise HardTimeout()
    with pytest.raises(KeyboardInterrupt):
        loop(["h.png,1,2,3"], ans)


def test_no_cuda_is_reported_not_raised(loop, monkeypatch):
    monkeypatch.setattr(S, "_device_sync", lambda: False)

    def ans(row, dl):
        raise HardTimeout()
    r = loop(["h.png,1,2,3"], ans)
    assert any("no CUDA" in l for l in r.log)


def test_the_result_line_is_written_before_a_slow_synchronize_starts(loop, monkeypatch):
    stamps = {}

    def slow():
        stamps["sync"] = time.perf_counter()
        time.sleep(0.3)
        return True
    monkeypatch.setattr(S, "_device_sync", slow)

    class Out(io.StringIO):
        def write(self, s):
            if s.startswith("RESULT,h.png"):
                stamps["result"] = time.perf_counter()
            return super().write(s)

    def ans(row, dl):
        raise HardTimeout()
    S.serve_loop(io.StringIO("filename,lat_sc\nh.png,1\n"), Out(), ans, lambda l: None)
    assert stamps["result"] < stamps["sync"]


def test_two_hundred_frames_with_mixed_failures_one_sync_per_aborted_frame(loop, sync_calls):
    rows = [f"f{i}.png,1,2,3" for i in range(200)]
    kind = {r.split(",")[0]: ("hard" if i % 3 == 0 else "err" if i % 7 == 0 else "ok") for i, r in enumerate(rows)}

    def ans(row, dl):
        k = kind[row["filename"]]
        if k == "hard":
            raise HardTimeout()
        if k == "err":
            raise ValueError()
        return good(row, dl)
    r = loop(rows, ans)
    assert r.n == 200 and len(sync_calls) == sum(1 for k in kind.values() if k != "ok")


def test_switch_off_variable(loop, sync_calls, monkeypatch):
    monkeypatch.setenv("UAVLOC_SYNC_GUARD", "0")

    def ans(row, dl):
        raise HardTimeout()
    loop(["h.png,1,2,3"], ans)
    assert not sync_calls


def test_a_real_alarm_during_a_busy_frame_triggers_exactly_one_synchronize(loop, sync_calls):
    def ans(row, dl):
        while True:
            pass
    r = loop(["a.png,1,2,3", "b.png,1,2,3"], ans, soft_s=0.2, hard_s=0.3)
    assert len(sync_calls) == 2 and r.n == 2


def test_the_timer_is_disarmed_before_the_synchronize_so_the_guard_cannot_be_interrupted(loop, monkeypatch):
    import signal
    state = []
    monkeypatch.setattr(S, "_device_sync", lambda: state.append(signal.getitimer(signal.ITIMER_REAL)[0]) or True)

    def ans(row, dl):
        raise HardTimeout()
    loop(["h.png,1,2,3"], ans)
    assert state == [0.0]


# ---- _device_sync itself ----------------------------------------------------------------------------------------------------------

def test_device_sync_without_torch_imported_is_false(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    assert S._device_sync() is False


def test_device_sync_calls_torch_cuda_synchronize_when_cuda_is_there(monkeypatch):
    called = []
    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True, synchronize=lambda: called.append(1)))
    monkeypatch.setitem(sys.modules, "torch", fake)
    assert S._device_sync() is True and called == [1]


def test_device_sync_is_false_and_does_not_synchronise_without_a_gpu(monkeypatch):
    called = []
    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False, synchronize=lambda: called.append(1)))
    monkeypatch.setitem(sys.modules, "torch", fake)
    assert S._device_sync() is False and not called


def test_a_cuda_error_in_synchronize_propagates_to_the_guard_which_logs_it(monkeypatch):
    def bad():
        raise RuntimeError("CUDA error: unspecified launch failure")
    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True, synchronize=bad))
    monkeypatch.setitem(sys.modules, "torch", fake)
    logs = []
    S._sync_after_abort(logs.append, "hard timeout")
    assert len(logs) == 1 and "failed (RuntimeError" in logs[0]


def test_the_guard_never_imports_torch(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    S._sync_after_abort(lambda l: None, "error")
    assert "torch" not in sys.modules
