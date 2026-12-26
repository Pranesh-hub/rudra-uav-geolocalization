"""geoloc.verify.budget: the soft budget, the per-image trace, fallbacks, the memory reader. Nothing here may carry state from one image to the next."""
import gc
import time

import pytest

from geoloc.verify import budget as B


@pytest.fixture(autouse=True)
def _no_current_trace():
    B.current = None
    yield
    B.current = None


class Clk:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


# ---- Budget -----------------------------------------------------------------------------------------------------------------------

def test_default_expectation_before_any_candidate():
    assert B.Budget(deadline=200.0, per_candidate_s=2.5).expected() == 2.5


def test_expectation_is_the_90th_percentile_of_this_image_only():
    b = B.Budget(deadline=0)
    for s in [1, 1, 1, 1, 1, 1, 1, 1, 1, 10]:
        b.record(s)
    assert b.expected() == pytest.approx(1.9)
    assert B.Budget(deadline=0).expected() == 2.5          # a fresh budget (next image) knows nothing of the previous one


def test_allow_next_is_inclusive_at_the_deadline():
    c = Clk(100.0)
    b = B.Budget(deadline=102.5, per_candidate_s=2.5, clock=c)
    assert b.allow_next() is True and not b.soft_fired
    c.t = 100.0000001
    assert b.allow_next() is False and b.soft_fired is True


def test_soft_fired_stays_set_once_set():
    c = Clk(100.0)
    b = B.Budget(deadline=101.0, per_candidate_s=2.5, clock=c)
    assert not b.allow_next() and b.soft_fired
    b.record(0.1)
    b.allow_next()
    assert b.soft_fired


def test_a_slow_candidate_in_this_image_stops_further_candidates():
    c = Clk(0.0)
    b = B.Budget(deadline=29.0, per_candidate_s=2.5, clock=c)
    c.t = 20.0
    assert b.allow_next()
    b.record(9.0)
    c.t = 21.0
    assert not b.allow_next()                              # 21 + 9 > 29


@pytest.mark.parametrize("deadline", [float("inf"), 1e12])
def test_an_infinite_deadline_always_allows(deadline):
    assert B.Budget(deadline=deadline).allow_next()


def test_a_deadline_in_the_past_never_allows_even_the_default_expectation():
    assert not B.Budget(deadline=time.monotonic() - 1.0).allow_next()


def test_zero_and_negative_times_are_accepted():
    b = B.Budget(deadline=1e18)
    b.record(0.0)
    b.record(-1.0)
    assert b.expected() <= 0.0 and b.allow_next()


# ---- ImageTrace -------------------------------------------------------------------------------------------------------------------

def test_stages_accumulate_and_total_comes_first_in_the_line():
    t = B.ImageTrace()
    t.add("decode", 0.25)
    t.add("decode", 0.25)
    t.add("coarse", 1.0)
    line = t.end().render("a.png")
    assert line.startswith("STAGES a.png total=") and "decode=0.500" in line and "coarse=1.000" in line


def test_candidates_take_the_attempts_noted_before_them_and_clear_them():
    t = B.ImageTrace()
    t.attempt(pol="normal", inliers=41, verified=False, seconds=0.85, q=(296, 296), m=(544, 544))
    t.attempt(pol="inverted", inliers=52, verified=True, seconds=1.2, q=(296, 296), m=(544, 544))
    t.candidate(engine="trt", inliers=52, verified=True, seconds=2.1)
    t.candidate(engine="trt", inliers=3, verified=False, seconds=0.5)
    line = t.render("f.png")
    assert "c1=trt/52/1/2.10/a=n:41:0:0.85,i:52:1:1.20/q=296x296/m=544x544" in line and "c2=trt/3/0/0.50" in line and "cands=2" in line


def test_render_with_no_candidates_and_odd_filenames():
    assert B.ImageTrace().end().render("with space.png").startswith("STAGES with space.png total=")
    assert "cands=0" in B.ImageTrace().end().render("a.png")


def test_candidate_with_missing_keys_renders_defaults_not_an_error():
    t = B.ImageTrace()
    t.candidate()
    assert "c1=?/0/0/0.00" in t.render("a.png")


def test_attempt_without_optional_keys_is_rendered():
    t = B.ImageTrace()
    t.attempt(pol="normal")
    t.candidate(engine="torch")
    assert "a=n:0:0:0.00/q=/m=" in t.render("a.png")


def test_fallbacks_are_counted_in_stage_order_and_the_first_detail_is_kept_and_cut():
    t = B.ImageTrace()
    t.fallback("fine", "engine error", "x" * 500)
    t.fallback("encoder", "canvas outside the profile", "seq 15630")
    t.fallback("encoder", "canvas outside the profile", "seq 99999")
    t.fallback("coarse", "no engine")
    lst = t.fallback_list()
    assert [f["stage"] for f in lst] == ["encoder", "coarse", "fine"]
    assert lst[0]["n"] == 2 and lst[0]["detail"] == "seq 15630" and len(lst[2]["detail"]) == 240


def test_unknown_fallback_stage_sorts_last_without_error():
    t = B.ImageTrace()
    t.fallback("zzz", "k")
    t.fallback("encoder", "k")
    assert [f["stage"] for f in t.fallback_list()] == ["encoder", "zzz"]


def test_note_fallback_is_a_noop_outside_an_image_and_recorded_inside():
    B.note_fallback("fine", "engine error")                 # no trace: must not raise
    t = B.begin()
    B.note_fallback("fine", "engine error", "d")
    assert t.fallback_list()[0]["n"] == 1


def test_expected_fallback_set_is_the_known_large_canvas_case_only():
    assert B.EXPECTED_FALLBACKS == {("encoder", "canvas outside the profile")}
    assert set(B.FALLBACK_STAGES) == {"encoder", "backbone", "coarse", "fine"}


# ---- begin / finish / stage -------------------------------------------------------------------------------------------------------

def test_begin_finish_pairing_and_double_finish():
    t = B.begin()
    assert B.current is t
    done = B.finish()
    assert done is t and "total" in done.stages and B.current is None
    assert B.finish() is None


def test_a_second_begin_replaces_the_trace_it_does_not_merge():
    a = B.begin()
    a.add("x", 1.0)
    b = B.begin()
    assert b is not a and "x" not in b.stages


def test_stage_is_a_noop_without_a_trace():
    with B.stage("anything"):
        pass
    assert B.current is None


def test_stage_records_time_even_when_the_block_raises():
    t = B.begin()
    with pytest.raises(ValueError):
        with B.stage("work"):
            time.sleep(0.02)
            raise ValueError()
    assert t.stages["work"] >= 0.019


def test_stage_records_time_when_a_hard_timeout_unwinds_it():
    t = B.begin()
    with pytest.raises(B.HardTimeout):
        with B.stage("work"):
            raise B.HardTimeout()
    assert "work" in t.stages


def test_nested_stages_each_get_their_own_time():
    t = B.begin()
    with B.stage("outer"):
        with B.stage("inner"):
            time.sleep(0.01)
    assert t.stages["outer"] >= t.stages["inner"] > 0


def test_gc_time_during_an_image_goes_to_the_gc_stage():
    t = B.begin()
    gc.collect()
    assert "gc" in t.stages and t.stages["gc"] >= 0


def test_the_gc_hook_is_registered_once_however_often_images_start():
    for _ in range(5):
        B.begin()
    assert gc.callbacks.count(B._gc_timer) == 1


def test_gc_callback_outside_an_image_is_harmless():
    B.current = None
    B._gc_timer("start", {})
    B._gc_timer("stop", {})


# ---- memory() ---------------------------------------------------------------------------------------------------------------------

def test_memory_reports_rss_and_avail_in_mib():
    m = B.memory()
    assert m["rss"] > 10 and m["avail"] > 10 and set(m) <= {"rss", "swap", "avail", "gpu"}


def test_memory_never_raises_when_proc_is_unreadable(monkeypatch):
    def nope(*a, **k):
        raise OSError("no /proc")
    monkeypatch.setattr("builtins.open", nope)
    assert B.memory() == {}


def test_memory_never_raises_on_garbage_proc_content(monkeypatch):
    import io
    real = open

    def fake(path, *a, **k):
        return io.StringIO("VmRSS: abc kB\n") if str(path) == "/proc/self/status" else real(path, *a, **k)
    monkeypatch.setattr("builtins.open", fake)
    B.memory()                                             # ValueError is caught


def test_end_adds_the_memory_flags_to_the_line():
    assert "rss=" in B.ImageTrace().end().render("a.png")
