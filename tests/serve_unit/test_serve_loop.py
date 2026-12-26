"""serve_loop: the protocol loop. One RESULT line per row, whatever the row or the answer function does; the hard timer is always disarmed afterwards;
the answer line is written (and flushed) before anything else about the frame. See also tests/test_serve_server.py for the basic cases."""
import io
import random
import signal
import time

import pytest

from geoloc.serve import server as S
from geoloc.verify.budget import HardTimeout


@pytest.fixture(autouse=True)
def _answer_class(monkeypatch):
    from geoloc.serve.locator import Answer
    monkeypatch.setattr(S, "Answer", Answer, raising=False)


def good(row, dl):
    return S.Answer("match", 27.0, 71.0, 0.9)


def disarmed():
    return signal.getitimer(signal.ITIMER_REAL)[0] == 0.0


# ---- input shapes -----------------------------------------------------------------------------------------------------------------

def test_empty_stdin_and_header_only_answer_nothing(loop):
    assert S.serve_loop(io.StringIO(""), io.StringIO(), good, lambda l: None) == 0
    assert loop("", good).n == 0


def test_crlf_line_endings(loop):
    r = loop("a.png,1,2,3\r\nb.png,1,2,3\r\n", good, header="filename,lat_sc,lon_sc,alt\r\n")
    assert r.n == 2 and all("\r" not in l for l in r.lines) and r.lines[0].startswith("RESULT,a.png,match")


def test_a_utf8_bom_on_the_header_still_gives_one_result_per_row(loop):
    seen = []
    r = loop(["a.png,1,2,3", "b.png,1,2,3"], lambda row, dl: seen.append(sorted(row)) or good(row, dl), header="﻿filename,lat_sc,lon_sc,alt\n")
    assert r.n == 2 and [l.split(",")[1] for l in r.lines] == ["a.png", "b.png"]     # filename comes from the first field; downstream parse_row would reject the BOM column name


def test_blank_lines_are_not_rows(loop):
    r = loop("\n\na.png,1,2,3\n\n\nb.png,1,2,3\n\n", good)
    assert r.n == 2 and len(r.lines) == 2


def test_last_row_without_a_trailing_newline_is_answered(loop):
    assert loop("a.png,1,2,3\nb.png,1,2,3", good).n == 2


def test_quoted_fields_with_commas_and_quotes(loop):
    got = []
    r = loop(['"a,b.png",1,2,3', '"c ""q"" d.png",1,2,3'], lambda row, dl: got.append(row["filename"]) or good(row, dl))
    assert got == ["a,b.png", 'c "q" d.png'] and r.n == 2


@pytest.mark.parametrize("row", ["a.png", "a.png,1", "a.png,1,2", "a.png,1,2,3,4", "a.png,1,2,3,4,5,6,7,8", ",,,", " ,1,2,3"])
def test_wrong_field_counts_are_no_match_and_the_answer_function_is_not_called(loop, row):
    called = []
    r = loop([row, "ok.png,1,2,3"], lambda row, dl: called.append(row["filename"]) or good(row, dl))
    n_fields = len(next(__import__("csv").reader([row])))
    if n_fields != 4:
        assert called == ["ok.png"] and r.lines[0].endswith("no_match,,,")
    assert r.n == 2 and r.lines[-1].startswith("RESULT,ok.png,match")


def test_duplicate_filenames_are_answered_independently(loop):
    k = []
    r = loop(["a.png,1,2,3"] * 3, lambda row, dl: k.append(1) or good(row, dl))
    assert r.n == 3 and len(k) == 3 and r.lines == [r.lines[0]] * 3


def test_empty_filename_field(loop):
    r = loop([",1,2,3"], good)
    assert r.n == 1 and r.lines == ["RESULT,,match,27.00000000,71.00000000,0.9000"]


def test_ten_thousand_rows_have_small_per_row_overhead(loop):
    t0 = time.perf_counter()
    r = loop([f"f{i}.png,1,2,3" for i in range(10000)], good)
    per_row_ms = 1000 * (time.perf_counter() - t0) / 10000
    assert r.n == 10000 and len(r.lines) == 10000
    assert per_row_ms < 5.0, f"serve_loop overhead {per_row_ms:.2f} ms per row: a log or /proc read became heavy"


def test_serve_loop_can_run_twice_in_one_process(loop):
    assert loop(["a.png,1,2,3"], good).n == 1 and loop(["b.png,1,2,3"], good).n == 1 and disarmed()


@pytest.mark.xfail(strict=True, reason="FINDING (low risk): a row that the csv module cannot read (a NUL byte, or a field over 131072 characters) raises csv.Error from "
                                       "`for fields in reader`, which is outside the per-row try, so the whole serve process ends and the harness restarts it. "
                                       "Fix: iterate the reader inside try, log, skip (or answer the row no_match if a filename can be recovered).")
@pytest.mark.parametrize("bad", ["a\x00b.png,1,2,3", "big.png," + "9" * 200000 + ",2,3"])
def test_an_unreadable_csv_row_does_not_end_the_process(loop, bad):
    r = loop([bad, "next.png,1,2,3"], good)
    assert r.lines and r.lines[-1].startswith("RESULT,next.png,match")


# ---- what the answer function returns ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("value", [None, {}, "match", 7, [], object(), (1, 2), b"x", float("nan")])
def test_any_return_value_gives_a_well_formed_line(loop, value):
    r = loop(["a.png,1,2,3", "b.png,1,2,3"], lambda row, dl: value)
    assert r.n == 2 and r.lines == ["RESULT,a.png,no_match,,,", "RESULT,b.png,no_match,,,"]


# ---- exceptions in the answer function --------------------------------------------------------------------------------------------

ERRORS = [ValueError("v"), KeyError("k"), IndexError("i"), ZeroDivisionError("z"), RuntimeError("CUDA error: an illegal memory access"), OSError(5, "io"),
          MemoryError(), RecursionError(), AssertionError("a"), UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad"), FileNotFoundError("img"), TimeoutError("t"),
          NotImplementedError(), StopIteration(), ArithmeticError(), ImportError("no module"), LookupError(), OverflowError(), BufferError(),
          type("Chained", (Exception,), {})("outer")]


@pytest.mark.parametrize("err", ERRORS, ids=lambda e: type(e).__name__)
def test_every_ordinary_exception_gives_no_match_disarms_the_timer_and_the_next_row_runs(loop, err):
    def ans(row, dl):
        if row["filename"] == "bad.png":
            raise err
        return good(row, dl)
    r = loop(["a.png,1,2,3", "bad.png,1,2,3", "c.png,1,2,3"], ans)
    assert r.lines[1] == "RESULT,bad.png,no_match,,," and r.lines[2].startswith("RESULT,c.png,match") and r.n == 3 and disarmed()


def test_the_exception_message_is_logged_with_a_traceback(loop):
    def ans(row, dl):
        raise ValueError("specific message 42")
    r = loop(["a.png,1,2,3"], ans)
    text = "\n".join(r.log)
    assert "ValueError: specific message 42" in text and "Traceback" in text


def test_an_exception_raised_from_another_exception_is_handled(loop):
    def ans(row, dl):
        try:
            raise KeyError("inner")
        except KeyError as e:
            raise RuntimeError("outer") from e
    assert loop(["a.png,1,2,3"], ans).lines == ["RESULT,a.png,no_match,,,"]


@pytest.mark.xfail(strict=True, reason="FINDING (very low risk): the except clause builds NoMatch(str(e)) and the log text from str(e); an exception whose __str__ raises "
                                       "therefore raises inside the handler and ends the serve process. Fix: str(e) in a try, or repr(e).")
def test_an_exception_whose_str_raises_does_not_end_the_process(loop):
    class Hostile(Exception):
        def __str__(self):
            raise RuntimeError("no str for you")

    def ans(row, dl):
        if row["filename"] == "bad.png":
            raise Hostile()
        return good(row, dl)
    r = loop(["bad.png,1,2,3", "c.png,1,2,3"], ans)
    assert r.lines[-1].startswith("RESULT,c.png,match")


@pytest.mark.parametrize("exc", [KeyboardInterrupt, SystemExit, GeneratorExit])
def test_process_level_exits_propagate_out_of_the_loop_and_leave_no_timer(loop, exc):
    """CURRENT BEHAVIOUR, on purpose: Ctrl-C / sys.exit end the process (the harness restarts it); nothing keeps a timer armed."""
    def ans(row, dl):
        raise exc()
    with pytest.raises(exc):
        loop(["a.png,1,2,3"], ans)
    assert disarmed()


# ---- the protocol stream and the log ----------------------------------------------------------------------------------------------

def test_every_result_line_is_flushed_at_once(loop):
    r = loop([f"f{i}.png,1,2,3" for i in range(7)], good)
    assert r.out.flushes == 7


def test_the_result_line_is_written_before_any_log_line_of_the_frame(loop):
    events = []
    loop(["a.png,1,2,3"], good, events=events)
    assert events[0][0] == "write" and events[0][1].startswith("RESULT,a.png")


def test_a_broken_protocol_pipe_ends_the_loop_with_an_error(loop):
    class Broken(io.StringIO):
        def write(self, s):
            raise BrokenPipeError()
    with pytest.raises(BrokenPipeError):
        S.serve_loop(io.StringIO(S_HEADER + "a.png,1,2,3\n"), Broken(), good, lambda l: None)
    assert disarmed()


S_HEADER = "filename,lat_sc,lon_sc,alt\n"


@pytest.mark.xfail(strict=True, reason="FINDING (low risk): the per-frame log calls are not guarded; a log function that raises (stderr closed, a full log volume) "
                                       "ends the serve process AFTER the RESULT line was written, and the following rows are not answered. "
                                       "Fix: wrap the logging of a frame in try/except Exception.")
def test_a_failing_log_function_does_not_stop_later_rows():
    out, calls = io.StringIO(), [0]

    def lg(line):
        calls[0] += 1
        raise OSError("stderr closed")
    try:
        S.serve_loop(io.StringIO(S_HEADER + "a.png,1,2,3\nb.png,1,2,3\nc.png,1,2,3\n"), out, good, lg)
    except OSError:
        pass
    assert len(out.getvalue().splitlines()) == 3


def test_the_log_has_one_stage_and_margin_and_ioprof_line_per_frame(loop):
    r = loop(["a.png,1,2,3", "b.png,1,2,3"], good)
    text = "\n".join(r.log)
    assert text.count("MARGIN ") == 2 and text.count("IOPROF ") == 2


# ---- deadlines handed to the answer, slow frames ----------------------------------------------------------------------------------

def test_the_deadline_is_the_row_start_plus_the_soft_limit_and_is_per_row(loop, clock):
    seen = []

    def ans(row, dl):
        seen.append((clock.t, dl))
        clock.t += 7.5
        return good(row, dl)
    loop(["a.png,1,2,3", "b.png,1,2,3"], ans, clock=clock, soft_s=29.0, hard_s=27.5)
    assert [dl - t for t, dl in seen] == [29.0, 29.0] and seen[1][0] == seen[0][0] + 7.5


def test_a_frame_past_the_soft_limit_is_flagged_slow_and_margin_shows_the_spec_time_left(loop, clock):
    def ans(row, dl):
        clock.t += 31.0
        return good(row, dl)
    r = loop(["a.png,1,2,3"], ans, clock=clock, soft_s=29.0, hard_s=27.5)
    text = "\n".join(r.log)
    assert "SLOW(past the soft deadline)" in text and "to_limit=-1.000" in text and "over_hard=3.500" in text


def test_a_fast_frame_is_not_flagged(loop, clock):
    def ans(row, dl):
        clock.t += 3.0
        return good(row, dl)
    r = loop(["a.png,1,2,3"], ans, clock=clock, soft_s=29.0, hard_s=27.5)
    assert "SLOW" not in "\n".join(r.log) and "to_limit=27.000" in "\n".join(r.log)


# ---- the hard timer (real SIGALRM, short limits) ----------------------------------------------------------------------------------

def test_hardtimeout_is_a_baseexception_so_library_except_clauses_do_not_swallow_it():
    assert issubclass(HardTimeout, BaseException) and not issubclass(HardTimeout, Exception)


def test_a_python_busy_loop_is_stopped_at_the_hard_limit(loop):
    t0 = time.perf_counter()

    def ans(row, dl):
        if row["filename"] == "hang.png":
            while True:
                pass
        return good(row, dl)
    r = loop(["hang.png,1,2,3", "b.png,1,2,3"], ans, soft_s=0.2, hard_s=0.3)
    assert r.lines[0] == "RESULT,hang.png,no_match,,," and r.lines[1].startswith("RESULT,b.png,match")
    assert time.perf_counter() - t0 < 2.0 and disarmed()
    assert any("HARD TIMEOUT" in l for l in r.log) and any("DEADLINE hang.png soft=0 hard=1" in l for l in r.log)


def test_a_sleeping_call_is_interrupted_by_the_hard_limit(loop):
    def ans(row, dl):
        time.sleep(30)
    t0 = time.perf_counter()
    r = loop(["a.png,1,2,3"], ans, soft_s=0.2, hard_s=0.3)
    assert r.lines == ["RESULT,a.png,no_match,,,"] and time.perf_counter() - t0 < 2.0


def test_an_inner_except_exception_does_not_swallow_the_hard_timeout(loop):
    def ans(row, dl):
        try:
            while True:
                pass
        except Exception:                                   # a library's catch-all
            return good(row, dl)
    r = loop(["a.png,1,2,3"], ans, soft_s=0.2, hard_s=0.3)
    assert r.lines == ["RESULT,a.png,no_match,,,"]


def test_finally_blocks_of_the_answer_run_when_the_hard_timeout_unwinds_it(loop):
    cleaned = []

    def ans(row, dl):
        try:
            while True:
                pass
        finally:
            cleaned.append(1)
    loop(["a.png,1,2,3"], ans, soft_s=0.2, hard_s=0.3)
    assert cleaned == [1]


def test_the_timer_is_rearmed_for_every_row_and_does_not_carry_over(loop):
    """A row that used 70% of the limit must not make the next row time out early."""
    def ans(row, dl):
        t_end = time.perf_counter() + 0.21
        while time.perf_counter() < t_end:
            pass
        return good(row, dl)
    r = loop([f"f{i}.png,1,2,3" for i in range(4)], ans, soft_s=0.25, hard_s=0.3)
    assert all(",match," in l for l in r.lines)


def test_the_alarm_handler_logs_where_it_was_stopped(loop):
    def ans(row, dl):
        while True:
            pass
    r = loop(["a.png,1,2,3"], ans, soft_s=0.2, hard_s=0.3)
    assert any(l.startswith("HARDSTACK ") for l in r.log) and any("alarm_lag=" in l for l in r.log)


def test_a_failing_log_inside_the_alarm_handler_still_raises_the_hard_timeout():
    def ans(row, dl):
        while True:
            pass
    n_log = [0]

    def lg(line):
        if line.startswith("HARDSTACK"):
            raise RuntimeError("log broke inside the handler")
        n_log[0] += 1
    out = io.StringIO()
    S.serve_loop(io.StringIO(S_HEADER + "a.png,1,2,3\n"), out, ans, lg, soft_s=0.2, hard_s=0.3)
    assert out.getvalue().strip() == "RESULT,a.png,no_match,,,"


def test_without_setitimer_there_is_no_watchdog_and_the_loop_still_works(loop, monkeypatch):
    import types
    monkeypatch.setattr(S, "signal", types.SimpleNamespace(signal=lambda *a: None, SIGALRM=signal.SIGALRM))      # a platform without setitimer; the real module stays intact
    assert not hasattr(S.signal, "setitimer")
    assert loop(["a.png,1,2,3"], good).n == 1


@pytest.mark.xfail(strict=True, reason="FINDING (tiny window, once per ~10^6 frames): if the SIGALRM handler runs between the end of the answer and the disarming "
                                       "setitimer(0) in the `finally`, HardTimeout is raised inside the finally and leaves serve_loop (the process ends, no RESULT "
                                       "line for that row). Simulated here by raising on the disarm call. Fix: disarm with a nested try/except HardTimeout, or block "
                                       "SIGALRM around the disarm.")
def test_a_signal_landing_in_the_disarm_step_does_not_end_the_process(loop, monkeypatch):
    real, fired = signal.setitimer, [False]

    def wrapper(which, secs, *a):
        if secs == 0 and not fired[0]:
            fired[0] = True
            raise HardTimeout()
        return real(which, secs, *a)
    monkeypatch.setattr(S.signal, "setitimer", wrapper)
    r = loop(["a.png,1,2,3", "b.png,1,2,3"], good, soft_s=5, hard_s=10)
    assert len(r.lines) == 2


# ---- seeded fuzz ------------------------------------------------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fuzz_one_result_line_per_row_in_order_whatever_the_answers_do(loop, seed):
    rng = random.Random(seed)
    kinds = ["ok", "ok", "ok", "nomatch", "raise", "hang", "sleep", "none", "nan", "range", "badrow", "float32like"]
    plan = [rng.choice(kinds) for _ in range(300)]
    names = [f"f{i}.png" for i in range(300)]
    rows = [(f"{n},1,2" if k == "badrow" else f"{n},1,2,3") for n, k in zip(names, plan)]
    kind_of = dict(zip(names, plan))

    def ans(row, dl):
        k = kind_of[row["filename"]]
        if k == "ok":
            return S.Answer("match", rng.uniform(-80, 80), rng.uniform(-170, 170), rng.random())
        if k == "nomatch":
            return S.Answer("no_match")
        if k == "raise":
            raise rng.choice([ValueError, KeyError, RuntimeError, OSError])("x")
        if k == "hang":
            while True:
                pass
        if k == "sleep":
            time.sleep(5)
        if k == "none":
            return None
        if k == "nan":
            return S.Answer("match", float("nan"), 71.0, 0.5)
        if k == "range":
            return S.Answer("match", 95.0, 71.0, 0.5)
        return S.Answer("match", 1.0, 2.0, 0.5)
    r = loop(rows, ans, soft_s=0.03, hard_s=0.05)
    assert r.n == 300 and len(r.lines) == 300 and disarmed()
    for name, k, line in zip(names, plan, r.lines):
        parts = line.split(",")
        assert parts[0] == "RESULT" and parts[1] == name and len(parts) == 6
        assert (parts[2] == "match") == (k in ("ok", "float32like")), (name, k, line)
