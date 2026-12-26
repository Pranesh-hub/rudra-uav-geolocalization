"""The real `serve` entry point in a subprocess with a fake answer function: stdout carries READY and RESULT lines only, whatever the answer function prints or writes
to fd 1; a hang is cut at the hard limit; the process ends cleanly at EOF; the deadline overrides are announced. No models, no GPU."""
import os
import subprocess
import sys
import textwrap

import pytest

from conftest import ROOT

pytestmark = pytest.mark.subproc

DRIVER = textwrap.dedent('''
    import os, sys
    sys.path.insert(0, r"%(root)s")
    from geoloc.serve import server as S
    from geoloc.serve.locator import Answer
    MODE = os.environ.get("FAKE_MODE", "normal")

    def fake_startup(paths, log):
        if MODE == "startup_fails":
            raise RuntimeError("models missing")
        log("fake startup done")
        def answer(row, deadline):
            f = row["filename"]
            print("noise from print", f)
            os.write(1, ("noise from fd 1 " + f + "\\n").encode())
            sys.stderr.write("noise to stderr\\n")
            if f.startswith("hang"):
                while True:
                    pass
            if f.startswith("boom"):
                raise RuntimeError("boom")
            if f.startswith("nomatch"):
                return Answer("no_match")
            return Answer("match", 27.0, 71.0, 0.9)
        return answer
    S.startup = fake_startup
    sys.exit(S.main(sys.argv[1:]))
''')


def run(stdin, env=None, args=("serve",), timeout=60):
    drv = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"serve_driver_{os.getpid()}.py")
    with open(drv, "w") as f:
        f.write(DRIVER % {"root": str(ROOT)})
    e = {**os.environ, "PYTHONPATH": str(ROOT), "UAVLOC_DATA": "/nonexistent", **(env or {})}
    try:
        p = subprocess.run([sys.executable, drv, *args], input=stdin, capture_output=True, text=True, env=e, timeout=timeout)
    finally:
        os.unlink(drv)
    return p


HEADER = "filename,lat_sc,lon_sc,alt\n"


def test_stdout_is_exactly_ready_then_one_result_per_row_and_noise_goes_to_stderr():
    p = run(HEADER + "a.png,1,2,3\nboom.png,1,2,3\nnomatch.png,1,2,3\nb.png,1,2,3\n")
    assert p.returncode == 0
    assert p.stdout.splitlines() == ["READY", "RESULT,a.png,match,27.00000000,71.00000000,0.9000", "RESULT,boom.png,no_match,,,",
                                     "RESULT,nomatch.png,no_match,,,", "RESULT,b.png,match,27.00000000,71.00000000,0.9000"]
    assert "noise from print a.png" in p.stderr and "noise from fd 1 a.png" in p.stderr and "fake startup done" in p.stderr


def test_ready_is_printed_once_before_any_result_even_with_no_rows():
    p = run(HEADER)
    assert p.returncode == 0 and p.stdout == "READY\n"


def test_empty_stdin_ends_cleanly_after_ready():
    p = run("")
    assert p.returncode == 0 and p.stdout == "READY\n"


def test_a_failed_startup_still_prints_ready_and_answers_every_row_no_match():
    p = run(HEADER + "a.png,1,2,3\nb.png,1,2,3\n", env={"FAKE_MODE": "startup_fails"})
    assert p.returncode == 0 and p.stdout.splitlines() == ["READY", "RESULT,a.png,no_match,,,", "RESULT,b.png,no_match,,,"]
    assert "START-UP FAILED" in p.stderr and "models missing" in p.stderr


@pytest.mark.parametrize("args", [[], ["serv"], ["serve", "extra"], ["--help"]])
def test_wrong_arguments_exit_2_without_ready(args):
    p = run("", args=args)
    assert p.returncode == 2 and "READY" not in p.stdout and "usage" in p.stderr


def test_a_hanging_frame_is_cut_at_the_hard_limit_and_the_next_rows_are_answered():
    import time
    t0 = time.perf_counter()
    p = run(HEADER + "hang1.png,1,2,3\na.png,1,2,3\nhang2.png,1,2,3\nb.png,1,2,3\n", env={"UAVLOC_SOFT_S": "0.5", "UAVLOC_HARD_S": "1.0"})
    assert p.returncode == 0 and time.perf_counter() - t0 < 20
    assert [l.split(",")[2] for l in p.stdout.splitlines()[1:]] == ["no_match", "match", "no_match", "match"]
    assert "DEADLINES OVERRIDDEN by the environment" in p.stderr and "HARD TIMEOUT" in p.stderr


def test_without_overrides_the_shipped_deadlines_are_used_and_not_announced():
    p = run(HEADER + "a.png,1,2,3\n")
    assert "OVERRIDDEN" not in p.stderr


def test_a_missing_last_newline_and_crlf_input():
    p = run("filename,lat_sc,lon_sc,alt\r\na.png,1,2,3\r\nb.png,1,2,3")
    assert p.stdout.splitlines()[1:] == ["RESULT,a.png,match,27.00000000,71.00000000,0.9000", "RESULT,b.png,match,27.00000000,71.00000000,0.9000"]


def test_a_thousand_rows_through_the_real_entry_point():
    rows = "".join(f"f{i}.png,1,2,3\n" for i in range(1000))
    p = run(HEADER + rows)
    lines = p.stdout.splitlines()
    assert p.returncode == 0 and len(lines) == 1001 and lines[-1].startswith("RESULT,f999.png,match")


def test_keephot_failure_does_not_stop_the_server(monkeypatch):
    p = run(HEADER + "a.png,1,2,3\n", env={"UAVLOC_KEEPHOT": "1"})
    assert p.returncode == 0 and p.stdout.splitlines()[-1].startswith("RESULT,a.png,match")


def test_a_malformed_deadline_override_stops_the_process_before_the_first_row():
    """CURRENT BEHAVIOUR: float('abc') raises in main after READY. The harness never sets these; the test keeps the behaviour visible."""
    p = run(HEADER + "a.png,1,2,3\n", env={"UAVLOC_HARD_S": "abc"})
    assert p.returncode != 0 and "RESULT" not in p.stdout
