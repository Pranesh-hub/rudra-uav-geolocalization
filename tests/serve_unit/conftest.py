"""Shared fixtures of the serve unit-test section (tests/serve_unit). See tests/serve_unit/README.md.

Every test runs with: no UAVLOC_* timing overrides in the environment, the SIGALRM handler and the interval timer of the process restored afterwards
(a test of the hard timeout must never leave a timer running into the next test), and no leftover test state in the serve module.
"""
import io
import signal
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]               # the code tree (the folder with geoloc/, configs/, tests/)
HEADER = "filename,lat_sc,lon_sc,alt\n"


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: needs a CUDA GPU (skipped without one)")
    config.addinivalue_line("markers", "slow: takes more than about 5 s")
    config.addinivalue_line("markers", "subproc: starts a Python subprocess")
    config.addinivalue_line("markers", "release: compares the shipped package (submission/) with the working tree; run after scripts/build_submission.py build")
    config.addinivalue_line("markers", "needs_models: reads the shipped models folder (UAVLOC_TEST_MODELS, default ../models_plans or submission/models); skipped when absent")


@pytest.fixture(autouse=True)
def _isolated_process_state(monkeypatch):
    for k in ("UAVLOC_SOFT_S", "UAVLOC_HARD_S", "UAVLOC_SYNC_GUARD", "UAVLOC_TRT_SHARE", "UAVLOC_LANES", "UAVLOC_RELEASE_MEM", "UAVLOC_KEEPHOT"):
        monkeypatch.delenv(k, raising=False)
    old = signal.getsignal(signal.SIGALRM)
    yield
    signal.setitimer(signal.ITIMER_REAL, 0)
    signal.signal(signal.SIGALRM, old)


class RecordingOut(io.StringIO):
    """The protocol stream: counts flushes (every RESULT line must be flushed at once) and records write order in `events` when given."""

    def __init__(self, events=None):
        super().__init__()
        self.flushes = 0
        self.events = events

    def write(self, s):
        if self.events is not None:
            self.events.append(("write", s.rstrip("\n")))
        return super().write(s)

    def flush(self):
        self.flushes += 1
        super().flush()


@pytest.fixture
def loop():
    """run(rows, answer, header=..., events=None, **serve_loop kwargs) -> namespace(n, lines, log, out, text).
    rows: a csv body string, or a list of row strings."""
    from geoloc.serve import server as S

    def run(rows, answer, header=HEADER, events=None, log=None, **kw):
        out, logs = RecordingOut(events), []
        body = rows if isinstance(rows, str) else "".join(r + "\n" for r in rows)

        def lg(line):
            if events is not None:
                events.append(("log", line))
            logs.append(line)
            if log is not None:
                log(line)
        n = S.serve_loop(io.StringIO(header + body), out, answer, lg, **kw)
        return types.SimpleNamespace(n=n, lines=out.getvalue().splitlines(), log=logs, out=out, text=out.getvalue())
    return run


@pytest.fixture
def Answer():
    from geoloc.serve.locator import Answer as A
    return A


@pytest.fixture
def clock():
    """A controllable clock: clk() reads it, clk.t += x moves it."""
    class Clk:
        t = 1000.0

        def __call__(self):
            return self.t
    return Clk()
