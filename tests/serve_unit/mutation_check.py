"""Mutation check of the serve unit tests: break the code in known ways on a scratch COPY and confirm the suite notices. Run from the code tree:
    python tests/serve_unit/mutation_check.py          (about 30 s per mutation; the copy is made under $TMPDIR and removed)
A mutation that SURVIVES means a behaviour that no test protects: add a test."""
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

M = [
    ("geoloc/serve/server.py", '        if aborted:\n            _sync_after_abort(log, aborted)\n', '', "sync guard call removed"),
    ("geoloc/serve/server.py", '        proto.write(line + "\\n")\n        proto.flush()\n', '        proto.write(line + "\\n")\n', "RESULT line not flushed"),
    ("geoloc/serve/server.py", '                signal.setitimer(signal.ITIMER_REAL, 0)\n            try:\n                import faulthandler\n                faulthandler.cancel',
     '                pass\n            try:\n                import faulthandler\n                faulthandler.cancel', "timer not disarmed after a frame"),
    ("geoloc/serve/server.py", "HARD_S = 27.5", "HARD_S = 29.0", "hard limit moved to 29 s"),
    ("geoloc/serve/server.py", '            aborted = "error"\n', '', "error frames not marked for the sync guard"),
    ("geoloc/serve/server.py", "min(max(float(conf), 0.0), 1.0)", "float(conf)", "confidence not clamped"),
    ("geoloc/serve/server.py", "-90 <= lat <= 90 and -180 <= lon <= 180", "True", "position range check removed"),
    ("geoloc/accel/trt_shared.py", "    for c in _contexts:\n        c.set_device_memory(new.data_ptr(), new.numel())\n    _pool = new", "    _pool = new",
     "growth does not re-point earlier contexts"),
    ("geoloc/accel/trt_shared.py", '    if ctx is None:\n        raise RuntimeError("TensorRT could not create an execution context")\n', "", "no check for a failed context"),
    ("geoloc/verify/budget.py", "if self.clock() + self.expected() <= self.deadline:", "if self.clock() + self.expected() < self.deadline:", "budget deadline made exclusive"),
    ("geoloc/verify/budget.py", "class HardTimeout(BaseException):", "class HardTimeout(Exception):", "HardTimeout swallowed by except Exception"),
    ("geoloc/serve/row.py", "        if not math.isfinite(out[c]):", "        if False:", "finite check on the row removed"),
    ("geoloc/serve/row.py", '"lat": np.nan, "lon": np.nan,', '"lat": r.get("lat", np.nan), "lon": r.get("lon", np.nan),', "truth reaches the meta row"),
    ("geoloc/serve/memory.py", 'if type(e).__name__ != "HardTimeout":', "if True:", "release() no longer swallows a HardTimeout"),
    ("geoloc/serve/profile.py", '"UAVLOC_KEEPHOT": "1"', '"UAVLOC_KEEPHOT": "0"', "keep-hot switched off in the profile"),
    ("configs/serve/r3.yaml", "  per_candidate_s: 2.5", "  per_candidate_s: 3.5", "per-candidate default changed"),
]


def main():
    tmp = Path(tempfile.mkdtemp(prefix="mut_", dir=os.environ.get("TMPDIR")))
    work = tmp / "code"
    for d in ("geoloc", "configs", "tests/serve_unit", "scripts", "experiments"):
        shutil.copytree(ROOT / d, work / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for f in ("pyproject.toml",):
        if (ROOT / f).exists():
            shutil.copy(ROOT / f, work / f)
    env = {**os.environ, "PYTHONPATH": str(work) + os.pathsep + os.environ.get("PYTHONPATH", "").replace(str(ROOT), ""), "CUDA_VISIBLE_DEVICES": ""}
    cmd = [sys.executable, "-m", "pytest", "tests/serve_unit", "-p", "no:cacheprovider", "-W", "ignore", "-q", "-x", "-m", "not gpu and not release and not needs_models"]
    base = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True)
    print("baseline on the copy:", base.stdout.strip().splitlines()[-1])
    if base.returncode != 0:
        print(base.stdout[-1500:])
        return 2
    survived = []
    for rel, old, new, label in M:
        p = work / rel
        src = p.read_text()
        if src.count(old) != 1:
            print(f"SKIP   {label}: pattern found {src.count(old)} times in {rel}")
            continue
        p.write_text(src.replace(old, new))
        t0 = time.time()
        r = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True)
        p.write_text(src)
        failed = [l for l in r.stdout.splitlines() if l.startswith("FAILED")]
        killed = r.returncode != 0
        print(f"{'KILLED ' if killed else 'SURVIVED'} {label:<52} {time.time() - t0:4.0f}s  {failed[0][7:110] if failed else ''}")
        if not killed:
            survived.append(label)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{len(M) - len(survived)} of {len(M)} mutations killed" + (f"; SURVIVED: {survived}" if survived else ""))
    return 1 if survived else 0


if __name__ == "__main__":
    sys.exit(main())
