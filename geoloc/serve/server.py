"""`code/run serve`: the kit's stdin/stdout protocol around the Locator (SPEC section 3).

    code/run serve          READY on stdout once everything is loaded, then one RESULT line per metadata row on stdin.

Rules this file enforces (each has a unit test):
  * STDOUT DISCIPLINE. The protocol writes through a private handle on the original stdout; file descriptor 1 and sys.stdout are
    redirected to stderr before anything else is imported, so no library (or C extension) can put a stray line on the protocol stream.
  * ONE LINE PER ROW, ALWAYS. Every row gets exactly one RESULT line: the answer, or `no_match` when the image fails for any reason
    (bad row, exception, deadline). The process never exits on a bad image, because a crash costs a restart and counts as a failure.
  * WATCHDOG. Soft (29.0 s after the row is read): a further verify candidate is started only if the expected time of one candidate (running
    90th percentile of this image's own candidates, serve.per_candidate_s before the first) still ends before it (with a verified candidate in hand, none after 23 s: verify.stop_if_verified_margin_s 6; the consensus
    passes not after 18 s: verify.consensus.max_elapsed_s). Hard (27.5 s, SIGALRM): what
    is running is stopped; during the verification the answer is made from the candidates finished so far, anywhere else the row is answered
    `no_match`; the next row proceeds. Both are safety nets against the kit's 30 s limit: they never change an answer that is ready before
    them, and every image where one fires is logged (DEADLINE lines).
  * STAGE LOG. One `STAGES` line per image on stderr (decode, coarse, cfog, each verify candidate, early exit, gate, total, deadline flags);
    Nothing from it ever reaches stdout.
  * START-UP FAILURE IS NOT A CRASH. If the models or /data/preprocess cannot be loaded, READY is still printed and every row is answered
    `no_match` (stderr says why), so the container is not restarted into the "three failures in a row" rule.
  * NO CROSS-IMAGE STATE. The answer of a row depends on that row, its image, map/, preprocess/, models/ and code/ only (SPEC section 6):
    random generators are reseeded with a constant before each image (geoloc.serve.determinism), nothing is cached between images but
    the loaded models and the memory-mapped map.
"""

import copy
import csv
import math
import os
import signal
import sys
import time
import traceback

from geoloc.verify.budget import HardTimeout, ImageTrace  # noqa: E402 (the SIGALRM guard raises it; the verification catches it)

SOFT_S = 29.0          # no new candidate is started when its expected time would end past this (geoloc.verify.budget.Budget)
HARD_S = 27.5          # whatever is running is stopped here and the answer is made from the finished candidates
SPEC_LIMIT_S = 30.0    # SPEC section 3.5: the RESULT line must reach the harness within 30 s of the row being sent (a late answer counts as no_match); only used to log the margin


def open_protocol():
    """A private handle on the real stdout. Descriptor 1 (and sys.stdout) then point at stderr for everything else."""
    out = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8", newline="\n")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return out


def fmt_result(filename: str, ans) -> str:
    """RESULT,<filename>,match,<lat>,<lon>,<confidence>   |   RESULT,<filename>,no_match,,,   (position / confidence optional on no_match)."""
    ok = lambda v: v is not None and isinstance(v, (int, float)) and math.isfinite(v)          # noqa: E731
    lat, lon, conf = (getattr(ans, "lat", None), getattr(ans, "lon", None), getattr(ans, "confidence", None))
    c = f"{min(max(float(conf), 0.0), 1.0):.4f}" if ok(conf) else ""
    if getattr(ans, "status", "no_match") == "match" and ok(lat) and ok(lon) and -90 <= lat <= 90 and -180 <= lon <= 180:
        return f"RESULT,{filename},match,{lat:.8f},{lon:.8f},{c}"
    return f"RESULT,{filename},no_match,,,"


class NoMatch:
    status, lat, lon, confidence, reason = "no_match", None, None, None, ""

    def __init__(self, reason=""):
        self.reason = reason


def _device_sync() -> bool:
    """Device-wide CUDA synchronize of the process (torch is already imported by then; it is never imported here)."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return False
    torch.cuda.synchronize()
    return True


def _sync_after_abort(log, why: str) -> None:
    """After a frame that ended in an exception: every TensorRT engine call interrupted between its enqueue and the caller's stream wait must have finished before the next frame starts,
    because the engines share one activation buffer (geoloc/accel/trt_shared.py). Runs after the RESULT line was written. A failure here is logged, never raised. UAVLOC_SYNC_GUARD=0: off."""
    if os.environ.get("UAVLOC_SYNC_GUARD", "1") == "0":
        return
    t0 = time.perf_counter()
    try:
        did = _device_sync()
        log(f"SYNC_GUARD after {why}: {'synchronised' if did else 'no CUDA'} in {1000 * (time.perf_counter() - t0):.1f} ms")
    except Exception as e:                                               # noqa: BLE001 - the next frame must still run
        log(f"SYNC_GUARD after {why}: failed ({type(e).__name__}: {str(e)[:120]})")


def _io_snap() -> dict:
    """Disk traffic counters of this process and the machine (diagnostics): read_bytes (/proc/self/io: bytes fetched from storage), major faults, swap-ins."""
    d = {}
    try:
        for l in open("/proc/self/io"):
            k, v = l.split(":")
            if k in ("read_bytes", "rchar"):
                d[k] = float(v)
    except Exception:                                                    # noqa: BLE001
        pass
    try:
        import resource
        d["majflt"] = float(resource.getrusage(resource.RUSAGE_SELF).ru_majflt)
        for l in open("/proc/vmstat"):
            if l.startswith(("pgmajfault ", "pswpin ")):
                k, v = l.split()
                d[k] = float(v)
    except Exception:                                                    # noqa: BLE001
        pass
    return d


def serve_loop(stdin, proto, answer, log, soft_s=SOFT_S, hard_s=HARD_S, clock=time.monotonic) -> int:
    """Header line, then one RESULT line per row until stdin closes. answer(row: dict, deadline: float) -> object with
    status / lat / lon / confidence (geoloc.serve.locator.Answer). Returns the number of rows answered."""
    reader = csv.reader(stdin)
    header = next(reader, None)
    if not header:
        return 0

    alarm = {"armed": None, "seen": None}                            # when the hard timer was armed / when Python first ran its handler (the signal latency is the gap past hard_s)

    def on_alarm(signum, frame):
        alarm["seen"] = clock()
        try:                                                             # logging only: the call the signal waited for
            log("HARDSTACK " + " | ".join(f"{x.filename.split(chr(47))[-1]}:{x.lineno}:{x.name}" for x in traceback.extract_stack(frame)[-8:]))
        except Exception:                                                # noqa: BLE001
            pass
        raise HardTimeout()
    use_alarm = hasattr(signal, "setitimer")
    if use_alarm:
        signal.signal(signal.SIGALRM, on_alarm)
    n = 0
    for fields in reader:
        if not fields:
            continue
        t0 = clock()
        filename = fields[0]
        reason = ""
        aborted = ""                                                       # "hard timeout" / "error": the frame ended in an exception (see _sync_after_abort)
        _io0 = _io_snap()
        try:
            import faulthandler, sys as _s
            faulthandler.dump_traceback_later(18.0, repeat=False, file=_s.stderr)       # where a frame is stuck at 18 s (diagnostics)
        except Exception:                                                # noqa: BLE001
            pass
        try:
            if len(fields) != len(header):
                raise ValueError(f"row has {len(fields)} fields, the header {len(header)}")
            if use_alarm:
                alarm["armed"], alarm["seen"] = clock(), None
                signal.setitimer(signal.ITIMER_REAL, hard_s)
            ans = answer(dict(zip(header, fields)), t0 + soft_s)
        except HardTimeout:
            ans, reason = NoMatch("hard timeout"), f"HARD TIMEOUT after {hard_s:.1f} s"
            aborted = "hard timeout"
        except Exception as e:                                           # noqa: BLE001 - one bad image must not end the run
            ans, reason = NoMatch(str(e)), f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
            aborted = "error"
        finally:
            if use_alarm:
                signal.setitimer(signal.ITIMER_REAL, 0)
            try:
                import faulthandler
                faulthandler.cancel_dump_traceback_later()
            except Exception:                                            # noqa: BLE001
                pass
        line = fmt_result(filename, ans)
        tw = clock()
        proto.write(line + "\n")
        proto.flush()
        t1 = clock()
        dt = t1 - t0
        tr = (getattr(ans, "info", None) or {}).get("trace")
        flags = tr.flags if isinstance(tr, ImageTrace) else {}
        slow = " SLOW(past the soft deadline)" if dt > soft_s else ""
        log(f"{filename} {line.split(',')[2]} {dt:.2f}s{slow} {reason or getattr(ans, 'reason', '')}")
        if isinstance(tr, ImageTrace):
            log(tr.render(filename))
        elif reason.startswith("HARD TIMEOUT"):
            log(f"STAGES {filename} total={dt:.3f} cands=0 hard=1")
        if flags.get("soft") or flags.get("hard") or reason.startswith("HARD TIMEOUT"):
            log(f"DEADLINE {filename} soft={int(bool(flags.get('soft')))} hard={int(bool(flags.get('hard')) or reason.startswith('HARD TIMEOUT'))} after {dt:.2f}s")
        # MARGIN: the time left to the SPEC limit when the RESULT line was written, how far past the hard deadline it was, the write itself, and, when the hard timer fired, how late
        # Python ran its handler (the signal waits for the C / TensorRT call that is running); the harness measures a little more than `total` (pipe, its own clock)
        late = f" alarm_lag={alarm['seen'] - (alarm['armed'] + hard_s):.3f}" if alarm["seen"] is not None and alarm["armed"] is not None else ""
        _io1 = _io_snap()
        log("IOPROF " + filename + " " + " ".join(f"{k}={_io1[k] - _io0.get(k, 0.0):.0f}" for k in _io1))
        log(f"MARGIN {filename} total={dt:.3f} to_limit={SPEC_LIMIT_S - dt:.3f} over_hard={max(0.0, dt - hard_s):.3f} write={t1 - tw:.4f}{late}")
        if aborted:
            _sync_after_abort(log, aborted)
        n += 1
    return n


# ---- start-up -----------------------------------------------------------------------------------------------------------------

class Paths:
    """Where the kit mounts things (SPEC section 1). UAVLOC_DATA replaces /data for tests on a development machine only."""

    def __init__(self, root=None):
        self.root = os.environ.get("UAVLOC_DATA", "/data") if root is None else str(root)
        j = lambda *p: os.path.join(self.root, *p)                      # noqa: E731
        self.code, self.models, self.preprocess, self.dataset, self.map = j("code"), j("models"), j("preprocess"), j("dataset"), j("map")


def log_to_stderr(msg: str) -> None:
    sys.stderr.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
    sys.stderr.flush()


def use_preprocess_dem(cfg: dict, preprocess_dir: str, log) -> None:
    """Point geometry.dem at the DEM that code/preprocess made. When there is none (code/preprocess found no DEM of the map area), use the
    take-off height instead (flat ground: geometry.height takeoff, no dem_scope), as the configs without a DEM do."""
    from geoloc.preprocess.dem import DEM_NAME
    geo = cfg.setdefault("geometry", {})
    dem = os.path.join(preprocess_dir, "dem", DEM_NAME)
    if os.path.isfile(dem):
        geo["dem"] = dem
        return
    geo.pop("dem", None)
    geo.pop("dem_scope", None)
    if geo.get("height") == "dem_agl":
        geo["height"] = "takeoff"
    log(f"geometry: WARNING no {dem} (see preprocess.log); using the take-off height (flat ground)")


def startup(paths: Paths, log, cfg: dict | None = None, artifacts=None, return_locator: bool = False):
    """Load everything; return answer(row, deadline). Raises when something required is missing (the caller then answers no_match).
    cfg: the serve config; None (`code/run serve`) reads code/config.yaml. A caller may pass a resolved config (a copy is used).
    artifacts, return_locator: for `code/preprocess`' adaptation steps only (geoloc/adapt): artifacts = the W + gate pair to load instead of
    the one `adapted.resolve` picks, return_locator = return the Locator itself (no warm-up) instead of answer()."""
    from geoloc.serve import determinism
    determinism.prepare_environment()
    os.environ.setdefault("TORCH_HOME", os.path.join(paths.models, "torch"))        # vendored DINOv2 hub code + weights
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import yaml

    from geoloc.serve.engine import build_engines, mem_line, prepare_encoder, prepare_matcher
    from geoloc.serve import va as VA
    from geoloc.serve.gate import ServeGate
    from geoloc.serve.locator import Locator
    from geoloc.verify.matchers import make_matcher

    cfg = yaml.safe_load(open(os.path.join(paths.code, "config.yaml"))) if cfg is None else copy.deepcopy(cfg)
    pre = os.path.join(paths.preprocess, "features")
    if not os.path.isfile(os.path.join(paths.preprocess, "manifest.json")):
        raise FileNotFoundError(f"{paths.preprocess}/manifest.json: no preprocess output (run code/preprocess on the map first)")
    cfg["verify"]["xoftr"]["weights"] = os.path.join(paths.models, "xoftr.ckpt")
    from geoloc.serve import adapted
    art = artifacts or adapted.resolve(paths, cfg)                       # W and the V7 gate: the pair fitted on this map when accepted, else the shipped pair
    cfg["coarse"]["query"]["transform_dir"] = art.transform_dir
    log(f"query transform + V7 gate: {art.source}" + (f" ({art.why})" if art.why else ""))
    if (cfg.get("preprocess") or {}).get("dem"):                        # the frozen config builds the DEM in code/preprocess: serve reads that file
        use_preprocess_dem(cfg, paths.preprocess, log)
    log(f"start-up: {mem_line()}")
    plans = build_engines(cfg, paths.models, log)                       # every engine first: nothing large is in memory yet, a build has the RAM to itself
    determinism.configure_torch(log)                                    # only now: it creates a CUDA stream (a CUDA context), device memory a TensorRT build needs
    encoder = prepare_encoder(cfg, paths.models, log, plan=plans["encoder"])
    matcher = prepare_matcher(cfg, paths.models, log, make_matcher({**cfg["verify"], "engine": "torch"}), plans=plans["xoftr"])
    gate = ServeGate.load(os.path.join(paths.models, "gate.joblib"))
    va, vs = None, VA.settings(cfg.get("decide"))
    if vs:                                                            # Venn-Abers V5 / V7 (on in the shipped config): <models>/<decide.va_gate.file>
        vp = art.gate_path
        try:
            va = VA.load_or_fallback(vp, {**vs, "on_load_error": "fail"} if art.source == "adapted" else vs, log)   # raises unless on_load_error is base_gate
        except Exception as e:                                          # noqa: BLE001 - an adapted gate that will not load: the shipped W + gate pair, not a mixed pair
            log(f"ADAPTED V7 GATE NOT LOADED, USING THE SHIPPED W + GATE PAIR: {type(e).__name__}: {str(e)[:200]}")
            art = adapted.shipped_pair(paths, cfg, "adapted gate failed to load")
            cfg["coarse"]["query"]["transform_dir"], vp = art.transform_dir, art.gate_path
            va = VA.load_or_fallback(vp, vs, log)
        if va is None:                                                # base gate fallback: the locator must not expect a VA gate
            cfg["decide"]["va_gate"]["enabled"] = False
        else:
            log(f"va_gate: {vp} ({ {'ag': 'V5', 'all': 'V7'}[va['features']] }, {len(va['model'].cols)} features, scikit-learn {va['scikit_learn']})")
    loc = Locator(cfg, store_dir=pre, map_dir=os.path.join(paths.preprocess, "map"), encoder=encoder, matcher=matcher, gate=gate, log=log,
                  va=va)
    forbidden = [m for m in ("kornia", "lightglue") if m in sys.modules]         # not in the image: the frozen config must never reach them
    log(f"locator ready; forbidden modules imported: {forbidden or 'none'}; {mem_line()}")
    if return_locator:
        return loc

    def answer(row, deadline):
        determinism.reseed()
        return loc.locate(row, os.path.join(paths.dataset, "images", row["filename"]), deadline=deadline)

    try:                                                                # warm CUDA / cuDNN with one synthetic frame; a failure here is harmless
        from geoloc.serve.warmup import warm_up
        warm_up(loc, log)
        from geoloc.serve import gcfreeze
        if os.environ.get("UAVLOC_GCFREEZE") == "1":                     # the warm-up frame has loaded the lazy parts: freeze again
            gcfreeze.install(log)
    except Exception as e:                                               # noqa: BLE001
        log(f"warm-up skipped: {type(e).__name__}: {e}")
    return answer


def deadlines_from_env(environ=None, log=None) -> tuple[float, float]:
    """(soft_s, hard_s): SOFT_S / HARD_S, unless the environment sets UAVLOC_SOFT_S / UAVLOC_HARD_S. For measuring on a development machine only (a short hard limit
    makes the SIGALRM fire inside every kind of call, which measures the signal latency); the harness sets neither."""
    env = os.environ if environ is None else environ
    soft, hard = float(env.get("UAVLOC_SOFT_S", SOFT_S)), float(env.get("UAVLOC_HARD_S", HARD_S))
    if (soft, hard) != (SOFT_S, HARD_S):
        (log or log_to_stderr)(f"DEADLINES OVERRIDDEN by the environment: soft {soft} s, hard {hard} s (shipped {SOFT_S} / {HARD_S}): a measurement run, not a result")
    return soft, hard


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    proto = open_protocol()
    if argv != ["serve"]:
        log_to_stderr("usage: run serve")
        return 2
    paths = Paths()
    try:
        answer = startup(paths, log_to_stderr)
    except Exception as e:                                               # noqa: BLE001
        log_to_stderr(f"START-UP FAILED, every image will be answered no_match: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        answer = lambda row, deadline: NoMatch("start-up failed")      # noqa: E731
    if os.environ.get("UAVLOC_KEEPHOT") == "1":                          # set by the serve profile (geoloc/serve/profile.py): keep the resident library pages hot (mincore), see geoloc/serve/keephot.py
        try:
            from geoloc.serve import keephot
            keephot.start(10.0, log_to_stderr)
        except Exception as e:                                           # noqa: BLE001
            log_to_stderr(f"keephot not started: {e}")
    proto.write("READY\n")
    proto.flush()
    soft_s, hard_s = deadlines_from_env()
    serve_loop(sys.stdin, proto, answer, log_to_stderr, soft_s=soft_s, hard_s=hard_s)
    return 0
