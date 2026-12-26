"""One activation buffer for every TensorRT execution context of the serve process.

A context normally owns its activation ("device") memory, sized for the largest shape of its optimisation profile. The four engines of the
serve path (DINOv2 blocks, XoFTR backbone / coarse / fine) need 1.0 + 0.5 + 0.7 + 1.1 GB, i.e. 3.2 GB, although they never run at the same time:
every call waits for the caller's stream before it starts and the caller waits for it after it finishes (trt_dinov2.Dinov2TrtEncoder._run,
trt_xoftr.TrtPart.__call__). On a Jetson, where CPU and GPU share one memory, that 3.2 GB is what makes allocations fail (NvMap error 12).
Here the contexts are created with user-managed memory and all point at one buffer of the size of the largest engine (about 1.1 GB).
The arithmetic is unchanged. UAVLOC_TRT_SHARE=0 restores one buffer per context.
"""
from __future__ import annotations

import os

_pool = None
_contexts: list = []


def make_context(engine):
    import tensorrt as trt
    import torch
    if os.environ.get("UAVLOC_TRT_SHARE", "1") == "0":
        return engine.create_execution_context()
    try:
        strategy = trt.ExecutionContextAllocationStrategy.USER_MANAGED
        need = int(engine.device_memory_size_v2)
    except AttributeError:                                              # an older TensorRT: keep one buffer per context
        return engine.create_execution_context()
    ctx = engine.create_execution_context(strategy)
    if ctx is None:
        raise RuntimeError("TensorRT could not create an execution context")
    _ensure(need, torch)
    ctx.set_device_memory(_pool.data_ptr(), _pool.numel())
    _contexts.append(ctx)
    return ctx


def _ensure(need: int, torch) -> None:
    """Grow the shared buffer to at least `need` bytes. Only runs while an engine is being loaded (no engine call is in flight)."""
    global _pool
    if _pool is not None and _pool.numel() >= need:
        return
    new = torch.empty(need + (1 << 20), dtype=torch.uint8, device="cuda")      # torch allocations are 512-byte aligned (TensorRT wants 256)
    for c in _contexts:
        c.set_device_memory(new.data_ptr(), new.numel())
    _pool = new


# ---- lanes (UAVLOC_LANES=N, default 1 = off): N matcher calls at the same time, each in its own thread with its own CUDA stream and its own TensorRT contexts
# and activation buffer (lane 0 = the calling thread and the shared buffer above). The arithmetic of every call is unchanged; only calls that are independent
# (the canvas and render-match checks of a candidate, the consensus passes) are started together.
import threading

_tls = threading.local()
_lane_pools: dict = {}
_lane_ctx: dict = {}
_workers = None
_wlock = threading.Lock()


import contextlib


@contextlib.contextmanager
def no_par():
    """Inside this block par_run in this thread runs its callables one after the other (the block itself is already one of several parallel tasks)."""
    old = getattr(_tls, "nopar", False)
    _tls.nopar = True
    try:
        yield
    finally:
        _tls.nopar = old


def lanes() -> int:
    return max(1, int(os.environ.get("UAVLOC_LANES", "1")))


def lane() -> int:
    return getattr(_tls, "lane", 0)


def make_lane_context(engine, lane_id: int):
    import tensorrt as trt
    import torch
    ctx = engine.create_execution_context(trt.ExecutionContextAllocationStrategy.USER_MANAGED)
    if ctx is None:
        raise RuntimeError("TensorRT could not create an execution context (lane)")
    need = int(engine.device_memory_size_v2)
    with _wlock:
        pool = _lane_pools.get(lane_id)
        if pool is None or pool.numel() < need:
            new = torch.empty(need + (1 << 20), dtype=torch.uint8, device="cuda")
            for c in _lane_ctx.get(lane_id, []):
                c.set_device_memory(new.data_ptr(), new.numel())
            _lane_pools[lane_id] = pool = new
        ctx.set_device_memory(pool.data_ptr(), pool.numel())
        _lane_ctx.setdefault(lane_id, []).append(ctx)
    return ctx


def _init_worker(counter=[0]):
    import torch
    with _wlock:
        counter[0] += 1
        _tls.lane = counter[0]
    torch.cuda.set_stream(torch.cuda.Stream())


def par_run(fns):
    """Results of the zero-argument callables, in order. With UAVLOC_LANES=N > 1 up to N of them run at the same time (the first in this thread); the call
    returns only after all of them finished, also when one raised (the first exception is re-raised then)."""
    n = lanes()
    if n <= 1 or len(fns) <= 1 or getattr(_tls, "nopar", False):
        return [f() for f in fns]
    global _workers
    from concurrent.futures import ThreadPoolExecutor, wait
    if _workers is None:
        _workers = ThreadPoolExecutor(max_workers=n - 1, thread_name_prefix="lane", initializer=_init_worker)
    out = [None] * len(fns)
    err = None
    for w0 in range(0, len(fns), n):
        wave = list(range(w0, min(w0 + n, len(fns))))
        futs = {i: _workers.submit(fns[i]) for i in wave[1:]}
        try:
            out[wave[0]] = fns[wave[0]]()
        except BaseException as e:                       # a HardTimeout of this thread: the others are waited for first
            err = err or e
        wait(list(futs.values()))
        for i, f in futs.items():
            try:
                out[i] = f.result()
            except BaseException as e:
                err = err or e
        if err is not None:
            raise err
    return out
