"""Memory housekeeping for a machine whose RAM is shared with the GPU (Jetson Orin: the CPU, the GPU and /tmp use the same memory).

Two things, both about memory only; neither changes an answer:
  release()            after every image: Python garbage and PyTorch's cached (unused) CUDA blocks go back to the system.
  is_gpu_alloc_error() a single large CUDA allocation that failed (PyTorch reports it on Tegra as an NVML assert, elsewhere as "out of
                       memory"). The images are independent, so Locator.locate frees the cached blocks and runs the same image once more.
UAVLOC_RELEASE_MEM=0 turns both off (an A/B switch for measuring their cost; not needed in a run).

This lives here and not in geoloc.serve.server on purpose: the preprocess imports server.py, so a change to it changes the preprocess fingerprint.
"""

import gc
import os
import sys


_frozen = False


def enabled() -> bool:
    return os.environ.get("UAVLOC_RELEASE_MEM", "1") != "0"


def is_gpu_alloc_error(e: BaseException) -> bool:
    m = str(e)
    return "NVML_SUCCESS" in m or "out of memory" in m.lower()


def release() -> None:
    """Never raises (it runs in a finally block). The serve watchdog's HardTimeout (a BaseException) can arrive here, after the answer is made: it must not
    turn a finished answer into no_match (seen in tests: the gate had answered, the hard-deadline alarm fired in this clean-up, the answer was lost)."""
    try:
        gc.collect()
        global _frozen
        if not _frozen:                                                  # once: the start-up heap leaves every later collection
            gc.freeze()
            _frozen = True
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    except Exception:                                                    # noqa: BLE001
        pass
    except BaseException as e:                                           # noqa: BLE001
        if type(e).__name__ != "HardTimeout":
            raise
