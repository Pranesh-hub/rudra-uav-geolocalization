"""The GPU name used in engine keys, read in a short child process so that the calling process never creates a CUDA context.

The serve process sits idle while the TensorRT build children run. A CUDA context in it (from torch.cuda.get_device_name or a stream) takes
device memory the build then lacks (a Jetson: tactic requests of 1058 / 1162 MB were refused with 633 - 1129 MB available). The child prints
exactly what torch.cuda.get_device_name(0) returns, so the keys are the same as before."""
import subprocess
import sys

_name = None


def gpu_name() -> str:
    global _name
    if _name is None:
        code = "import torch;print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'nogpu')"
        try:
            r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=True)
            _name = r.stdout.strip().splitlines()[-1]
        except Exception:                                                   # noqa: BLE001 - fall back to the in-process query
            import torch
            _name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "nogpu"
    return _name
