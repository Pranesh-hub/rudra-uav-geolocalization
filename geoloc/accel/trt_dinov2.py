"""DINOv2 as a TensorRT engine for the ONLINE query side (features.engine: trt).

    python -m geoloc.accel.trt_dinov2 build ONNX ENGINE ...   # engine from the ONNX (serve start-up does this in a child process when no prebuilt plan in models/engines matches)
    enc = make_online_encoder(cfg)               # Dinov2TrtEncoder if features.engine is trt

The model is split. Patch embedding, the position-embedding interpolation (shape dependent, bicubic)
and the CLS / register tokens stay in PyTorch (`prepare_tokens_with_masks`); the 12 transformer blocks
plus the final norm run in TensorRT with a dynamic batch and sequence length, so ONE engine serves every
canvas size (n x n cells, n odd) of the coarse query and of CropTTA. fp16 inside the engine, like the
PyTorch encoder; the engine's input and output stay float32.

The unmasked forward (query.fill zero | mean | pushpull) runs on the engine; a masked fill (attnmask) runs on it
only with UAVLOC_PACKED=1 (the valid patch tokens packed, _packed_call; set by the serve profile), else it raises here.

A call whose sequence length (1 + registers + n x n) is outside the engine's profile runs on the PyTorch encoder instead (the same model,
fp16 as features.fp16), so a frame with a larger canvas than the profile foresaw still gets its features; `fallbacks` counts these calls
and `last_fallback` says why (geoloc.serve.locator logs one line per frame and adds them to the STAGES line's fb=). Offline map encoding stays on the PyTorch encoder, so the feature
store is unchanged. An engine is specific to the GPU and the TensorRT version: build it on the machine
that runs it (the file name carries both).
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from geoloc.offline.features import Dinov2Encoder

ENGINE_DIR = Path("outputs/engines")
IN_NAME, OUT_NAME = "tokens", "patch_tokens"
# optimisation profile: batch 1..16 (R rotations x polarities per coarse query: 5 x 1 below coarse.low_alt.below_m, 1 x 2 above
# coarse.high_alt.above_m; CropTTA crops, or an offline tile batch of 16), canvases n = 17..125 cells (n * n patches), `opt` n = 27. The level is chosen from the NADIR footprint
# (geoloc.coarse.levels) but the canvas from the real, tilted one (geoloc.coarse.query.footprint_size_m), so tilt makes canvases larger:
# The Pokhran frames (100-2017 m, tilt up to 22 deg) with serve.camera_f_scale 0.985 have 20 of 500 frames above 95 cells:
# 97 x12, 99 x4, 103, 105, 111, 121, 123, 125 x2. Serve centre-crops every canvas to coarse.query.max_cells (95), so all run on
# the engine. A canvas beyond the profile runs on the PyTorch encoder for that call (Dinov2TrtEncoder.__call__). The profile is NOT wider because the build cannot be: at n = 135 TensorRT's attention needed ~5.4 GB of
# scratch for one tactic (it grows with the square of the sequence: n^4) and the build failed on an 8 GB GPU, which made
# the whole encoder fall back to PyTorch; the shipped plan (n up to 125) was built on the 16 GB Orin NX. The engine file name hashes the profile, so the loader and the preflight only find an engine built with
# exactly this profile; an engine built with another profile is not used.
DEFAULT_PROFILE = {"batch": (1, 5, 16), "n": (17, 27, 125)}


def _attention_forward(self, x, is_causal: bool = False):
    """DINOv2's Attention.forward with q, k, v split on the channel axis instead of
    torch.unbind(reshape(B, N, 3, H, D), 2): the same maths, but TensorRT 10.3 computes the unbind
    version wrongly (cosine ~0.1 against PyTorch on the attention block alone; found by bisecting)."""
    import torch
    B, N, C = x.shape
    H = self.num_heads
    q, k, v = [t.reshape(B, N, H, C // H).transpose(1, 2) for t in self.qkv(x).chunk(3, dim=-1)]
    o = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=is_causal)
    return self.proj(o.transpose(1, 2).reshape(B, N, C))


def _blocks_module(model):
    """tokens (B, 1 + registers + N, C) -> patch tokens (B, N, C): the blocks and the final norm.
    The attention forward is replaced (see _attention_forward) on the model passed in."""
    import types

    import torch

    for blk in model.blocks:
        blk.attn.forward = types.MethodType(_attention_forward, blk.attn)

    class Blocks(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.blocks, self.norm, self.n_extra = m.blocks, m.norm, 1 + m.num_register_tokens

        def forward(self, t):
            for blk in self.blocks:
                t = blk(t)
            return self.norm(t)[:, self.n_extra:]
    return Blocks(model).eval()


def export_onnx(model_cfg: dict, path, opset: int = 17) -> Path:
    """Export the blocks of the fp32 PyTorch model with a dynamic batch and sequence length."""
    import torch
    base = Dinov2Encoder(model_cfg, device="cpu", fp16=False)
    m = base.model
    dummy = torch.randn(2, 1 + m.num_register_tokens + 27 * 27, base.dim)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(_blocks_module(m), (dummy,), str(path), input_names=[IN_NAME],
                          output_names=[OUT_NAME], opset_version=opset, dynamo=False,
                          dynamic_axes={IN_NAME: {0: "batch", 1: "seq"}, OUT_NAME: {0: "batch", 1: "seq"}})
    return path


def build_engine(onnx_path, engine_path, dim: int, n_extra: int, profile: dict | None = None,
                 workspace_gb: float = 6.0, fp16: bool = True, timing_cache_in=None, timing_cache_out=None) -> Path:
    """ONNX -> serialized TensorRT engine with one dynamic-shape optimisation profile.

    timing_cache_in / timing_cache_out: a TensorRT timing cache. The builder times kernel tactics and keeps the fastest; two builds
    without a cache can pick different tactics (different fp16 rounding, so slightly different features). Building with the cache of an
    earlier build on the same GPU and TensorRT version reuses its choices (the cache is only valid there: a cache from another device is
    ignored by TensorRT, and the build then times everything again)."""
    import tensorrt as trt
    prof = {**DEFAULT_PROFILE, **(profile or {})}
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError("ONNX parse failed: " + "; ".join(str(parser.get_error(i))
                                                            for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    if fp16:
        cfg.set_flag(trt.BuilderFlag.FP16)
    cache = cfg.create_timing_cache(Path(timing_cache_in).read_bytes() if timing_cache_in and Path(timing_cache_in).is_file() else b"")
    cfg.set_timing_cache(cache, True)                        # True: a cache from another device/version is ignored, not an error
    p = builder.create_optimization_profile()
    shape = lambda b, n: (b, n_extra + n * n, dim)           # noqa: E731
    p.set_shape(IN_NAME, shape(prof["batch"][0], prof["n"][0]), shape(prof["batch"][1], prof["n"][1]),
                shape(prof["batch"][2], prof["n"][2]))
    cfg.add_optimization_profile(p)
    blob = builder.build_serialized_network(network, cfg)
    if blob is None:
        raise RuntimeError("TensorRT engine build failed (see the log above)")
    engine_path = Path(engine_path)
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(blob))
    if timing_cache_out:
        Path(timing_cache_out).parent.mkdir(parents=True, exist_ok=True)
        Path(timing_cache_out).write_bytes(bytes(cfg.get_timing_cache().serialize()))
    engine_path.with_suffix(".json").write_text(json.dumps(
        {"profile": prof, "fp16": fp16, "tensorrt": trt.__version__, "onnx": Path(onnx_path).name,
         "dim": dim, "n_extra": n_extra}, indent=2))
    return engine_path


def engine_path_for(model_cfg: dict, profile: dict | None = None, fp16: bool = True) -> Path:
    """ENGINE_DIR/dinov2_<key>.plan; the key hashes weights, TensorRT version, GPU, precision, profile."""
    import tensorrt as trt
    import torch
    enc_name = model_cfg["name"]
    hub = Path(torch.hub.get_dir()) / "checkpoints"
    ck = sorted(hub.glob(f"{enc_name.replace('_reg', '')}_reg*" if "_reg" in enc_name else f"{enc_name}_*"))
    wsha = hashlib.sha256(ck[0].read_bytes()).hexdigest()[:12] if ck else "noweights"
    from geoloc.accel.gpuname import gpu_name
    gpu = gpu_name()
    key = hashlib.sha256(json.dumps([wsha, trt.__version__, gpu, fp16, {**DEFAULT_PROFILE, **(profile or {})}],
                                    sort_keys=True).encode()).hexdigest()[:10]
    return ENGINE_DIR / f"dinov2_{enc_name}_{key}.plan"


class Dinov2TrtEncoder(Dinov2Encoder):
    """Dinov2Encoder with the transformer blocks in a TensorRT engine (unmasked forward only)."""

    def __init__(self, model_cfg: dict, engine_path=None, device: str | None = None):
        import tensorrt as trt
        super().__init__(model_cfg, device=device, fp16=False)        # fp32 front end (patch embed, pos)
        if self.device != "cuda":
            raise RuntimeError("the TensorRT encoder needs a CUDA device")
        self.model.blocks = self.torch.nn.ModuleList()                # blocks live in the engine now
        path = Path(engine_path) if engine_path else engine_path_for(model_cfg)
        if not path.exists():
            raise FileNotFoundError(f"TensorRT engine {path} not found: run "
                                    "`python -m geoloc.accel.trt_dinov2 build` on this machine first")
        self.engine_file = str(path)
        self.meta = json.loads(path.with_suffix(".json").read_text())
        self._trt = trt
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = runtime.deserialize_cuda_engine(path.read_bytes())
        from geoloc.accel.trt_shared import make_context          # one shared activation buffer for all engines of the process
        self.context = make_context(self.engine)
        prof = self.meta["profile"]
        self.max_batch = int(prof["batch"][2])
        self._side = self.torch.cuda.Stream()      # TensorRT is enqueued on a stream of its own (the default stream makes it warn and sync the device)
        n_extra = int(self.meta["n_extra"])
        self.seq_range = (n_extra + prof["n"][0] ** 2, n_extra + prof["n"][2] ** 2)
        self.model_cfg = model_cfg
        self.fallback_fp16 = True                  # the PyTorch path of the serve config (features.fp16); prepare_encoder sets both
        self.fallback = None                       # the PyTorch encoder for calls outside the profile (built on the first such call if unset)
        self.n_calls = 0
        self.fallbacks = 0
        self.last_fallback = ""

    def engine_stats(self) -> dict:
        """{"calls": encoder calls, "fallbacks": calls that ran on PyTorch because their sequence was outside the profile, "last": why}."""
        return {"calls": self.n_calls, "fallbacks": self.fallbacks, "last": self.last_fallback}

    def fits(self, h: int, w: int) -> bool:
        """True when a (h, w)-pixel canvas gives a sequence length inside the engine's profile."""
        s = int(self.meta["n_extra"]) + (h // self.patch_px) * (w // self.patch_px)
        return self.seq_range[0] <= s <= self.seq_range[1]

    def _force_tile(self, h: int, w: int) -> bool:
        """UAVLOC_TILED_MIN_CELLS=N (with UAVLOC_TILED_ENC=1): tile a canvas of N cells or more per side even when it fits the engine."""
        import os
        mc = int(os.environ.get("UAVLOC_TILED_MIN_CELLS", "0"))
        return bool(mc) and os.environ.get("UAVLOC_TILED_ENC") == "1" and not getattr(self, "_in_tile", False) and max(h, w) // self.patch_px >= mc

    def _tiled_call(self, tiles: np.ndarray) -> np.ndarray:
        """A canvas outside the profile, cut into overlapping tiles that fit it: (B, H, W, 3) uint8 -> (B, H/p, W/p, C), same layout as the engine call."""
        import math
        import os
        p = self.patch_px
        b, h, w, _ = tiles.shape
        gh, gw = h // p, w // p
        core = max(8, int(os.environ.get("UAVLOC_TILE_CORE", "80")))
        mg = max(0, int(os.environ.get("UAVLOC_TILE_MARGIN", "8")))
        kh, kw = max(1, math.ceil(gh / core)), max(1, math.ceil(gw / core))
        rb = [round(i * gh / kh) for i in range(kh + 1)]
        cb = [round(j * gw / kw) for j in range(kw + 1)]
        out = None
        self._in_tile = True
        try:
            for i in range(kh):
                for j in range(kw):
                    r0, r1, c0, c1 = rb[i], rb[i + 1], cb[j], cb[j + 1]
                    R0, R1, C0, C1 = max(0, r0 - mg), min(gh, r1 + mg), max(0, c0 - mg), min(gw, c1 + mg)
                    tok = self(np.ascontiguousarray(tiles[:, R0 * p:R1 * p, C0 * p:C1 * p, :]))
                    if out is None:
                        out = np.empty((b, gh, gw, tok.shape[-1]), tok.dtype)
                    out[:, r0:r1, c0:c1] = tok[:, r0 - R0:r1 - R0, c0 - C0:c1 - C0]
        finally:
            self._in_tile = False
        self.tiled_calls = getattr(self, "tiled_calls", 0) + 1
        print(f"[tiled-encode] canvas {gw} x {gh} cells in {kh * kw} tiles (core {core}, margin {mg}), batch {b}", flush=True)
        return out

    def _tiled_call_full(self, tiles: np.ndarray) -> np.ndarray:
        """Tiled blocks on the whole canvas's own front end: (B, H, W, 3) uint8 -> (B, H/p, W/p, C). Positions are those of the full canvas."""
        import math
        import os
        torch = self.torch
        p = self.patch_px
        b, h, w, _ = tiles.shape
        gh, gw = h // p, w // p
        core = max(8, int(os.environ.get("UAVLOC_TILE_CORE", "80")))
        mg = max(0, int(os.environ.get("UAVLOC_TILE_MARGIN", "8")))
        cf = int(os.environ.get("UAVLOC_TILE_CTX", "0"))
        ne = int(self.meta["n_extra"])
        kh, kw = max(1, math.ceil(gh / core)), max(1, math.ceil(gw / core))
        rb = [round(i * gh / kh) for i in range(kh + 1)]
        cb = [round(j * gw / kw) for j in range(kw + 1)]
        out = None
        n_ctx = 0
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(tiles)).to(self.device)
            x = x.permute(0, 3, 1, 2).float().div_(255.0).sub_(self.mean).div_(self.std)
            tok = self.model.prepare_tokens_with_masks(x).contiguous()          # (B, ne + gh*gw, C): the whole canvas
            del x
            ext, grid = tok[:, :ne], tok[:, ne:].reshape(b, gh, gw, -1)
            ctx = None
            if cf > 1:
                ctx = torch.nn.functional.avg_pool2d(grid.permute(0, 3, 1, 2), cf, ceil_mode=True).flatten(2).transpose(1, 2).contiguous()
                n_ctx = ctx.shape[1]
            for i in range(kh):
                for j in range(kw):
                    r0, r1, c0, c1 = rb[i], rb[i + 1], cb[j], cb[j + 1]
                    R0, R1, C0, C1 = max(0, r0 - mg), min(gh, r1 + mg), max(0, c0 - mg), min(gw, c1 + mg)
                    sub = grid[:, R0:R1, C0:C1].reshape(b, -1, grid.shape[-1])
                    n_t = sub.shape[1]
                    seq = torch.cat([ext, sub] + ([ctx] if ctx is not None else []), 1).contiguous()
                    res = [self._run(seq[k:k + self.max_batch].contiguous()) for k in range(0, b, self.max_batch)]
                    o = (torch.cat(res) if len(res) > 1 else res[0])[:, :n_t].reshape(b, R1 - R0, C1 - C0, -1)
                    if out is None:
                        out = torch.empty((b, gh, gw, o.shape[-1]), dtype=o.dtype, device=o.device)
                    out[:, r0:r1, c0:c1] = o[:, r0 - R0:r1 - R0, c0 - C0:c1 - C0]
            torch.cuda.current_stream().synchronize()
            res_np = out.cpu().numpy()
        self.tiled_calls = getattr(self, "tiled_calls", 0) + 1
        print(f"[tiled-encode full] canvas {gw} x {gh} cells in {kh * kw} tiles (core {core}, margin {mg}, ctx tokens {n_ctx}), batch {b}", flush=True)
        return res_np

    def _torch_call(self, tiles: np.ndarray, why: str, kind: str = "canvas outside the profile") -> np.ndarray:
        """The PyTorch encoder for one call the engine does not run (kind: canvas outside the profile | engine error), counted and recorded
        on the image's trace (geoloc.verify.budget.note_fallback): the frame keeps its features. Under UAVLOC_TRT_STRICT=1 (development
        and test runs) a fallback is an error instead, as for the XoFTR engines."""
        import os

        from geoloc.verify import budget
        if os.environ.get("UAVLOC_TRT_STRICT") == "1":
            raise RuntimeError(f"UAVLOC_TRT_STRICT: PyTorch fallback for the encoder ({why})")
        if self.fallback is None:
            self.fallback = Dinov2Encoder(self.model_cfg, device=self.device, fp16=self.fallback_fp16)
        self.fallbacks += 1
        self.last_fallback = why
        budget.note_fallback("encoder", kind, why)
        return self.fallback(tiles)

    def _packed_call(self, tiles: np.ndarray, masks: np.ndarray) -> np.ndarray:
        """UAVLOC_PACKED=1, query.fill attnmask: (B, H, W, 3) uint8 + masks (B, H/p, W/p) bool (True = empty patch) -> (B, H/p, W/p, C). The valid patch tokens of each canvas (with the class and
        register tokens) go through the engine as one sequence of their own (batch 1, any length inside the profile); a sequence outside the profile runs on PyTorch (packed too)."""
        torch = self.torch
        b, h, w, _ = tiles.shape
        self.n_calls += 1
        gh, gw = h // self.patch_px, w // self.patch_px
        ne = int(self.meta["n_extra"])
        m = torch.from_numpy(np.ascontiguousarray(masks)).to(self.device).reshape(b, -1)
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(tiles)).to(self.device)
            x = x.permute(0, 3, 1, 2).float().div_(255.0).sub_(self.mean).div_(self.std)
            t_all = self.model.prepare_tokens_with_masks(x).contiguous()
            out = torch.zeros((b, gh * gw, t_all.shape[-1]), dtype=torch.float32, device=t_all.device)
            for i in range(b):
                keep = (~m[i]).nonzero().squeeze(1)
                seq = torch.cat([t_all[i:i + 1, :ne], t_all[i:i + 1, ne:][:, keep]], dim=1).contiguous()
                try:
                    if not self.seq_range[0] <= seq.shape[1] <= self.seq_range[1]:
                        raise ValueError(f"packed sequence {seq.shape[1]} outside the profile {self.seq_range}")
                    out[i, keep] = self._run(seq)[0]
                except (ValueError, RuntimeError) as e:
                    if self.fallback is None:
                        self.fallback = Dinov2Encoder(self.model_cfg, device=self.device, fp16=self.fallback_fp16)
                    self.fallbacks += 1
                    self.last_fallback = f"packed: {type(e).__name__}: {str(e)[:120]}"
                    out[i] = torch.from_numpy(self.fallback(tiles[i:i + 1], masks=masks[i:i + 1], mask_mode="attention").reshape(gh * gw, -1)).to(out.device)
            torch.cuda.current_stream().synchronize()
            return out.reshape(b, gh, gw, -1).cpu().numpy()

    def describe(self, model_cfg: dict) -> dict:
        d = super().describe(model_cfg)
        eng = Path(self.engine_file)
        return {**d, "engine": {"file": eng.name, "sha256": hashlib.sha256(eng.read_bytes()).hexdigest(),
                                "tensorrt": self._trt.__version__, "precision": "fp16" if self.meta["fp16"]
                                else "fp32", "profile": self.meta["profile"],
                                "split": "front end (patch embed, pos interp, tokens) in PyTorch fp32; "
                                         "blocks + norm in TensorRT"}}

    def _run(self, tokens):
        """tokens (B, S, C) float32 cuda -> patch tokens (B, S - n_extra, C) float32 (engine call)."""
        torch = self.torch
        b, s, c = tokens.shape
        if not self.seq_range[0] <= s <= self.seq_range[1]:
            raise ValueError(f"sequence length {s} is outside the engine profile {self.seq_range}; "
                             "rebuild with a wider --n-max / --n-min")
        cur, side = torch.cuda.current_stream(), self._side
        side.wait_stream(cur)                                      # the tokens are finished before the engine starts
        tokens.record_stream(side)
        with torch.cuda.stream(side):
            out = torch.empty((b, s - int(self.meta["n_extra"]), c), dtype=torch.float32, device=tokens.device)
            ctx = self.context
            ctx.set_input_shape(IN_NAME, tuple(tokens.shape))
            ctx.set_tensor_address(IN_NAME, tokens.data_ptr())
            ctx.set_tensor_address(OUT_NAME, out.data_ptr())
            ok = ctx.execute_async_v3(side.cuda_stream)
        if not ok:
            raise RuntimeError("TensorRT execution failed")
        cur.wait_stream(side)                                      # the next kernels on the caller's stream see the finished output
        out.record_stream(cur)
        return out

    def __call__(self, tiles: np.ndarray, masks: np.ndarray | None = None,
                 mask_mode: str = "token") -> np.ndarray:
        if masks is not None:
            import os as _os
            if _os.environ.get("UAVLOC_PACKED") == "1" and mask_mode == "attention":
                return self._packed_call(tiles, masks)
            raise NotImplementedError("the TensorRT encoder has no masked forward: use features.engine: "
                                      "torch with query.fill attnmask (or UAVLOC_PACKED=1)")
        torch = self.torch
        b, h, w, _ = tiles.shape
        self.n_calls += 1
        if (not self.fits(h, w)) or self._force_tile(h, w):
            s = int(self.meta["n_extra"]) + (h // self.patch_px) * (w // self.patch_px)
            import os as _os
            if _os.environ.get("UAVLOC_TILED_ENC") == "1" and not getattr(self, "_in_tile", False):
                if _os.environ.get("UAVLOC_TILE_FRONT") == "full":
                    try:
                        return self._tiled_call_full(tiles)
                    except Exception as e:
                        print(f"[tiled-encode] FULL-FRONT FAILED ({type(e).__name__}: {str(e)[:200]}); PyTorch fallback", flush=True)
                        return self._torch_call(tiles, "tiled full-front failed")
                return self._tiled_call(tiles)
            return self._torch_call(tiles, f"sequence length {s} ({w // self.patch_px} x {h // self.patch_px} cells) outside the engine profile "
                                           f"{self.seq_range}")
        try:
            outs = []
            with torch.inference_mode():
                for i in range(0, b, self.max_batch):
                    x = torch.from_numpy(np.ascontiguousarray(tiles[i:i + self.max_batch])).to(self.device)
                    x = x.permute(0, 3, 1, 2).float().div_(255.0).sub_(self.mean).div_(self.std)
                    t = self.model.prepare_tokens_with_masks(x).contiguous()
                    outs.append(self._run(t))
                tok = torch.cat(outs) if len(outs) > 1 else outs[0]
                torch.cuda.current_stream().synchronize()
                return tok.reshape(b, h // self.patch_px, w // self.patch_px, -1).cpu().numpy()
        except RuntimeError as e:                              # the engine failed on this call: PyTorch for it (strict: _torch_call raises)
            return self._torch_call(tiles, f"{type(e).__name__}: {str(e)[:200]}", kind="engine error")


def main(argv=None):
    """python -m geoloc.accel.trt_dinov2 build ONNX ENGINE --dim 384 --n-extra 5 [--timing-cache-in F] [--timing-cache-out F]
    (the serve start-up runs this in a child process with a time limit)."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("onnx")
    ap.add_argument("engine")
    ap.add_argument("--dim", type=int, required=True)
    ap.add_argument("--n-extra", type=int, required=True)
    ap.add_argument("--timing-cache-in")
    ap.add_argument("--timing-cache-out")
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--n-max", type=int, help="largest canvas (cells per side) of the profile; default DEFAULT_PROFILE (104; tests use a small one)")
    a = ap.parse_args(argv)
    profile = {"n": (DEFAULT_PROFILE["n"][0], min(27, a.n_max), a.n_max)} if a.n_max else None
    build_engine(a.onnx, a.engine, a.dim, a.n_extra, profile=profile, fp16=not a.no_fp16,
                 timing_cache_in=a.timing_cache_in, timing_cache_out=a.timing_cache_out)
    print(a.engine)
    return 0


def make_online_encoder(cfg: dict):
    """The encoder for the online query side: features.engine torch (default) | trt."""
    fcfg = cfg["features"]
    kind = fcfg.get("engine", "torch")
    if kind == "torch":
        from geoloc.offline import features     # looked up here, so a test can swap features.Dinov2Encoder
        return features.Dinov2Encoder(fcfg["model"], fp16=fcfg["fp16"])
    if kind == "trt":
        return Dinov2TrtEncoder(fcfg["model"])
    raise ValueError(f"features.engine must be torch or trt, got {kind!r}")


if __name__ == "__main__":
    raise SystemExit(main())
