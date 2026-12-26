"""The fine-tuned XoFTR verify matcher with its static parts in TensorRT (verify.engine: trt).

    export_all_onnx(net, out_dir); build_engine(...)    # ONNX + three engines (serve start-up: geoloc.serve.engine, unless a prebuilt plan in models/engines matches)
    model = XoftrTrt(net, engines)                      # drop-in for geoloc.verify.xoftr_net.XoFTR: model(data)

The network is split at the two places where its shapes depend on the data. Three engines carry the heavy, static
parts; everything data dependent stays in PyTorch, as written in xoftr_net.py:

    backbone  image (1, 1, H, W) -> coarse (256, H/8, W/8), medium (196, H/4, W/4), fine (128, H/2, W/2) maps. The
              two 1x1 convs that fine_process applies to the medium and fine maps are folded in. Dynamic H and W
              (multiples of 8); called once per tile (query and map differ in size).
    coarse    the 8-layer linear-attention transformer on the two flattened coarse maps, dynamic sequence lengths.
              The 3-input einsum (a TensorRT blocker) is rewritten as batched matmuls.
    fine      the medium and fine window attention on the M matched windows (fixed 3x3 / 5x5 windows), dynamic M.
              q/k/v are split on the channel axis (TensorRT 10.3 computes index-after-reshape wrongly, see
              trt_dinov2._attention_forward).

    PyTorch: image normalisation, positional encoding, coarse similarity + dual softmax + nonzero (the number of
    coarse matches M), conv_merge, window unfold + gather, fine similarity + selection + sub-pixel refinement.

The matcher keeps every tile inside the profile (see tile_limits / fit_scale below: scaled to the hw range or skipped), so the PyTorch fallback for a call outside
an engine's profile is only a safety net (strict mode makes it an error); an M above the fine profile is processed in chunks (windows are independent). An engine is specific to the GPU and the
TensorRT version: the file name carries both, build it on the machine that runs it. The weights are a fine-tune with an
unsettled licence: an engine built from them is derived from them, do not redistribute it.
"""

import hashlib
import json
import os
import types
from pathlib import Path


ENGINE_DIR = Path("outputs/engines")
# Optimisation profiles (min, opt, max). Measured on the verify geometry of every development frame (three datasets, 5 coarse
# rotations each = 90330 tiles). The tile follows the camera footprint, so there is no
# fixed shape:
#   backbone, square side in px (multiple of 8, capped at verify max_side 1024): 104-1024 (p1 120, median 368, p99 688); old-map/pan 120-1024 (median 448),
#     Thermal-UAV 104-472 (median 288, 18 % of the tiles are below 160 px, so the earlier minimum of 160 was wrong);
#   coarse sequence = (H/8)*(W/8) cells of a query or a map tile: 182-15488 (median 2254; Thermal-UAV 182-3481, old/pan 300-15488);
#   fine batch = coarse matches M <= min(seq_q, seq_m): 182-9108 as an upper bound, median 396 (more than max windows run as chunks of max).
# min leaves a margin below the smallest measured value, max sits at the cap / above the largest sequence, opt at the most common value
# (the tactic choice follows opt).
DEFAULT_PROFILE = {"hw": (64, 416, 1024), "seq": (64, 1024, 16384), "m": (1, 512, 2048)}


# ---- the profile IS the limit of what the matcher feeds an engine ----------------------------------------------
# The tile clamp of the matcher (min_side, max_side below) is read from the SAME profile (hw min / max), so the two cannot drift apart; the serve config
# repeats the profile under verify.xoftr_trt.profile, equal to DEFAULT_PROFILE.

def resolve_profile(profile=None) -> dict:
    """DEFAULT_PROFILE with the given entries (hw / seq / m = [min, opt, max]) on top, as tuples of ints, checked to be consistent:
    min <= opt <= max; hw min and max are multiples of 8; the coarse sequence range contains every sequence a tile in the hw range can give,
    (hw_min / 8)**2 .. (hw_max / 8)**2; fine min is 1 (the last chunk of a split batch can be any size)."""
    p = {k: tuple(int(x) for x in v) for k, v in {**DEFAULT_PROFILE, **(profile or {})}.items()}
    unknown = set(p) - set(DEFAULT_PROFILE)
    if unknown:
        raise ValueError(f"unknown profile entries {sorted(unknown)}; expected {sorted(DEFAULT_PROFILE)}")
    for k, v in p.items():
        if len(v) != 3 or not v[0] <= v[1] <= v[2] or v[0] < 1:
            raise ValueError(f"profile[{k!r}] must be [min, opt, max] with 1 <= min <= opt <= max, got {list(v)}")
    lo, _, hi = p["hw"]
    if lo % 8 or hi % 8:
        raise ValueError(f"profile hw min and max must be multiples of 8 (the network cuts tiles to multiples of 8), got {lo} and {hi}")
    if p["seq"][0] > (lo // 8) ** 2 or p["seq"][2] < (hi // 8) ** 2:
        raise ValueError(f"profile seq {list(p['seq'])} does not contain the sequences of tiles of {lo}..{hi} px: {(lo // 8) ** 2}..{(hi // 8) ** 2}")
    if p["m"][0] != 1:
        raise ValueError(f"profile m must start at 1, got {p['m'][0]}")
    return p


def tile_limits(profile=None) -> tuple[int, int]:
    """(min_side, max_side) in px of a tile side at the engine: the backbone profile's hw min and max."""
    p = resolve_profile(profile)
    return p["hw"][0], p["hw"][2]


def tensor_hw(h: int, w: int, s: float) -> tuple[int, int]:
    """The size a tile of h x w px reaches the network at: cv2.resize by s (round half to even, as OpenCV) when s != 1, then cut down to multiples of 8."""
    if s != 1:
        h, w = max(1, round(h * s)), max(1, round(w * s))
    return h // 8 * 8, w // 8 * 8


def fit_scale(shapes, min_side: int, max_side: int):
    """One scale factor for all tiles of a call (the query and the map tile share it) so that every side at the network is in min_side..max_side,
    or None when no factor does that (an extreme aspect ratio: longest / shortest side above max_side / min_side).
    First choice is the long-standing rule s = min(1, max_side / longest side), unchanged for every call it already serves; only when that
    leaves a side below min_side is the factor raised (an upsampling) to the smallest that lifts the shortest side to it."""
    longest = max(max(sh) for sh in shapes)
    shortest = min(min(sh) for sh in shapes)
    ok = lambda s: all(min_side <= d <= max_side for sh in shapes for d in tensor_hw(sh[0], sh[1], s))      # noqa: E731
    first = min(1.0, max_side / longest)
    if ok(first):
        return first
    up = (min_side + 0.5) / shortest
    return up if ok(up) else None
PARTS = ("backbone", "coarse", "fine")


def _nullcontext():
    import contextlib
    return contextlib.nullcontext()


def strict_mode() -> bool:
    """UAVLOC_TRT_STRICT=1: a failed engine build, an engine that disagrees with PyTorch and every PyTorch fallback are hard errors (development
    and test runs; the serve default keeps the fallback and reports it loudly, see geoloc.serve.engine)."""
    return os.environ.get("UAVLOC_TRT_STRICT") == "1"
PROFILE_KEY = {"backbone": "hw", "coarse": "seq", "fine": "m"}          # the profile entry each engine depends on
BUILD_WORKSPACE_GB = 4.0                                                # build-time pool only (NOT in the engine key): a 2 GiB pool ran out on a Jetson (a 1.2 GB tactic with ~1 GB already taken)
WORKSPACE_GB = 2.0                                                      # M = 2048 windows: one fine tactic wants ~1.2 GB


# ---- the rewrites that make the graph exportable ---------------------------------------------------------------

def _linear_attention_forward(self, queries, keys, values, q_mask=None, kv_mask=None):
    """LinearAttention.forward (inference) with the einsums as matmuls: the same maths as xoftr_net, but
    "nlhd,nhdv,nlh->nlhv" has three operands, which TensorRT's einsum does not take.

    Written with the means over the S key tokens instead of the sums (S = values.size(1)): the original is
    (Q @ K^T(V/S)) * S / (Q . sum(K) + eps) = (Q @ K^T(V/S)) / (Q . mean(K) + eps/S). Identical up to rounding, but
    every intermediate stays near 1: Q . sum(K) reaches ~4e5 for the 12,000-token map tile, beyond fp16's 65,504."""
    import torch.nn.functional as F
    Q = F.elu(queries) + 1                                   # n l h d
    K = F.elu(keys) + 1                                      # n s h d
    s = values.size(1)
    Qh = Q.permute(0, 2, 1, 3)                               # n h l d
    KV = K.permute(0, 2, 3, 1) @ (values / s).permute(0, 2, 1, 3)            # n h d s @ n h s v -> n h d v
    den = (Qh * (K.sum(dim=1) / s)[:, :, None, :]).sum(-1) + self.eps / s    # n h l
    return ((Qh @ KV) / den[..., None]).permute(0, 2, 1, 3).contiguous()


def _vanilla_attention_forward(self, x_q, x_kv=None):
    """VanillaAttention.forward with k and v split on the channel axis (kv_proj's output is laid out (2, heads,
    head_dim), so its two halves are k and v) instead of kv[0], kv[1] after a reshape + permute."""
    if x_kv is None:
        x_kv = x_q
    bs, _, dim = x_kv.shape
    k, v = self.kv_proj(x_kv).chunk(2, dim=-1)
    k = k.reshape(bs, -1, self.num_heads, self.head_dim).permute(0, 2, 3, 1)             # n h d s
    v = v.reshape(bs, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)             # n h s d
    q = self.q_proj(x_q).reshape(bs, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
    attn = ((q @ k) * self.softmax_temp).softmax(dim=-1)
    return self.merge((attn @ v).transpose(1, 2).reshape(bs, -1, dim))


def _patch_attention(net):
    """Swap the two attention forwards on `net` (a loaded XoFTR) in place; returns net."""
    from geoloc.verify.xoftr_net import LinearAttention, VanillaAttention
    for mod in net.modules():
        if isinstance(mod, LinearAttention):
            mod.forward = types.MethodType(_linear_attention_forward, mod)
        elif isinstance(mod, VanillaAttention):
            mod.forward = types.MethodType(_vanilla_attention_forward, mod)
    return net


def _two(t, n):
    """The two halves of a batch built by torch.cat([a, b]) with `n` rows in a (explicit slices, no chunk)."""
    return t[:n], t[n:]


def make_modules(net):
    """The three exportable modules, sharing weights with `net` (already patched by _patch_attention)."""
    import torch

    fp = net.fine_process

    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone, self.out_conv_m, self.out_conv_f = net.backbone, fp.out_conv_m, fp.out_conv_f

        def forward(self, x):
            c, m, f = self.backbone(x)
            return c, self.out_conv_m(m), self.out_conv_f(f)

    class Coarse(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.t = net.loftr_coarse

        def forward(self, x0, x1):
            return self.t(x0, x1)

    class Fine(torch.nn.Module):
        """fine_process.forward after pre_process: windows in, matched-window features out."""

        def __init__(self):
            super().__init__()
            self.fp = fp

        def forward(self, c0, c1, m0, m1, f0, f1):
            n = c0.shape[0]
            fp = self.fp
            m_u, _ = fp.self_attn_m(torch.cat([m0, m1], dim=0), torch.cat([c0, c1], dim=0))
            m0, m1 = _two(m_u, n)
            m0, m1 = fp.cross_attn_m(m0, m1)
            m_u = fp.down_proj_m_f(torch.cat([m0, m1], dim=0))
            m0, m1 = _two(m_u, n)
            f_u, _ = fp.self_attn_f(torch.cat([f0, f1], dim=0), torch.cat([m0, m1], dim=0))
            f0, f1 = _two(f_u, n)
            return fp.cross_attn_f(f0, f1)

    return Backbone().eval(), Coarse().eval(), Fine().eval()


def warm_up(net):
    """SwinPosEmbMLP caches its position embedding on the first call; run one eager forward so the cache holds
    plain tensors (constants in the exported graph)."""
    import torch
    fp = net.fine_process
    with torch.no_grad():
        n = 2
        fp.self_attn_m(torch.randn(n, 9, fp.block_dims[1]), torch.randn(n, 1, fp.block_dims[1]))
        fp.self_attn_f(torch.randn(n, 25, fp.block_dims[0]), torch.randn(n, 9, fp.block_dims[0]))


# ---- ONNX export and engine build ------------------------------------------------------------------------------

def _dummy_inputs(net, part):
    import torch
    d = net.config["coarse"]["d_model"]
    bd = net.config["resnet"]["block_dims"]
    if part == "backbone":
        return (torch.randn(1, 1, 480, 512),), ["image"], ["c", "m", "f"], \
            {"image": {2: "h", 3: "w"}, "c": {2: "hc", 3: "wc"}, "m": {2: "hm", 3: "wm"}, "f": {2: "hf", 3: "wf"}}
    if part == "coarse":
        return (torch.randn(1, 1500, d), torch.randn(1, 2300, d)), ["x0", "x1"], ["y0", "y1"], \
            {"x0": {1: "l0"}, "x1": {1: "l1"}, "y0": {1: "l0"}, "y1": {1: "l1"}}
    names = ["c0", "c1", "m0", "m1", "f0", "f1"]
    shapes = [(1, bd[1]), (1, bd[1]), (9, bd[1]), (9, bd[1]), (25, bd[0]), (25, bd[0])]
    dummy = tuple(torch.randn(6, *s) for s in shapes)
    return dummy, names, ["g0", "g1"], {k: {0: "m"} for k in names + ["g0", "g1"]}


def export_onnx(net, part: str, path, opset: int = 17) -> Path:
    """Export one part of the (patched, warmed-up, eval, fp32, CPU) network with its dynamic axes."""
    import torch
    mods = dict(zip(PARTS, make_modules(net)))
    dummy, in_names, out_names, dyn = _dummy_inputs(net, part)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(mods[part], dummy, str(path), input_names=in_names, output_names=out_names,
                          opset_version=opset, dynamo=False, dynamic_axes=dyn)
    return path


def _profiles(net, part: str, prof: dict):
    """{input name: (min, opt, max) shape} for the part. net: a loaded XoFTR or None (the dimensions then come from xoftr_net.CONFIG)."""
    if net is None:
        from geoloc.verify.xoftr_net import CONFIG
        d, bd = CONFIG["coarse"]["d_model"], CONFIG["resnet"]["block_dims"]
    else:
        d, bd = net.config["coarse"]["d_model"], net.config["resnet"]["block_dims"]
    if part == "backbone":
        return {"image": tuple((1, 1, v, v) for v in prof["hw"])}
    if part == "coarse":
        return {k: tuple((1, s, d) for s in prof["seq"]) for k in ("x0", "x1")}
    dims = {"c0": (1, bd[1]), "c1": (1, bd[1]), "m0": (9, bd[1]), "m1": (9, bd[1]), "f0": (25, bd[0]), "f1": (25, bd[0])}
    return {k: tuple((m, *s) for m in prof["m"]) for k, s in dims.items()}


def build_engine(onnx_path, engine_path, shapes: dict, workspace_gb: float = BUILD_WORKSPACE_GB, fp16: bool = False,
                 tf32: bool = True, timing_cache_in=None, timing_cache_out=None) -> Path:
    """ONNX -> serialized TensorRT engine with one optimisation profile. fp16 off by default: the fine-tuned network's
    fp16 behaviour is checked separately. tf32 is TensorRT's default on Ampere and
    newer (10-bit mantissa matmuls and convs inside an "fp32" engine); False builds strict fp32.
    timing_cache_in / timing_cache_out: a TensorRT timing cache (as geoloc.accel.trt_dinov2.build_engine): the builder then repeats the
    tactic choices of an earlier build on the same GPU and TensorRT version; a cache from another device is ignored, not an error."""
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError("ONNX parse failed: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    if fp16:
        cfg.set_flag(trt.BuilderFlag.FP16)
    tf32_default = bool(cfg.get_flag(trt.BuilderFlag.TF32))            # TensorRT 10: on unless cleared
    if not tf32:
        cfg.clear_flag(trt.BuilderFlag.TF32)
    tf32_flag = bool(cfg.get_flag(trt.BuilderFlag.TF32))                # what the engine is really built with (recorded next to the plan)
    cache = cfg.create_timing_cache(Path(timing_cache_in).read_bytes() if timing_cache_in and Path(timing_cache_in).is_file() else b"")
    cfg.set_timing_cache(cache, True)
    p = builder.create_optimization_profile()
    for name, (lo, op, hi) in shapes.items():
        p.set_shape(name, lo, op, hi)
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
        {"shapes": {k: [list(s) for s in v] for k, v in shapes.items()}, "fp16": fp16, "tf32": tf32, "tf32_flag_default": tf32_default, "tf32_flag_built_with": tf32_flag,
         "tensorrt": trt.__version__,
         "onnx": Path(onnx_path).name}, indent=2))
    return engine_path


def weights_sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def engine_path_for(part: str, weights: str, profile: dict | None = None, fp16: bool = False, tf32: bool = True) -> Path:
    """ENGINE_DIR/xoftr_<part>_<key>.plan; the key hashes the weights, TensorRT version, GPU, precision, profile."""
    import tensorrt as trt
    import torch
    from geoloc.accel.gpuname import gpu_name
    gpu = gpu_name()
    prof = {**DEFAULT_PROFILE, **(profile or {})}[PROFILE_KEY[part]]
    key = hashlib.sha256(json.dumps([weights_sha(weights), trt.__version__, gpu, fp16, prof, WORKSPACE_GB] + ([] if tf32 else ["no_tf32"]),
                                    sort_keys=True).encode()).hexdigest()[:10]
    return ENGINE_DIR / f"xoftr_{part}_{key}.plan"


# ---- runtime ---------------------------------------------------------------------------------------------------

class TrtPart:
    """One deserialized engine with dynamic input shapes; float32 tensors in and out.

    side_stream (default): the engine is enqueued on a CUDA stream of its own (TensorRT warns "Using default stream in enqueueV3()" and syncs the
    device when it is given the default stream). It waits for the work queued so far on the caller's stream, and the caller's stream waits for the
    engine before it uses the outputs, so the results are the same as with a single stream. side_stream=False: the caller's current stream."""

    def __init__(self, path, side_stream: bool = True):
        import tensorrt as trt
        import torch
        self.torch, path = torch, Path(path)
        self._side = torch.cuda.Stream() if side_stream else None
        if not path.exists():
            raise FileNotFoundError(f"TensorRT engine {path} not found: build it "
                                    "on this machine first")
        self.path = path
        self.meta = json.loads(path.with_suffix(".json").read_text())
        self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(path.read_bytes())
        from geoloc.accel.trt_shared import make_context          # one shared activation buffer for all engines of the process
        self.context = make_context(self.engine)
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in names if n not in self.inputs]
        self.shapes = {k: [tuple(s) for s in v] for k, v in self.meta["shapes"].items()}

    def fits(self, **inputs) -> bool:
        """Whether every input shape is inside the optimisation profile."""
        return all(all(a <= b <= c for a, b, c in zip(self.shapes[k][0], t.shape, self.shapes[k][2]))
                   for k, t in inputs.items())

    def _cs(self):
        """(context, side stream) of the calling thread's lane (lane 0: the shared-buffer context and the stream of the part)."""
        from geoloc.accel import trt_shared
        ln = trt_shared.lane()
        if ln == 0:
            return self.context, self._side
        st = self.__dict__.setdefault("_lanes", {})
        if ln not in st:
            st[ln] = (trt_shared.make_lane_context(self.engine, ln), self.torch.cuda.Stream() if self._side is not None else None)
        return st[ln]

    def __call__(self, **inputs):
        torch = self.torch
        cur = torch.cuda.current_stream()
        ctx, side = self._cs()
        ins = {k: inputs[k].contiguous() for k in self.inputs}
        if side is not None:
            side.wait_stream(cur)                                 # everything the caller queued (the inputs) is done before the engine starts
            for t in ins.values():
                t.record_stream(side)                             # the allocator must not reuse an input while the engine still reads it
        with torch.cuda.stream(side) if side is not None else _nullcontext():
            for k, t in ins.items():
                ctx.set_input_shape(k, tuple(t.shape))
                ctx.set_tensor_address(k, t.data_ptr())
            outs = {k: torch.empty(tuple(ctx.get_tensor_shape(k)), dtype=torch.float32, device="cuda")
                    for k in self.outputs}
            for k, t in outs.items():
                ctx.set_tensor_address(k, t.data_ptr())
            ok = ctx.execute_async_v3((side or cur).cuda_stream)
        if not ok:
            raise RuntimeError("TensorRT execution failed")
        if side is not None:
            cur.wait_stream(side)                                 # the caller's next kernels see the finished outputs
            for t in outs.values():
                t.record_stream(cur)
        return outs


# ---- the two heads as engines (optional) ----------------------------------------------------------------------------------------------------------
HEAD_PARTS = ("fine_head", "coarse_rc")
HEAD_PROFILE = {"fine_head": {"f0u": ((1, 25, 128), (512, 25, 128), (2048, 25, 128)), "f1u": ((1, 25, 128), (512, 25, 128), (2048, 25, 128))},
                "coarse_rc": {"f0": ((1, 64, 256), (1, 1024, 256), (1, 3072, 256)), "f1": ((1, 64, 256), (1, 1024, 256), (1, 3072, 256))}}   # coarse sequences above 3072 (the (L, S) similarity would be > 36 MB) stay on the chunked PyTorch mask


def make_heads(net):
    """(FineHead, CoarseRC): the data-dependent heads of a call as graphs with fixed-shape outputs (argmax indices as float32: exact below 2^24)."""
    import torch
    import torch.nn.functional as F
    fm, cm = net.fine_matching, net.coarse_matching

    class FineHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fine_proj, self.mlp, self.T = fm.fine_proj, fm.subpixel_mlp, float(fm.temperature)

        def forward(self, f0u, f1u):                                    # (M, 25, 128) each -> max conf, arg-max cell (float), the 4 sub-pixel offsets at that cell
            a0, a1 = self.fine_proj(f0u), self.fine_proj(f1u)
            a0, a1 = a0 / (a0.shape[-1] ** .5), a1 / (a1.shape[-1] ** .5)
            sim = torch.einsum("nlc,nsc->nls", a0, a1) / self.T
            conf = F.softmax(sim, 1) * F.softmax(sim, 2)
            M, A, B = conf.shape
            mx, am = conf.reshape(M, A * B).max(dim=1)
            i, j = am // B, am % B
            g0 = torch.gather(f0u, 1, i[:, None, None].expand(M, 1, f0u.shape[2]))[:, 0]
            g1 = torch.gather(f1u, 1, j[:, None, None].expand(M, 1, f1u.shape[2]))[:, 0]
            sub = torch.tanh(self.mlp(torch.cat([g0, g1], dim=-1)).float()) * 0.5
            return mx, am.float(), sub

    class CoarseRC(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj, self.T = cm.final_proj, float(cm.temperature)

        def forward(self, f0, f1):                                      # (1, L, 256), (1, S, 256) -> per row: conf at its maximum + the column; per column: conf + the row
            a0, a1 = self.proj(f0), self.proj(f1)
            a0, a1 = a0 / (a0.shape[-1] ** .5), a1 / (a1.shape[-1] ** .5)
            sim = torch.einsum("nlc,nsc->nls", a0, a1) / self.T
            rmax, rarg = sim.max(dim=2)
            cmax, carg = sim.max(dim=1)
            rconf = torch.exp(rmax - torch.logsumexp(sim, dim=2))
            cconf = torch.exp(cmax - torch.logsumexp(sim, dim=1))
            return rconf[0], rarg[0].float(), cconf[0], carg[0].float()

    return FineHead().eval(), CoarseRC().eval()


def export_heads_onnx(net, out_dir, opset: int = 17) -> dict:
    """xoftr_fine_head.onnx and xoftr_coarse_rc.onnx (weights of `net` inside, fp32, dynamic M / L / S)."""
    import copy
    import torch
    work = copy.deepcopy(net).cpu().eval()
    fh, cr = make_heads(work)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"fine_head": out_dir / "xoftr_fine_head.onnx", "coarse_rc": out_dir / "xoftr_coarse_rc.onnx"}
    with torch.inference_mode():
        torch.onnx.export(fh, (torch.randn(8, 25, 128), torch.randn(8, 25, 128)), str(paths["fine_head"]), input_names=["f0u", "f1u"], output_names=["mx", "am", "sub"],
                          dynamic_axes={k: {0: "M"} for k in ("f0u", "f1u", "mx", "am", "sub")}, opset_version=opset, dynamo=False)
        torch.onnx.export(cr, (torch.randn(1, 50, 256), torch.randn(1, 60, 256)), str(paths["coarse_rc"]), input_names=["f0", "f1"], output_names=["rconf", "rarg", "cconf", "carg"],
                          dynamic_axes={"f0": {1: "L"}, "f1": {1: "S"}, "rconf": {0: "L"}, "rarg": {0: "L"}, "cconf": {0: "S"}, "carg": {0: "S"}}, opset_version=opset, dynamo=False)
    return {k: str(v) for k, v in paths.items()}


def head_key(onnx: Path, part: str) -> str:
    """Names a head engine: the ONNX content, TensorRT version, GPU, the profile (always fp32, TF32 off: the heads stay as close to PyTorch fp32 as an engine gets)."""
    import tensorrt as trt
    import torch
    from geoloc.accel.gpuname import gpu_name
    gpu = gpu_name()
    h = hashlib.sha256(Path(onnx).read_bytes()).hexdigest()[:16]
    return hashlib.sha256(json.dumps([h, trt.__version__, gpu, "fp32", "notf32", HEAD_PROFILE[part]], default=list).encode()).hexdigest()[:12]


def build_heads(onnx_dir, plan_dir, timing_cache_in=None) -> dict:
    """Build both head engines from out_dir/xoftr_<part>.onnx into plan_dir/xoftr_<part>_<key>.plan (+ .json). One call, run once on the target device."""
    out = {}
    for part in HEAD_PARTS:
        onnx = Path(onnx_dir) / f"xoftr_{part}.onnx"
        plan = Path(plan_dir) / f"xoftr_{part}_{head_key(onnx, part)}.plan"
        build_engine(onnx, plan, HEAD_PROFILE[part], fp16=False, tf32=False, timing_cache_in=timing_cache_in)
        out[part] = str(plan)
    return out


class XoftrTrt:
    """XoFTR (xoftr_net) with the backbone, the coarse transformer and the matched-window fine attention in TensorRT.
    `net` is the loaded XoFTR on CUDA (it keeps the data-dependent steps and is the fallback); the call is the same:
    model(data) adds mkpts0_f, mkpts1_f, mconf_f.

    engines: {part: plan path or None}. A part without an engine (its build failed or timed out at start-up) runs in PyTorch for every
    call; so does a call whose tensor shapes are outside the part's profile. EVERY such fallback is counted (engine_stats()) and, up to
    `max_log` of them, reported through `log`."""

    def __init__(self, net, engines: dict, log=None, max_log: int = 50, strict: bool | None = None):
        self.net = net
        self.strict = strict_mode() if strict is None else bool(strict)
        self.collect = False                     # True (a debugging switch): strict mode records every fallback instead of stopping at the first
        self.records: list[tuple] = []
        self.parts = {k: TrtPart(engines[k]) for k in PARTS if engines.get(k)}
        self.max_m = int(self.parts["fine"].shapes["c0"][2][0]) if "fine" in self.parts else 2048
        self.log, self.max_log = log, max_log
        self.fallbacks: dict[str, int] = {}
        self.n_calls = 0
        self._torch_fine = None

    def eval(self):
        return self

    def engine_stats(self) -> dict:
        """{"calls": model calls, "fallbacks": PyTorch fallbacks so far (all parts), "by_part": {"backbone: outside the profile": n, ...}}."""
        return {"calls": self.n_calls, "fallbacks": sum(self.fallbacks.values()), "by_part": dict(self.fallbacks)}

    def fallback_table(self) -> list[dict]:
        """Every recorded fallback grouped by part, reason and input shape (only filled while `collect` is set), most frequent first."""
        from collections import Counter
        return [{"part": p, "reason": w, "shape": sh, "count": n} for (p, w, sh), n in Counter(self.records).most_common()]

    def _fallback(self, part: str, why: str, shape=None, error: str = ""):
        """One call of `part` on PyTorch. why: no engine | outside the profile | engine error (geoloc.verify.budget.FALLBACK_KINDS); counted
        here (engine_stats) and recorded on the image's trace with the shape (and the error) for the per-frame line and the run summary."""
        from geoloc.verify import budget
        budget.note_fallback(part, why, ("" if shape is None else f"shape {tuple(shape)}") + (f"; {error}" if error else ""))
        key = f"{part}: {why}"
        self.fallbacks[key] = self.fallbacks.get(key, 0) + 1
        total = sum(self.fallbacks.values())
        if self.collect:
            self.records.append((part, why, str(tuple(shape)) if shape is not None else ""))
        elif self.strict:
            raise RuntimeError(f"UAVLOC_TRT_STRICT: PyTorch fallback for the XoFTR {part} ({why}{'' if shape is None else ', shape ' + str(tuple(shape))})")
        if self.log is not None and total <= self.max_log:
            self.log(f"xoftr: PyTorch fallback for the {part} ({why}{'' if shape is None else ', shape ' + str(tuple(shape))}); {total} so far")
        elif self.log is not None and total == self.max_log + 1:
            self.log("xoftr: further PyTorch fallbacks are counted but not logged one by one")

    def describe(self) -> dict:
        import tensorrt as trt
        return {"tensorrt": trt.__version__,
                "engines": {k: {"file": p.path.name, "sha256": hashlib.sha256(p.path.read_bytes()).hexdigest(),
                                "precision": "fp16" if p.meta["fp16"] else "fp32", "shapes": p.meta["shapes"]}
                            for k, p in self.parts.items()},
                "parts_in_pytorch": [k for k in PARTS if k not in self.parts]}

    def _backbone(self, img):
        bb = self.parts.get("backbone")
        if bb is not None and bb.fits(image=img):
            try:
                o = bb(image=img)                               # ONE engine call for the three maps (it used to be one per map: 3x the backbone time)
                return o["c"], o["m"], o["f"]
            except RuntimeError as e:                           # this call on PyTorch (strict: _fallback raises)
                self._fallback("backbone", "engine error", img.shape, f"{type(e).__name__}: {str(e)[:160]}")
        else:
            self._fallback("backbone", "no engine" if bb is None else "outside the profile", img.shape)
        net = self.net                                          # PyTorch backbone (+ the folded 1x1 convs), same maths
        c, m, f = net.backbone(img)
        return c, net.fine_process.out_conv_m(m), net.fine_process.out_conv_f(f)

    def attach_heads(self, models_dir, log=None) -> list:
        """Attach the prebuilt head engines found in models_dir/engines whose key matches this ONNX, TensorRT and GPU and that agree with PyTorch on a fixed random
        input; anything else is left in PyTorch. Returns the names attached."""
        import torch
        self.heads = {}
        if os.environ.get("UAVLOC_TRT_HEADS", "0") == "0":
            return []
        net = self.net
        fh, cr = make_heads(net)
        mods = {"fine_head": fh.to(next(net.parameters()).device), "coarse_rc": cr.to(next(net.parameters()).device)}
        for part in HEAD_PARTS:
            try:
                onnx = Path(models_dir) / f"xoftr_{part}.onnx"
                plan = Path(models_dir) / "engines" / f"xoftr_{part}_{head_key(onnx, part)}.plan"
                if not plan.is_file():
                    raise FileNotFoundError(f"no prebuilt engine {plan.name}")
                eng = TrtPart(plan)
                g = torch.Generator(device="cpu").manual_seed(0)
                dev = next(net.parameters()).device
                with torch.inference_mode():
                    if part == "fine_head":
                        a, b = torch.randn(300, 25, 128, generator=g).to(dev), torch.randn(300, 25, 128, generator=g).to(dev)
                        ref, got = mods[part](a, b), eng(f0u=a, f1u=b)
                        ok = bool((ref[1] == got["am"]).float().mean() > 0.99) and float((ref[0] - got["mx"]).abs().max()) < 1e-3 and float((ref[2] - got["sub"]).abs().max()) < 1e-3
                    else:
                        a, b = torch.randn(1, 1400, 256, generator=g).to(dev), torch.randn(1, 2100, 256, generator=g).to(dev)
                        ref, got = mods[part](a, b), eng(f0=a, f1=b)
                        ok = bool((ref[1] == got["rarg"]).float().mean() > 0.99) and bool((ref[3] == got["carg"]).float().mean() > 0.99) \
                            and float((ref[0] - got["rconf"]).abs().max()) < 1e-3 and float((ref[2] - got["cconf"]).abs().max()) < 1e-3
                if not ok:
                    raise RuntimeError("disagrees with PyTorch on the fixed input")
                self.heads[part] = eng
                if log:
                    log(f"matcher: {part}: TensorRT head engine {plan.name} attached (agrees with PyTorch)")
            except Exception as e:                                           # noqa: BLE001 - the head then stays in PyTorch
                if log:
                    log(f"matcher: {part}: head engine not used ({type(e).__name__}: {str(e)[:160]}); PyTorch")
        return list(self.heads)

    def _coarse_match(self, t0, t1, data):
        """net.coarse_matching(t0, t1, data), through the row / column-maximum engine when attached and the call fits (L, S <= the profile, one pair, not supervised)."""
        import torch
        net = self.net
        cm = net.coarse_matching
        eng = getattr(self, "heads", {}).get("coarse_rc")
        L, S = t0.shape[1], t1.shape[1]
        if eng is None or cm.supervised or t0.shape[0] != 1 or not eng.fits(f0=t0, f1=t1):
            return net.coarse_matching(t0, t1, data)
        try:
            o = eng(f0=t0.contiguous(), f1=t1.contiguous())
        except RuntimeError as e:
            self._fallback("coarse", "engine error", (t0.shape, t1.shape), f"coarse_rc {type(e).__name__}: {str(e)[:120]}")
            return net.coarse_matching(t0, t1, data)
        rconf, rarg, cconf, carg = o["rconf"], o["rarg"].long(), o["cconf"], o["carg"].long()
        rows = torch.nonzero(rconf > cm.thr)[:, 0]
        cols = torch.nonzero(cconf > cm.thr)[:, 0]
        keys = torch.unique(torch.cat([rows * S + rarg[rows], carg[cols] * S + cols]))            # sorted = the order of mask.nonzero
        i_ids, j_ids = keys // S, keys % S
        (h0c, w0c), (h1c, w1c) = data["hw0_c"], data["hw1_c"]
        bd = cm.border_rm
        iy, ix, jy, jx = i_ids // w0c, i_ids % w0c, j_ids // w1c, j_ids % w1c
        keep = (iy >= bd) & (iy < h0c - bd) & (ix >= bd) & (ix < w0c - bd) & (jy >= bd) & (jy < h1c - bd) & (jx >= bd) & (jx < w1c - bd)
        i_ids, j_ids = i_ids[keep], j_ids[keep]
        b_ids = torch.zeros_like(i_ids)
        scale = data["hw0_i"][0] / data["hw0_c"][0]
        mkpts0_c = torch.stack([i_ids % w0c, torch.div(i_ids, w0c, rounding_mode="trunc")], dim=1) * scale
        mkpts1_c = torch.stack([j_ids % w1c, torch.div(j_ids, w1c, rounding_mode="trunc")], dim=1) * scale
        data.update({"b_ids": b_ids, "i_ids": i_ids, "j_ids": j_ids, "m_bids": b_ids, "mkpts0_c": mkpts0_c, "mkpts1_c": mkpts1_c})

    def _fine_match(self, fine0, fine1, data):
        """net.fine_matching(fine0, fine1, data), through the fine-head engine when attached (non-denser inference, at least one window above the threshold)."""
        import torch
        net = self.net
        fm = net.fine_matching
        eng = getattr(self, "heads", {}).get("fine_head")
        if eng is None or fm.supervised or fm.denser or fine0.shape[0] == 0:
            return fm(fine0, fine1, data)
        try:
            mxs, ams, subs = [], [], []
            for s in range(0, fine0.shape[0], self.max_m):
                o = eng(f0u=fine0[s:s + self.max_m].contiguous(), f1u=fine1[s:s + self.max_m].contiguous())
                mxs.append(o["mx"]); ams.append(o["am"]); subs.append(o["sub"])
            mx, am, sub = (mxs[0], ams[0], subs[0]) if len(mxs) == 1 else (torch.cat(mxs), torch.cat(ams), torch.cat(subs))
        except RuntimeError as e:
            self._fallback("fine", "engine error", fine0.shape, f"fine_head {type(e).__name__}: {str(e)[:120]}")
            return fm(fine0, fine1, data)
        ok = mx > fm.fine_thr
        if not bool(ok.any()):                                              # the original's all-below-threshold fallback (a match at window 0, cell (0, 0)): its own code
            return fm(fine0, fine1, data)
        W_f = fm.W_f
        b_ids = torch.nonzero(ok, as_tuple=True)[0]
        am = am[b_ids].long()
        i_ids, j_ids = torch.div(am, W_f * W_f, rounding_mode="floor"), am % (W_f * W_f)
        mconf = mx[b_ids]
        b_c, i_c, j_c = data["b_ids"], data["i_ids"], data["j_ids"]
        scale_f_c = data["hw0_f"][0] // data["hw0_c"][0]
        w0c, w1c = data["hw0_c"][1], data["hw1_c"][1]
        m0c = torch.stack([i_c % w0c, torch.div(i_c, w0c, rounding_mode="trunc")], dim=1) * scale_f_c
        m1c = torch.stack([j_c % w1c, torch.div(j_c, w1c, rounding_mode="trunc")], dim=1) * scale_f_c
        scale = data["hw0_i"][0] / data["hw0_f"][0]
        w0 = torch.stack([i_ids % W_f, torch.div(i_ids, W_f, rounding_mode="trunc")], dim=1)
        w1 = torch.stack([j_ids % W_f, torch.div(j_ids, W_f, rounding_mode="trunc")], dim=1)
        sub = sub[b_ids]
        k0 = (w0 + m0c[b_ids] - (W_f // 2) + sub[:, :2]) * scale
        k1 = (w1 + m1c[b_ids] - (W_f // 2) + sub[:, 2:]) * scale
        keep = mconf != 0
        data.update({"m_bids": b_c[b_ids[keep]], "mkpts0_f": k0[keep], "mkpts1_f": k1[keep], "mconf_f": mconf[keep]})

    def _qbackbone(self, img, key):
        """_backbone(img) for the query tile, cached under `key` (a digest of the query bytes + scale set by the matcher): the same engine on the same input."""
        cache = self.__dict__.setdefault("_qc", {})
        hit = cache.get(key) if key is not None and os.environ.get("UAVLOC_QCACHE", "1") != "0" else None
        if hit is not None:
            cache[key] = cache.pop(key)                                    # most recent last
            self.qc_hits = getattr(self, "qc_hits", 0) + 1
            return hit
        out = self._backbone(img)
        if key is not None and os.environ.get("UAVLOC_QCACHE", "1") != "0":
            nbytes = sum(t.numel() * t.element_size() for t in out)
            if nbytes <= (64 << 20):                                        # small tiles only (the cache is GPU memory on a shared-RAM board)
                cache[key] = out
                while len(cache) > 4:
                    cache.pop(next(iter(cache)))
        return out

    def _mbackbone(self, img, key):
        """_backbone(img) for the MAP tile, cached under `key` (digest of the map tile bytes + scale set by the matcher), one entry, UAVLOC_MCACHE=1 only."""
        if key is None or os.environ.get("UAVLOC_MCACHE", "0") != "1":
            return self._backbone(img)
        cache = self.__dict__.setdefault("_mc", {})
        hit = cache.get(key)
        if hit is not None:
            self.mc_hits = getattr(self, "mc_hits", 0) + 1
            return hit
        out = self._backbone(img)
        cache.clear()
        if sum(t.numel() * t.element_size() for t in out) <= (128 << 20):
            cache[key] = out
        return out

    def __call__(self, data):
        import torch
        from geoloc.verify.xoftr_net import _unfold_windows
        self.n_calls += 1
        net, fp = self.net, self.net.fine_process
        data.update({"bs": data["image0"].size(0), "hw0_i": data["image0"].shape[2:], "hw1_i": data["image1"].shape[2:]})
        eps = 1e-6
        import time as _time
        _T = os.environ.get("UAVLOC_MATCH_TIMERS") == "1"
        _tm, _tk = {}, [_time.perf_counter()]
        _t00 = _tk[0]

        def _mark(name):
            if _T:
                torch.cuda.synchronize()
                _now = _time.perf_counter()
                _tm[name] = _now - _tk[0]
                _tk[0] = _now
        if _T:
            torch.cuda.synchronize()
            _tk[0] = _t00 = _time.perf_counter()
        norm = lambda x: (x - x.mean(dim=[2, 3], keepdim=True)) / (x.std(dim=[2, 3], keepdim=True) + eps)  # noqa: E731
        c0, m0, f0 = self._qbackbone(norm(data["image0"]), data.get("_qkey"))
        c1, m1, f1 = self._mbackbone(norm(data["image1"]), data.get("_mkey"))
        _mark("backbone")
        data.update({"hw0_c": c0.shape[2:], "hw1_c": c1.shape[2:], "hw0_m": m0.shape[2:], "hw1_m": m1.shape[2:],
                     "hw0_f": f0.shape[2:], "hw1_f": f1.shape[2:]})
        x0 = net.pos_encoding(c0).flatten(2).transpose(1, 2).contiguous()
        x1 = net.pos_encoding(c1).flatten(2).transpose(1, 2).contiguous()
        co = self.parts.get("coarse")
        t0 = t1 = None
        if co is not None and co.fits(x0=x0, x1=x1):
            try:
                o = co(x0=x0, x1=x1)
                t0, t1 = o["y0"], o["y1"]
            except RuntimeError as e:                           # this call on PyTorch (strict: _fallback raises)
                self._fallback("coarse", "engine error", (x0.shape, x1.shape), f"{type(e).__name__}: {str(e)[:160]}")
        else:
            self._fallback("coarse", "no engine" if co is None else "outside the profile", (x0.shape, x1.shape))
        if t0 is None:
            t0, t1 = net.loftr_coarse(x0, x1)
        self._coarse_match(t0, t1, data)
        _mark("coarse")
        b, i, j = data["b_ids"], data["i_ids"], data["j_ids"]
        if b.shape[0] == 0:
            empty = torch.empty(0, fp.W_f ** 2, fp.block_dims[0], device=c0.device)
            fine0, fine1 = empty, empty.clone()
        else:
            (h0c, w0c), (h1c, w1c) = data["hw0_c"], data["hw1_c"]
            n = t0.shape[0]
            cm0 = fp.conv_merge(torch.cat([t0.transpose(1, 2).reshape(n, -1, h0c, w0c), c0], dim=1))
            cm1 = fp.conv_merge(torch.cat([t1.transpose(1, 2).reshape(n, -1, h1c, w1c), c1], dim=1))
            cm0 = cm0.flatten(2).transpose(1, 2).unsqueeze(2)
            cm1 = cm1.flatten(2).transpose(1, 2).unsqueeze(2)
            stride_f = data["hw0_f"][0] // data["hw0_c"][0]
            stride_m = data["hw0_m"][0] // data["hw0_c"][0]
            win = (cm0[b, i], cm1[b, j],
                   _win(m0, fp.W_m, stride_m, b, i), _win(m1, fp.W_m, stride_m, b, j),
                   _win(f0, fp.W_f, stride_f, b, i), _win(f1, fp.W_f, stride_f, b, j))
            fine0, fine1 = self._fine(win)
        _mark("fine")
        self._fine_match(fine0, fine1, data)
        if _T:
            _mark("fine_match")
            print(f"[match-split] q={tuple(data['hw0_i'])} m={tuple(data['hw1_i'])} M={int(b.shape[0])} backbone={_tm.get('backbone', 0):.4f} coarse={_tm.get('coarse', 0):.4f} "
                  f"fine={_tm.get('fine', 0):.4f} fine_match={_tm.get('fine_match', 0):.4f} total={_time.perf_counter() - _t00:.4f}", flush=True)

    def _fine(self, win):
        """The fine engine over the M windows, in chunks of at most the profile's M (windows are independent); PyTorch without an engine."""
        import torch
        names = ("c0", "c1", "m0", "m1", "f0", "f1")
        if "fine" in self.parts:
            try:
                outs0, outs1 = [], []
                for s in range(0, win[0].shape[0], self.max_m):
                    part = {k: t[s:s + self.max_m].contiguous() for k, t in zip(names, win)}
                    o = self.parts["fine"](**part)
                    outs0.append(o["g0"])
                    outs1.append(o["g1"])
                return (outs0[0], outs1[0]) if len(outs0) == 1 else (torch.cat(outs0), torch.cat(outs1))
            except RuntimeError as e:                           # this call on PyTorch (strict: _fallback raises)
                self._fallback("fine", "engine error", win[0].shape, f"{type(e).__name__}: {str(e)[:160]}")
        else:
            self._fallback("fine", "no engine", win[0].shape)
        if self._torch_fine is None:
            self._torch_fine = make_modules(self.net)[2]
        with torch.no_grad():
            return self._torch_fine(*win)


def engine_spec(vcfg: dict) -> dict:
    """The settings of `verify` that name a benchmark-path engine besides the weights file and the GPU: {fp16, profile, tf32}.
    fp16 from verify.engine (trt = fp16, trt_fp32 = fp32), profile and tf32 from verify.xoftr_trt (absent: DEFAULT_PROFILE, TF32 on).
    The matcher (geoloc.verify.matchers) and the engine build read the key from here, so they cannot disagree."""
    eng = str(vcfg.get("engine") or "torch")
    if eng not in ("trt", "trt_fp32"):
        raise ValueError(f"verify.engine {eng!r} has no TensorRT engines (trt | trt_fp32)")
    xt = vcfg.get("xoftr_trt") or {}
    return {"fp16": eng == "trt", "profile": xt.get("profile"), "tf32": bool(xt.get("tf32", True))}


def engine_paths(weights, vcfg: dict) -> dict:
    """{part: ENGINE_DIR/xoftr_<part>_<key>.plan} for the weights file and the verify config (engine_spec)."""
    return {p: engine_path_for(p, str(weights), **engine_spec(vcfg)) for p in PARTS}


def wrap(net, weights, fp16: bool = True, profile: dict | None = None, log=None, tf32: bool = True) -> XoftrTrt:
    """verify.engine: trt (fp16 engines) | trt_fp32. The engines are pre-built (keyed by
    weights, TensorRT, GPU, precision and profile). At serve start-up the engines are built by geoloc.serve.engine instead."""
    return XoftrTrt(net, {p: engine_path_for(p, str(weights), profile=profile, fp16=fp16, tf32=tf32) for p in PARTS}, log=log)


# ---- the serve side: ONNX in models/, engines built at start-up ------------------------------------------------

def onnx_name(part: str) -> str:
    return f"xoftr_{part}.onnx"


def export_all_onnx(net, out_dir) -> dict:
    """The three parts as ONNX files out_dir/xoftr_<part>.onnx (weights inside; fp32). net: the loaded XoFTR; it is copied, not changed."""
    import copy
    work = _patch_attention(copy.deepcopy(net).cpu().eval())
    warm_up(work)
    out = {}
    for part in PARTS:
        out[part] = str(export_onnx(work, part, Path(out_dir) / onnx_name(part)))
    return out


def serve_key(onnx: Path, part: str, profile: dict, fp16: bool, tf32: bool = True) -> str:
    """Names a serve-built engine: the ONNX content, TensorRT version, GPU, precision, workspace and the part's profile entry."""
    import tensorrt as trt
    import torch
    from geoloc.accel.gpuname import gpu_name
    gpu = gpu_name()
    prof = {**DEFAULT_PROFILE, **(profile or {})}[PROFILE_KEY[part]]
    h = hashlib.sha256(Path(onnx).read_bytes()).hexdigest()[:16]
    return hashlib.sha256(json.dumps([h, trt.__version__, gpu, bool(fp16), list(prof), WORKSPACE_GB] + ([] if tf32 else ["no_tf32"])).encode()).hexdigest()[:12]


def cli_build(argv=None) -> int:
    """python -m geoloc.accel.trt_xoftr build ONNX PLAN --part backbone|coarse|fine [--fp16] [--no-tf32] [--profile JSON] [--timing-cache-in F] [--timing-cache-out F]

    One engine per call, so that a start-up can give each part its own time limit (and fall back to PyTorch for that part only)."""
    import argparse
    ap = argparse.ArgumentParser(prog="python -m geoloc.accel.trt_xoftr build")
    ap.add_argument("onnx")
    ap.add_argument("plan")
    ap.add_argument("--part", required=True, choices=PARTS)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--no-tf32", action="store_true", help="clear TensorRT's TF32 flag (on by default): fp32 engines then compute in full fp32")
    ap.add_argument("--profile", default="{}", help='JSON: {"hw": [min, opt, max], "seq": [...], "m": [...]}')
    ap.add_argument("--timing-cache-in")
    ap.add_argument("--timing-cache-out")
    a = ap.parse_args(argv)
    prof = {**DEFAULT_PROFILE, **json.loads(a.profile)}
    build_engine(a.onnx, a.plan, _profiles(None, a.part, prof), fp16=a.fp16, tf32=not a.no_tf32,
                 timing_cache_in=a.timing_cache_in, timing_cache_out=a.timing_cache_out)
    return 0


def _win(feat, W, stride, bb, idx):
    """== _unfold_windows(feat, W, stride)[bb, idx]. Above ~3000 matches the windows are gathered straight from the padded map (no unfolded copy of the whole
    map): faster there (1.6x on the Jetson at 7000 matches), slower below, so the original path stays for few matches."""
    import torch
    import torch.nn.functional as F
    from geoloc.verify.xoftr_net import _unfold_windows
    if idx.shape[0] <= 3000:
        return _unfold_windows(feat, W, stride)[bb, idx]
    p = W // 2
    lw = (feat.shape[3] + 2 * p - W) // stride + 1
    fp = F.pad(feat, (p, p, p, p)).permute(0, 2, 3, 1).contiguous()
    oy = torch.div(idx, lw, rounding_mode="floor") * stride; ox = (idx % lw) * stride
    d = torch.arange(W, device=feat.device)
    return fp[bb[:, None], oy[:, None] + d.repeat_interleave(W)[None], ox[:, None] + d.repeat(W)[None]]


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["build"]:
        raise SystemExit(cli_build(sys.argv[2:]))
    raise SystemExit("usage: python -m geoloc.accel.trt_xoftr build ONNX PLAN --part P [--fp16] ...")
