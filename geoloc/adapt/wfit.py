"""Step 1 of the adaptation: refit W (the coarse query transform) on synthetic frames of the released map, against the serve's FUSED coarse score.

W is a 384 x 384 matrix and a bias applied to the raw DINOv2 tokens of the query frame (geoloc.coarse.qtransform); the map features are NOT
changed by it (it acts on the query side only), so the feature grids that the preprocess already wrote stay valid. We start from the shipped W
(W0, the file the serve would use without this step) and move it by a few Adam steps so that the right place scores higher in the serve's re-rank:

  cache   (once) every frame of the fit and held-out sets goes through decode + coarse with W0, as the serve does, and we keep per frame what
          the training needs and does not depend on W: the raw tokens of the query canvases, the re-rank pool (DINOv2 top K) with its CFOG / MIND
          z-scores, the truth's placement, hard negatives (the best local maxima of W0's heat map) and random ones.
  fit     per step one frame: Q(W) = chain(tokens; W, b) -> placement scores over the stored window -> loss
              L_fused = logsumexp(f / tf) - logsumexp(f[right place] / tf),  f = z(s_W) + alpha_cfog z_cfog + alpha_mind z_mind over the pool
              L_place = logsumexp(s / tau) - logsumexp(s[truth, 3 x 3] / tau) over {truth} + negatives farther than the NMS radius
          + l2 |W - W0|^2. The pool is W0's (W is trained to order it, not to change which places enter it).
  test    on the held-out frames (other 10 km squares of the map than the fit frames): share with the right place first / in the top 15
          of the fused order, W against W0. W is ACCEPTED only when neither number is lower than W0's and there are enough frames.

It works on `geoloc` alone.
GPU arithmetic is not bit-reproducible across GPU models: the same inputs give the same W up to rounding.
"""

from __future__ import annotations

import glob
import hashlib
import json
import time
import zlib
from pathlib import Path

import numpy as np

from geoloc.adapt import chain as C
from geoloc.adapt import frames as F

N_HARD, N_RAND = 300, 200      # negatives per frame
POS_M = 60.0                   # a pool candidate within this of the truth is the right place
TOP_VERIFY = 15                # the fused top 15 is what verify sees (verify.top_k)
MIN_CHAIN_COS = 0.999          # the training chain must reproduce the deployed query cells
DEFAULTS = {"frames": 600, "eval_frames": 150, "steps": 1200, "lam": 1.0, "l2": 1e-2, "tau": 0.01, "tf": 0.5, "lr": 5e-4, "min_eval": 50,
            "seed": 0}


def settings(wcfg: dict | None) -> dict:
    """The `preprocess.adapt.w` block with defaults; unknown keys are errors."""
    bad = set(wcfg or {}) - set(DEFAULTS)
    if bad:
        raise ValueError(f"preprocess.adapt.w: unknown keys {sorted(bad)}")
    return {**DEFAULTS, **(wcfg or {})}


# ---- cache -----------------------------------------------------------------------------------------------------------------------------

def local_maxima(heat: np.ndarray, k: int) -> np.ndarray:
    """(<= k, 2) int (y, x) of the k best 5 x 5 local maxima of heat (-inf = not allowed), best first."""
    from scipy.ndimage import maximum_filter
    fin = np.isfinite(heat)
    h = np.where(fin, heat, -np.inf)
    loc = (h == maximum_filter(h, size=5, mode="constant", cval=-np.inf)) & fin
    ys, xs = np.nonzero(loc)
    top = np.argsort(-h[ys, xs], kind="stable")[:k]
    return np.stack([ys[top], xs[top]], 1).astype(np.int32)


def random_allowed(heat: np.ndarray, k: int, seed: int) -> np.ndarray:
    """(<= k, 2) int (y, x): k distinct random placements where heat is finite (allowed), seeded per frame."""
    ys, xs = np.nonzero(np.isfinite(heat))
    pick = np.random.default_rng(seed).permutation(len(ys))[:k]
    return np.stack([ys[pick], xs[pick]], 1).astype(np.int32)


def chain_check(tokens, valid, q_features, t, pca, device) -> float:
    """Min cosine over valid cells between chain.py (with the bound transform t: W0, b0, coral_frame) and the serve's query cells."""
    import torch
    W, b = t.AB
    tt = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=device)          # noqa: E731
    with torch.no_grad():
        f = C.pipeline_t_coral(tt(tokens), torch.as_tensor(valid, device=device), tt(W), tt(b), tt(pca.mean), tt(pca.components),
                               tt(t.Cm_half, torch.float64), float(t.s["coral_shrink"]), float(t.eps)).cpu().numpy()
    v = np.asarray(valid, bool)
    return float((f[v] * q_features[v]).sum(-1).min()) if v.any() else float("nan")


def frame_cache(loc, kit, row: dict, device) -> tuple[dict | None, dict]:
    """(arrays to save or None, index line) for one kit row: what training W needs of this frame (the arrays are listed in the module doc)."""
    from geoloc.coarse import cfog_rerank as CR
    from geoloc.coarse.query import encode_canvases
    from geoloc.coarse.search import high_alt_nms, nms_radius_cells
    from geoloc.coarse.stats import bind_stats, encoder_of, grid_transform
    from geoloc.coarse.window import placement_centres, placement_of_centre
    from geoloc.geometry.crs import latlon_to_utm
    from geoloc.serve import determinism

    determinism.reseed()                                                      # as the serve before every frame
    meta, _cam, cell, r, q, res = F.replay_coarse(loc, kit, row)
    line = {"filename": row["filename"], "cell_m": cell}
    pool_rows = getattr(res, "cfog_pool", None) if res is not None else None
    if not pool_rows:
        return None, {**line, "note": "no coarse candidate or no re-rank pool"}
    pipe = loc.pipe
    grid = pipe.grids[cell]
    ccfg = {**pipe.ccfg, "cell_m": cell}
    qcfg = dict(ccfg["query"])
    if qcfg.get("center") != "self" or qcfg.get("stats") != "nce_place_384+coral_frame":
        raise ValueError(f"the training chain is nce_place_384+coral_frame with center self; this config has {qcfg.get('stats')} / {qcfg.get('center')}")
    _, valid, _, tokens = encode_canvases(q.canvases, q.valid_px, pipe.encoder, grid.pca, qcfg, None, return_tokens=True)
    t = bind_stats(grid_transform(grid, qcfg, encoder=encoder_of(ccfg)), meta)
    cos_min = chain_check(tokens, valid, q.features, t, grid.pca, device)

    win = res.window
    py, px = placement_of_centre(win, np.array([p["e"] for p in pool_rows]), np.array([p["n"] for p in pool_rows]), q.n)
    pool_yx = np.stack([np.rint(py), np.rint(px)], 1).astype(np.int32)
    s = CR.settings(ccfg)
    fd = int(s["fuse_div"])
    num = lambda v: np.nan if v is None else float(v)                          # noqa: E731
    z = {"cfog": CR.zscore([num(p.get(f"s_cfog_d{fd}")) for p in pool_rows])}
    z["mind"] = CR.zscore([num(p.get(f"s_mind_d{fd}")) for p in pool_rows]) if s["descriptor"] == "cfog+mind" else np.zeros(len(pool_rows))
    al = s["alphas"]
    alphas = np.array([al.get("cfog", 0.0), al.get("mind", 0.0)], float)
    score = np.array([p["score"] for p in pool_rows], float)
    fused = CR.fuse_all(CR.zscore(score), {k: z[k] for k in al}, al)
    i1 = int(np.argmax(fused))
    top1_ok = bool(np.hypot(pool_rows[i1]["e"] - res.peaks[0]["e"], pool_rows[i1]["n"] - res.peaks[0]["n"]) < 1e-6)

    te, tn, _ = latlon_to_utm(float(row["lat_gtruth"]), float(row["lon_gtruth"]), epsg=grid.epsg)
    pe, pn, _ = latlon_to_utm(r["lat_sc"], r["lon_sc"], epsg=grid.epsg)
    ty, tx = placement_of_centre(win, float(te), float(tn), q.n)
    pool_en = np.stack(placement_centres(win, pool_yx[:, 0], pool_yx[:, 1], q.n), 1)
    in_pool = bool((np.hypot(pool_en[:, 0] - te, pool_en[:, 1] - tn) <= POS_M).any())
    cfg_nms = high_alt_nms(ccfg, float(meta.agl)) if ccfg.get("high_alt_nms") else ccfg
    seed = zlib.crc32(row["filename"].encode())
    neg = np.concatenate([local_maxima(res.heat, N_HARD), random_allowed(res.heat, N_RAND, seed)])
    arrays = {"tokens": tokens.astype(np.float16), "valid": valid, "cell_m": cell, "n": q.n, "agl": float(meta.agl),
              "prior_en": np.array([pe, pn], float), "truth_en": np.array([te, tn], float), "win_rc0": np.array([win.row0, win.col0]),
              "truth_yx": np.array([ty, tx], float), "nms_r_cells": float(nms_radius_cells(q, cfg_nms, cell)),
              "pool_yx": pool_yx, "pool_en": pool_en, "pool_score": score, "pool_zc": z["cfog"], "pool_zm": z["mind"], "alphas": alphas, "neg_yx": neg}
    return arrays, {**line, "chain_cos_min": round(cos_min, 6), "fused_top1_ok": int(top1_ok), "truth_in_pool": int(in_pool)}


def build_cache(loc, kit, rows: list[dict], out: Path, log) -> dict:
    """Cache every row into out/<filename>.npz; returns counts and the worst chain cosine (a frame whose coarse stage fails is skipped, counted)."""
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out.mkdir(parents=True, exist_ok=True)
    t0, done, skipped, cos, in_pool, top1 = time.time(), 0, 0, [], 0, 0
    for i, row in enumerate(rows):
        try:
            arrays, line = frame_cache(loc, kit, row, device)
        except ValueError:
            raise
        except Exception as e:                                                  # noqa: BLE001 - one bad frame must not end the adaptation
            log(f"adapt/w: {row['filename']} skipped: {type(e).__name__}: {str(e)[:120]}")
            skipped += 1
            if skipped >= 5 and done == 0:                                      # every frame fails: a bug or a wrong setup, not a bad frame
                raise RuntimeError(f"the first {skipped} frames all failed (last: {type(e).__name__}: {e})") from e
            continue
        if arrays is None:
            skipped += 1
            continue
        np.savez(out / (row["filename"] + ".npz"), **arrays)
        done += 1
        cos.append(line["chain_cos_min"])
        in_pool += line["truth_in_pool"]
        top1 += line["fused_top1_ok"]
        if (i + 1) % 100 == 0:
            log(f"adapt/w: cache {i + 1}/{len(rows)} frames, {(time.time() - t0) / (i + 1):.2f} s/frame")
    return {"frames": done, "skipped": skipped, "chain_cos_min": float(np.nanmin(cos)) if cos else float("nan"), "truth_in_pool": in_pool,
            "fused_top1_ok": top1, "seconds": round(time.time() - t0, 1)}


# ---- training --------------------------------------------------------------------------------------------------------------------------

def cached_frames(cache: Path, radius_m: float) -> list[dict]:
    """The cached frames (small fields only; tokens are read per step). A frame whose truth lies farther than radius_m from its search centre is
    left out (the search never covers it)."""
    out = []
    for f in sorted(glob.glob(str(Path(cache) / "*.npz"))):
        z = np.load(f)
        if float(np.hypot(*(z["truth_en"] - z["prior_en"]))) > radius_m:
            continue
        out.append({"path": f, "fn": Path(f).name[:-4], "cell": float(z["cell_m"]), "n": int(z["n"]), "prior": z["prior_en"]})
    return out


class Levels:
    """The map levels as memmaps, and per level the PCA and coral_frame basis of the query chain (as the serve binds them)."""

    def __init__(self, store, cfg: dict, device):
        self.store, self.cfg, self.dev = store, cfg, device
        self.grids, self.basis = {}, {}

    def grid(self, cell: float):
        import torch

        from geoloc.coarse.stats import encoder_of, grid_transform
        from geoloc.offline.features import load_feature_level
        if cell not in self.grids:
            cc = self.cfg["coarse"]
            g = load_feature_level(self.store, cell, use_dim=cc.get("use_dim"))
            t = grid_transform(g, cc["query"], log=lambda *_: None, encoder=encoder_of(cc))
            dev = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=self.dev)       # noqa: E731
            self.grids[cell] = g
            self.basis[cell] = {"mean": dev(g.pca.mean), "comp": dev(g.pca.components), "cm_half": dev(t.Cm_half, torch.float64),
                                "shrink": float(t.s["coral_shrink"]), "eps": float(t.eps)}
        return self.grids[cell]

    def window(self, f: dict, z):
        """The frame's search window (features fp16, valid) on the device: the serve's read_window, checked against the cached top-left."""
        import torch

        from geoloc.coarse.window import read_window
        cc = self.cfg["coarse"]
        w = read_window(self.grid(f["cell"]), tuple(f["prior"]), float(self.cfg["prior"]["radius_m"]), f["n"], float(cc["window"]["margin_m"]))
        if (w.row0, w.col0) != tuple(int(v) for v in z["win_rc0"]):
            raise RuntimeError(f"{f['fn']}: window top-left {(w.row0, w.col0)} != cached {tuple(z['win_rc0'])}: the map or the config changed")
        return torch.from_numpy(np.ascontiguousarray(w.features)).to(self.dev), torch.from_numpy(np.ascontiguousarray(w.valid)).to(self.dev)

    def cells(self, cell: float, tok, qv, W, b):
        B = self.basis[cell]
        return C.pipeline_t_coral(tok, qv, W, b, B["mean"], B["comp"], B["cm_half"], B["shrink"], B["eps"])


def scores(Fw, Vw, Q, qv, P, min_ov: float, chunk: int = 64):
    """(k,) placement scores at P (k, 2) window top-left (y, x): max over the canvases with enough map under the query (cells valid in both
    >= max(min_ov x the canvas's valid cells, 1), the serve's allowed_mask) of the masked mean cosine; -inf where no canvas is allowed.
    Fw (H, W, D) and Vw (H, W) the window; Q (R, n, n, D) the query cells, qv (R, n, n). Differentiable in Q."""
    import torch
    n = Q.shape[1]
    H, W_ = Vw.shape
    ar = torch.arange(n, device=Q.device)
    need = torch.clamp(min_ov * qv.flatten(1).sum(1).float(), min=1.0)
    Pt = torch.as_tensor(np.asarray(P), device=Q.device).long()
    Pt = torch.stack([Pt[:, 0].clamp(0, H - n), Pt[:, 1].clamp(0, W_ - n)], 1)
    def one(Q_, p):
        iy = (p[:, 0, None] + ar)[:, :, None]
        ix = (p[:, 1, None] + ar)[:, None, :]
        M = Fw[iy, ix].float()                                                         # (k, n, n, D)
        Mv = Vw[iy, ix].float()
        num = torch.einsum("kijd,rijd->kr", M, Q_)
        cnt = torch.einsum("kij,rij->kr", Mv, qv.float())
        s = num / cnt.clamp_min(1.0)
        s = torch.where(cnt >= need[None] - 1e-6, s, torch.full_like(s, -float("inf")))
        return s.max(1).values

    out = []
    for i in range(0, len(Pt), chunk):
        p = Pt[i:i + chunk]
        if torch.is_grad_enabled() and Q.requires_grad:
            # the gathered window M (k, n, n, D) of every chunk would stay in memory for the backward pass (gigabytes on a large query grid):
            # recompute it there instead; same values, the memory of one chunk
            from torch.utils.checkpoint import checkpoint
            out.append(checkpoint(one, Q, p, use_reentrant=False))
        else:
            out.append(one(Q, p))
    return torch.cat(out)


def zscore_t(s):
    """(s - mean) / std over the pool (non-finite entries set to the finite minimum first): the serve's cfog_rerank.zscore."""
    import torch
    ok = torch.isfinite(s)
    s = torch.where(ok, s, s[ok].min() if bool(ok.any()) else torch.zeros_like(s))
    return (s - s.mean()) / s.std(unbiased=False).clamp_min(1e-6)


def fused_scores(s_pool, zc, zm, alphas):
    """f = z(s_W) + alpha_cfog z_cfog + alpha_mind z_mind (cfog_rerank.fuse_all with the cached z's)."""
    import torch
    t = lambda a: torch.as_tensor(np.asarray(a), device=s_pool.device, dtype=s_pool.dtype)     # noqa: E731
    return zscore_t(s_pool) + float(alphas[0]) * t(zc) + float(alphas[1]) * t(zm)


def nce(x, pos, temp: float):
    """logsumexp(x / temp) - logsumexp(x[pos] / temp); None without a finite positive. Non-finite entries are left out."""
    import torch
    ok = torch.isfinite(x)
    if not bool((ok & pos).any()):
        return None
    xa = torch.where(ok, x, torch.full_like(x, -1e4))
    return torch.logsumexp(xa / temp, 0) - torch.logsumexp(xa[pos & ok] / temp, 0)


def frame_data(z) -> dict:
    """Placements and labels of one frame: positives (3 x 3 at the truth), far negatives, pool and its right-place mask."""
    ty, tx = np.rint(z["truth_yx"]).astype(int)
    pos = np.array([(ty + dy, tx + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    neg = z["neg_yx"]
    far = np.hypot(neg[:, 0] - z["truth_yx"][0], neg[:, 1] - z["truth_yx"][1]) > float(z["nms_r_cells"])
    d = np.hypot(z["pool_en"][:, 0] - z["truth_en"][0], z["pool_en"][:, 1] - z["truth_en"][1])
    return {"pos": pos, "neg": neg[far], "pool": z["pool_yx"], "pool_pos": d <= POS_M, "zc": z["pool_zc"], "zm": z["pool_zm"], "alphas": z["alphas"]}


def frame_terms(L: Levels, f: dict, Ws: dict, tau: float, tf: float, grad: bool):
    """Per transform name in Ws ({name: (W, b)}): (L_place, L_fused, s at pos+neg, number of positives, fused pool scores, pool right-place mask)."""
    import torch
    z = np.load(f["path"])
    L.grid(f["cell"])
    Fw, Vw = L.window(f, z)
    tok = torch.from_numpy(z["tokens"].astype(np.float32)).to(L.dev)
    qv = torch.from_numpy(z["valid"]).to(L.dev)
    D = frame_data(z)
    allp = np.concatenate([D["pos"], D["neg"]])
    pp = torch.as_tensor(D["pool_pos"], device=L.dev)
    pos = torch.zeros(len(allp), dtype=torch.bool, device=L.dev)
    pos[:len(D["pos"])] = True
    min_ov = float(L.cfg["coarse"]["window"]["min_map_overlap"])
    out = {}
    with torch.set_grad_enabled(grad):
        for name, (W, b) in Ws.items():
            Q = L.cells(f["cell"], tok, qv, W, b)
            s = scores(Fw, Vw, Q, qv, allp, min_ov)
            sp = scores(Fw, Vw, Q, qv, D["pool"], min_ov)
            fu = fused_scores(sp, D["zc"], D["zm"], D["alphas"])
            out[name] = (nce(s, pos, tau), nce(fu, pp, tf), s, len(D["pos"]), fu, pp)
    return out


def fit(L: Levels, frs: list, W0, b0, lam: float, l2: float, steps: int, tau: float, tf: float, lr: float, seed: int, log):
    """Adam on (dW, db) from W0, b0; one frame per step, drawn with replacement (seeded)."""
    import torch
    torch.manual_seed(seed)
    log_every = max(1, min(200, steps // 5))
    dW = torch.zeros_like(W0, requires_grad=True)
    db = torch.zeros_like(b0, requires_grad=True)
    opt = torch.optim.Adam([dW, db], lr=lr)
    order = np.random.default_rng(seed).choice(len(frs), size=steps, replace=True)
    hist, t0 = [], time.time()
    for st, i in enumerate(order):
        res = frame_terms(L, frs[int(i)], {"W": (W0 + dW, b0 + db)}, tau, tf, grad=True)
        lp, lf = res["W"][:2]
        terms = [t for t in (lf, None if lp is None else lam * lp) if t is not None]
        if not terms:
            continue
        loss = sum(terms) + l2 * (dW.pow(2).sum() + db.pow(2).sum())
        if not bool(torch.isfinite(loss)):
            continue
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(float(loss.detach()))
        if (st + 1) % log_every == 0:
            log(f"adapt/w: step {st + 1}/{steps} loss {np.mean(hist[-log_every:]):.4f} |dW| {float(dW.detach().norm()):.3f} {(time.time() - t0) / (st + 1):.2f} s/step")
    return (W0 + dW).detach(), (b0 + db).detach()


def evaluate(L: Levels, frs: list, Ws: dict, tf: float) -> dict:
    """{transform: counts} over the frames: n, frames with the right place in the pool, fused top-1 is the right place, right place in the fused
    top 15, the truth's best placement beats every far negative."""
    import torch
    acc = {name: {"n": 0, "pos_in_pool": 0, "fused_top1": 0, "fused_top15": 0, "truth_beats_all": 0} for name in Ws}
    with torch.no_grad():
        for f in frs:
            for name, (_, _, s, npos, fu, pp) in frame_terms(L, f, Ws, 0.01, tf, grad=False).items():
                order = torch.argsort(fu, descending=True)
                has = bool(pp.any())
                a = acc[name]
                a["n"] += 1
                a["pos_in_pool"] += int(has)
                a["fused_top1"] += int(has and bool(pp[order[0]]))
                a["fused_top15"] += int(has and bool(pp[order[:TOP_VERIFY]].any()))
                a["truth_beats_all"] += int(bool(s[:npos].max() > s[npos:].max()) if len(s) > npos else True)
    return acc


def decide(w0: dict, w1: dict, min_eval: int) -> tuple[bool, str]:
    """The acceptance rule: enough held-out frames, and W is not below W0 on the right place first AND on the right place in the top 15."""
    if w0["n"] < min_eval:
        return False, f"only {w0['n']} held-out frames with a cache (need {min_eval})"
    if w1["fused_top1"] < w0["fused_top1"]:
        return False, f"held-out fused top-1 {w1['fused_top1']} < W0's {w0['fused_top1']} (n={w0['n']})"
    if w1["fused_top15"] < w0["fused_top15"]:
        return False, f"held-out fused top-15 {w1['fused_top15']} < W0's {w0['fused_top15']} (n={w0['n']})"
    return True, f"held-out (n={w0['n']}): top-1 {w0['fused_top1']} -> {w1['fused_top1']}, top-15 {w0['fused_top15']} -> {w1['fused_top15']}"


def check_w_config(cfg: dict) -> None:
    """The W refit needs the CFOG re-rank (the fused score it trains against) and the prior-disc search window."""
    if not (cfg["coarse"].get("cfog") or {}).get("enabled"):
        raise F.AdaptSkipped("coarse.cfog (the re-rank) is off in this config: there is no fused score to train W against")
    if cfg["coarse"]["search"].get("region", "prior_disc") != "prior_disc":
        raise F.AdaptSkipped("W is trained on the prior-disc search window; coarse.search.region must be prior_disc")


def cache_w(loc, kit, sp: F.Split, work: Path, wcfg: dict, log) -> dict:
    """Part 1 of the step, with a started Locator `loc` (shipped W0): the training cache of the fit and held-out frames. The caller then gives the
    GPU back (the Locator holds the encoder, the matcher and their engines) before fit_w, which needs the memory for the differentiable scores."""
    settings(wcfg)
    check_w_config(loc.cfg)
    t0 = time.time()
    cache = work / "wcache"
    log(f"adapt/w: caching {len(sp.w_fit)} fit frames and {len(sp.w_eval)} held-out frames with the shipped W")
    fit_info = build_cache(loc, kit, sp.w_fit, cache / "fit", log)
    eval_info = build_cache(loc, kit, sp.w_eval, cache / "eval", log)
    log(f"adapt/w: cache done in {time.time() - t0:.0f} s: fit {fit_info}, held-out {eval_info}")
    return {"fit": fit_info, "eval": eval_info, "seconds": time.time() - t0}


def fit_w(cfg: dict, cinfo: dict, work: Path, wcfg: dict, w0_path, store, log) -> dict:
    """Part 2: fit and held-out test on the cache of cache_w (no Locator needed, so the GPU is free for it). Writes work/query_transform/all.npz
    (W when accepted, else nothing). Returns the record for the adapted manifest: accepted, reason, counts, the file."""
    import torch

    from geoloc.coarse import qtransform as qt
    s = settings(wcfg)
    t0 = time.time() - cinfo["seconds"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = work / "wcache"
    fit_info, eval_info = cinfo["fit"], cinfo["eval"]
    worst = np.nanmin([fit_info["chain_cos_min"], eval_info["chain_cos_min"]]) if (fit_info["frames"] or eval_info["frames"]) else float("nan")
    out = {"fit_frames": fit_info["frames"], "eval_frames": eval_info["frames"], "chain_cos_min": float(worst), "accepted": False}
    if not np.isfinite(worst) or worst < MIN_CHAIN_COS:
        out["reason"] = f"the training chain does not reproduce the deployed query cells (min cosine {worst}, need {MIN_CHAIN_COS})"
        return out
    radius = float(cfg["prior"]["radius_m"])
    fr_fit, fr_eval = cached_frames(cache / "fit", radius), cached_frames(cache / "eval", radius)
    if not fr_fit:
        out["reason"] = "no usable fit frame"
        return out
    L = Levels(store, cfg, dev)
    W0n, b0n, meta0 = qt.load_affine(w0_path)
    W0 = torch.from_numpy(W0n.astype(np.float32)).to(dev)
    b0 = torch.from_numpy(b0n.astype(np.float32)).to(dev)
    sha0 = hashlib.sha256(Path(w0_path).resolve().read_bytes()).hexdigest()
    log(f"adapt/w: fit on {len(fr_fit)} frames, {s['steps']} steps, lam {s['lam']} l2 {s['l2']}, W0 sha256 {sha0[:12]}, device {dev}")
    W, b = fit(L, fr_fit, W0, b0, float(s["lam"]), float(s["l2"]), int(s["steps"]), float(s["tau"]), float(s["tf"]), float(s["lr"]), int(s["seed"]), log)
    ev = evaluate(L, fr_eval, {"W0": (W0, b0), "W": (W, b)}, float(s["tf"]))
    ok, why = decide(ev["W0"], ev["W"], int(s["min_eval"]))
    log(f"adapt/w: held-out W0 {json.dumps(ev['W0'])}")
    log(f"adapt/w: held-out W  {json.dumps(ev['W'])}")
    log(f"adapt/w: W {'ACCEPTED' if ok else 'REJECTED (the shipped W is kept)'}: {why}")
    rel = float((W - W0).norm() / W0.norm())
    out.update({"accepted": bool(ok), "reason": why, "held_out": ev, "rel_change": rel, "steps": int(s["steps"]), "lam": float(s["lam"]),
                "l2": float(s["l2"]), "base_sha256": sha0, "seconds": round(time.time() - t0, 1)})
    if ok:
        meta = {**meta0, "name": "adapted_on_map", "base": f"shipped W (sha256 {sha0})", "trained": "fused coarse score + placement NCE on synthetic frames of the map",
                "steps": int(s["steps"]), "lam": float(s["lam"]), "l2": float(s["l2"]), "rel_change": rel, "train_frames": len(fr_fit)}
        qt.save_affine(work / "query_transform" / "all.npz", W.cpu().numpy(), b.cpu().numpy(), meta)
    del L
    return out
