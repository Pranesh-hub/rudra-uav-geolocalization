"""coarse.search.backend fft_gpu: the shipped FFT correlation with the score maps kept on the
device, and the rest of search_from_scores (mask, ensemble, max over rotations, NMS, peak scores) done there too. Only the (Hp, Wp) heat map, the
rotation index map and the allowed mask come back to the host. Same semantics as search_from_scores (merge "max"); anything else falls back to it."""
import time

import numpy as np
import torch

from geoloc.coarse import search as S
from geoloc.coarse.window import placement_centres, prior_disc_mask


def correlate_fft_gpu(win_feat, win_valid, q_feat, q_valid, device=None, max_cells=None, placement_mask=None):
    """(scores, counts) as (R, Hp, Wp) float32 DEVICE tensors. Tiles with no placement inside placement_mask are skipped (left 0)."""
    device = device or "cuda"
    import os as _os
    import time as _t
    _T = _os.environ.get("UAVLOC_CORR_TIMERS") == "1"
    _acc = {"qfft": 0.0, "upload": 0.0, "fwd": 0.0, "prod": 0.0, "inv": 0.0}
    _n = [0]
    _t_all = _t.perf_counter()

    def _sync():
        if _T:
            torch.cuda.synchronize()
    H, W, D = win_feat.shape
    R, n = q_valid.shape[0], q_valid.shape[1]
    Hp, Wp = H - n + 1, W - n + 1
    cap = S._smooth_down(max(int(np.sqrt(S.FFT_QUERY_BYTES / (4.0 * R * D))), 2 * n))
    if max_cells:
        cap = min(cap, int(np.floor(np.sqrt(max_cells))))
    if cap < n:
        raise ValueError(f"coarse.search.max_window_cells {max_cells} is too small for a {n}-cell canvas")
    th, tw = min(cap, H), min(cap, W)
    step_h, step_w = th - n + 1, tw - n + 1
    Sh, Sw = S._smooth_up(th), S._smooth_up(tw)
    Swf = Sw // 2 + 1
    dc = max(1, min(D, S.FFT_CHUNK_BYTES // (8 * R * Sh * Swf)))
    with torch.inference_mode():
        scores = torch.zeros((R, Hp, Wp), dtype=torch.float32, device=device)
        counts = torch.zeros((R, Hp, Wp), dtype=torch.float32, device=device)
        qv = torch.from_numpy(np.ascontiguousarray(q_valid)).to(device)
        Q = torch.from_numpy(np.ascontiguousarray(q_feat)).to(device).float()
        Q = (Q * qv[..., None]).permute(0, 3, 1, 2)
        _sync()
        _m = _t.perf_counter()
        Qf = torch.empty((R, D, Sh, Swf), dtype=torch.complex64, device=device)
        for d0 in range(0, D, 16):
            Qf[:, d0:d0 + 16] = torch.fft.rfft2(Q[:, d0:d0 + 16], s=(Sh, Sw)).conj()
        Qm = torch.fft.rfft2(qv.float(), s=(Sh, Sw)).conj()
        _sync()
        _acc["qfft"] += _t.perf_counter() - _m
        for y0 in range(0, Hp, step_h):
            oh = min(step_h, Hp - y0)
            for x0 in range(0, Wp, step_w):
                ow = min(step_w, Wp - x0)
                if placement_mask is not None and not placement_mask[y0:y0 + oh, x0:x0 + ow].any():
                    continue
                ys, xs = slice(y0, y0 + oh + n - 1), slice(x0, x0 + ow + n - 1)
                _n[0] += 1
                _sync()
                _m = _t.perf_counter()
                F = torch.from_numpy(np.ascontiguousarray(win_feat[ys, xs])).to(device).permute(2, 0, 1)
                M = torch.from_numpy(np.ascontiguousarray(win_valid[ys, xs])).to(device).float()
                _sync()
                _acc["upload"] += _t.perf_counter() - _m
                acc = torch.zeros((R, Sh, Swf), dtype=torch.complex64, device=device)
                for d0 in range(0, D, dc):                                                  # the shipped product (a batched matrix product measured 40-60% slower)
                    _sync()
                    _m = _t.perf_counter()
                    Ff = torch.fft.rfft2(F[d0:d0 + dc].float(), s=(Sh, Sw))
                    _sync()
                    _m2 = _t.perf_counter()
                    acc += (Ff[None] * Qf[:, d0:d0 + dc]).sum(dim=1)
                    _sync()
                    _acc["fwd"] += _m2 - _m
                    _acc["prod"] += _t.perf_counter() - _m2
                _sync()
                _m = _t.perf_counter()
                num = torch.fft.irfft2(acc, s=(Sh, Sw))[:, :oh, :ow]
                cnt = torch.round(torch.fft.irfft2(torch.fft.rfft2(M, s=(Sh, Sw))[None] * Qm, s=(Sh, Sw))[:, :oh, :ow])
                scores[:, y0:y0 + oh, x0:x0 + ow] = torch.where(cnt > 0, num / cnt.clamp(min=1), torch.zeros_like(num))
                counts[:, y0:y0 + oh, x0:x0 + ow] = cnt
                _sync()
                _acc["inv"] += _t.perf_counter() - _m
    if _T:
        print(f"[corr-split] R={R} D={D} window={H}x{W} n={n} tile={th}x{tw} tiles={_n[0]} qfft={_acc['qfft']:.3f} upload={_acc['upload']:.3f} fwd={_acc['fwd']:.3f} "
              f"prod={_acc['prod']:.3f} inv={_acc['inv']:.3f} total={_t.perf_counter() - _t_all:.3f}", flush=True)
    return scores, counts


def _ensemble_gpu(scores, member):
    """geoloc.coarse.search.ensemble_scores on the device, in float64 like the numpy version (which divides by an int array)."""
    member = np.asarray(member)
    M = int(member.max()) + 1
    R = scores.shape[0] // M
    z, mu, sd = [], [], []
    for m in range(M):
        s = scores[m * R:(m + 1) * R].double()
        fin = torch.isfinite(s)
        n = fin.sum(dim=(1, 2)).clamp(min=1).double()
        mean = torch.where(fin, s, torch.zeros_like(s)).sum(dim=(1, 2)) / n
        var = torch.where(fin, (s - mean[:, None, None]) ** 2, torch.zeros_like(s)).sum(dim=(1, 2)) / n
        std = torch.sqrt(var.clamp(min=1e-12))
        z.append(torch.where(fin, (s - mean[:, None, None]) / std[:, None, None], torch.full_like(s, -np.inf)))
        mu.append(mean)
        sd.append(std)
    zbar = torch.stack(z).mean(dim=0)
    out = zbar * torch.stack(sd).mean(dim=0)[:, None, None] + torch.stack(mu).mean(dim=0)[:, None, None]
    return torch.where(torch.isfinite(zbar), out, torch.full_like(out, -np.inf)).float()


def _nms_gpu(heat, radius_cells, k):
    """geoloc.coarse.search.nms_peaks on the device: same loop, same tie-break (first maximum in C order)."""
    h = heat.clone()
    r = int(np.floor(radius_cells))
    dy, dx = torch.meshgrid(torch.arange(-r, r + 1, device=h.device), torch.arange(-r, r + 1, device=h.device), indexing="ij")
    disc = (dy ** 2 + dx ** 2).double() <= float(radius_cells) ** 2
    out = []
    Hh, Ww = h.shape
    for _ in range(k):
        idx = int(torch.argmax(h.reshape(-1)))
        y, x = divmod(idx, Ww)
        if not bool(torch.isfinite(h[y, x])):
            break
        out.append((y, x))
        y0, y1, x0, x1 = max(0, y - r), min(Hh, y + r + 1), max(0, x - r), min(Ww, x + r + 1)
        d = disc[y0 - y + r:y1 - y + r, x0 - x + r:x1 - x + r]
        h[y0:y1, x0:x1][d] = -np.inf
    return out


def search_from_scores_gpu(scores_t, counts_t, win, q, ccfg, radius_m, t0, t1):
    from geoloc.coarse.search import CoarseResult, POLARITY_MERGES, _nms_k, coarse_signals, nms_radius_cells, rotation_curve
    merge = ccfg["search"].get("polarity_merge", "max")
    if merge != "max":                                                           # the other merges stay on the host path
        return S.search_from_scores(scores_t.cpu().numpy(), counts_t.cpu().numpy(), win, q, ccfg, radius_m, t0, t1)
    dev = scores_t.device
    with torch.inference_mode():
        need = np.maximum(ccfg["window"]["min_map_overlap"] * np.asarray(q.valid.sum(axis=(1, 2)), float), 1.0)
        ok = counts_t.double() >= torch.from_numpy(need - 1e-6).to(dev)[:, None, None]
        if win.region != "whole_map":
            dm = torch.from_numpy(prior_disc_mask(win, tuple(counts_t.shape[1:]), q.n, radius_m)).to(dev)
            ok = ok & dm[None]
        scores = torch.where(ok, scores_t, torch.full_like(scores_t, -np.inf))
        del counts_t
        if getattr(q, "member", None) is not None:
            scores = _ensemble_gpu(scores, q.member)
            ok = ok[:len(scores)]
            q = q.base()
        pol = getattr(q, "polarity", None)
        pol = np.zeros(len(scores), int) if pol is None else np.asarray(pol, int)
        hedged = pol.min() != pol.max()
        rot_idx = torch.argmax(scores, dim=0)
        heat = torch.gather(scores, 0, rot_idx[None])[0]
        allowed = ok.any(dim=0)
        radius_cells = nms_radius_cells(q, ccfg, win.cell_m)
        k = _nms_k(ccfg)
        yx = _nms_gpu(heat, radius_cells, k)
        ci = [int(v) for v in rot_idx[[p[0] for p in yx], [p[1] for p in yx]].cpu()] if yx else []
        sc_at = [float(v) for v in scores[ci, [p[0] for p in yx], [p[1] for p in yx]].cpu()] if yx else []
        heat_np, rot_np, allowed_np = heat.cpu().numpy(), rot_idx.cpu().numpy(), allowed.cpu().numpy()
        peaks = []
        for rank, ((y, x), c, s) in enumerate(zip(yx, ci, sc_at), 1):
            e, n = placement_centres(win, y, x, q.n)
            peaks.append({"rank": rank, "y": y, "x": x, "e": float(e), "n": float(n), "score": s,
                          "rotation_deg": float(q.offsets_deg[c]), "polarity": int(pol[c])})
        if yx:
            rows = np.nonzero(pol == pol[ci[0]])[0]
            y, x = yx[0]
            r = int(np.floor(radius_cells))
            y0, y1, x0, x1 = max(0, y - r), min(scores.shape[1], y + r + 1), max(0, x - r), min(scores.shape[2], x + r + 1)
            patch = scores[torch.from_numpy(rows).to(dev)][:, y0:y1, x0:x1].cpu().numpy()
            curve = rotation_curve(patch, (y - y0, x - x0), radius_cells)
        else:
            curve = np.full(int((pol == 0).sum()) or len(q.offsets_deg), np.nan)
        sig = coarse_signals(heat_np, allowed_np, peaks, curve, ccfg["spread_top_n"], win.cell_m)
        if hedged:
            best = [float(scores[torch.from_numpy(np.nonzero(pol == p)[0]).to(dev)].max()) for p in (0, 1)]
            sig.update({"best_polarity": float(peaks[0]["polarity"]) if peaks else np.nan,
                        "s1_normal": best[0], "s1_inverted": best[1], "pol_gap": best[1] - best[0]})
    t2 = time.perf_counter()
    return CoarseResult(heat_np, rot_np, allowed_np, peaks, curve, q.offsets_deg, sig, q.n, win, {"correlate_s": t1 - t0, "peaks_s": t2 - t1})
