"""The adaptation steps (geoloc/adapt): the split, the acceptance rules, the gate fit and its held-out test, and that a failed run leaves the shipped pair."""

import json

import numpy as np
import pandas as pd
import pytest

from geoloc.adapt import frames as F
from geoloc.adapt import gatefit, wfit

EPSG = 32643
SCORING = {"mode": "sigma", "sigma": {"floor_m": 8, "gsd_mult": 3, "boundary": "inclusive", "no_match_points": 0, "beyond_points": -20,
                                      "camera": "competition", "competition_f_px": 1000.0,
                                      "bands": [{"max_sigma": 1, "points": 10}, {"max_sigma": 2, "points": 6}, {"max_sigma": 4, "points": 3},
                                                {"max_sigma": 8, "points": 0}]}}


def _rows(n, side_m=40000.0, seed=0):
    """n kit-like rows spread over a side_m square of the map (UTM 43N), truth as lat / lon."""
    from geoloc.geometry.crs import utm_to_latlon
    rng = np.random.default_rng(seed)
    e, nn = 600000 + rng.uniform(0, side_m, n), 2900000 + rng.uniform(0, side_m, n)
    out = []
    for i in range(n):
        lat, lon = utm_to_latlon(e[i], nn[i], EPSG)
        out.append({"filename": f"f{i:04d}.png", "lat_gtruth": str(lat), "lon_gtruth": str(lon)})
    return out


def test_split_is_geographic_disjoint_and_deterministic():
    rows = _rows(400)
    sp = F.split(rows, EPSG, group_m=10000.0, holdout_every=3, w_frames=100, w_eval_frames=40)
    g = dict(zip((r["filename"] for r in rows), F.group_of(rows, EPSG, 10000.0)))
    held = {g[r["filename"]] for r in sp.w_eval} | {g[r["filename"]] for r in sp.gate_eval}
    assert len(sp.w_fit) == 100 and len(sp.w_eval) == 40
    assert not held & {g[r["filename"]] for r in sp.w_fit} and not held & {g[r["filename"]] for r in sp.gate_fit}      # whole squares are held out
    fit = {r["filename"] for r in sp.w_fit}
    assert not fit & {r["filename"] for r in sp.gate_fit + sp.gate_eval}                                      # the gate never sees a frame W was fitted on
    assert len(sp.gate_fit) + len(sp.gate_eval) == 400 - 100
    assert [r["filename"] for r in F.split(rows, EPSG, 10000.0, 3, 100, 40).gate_eval] == [r["filename"] for r in sp.gate_eval]


def test_split_refuses_a_map_with_fewer_than_three_squares():
    with pytest.raises(F.AdaptSkipped, match="fewer than 3"):
        F.split(_rows(50, side_m=8000.0), EPSG, group_m=10000.0)


def test_w_rule_needs_frames_and_no_drop_in_either_number():
    base = {"n": 100, "pos_in_pool": 90, "fused_top1": 60, "fused_top15": 85, "truth_beats_all": 70}
    assert wfit.decide(base, {**base, "fused_top1": 66, "fused_top15": 85}, 50)[0]
    assert not wfit.decide(base, {**base, "fused_top1": 59}, 50)[0]
    assert not wfit.decide(base, {**base, "fused_top15": 84}, 50)[0]
    assert "only 30" in wfit.decide({**base, "n": 30}, base, 50)[1]


def test_gate_rule_compares_points_and_caps_wrong_answers():
    shipped = {"n": 300, "answered": 200, "wrong": 1, "points": 1500.0}
    assert gatefit.accept({"n": 300, "answered": 210, "wrong": 1, "points": 1600.0}, shipped, 0.01)[0]
    assert not gatefit.accept({"n": 300, "answered": 210, "wrong": 1, "points": 1400.0}, shipped, 0.01)[0]
    assert not gatefit.accept({"n": 300, "answered": 200, "wrong": 5, "points": 1700.0}, shipped, 0.01)[0]


def _signals(n, seed=1):
    """A per_image-like table where a larger inlier count means a better position: enough structure for the gate to learn from."""
    rng = np.random.default_rng(seed)
    good = rng.random(n) < 0.7
    inl = np.where(good, rng.integers(40, 120, n), rng.integers(4, 40, n)).astype(float)
    err = np.where(good, rng.uniform(0, 9, n), rng.uniform(100, 400, n))                      # metres; sigma_m = 10 below
    df = pd.DataFrame({"filename": [f"f{i}" for i in range(n)], "sig_v_inliers": inl, "sig_v_matches": inl * 2.0, "sig_v_n_checked": 3.0,
                       "sig_v_verified": good.astype(float), "sigma_m": 10.0, "dino_candidates": "[]", "has_position": True,
                       "err_m": err})
    from geoloc.eval.score import band_index
    df["band"] = band_index(err / 10.0, SCORING)
    return df


def test_gate_fit_and_held_out_test_run_on_a_table_and_save_a_loadable_file(tmp_path):
    df = _signals(900)
    fit_df, ev = df.iloc[:600].reset_index(drop=True), df.iloc[600:].reset_index(drop=True)
    g, dropped = gatefit.fit_gate(fit_df, SCORING)
    ans = gatefit.decide_gate(g, ev)
    new = gatefit.points_of(ev, ans, SCORING)
    assert new["n"] == 300 and new["answered"] > 100 and new["points"] > 0
    assert new["wrong"] <= 0.05 * new["answered"]
    sha = gatefit.save_gate(tmp_path / "gate_v7.joblib", g, "all", dropped, 600)
    from geoloc.serve import va as VA
    d = VA.load(tmp_path / "gate_v7.joblib")
    assert d["features"] == "all" and len(sha) == 64
    assert np.allclose(d["model"].score(__import__("geoloc.confidence.va_gate", fromlist=["build_X"]).build_X(ev, "all")), g.score(
        __import__("geoloc.confidence.va_gate", fromlist=["build_X"]).build_X(ev, "all")), equal_nan=True)


def test_a_failed_adaptation_leaves_a_not_accepted_manifest_and_the_shipped_pair(tmp_path):
    """The kit does not exist: adapt() must not raise; serve then sees `not accepted` and uses the shipped files."""
    from types import SimpleNamespace

    from geoloc.adapt.run import adapt
    from geoloc.serve import adapted
    paths = SimpleNamespace(models=str(tmp_path / "models"), preprocess=str(tmp_path / "pre"), code=str(tmp_path / "code"))
    (tmp_path / "pre").mkdir()
    cfg = {"preprocess": {"adapt": {}}, "decide": {"va_gate": {"enabled": True, "file": "gate_v7.joblib"}}}
    logs = []
    res = adapt(paths, cfg, tmp_path / "no_kit", EPSG, logs.append)
    assert res["accepted"] is False and "failed" in res["reason"]
    man = json.loads((tmp_path / "pre" / "adapted" / "manifest.json").read_text())
    assert man["accepted"] is False and not (tmp_path / "pre" / "adapted" / "query_transform").exists()
    r = adapted.resolve(paths, cfg)
    assert r.source == "shipped" and "not accepted" in r.why


def test_unknown_keys_in_the_adapt_block_are_errors():
    with pytest.raises(ValueError, match="unknown keys"):
        wfit.settings({"step": 5})
    with pytest.raises(ValueError, match="unknown keys"):
        gatefit.settings({"frame": 5})


def test_scores_checkpoint_matches_plain_gradient():
    """The memory-saving recompute in wfit.scores gives the same scores and the same gradient as the plain pass."""
    import numpy as np
    import torch

    from geoloc.adapt import wfit
    g = torch.Generator().manual_seed(0)
    Fw = torch.randn(40, 40, 8, generator=g).half()
    Vw = torch.ones(40, 40, dtype=torch.bool)
    qv = torch.ones(1, 6, 6, dtype=torch.bool)
    P = np.array([[0, 0], [5, 7], [30, 30], [12, 3], [20, 20]])
    Q0 = torch.randn(1, 6, 6, 8, generator=g)
    a, b = Q0.clone().requires_grad_(True), Q0.clone().requires_grad_(True)
    sa = wfit.scores(Fw, Vw, a, qv, P, 0.5, chunk=2)                                  # checkpointed (grad on)
    with torch.no_grad():
        sb = wfit.scores(Fw, Vw, b, qv, P, 0.5, chunk=2)                              # plain
    assert torch.allclose(sa, sb, atol=1e-6)
    sa.sum().backward()
    ref = Q0.clone().requires_grad_(True)
    # reference gradient: the same sum computed with one chunk covering every placement
    wfit.scores(Fw, Vw, ref, qv, P, 0.5, chunk=64).sum().backward()
    assert torch.allclose(a.grad, ref.grad, atol=1e-5)
