# `geoloc/decide`: answer or decline (step 6)

Answer only when answering is expected to earn points.

`decide.py`: from the band probabilities P of step 5, E = Σ points_b · P(band b) with the official sigma table
(10 P(≤ 1σ) + 6 P(1–2σ) + 3 P(2–4σ) + 0 P(4–8σ) − 20 P(> 8σ)); answer when E > `decide.min_expected_score` (0). With only "≤ 1σ" and
"> 8σ" possible, E > 0 means P(≤ 1σ) > 2/3. Optional per-group availability floors (`scoring.min_answer_rate`, off).

In rudra_v1 the base gate's E is computed here, but the answer rule is the V7 gate (`decide.va_gate`, `geoloc/serve/va.py`,
`geoloc/confidence/va_gate.py`): it replaces E > 0 by E_va = (1 − q) m − 20 q > 0. `decide.min_candidates_checked: 1` adds "no answer when no
candidate was checked". `decide.gate2` is retired: only `{enabled: false}` is accepted (`geoloc/serve/overrides.py`).

`experiments/rudra_v1_safe.yaml` adds two safety keys (both off unless set):
- `decide.require_verified: true`: no answer when no candidate verified. Without a verified candidate the position is only the coarse
  top-1 centre, good to about one cell (8–64 m): inside 8σ at 3000 m, but a likely −20 at 100 m.
- `decide.va_gate.on_load_error: base_gate`: if `gate_v7.joblib` is missing or does not load (for example another scikit-learn), start-up
  logs `VA GATE NOT LOADED, FALLING BACK TO THE BASE GATE` and the base gate (E > 0) decides, with the same overrides. The default `fail`
  stops start-up, so every frame is `no_match`; it stays the default so that a bench run never changes gate without failing.
Both overrides run after whichever gate decided (`geoloc/serve/overrides.py: checked_overrides`).
