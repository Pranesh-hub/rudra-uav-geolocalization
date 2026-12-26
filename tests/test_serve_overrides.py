"""geoloc/serve/overrides.py: the two decide overrides (the base gate's fallback path), the retired decide.gate2 key. CPU."""
import pytest

from geoloc.serve import overrides as O


def test_check_accepts_only_a_disabled_gate2():
    for ok in (None, {}, {"gate2": None}, {"gate2": {"enabled": False}}):
        O.check(ok)
    for bad in ({"gate2": {"enabled": True}}, {"gate2": {"enabled": False, "rescue": {"rule": "consensus"}}}):
        with pytest.raises(ValueError):
            O.check(bad)


def test_active_only_with_an_override():
    assert not O.active(None) and not O.active({}) and not O.active({"min_candidates_checked": 0, "require_verified": False})
    assert O.active({"min_candidates_checked": 1}) and O.active({"require_verified": True})


def test_min_candidates_checked_and_require_verified():
    sig = {"v_n_checked": 1.0, "v_verified": 1.0}
    assert O.apply(True, sig, {"min_candidates_checked": 1, "require_verified": True}) == (True, {})
    a, info = O.apply(True, {**sig, "v_n_checked": 0.0}, {"min_candidates_checked": 1})
    assert not a and info["decide_override"] == "v_n_checked < 1"
    a, info = O.apply(True, {**sig, "v_verified": 0.0}, {"require_verified": True})
    assert not a and info["decide_override"] == "no verified candidate (v_verified < 1)"
    assert O.apply(False, {}, {}) == (False, {})                           # no override turns a no-answer into an answer


def test_reason_text():
    assert O.reason(True, 1.5, {}) == "answer: E=+1.50 > 0"
    assert O.reason(False, -0.5, {"decide_override": "v_n_checked < 1"}) == "no match: E=-0.50 <= 0; override: v_n_checked < 1"
