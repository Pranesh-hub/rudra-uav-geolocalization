"""The two decide overrides that follow whichever gate decided (the V7 gate, or the base gate when the V7 file does not load).

  decide.min_candidates_checked n   no answer when the signal v_n_checked < n
  decide.require_verified true      no answer when no candidate verified (signal v_verified < 1): the position would then only be
                                    the coarse top-1 centre

Both only ever turn an answer into no answer, and write the reason to info["decide_override"]. `check` refuses the retired decide.gate2
(an earlier second gate, removed): older configs still carry `decide.gate2: {enabled: false}`, which stays accepted.
"""


def check(dcfg: dict) -> None:
    """Raise when decide.gate2 asks for anything: the key is retired and only `{enabled: false}` (or absent) is accepted."""
    g = (dcfg or {}).get("gate2") or {}
    if any(g.values()):
        raise ValueError("decide.gate2 was removed (the V7 gate, geoloc/serve/va.py, is the answer rule): set decide.gate2.enabled false")


def checked_overrides(ans: bool, sig: dict, dcfg: dict, info: dict) -> bool:
    """decide.min_candidates_checked and decide.require_verified applied to the gate's answer; writes info["decide_override"] when one
    of them turns an answer into no answer."""
    d = dcfg or {}
    mc = d.get("min_candidates_checked")
    if mc and float(sig.get("v_n_checked", 0) or 0) < float(mc):
        ans, info["decide_override"] = False, f"v_n_checked < {float(mc):g}"
    if d.get("require_verified") and not float(sig.get("v_verified", 0) or 0) >= 1:
        ans, info["decide_override"] = False, "no verified candidate (v_verified < 1)"
    return bool(ans)


def active(dcfg: dict) -> bool:
    """True when an override is configured."""
    d = dcfg or {}
    return bool(d.get("min_candidates_checked")) or bool(d.get("require_verified"))


def apply(ans: bool, sig: dict, dcfg: dict) -> tuple[bool, dict]:
    """(answer, info) of the base gate's answer after the overrides."""
    info = {}
    return checked_overrides(ans, sig, dcfg, info), info


def reason(ans: bool, E: float, info: dict) -> str:
    """The per-image reason string when the base gate (answer iff E > 0) decided: E, then the override that fired, if any."""
    parts = [f"E={E:+.2f} {'>' if E > 0 else '<='} 0"]
    if info.get("decide_override"):
        parts.append(f"override: {info['decide_override']}")
    return ("answer: " if ans else "no match: ") + "; ".join(parts)
