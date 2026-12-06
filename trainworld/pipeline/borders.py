"""Shared Python reader for national border factors (pipeline/borders.json) and long-trip border
rules (pipeline/longhaul.json). Mirrors sim/src/demand/cross.rs `border` and
sim/src/demand/intercity.rs `pair_floor` / `border_factor` / `closed_borders`.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BORDERS_PATH = HERE / "borders.json"
LONGHAUL_PATH = HERE / "longhaul.json"

_cache = {}


def pair_key(a, b):
    """Canonical alphabetical ISO-2 country pair key ("A|B")."""
    a, b = a.upper(), b.upper()
    return f"{a}|{b}" if a < b else f"{b}|{a}"


def load(path=None):
    """Load pipeline/borders.json (cached per resolved path)."""
    p = Path(path or BORDERS_PATH).resolve()
    if p not in _cache:
        _cache[p] = json.loads(p.read_text(encoding="utf-8"))
    return _cache[p]


def load_longhaul(path=None):
    """Load pipeline/longhaul.json (cached per resolved path)."""
    p = Path(path or LONGHAUL_PATH).resolve()
    if p not in _cache:
        _cache[p] = json.loads(p.read_text(encoding="utf-8"))
    return _cache[p]


def clear_cache():
    _cache.clear()


def national(a, b, data=None):
    """Commute and everyday outing border factor between two countries (cross.rs `border`)."""
    a, b = a.upper(), b.upper()
    if a == b:
        return 1.0
    d = load() if data is None else data
    return float(d["national"].get(pair_key(a, b), d.get("national_default", 1.0)))


def closed(data=None):
    """Sorted list of country pairs ("A|B") closed to crossings (commute factor 0)."""
    d = load() if data is None else data
    return sorted(k for k, v in d.get("national", {}).items() if float(v) == 0.0)


def long_pair_floor(rule, a, b):
    """Long-trip border floor for country pair (a, b): per-pair `border_floors` wins, else
    `open_area_border` when both countries are in `open_area`, else 0.0."""
    a, b = a.upper(), b.upper()
    if a == b:
        return 1.0
    floors = rule.get("border_floors") or {}
    if floors:
        key = pair_key(a, b)
        if key in floors:
            return float(floors[key])
    open_area = rule.get("open_area") or ()
    if a in open_area and b in open_area:
        return float(rule.get("open_area_border", 0.0))
    return 0.0


def long_factor(rule, a, inc, b, borders_data=None):
    """Long-trip border factor from country `a` (income ratio `inc`) to country `b`.
    When `borders_data` is given, a closed border (national factor 0) returns 0.0."""
    a, b = a.upper(), b.upper()
    if a == b:
        return 1.0
    if borders_data is not None and national(a, b, borders_data) == 0.0:
        return 0.0
    general = float(rule["border"]) * (float(inc) ** float(rule["border_eps"]))
    return max(long_pair_floor(rule, a, b), general)


def long_floor_matrix(rule, iso_codes):
    """Dense (nc, nc) float64 floor matrix indexed by country id, for Field.normalisers."""
    import numpy as np
    nc = len(iso_codes)
    codes = [c.upper() for c in iso_codes]
    open_set = {c.upper() for c in (rule.get("open_area") or ())}
    open_b = float(rule.get("open_area_border", 0.0))
    floors = {k.upper(): float(v) for k, v in (rule.get("border_floors") or {}).items()}
    mat = np.zeros((nc, nc), dtype=np.float64)
    for i, ci in enumerate(codes):
        for j, cj in enumerate(codes):
            if i == j:
                continue
            key = f"{ci}|{cj}" if ci < cj else f"{cj}|{ci}"
            if key in floors:
                mat[i, j] = floors[key]
            elif ci in open_set and cj in open_set:
                mat[i, j] = open_b
    return mat
