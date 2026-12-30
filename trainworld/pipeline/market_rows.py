"""T-776: the world market's rows, kept beside the registry.

`app/src/game/registry.json` is the index the app bundles (what is needed before a zone opens);
each zone's market row lives in `app/src/game/market-rows.json`, keyed by zone id in the registry's
order, which the demand workers fetch once a market pack opens (docs/architecture.md). A row is
written by `market_zones.py` (from the sim's `market_pack`); its `country` is copied into the zone's
index entry, which the new game sheet and the joint solve read.
"""
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_NAMED = re.compile(rb'"(commute_home|commute_place|commute_work|everyday_home|everyday_place|everyday_zone|everyday_kind)"\s*:\s*\[([-0-9,\s]*)\]')


def trip_arrays(data, keys):
    """Read selected integer arrays without decoding tens of MB of unrelated market pack data."""
    return {m[1]: list(map(int, m[2].split(b","))) if m[2].strip() else []
            for m in _NAMED.finditer(data) if m[1] in keys}


def path(root=ROOT):
    return Path(root) / "app/src/game/market-rows.json"


def load(root=ROOT):
    """{zone id: row}; empty if the file is not there yet."""
    p = path(root)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def abroad_fault(row):
    for key in ("fx", "tx", "near_open"):
        value = row.get(key)
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            return f"{key} must be positive (market_zones.py --rows)"


def save(reg, rows, root=ROOT):
    """Write the rows of the zones `reg` registers, in its order, one row a line (a rebuild's diff is
    per zone). Rows of zones it lacks are dropped. Returns the rows written."""
    keep = {c["id"]: rows[c["id"]] for c in reg["cities"] if c["id"] in rows}
    lines = [f"{json.dumps(k)}:{json.dumps(v, ensure_ascii=False, separators=(',', ':'))}" for k, v in keep.items()]
    text = "{\n" + ",\n".join(lines) + "\n}\n"
    import shared_lock
    shared_lock.write_atomic(path(root), text)
    return keep


def with_countries(reg, rows):
    """Copy each row's country into its zone's index entry (`country`)."""
    for c in reg["cities"]:
        cc = (rows.get(c["id"]) or {}).get("country")
        if cc:
            c["country"] = cc
    return reg
