"""T-6307: the share of jobs worked from home, stored once per country in work_from_home.json and read one way, by
tier 0's build and by the pack step below. Invariant: a pack's commuters are its jobs x (1 - its share).

`share(cfg)`, in order:
1. `wfh` in the config (a US row's county survey, Sao Paulo, Mumbai; a callable is resolved once): a local source wins,
   and the pack step leaves such a pack alone (it already stores that figure);
2. the country's table entry (`iso2`), at most CAP (her 12-12; the table only, local figures stay as they are);
3. else 0.
A config with `at_home` (Japan) sets the share per cell; its callers do not ask, and the pack step leaves it alone.

An entry is Eurostat's "usually" and "sometimes" per cent (the days rule below, T-289) or a `share` taken whole from a
census or survey. The share is one number for the whole country, so inside a country a re-solve with it is the old
solve x (1 - share): a pack made before it takes k = (1 - share) / (1 - its stored share) on both commute ends.

    python pipeline/work_from_home.py <ids>        put these packs at their country's share (a pack at it: unchanged)
    python pipeline/work_from_home.py --differs <ids>   the ids whose pack would change, as a RESULT line
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE = os.path.join(HERE, "work_from_home.json")
CAP = 0.20
# a worker "usually" at home is home at about 0.6 of their days, one "sometimes" at about 0.2: judgements (T-289)
USUALLY_DAYS, SOMETIMES_DAYS = 0.6, 0.2
# tier0.work_rule's line for a plain build; a pack with any other work rule (the US hand-made packs, Toronto, Japan) keeps its own
PLAIN = "tier 0 jobs x (1 - {:.3f} working at home)"
_PLAIN = re.compile(r"tier 0 jobs x \(1 - [0-9.]+ working at home\)")
_table = None


def national(iso2):
    """The country's published share, capped; None where the table has no entry."""
    global _table
    if _table is None:
        with open(TABLE, encoding="utf-8") as f:
            _table = json.load(f)
    e = _table.get(iso2)
    if e is None:
        return None
    s = e["share"] if "share" in e else (USUALLY_DAYS * e["usually"] + SOMETIMES_DAYS * e["sometimes"]) / 100
    return min(s, CAP)


def share(cfg):
    w = cfg.get("wfh")
    if callable(w):  # a share the module reads from a census table (T-1016)
        w = cfg["wfh"] = w()
    if w is not None:
        return w
    return national(cfg.get("iso2")) or 0.0


def plain_rule(header):
    """True for a pack tier 0 built with its plain work rule (the one the step may rewrite)."""
    return bool(_PLAIN.fullmatch(header.get("commute", {}).get("work", "")))


def scale_pack(city, stem=None, dry=False):
    """Put the pack at `stem` (default data/packs/<city>) at its share, rewritten in place. Returns
    (commute_work before, after), or None where nothing changes: a pack at its share, a per-cell share, another work rule."""
    import numpy as np
    import build_city as b
    import packio
    live = stem is None
    stem = stem or os.path.join(b.PACKS, city)
    with open(stem + ".json", encoding="utf-8") as f:
        header = json.load(f)
    if not plain_rule(header):
        return None
    cfg = b.CITIES[city]
    if cfg.get("at_home") or cfg.get("wfh") is not None:  # a local figure is already what the pack stores
        return None
    new, old = share(cfg), header["commute"]["region_share"]
    k = (1 - new) / (1 - old)
    if abs(k - 1) < 1e-9:
        return None
    totals = header["totals"]
    before = totals["commute_work"]
    if dry:
        return before, int(round(before * k))
    import built_dirs
    if live and "merged" in header and os.path.exists(os.path.join(built_dirs.res9(), city + ".json")):
        sys.exit(f"{city}: merged, and the merge counts commuters; merge_cells.py {city} --through \"work_from_home {{id}}\" (T-1261)")
    from read_pack import DTYPES
    with open(stem + ".bin", "rb") as f:
        buf = bytearray(f.read())
    # the solved gravity is absolute and its balance linear in the margins, so it scales with them: the pack still
    # passes read_pack (columns, not rows, so each column's pull stays in its band) until the solve rewrites it
    for a in header["arrays"]:
        if a["name"] in ("commute_home", "commute_work", "zone_col", "zone_home", "zone_work"):
            dt = DTYPES[a["dtype"]]
            v = (np.frombuffer(buf, dt, a["count"], a["offset"]).astype(np.float64) * k).astype(dt)
            buf[a["offset"]:a["offset"] + v.nbytes] = v.tobytes()
            if a["name"] in totals:
                totals[a["name"]] = int(round(float(v.sum(dtype=np.float64))))
    g = header.get("gravity", {})
    for d, keys in ((g, ("trips",)), (g.get("joint", {}), ("commuters_out", "commuters_in", "long_out"))):
        for key in keys:
            if key in d:
                d[key] *= k
    header["commute"].update(work=PLAIN.format(new), region_share=new)
    packio.write(stem, header, bytes(buf))
    return before, totals["commute_work"]


def put_at_share(run, members, res9):
    """The start of a join's solve (world_run.solve_staged, before its snapshot): each member off its country's share
    put there, a res-9 member (in `res9`) through merge_cells, since the merge counts commuters and its layout follows
    them (undone, scaled, merged again, as the solve will), the others where they are. A member at its share costs no
    step. `run(what, module, args, **kw)` runs one step, raises on a failure and returns its RESULT."""
    off = run("work_from_home", "work_from_home", ["--differs", *members], quiet=True)
    if back := [i for i in off if i in res9]:
        run("work_from_home", "merge_cells", [*back, "--through", "work_from_home {id}"])
    if rest := [i for i in off if i not in res9]:
        run("work_from_home", "work_from_home", rest)


if __name__ == "__main__":
    args = sys.argv[1:]
    ids = [a for a in args if not a.startswith("--")]
    if not ids:
        sys.exit(__doc__)
    if "--differs" in args:  # world_run reads the RESULT line
        print("RESULT " + json.dumps([i for i in ids if scale_pack(i, dry=True)]))
    else:
        for cid in ids:
            r = scale_pack(cid)
            print(f"{cid}: {'at its share' if r is None else f'commuters {r[0]:,} -> {r[1]:,}'}", flush=True)
