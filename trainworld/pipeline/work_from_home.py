"""T-6307: the share of jobs worked from home, stored once per country in work_from_home.json and read one way, by
tier 0's build and by the pack step below. Invariant: a pack's commuters are its jobs x (1 - its share).

`share(cfg)`, in order:
1. `wfh` in the config (a US row's county survey, Sao Paulo, Mumbai; a callable is resolved once): a local source wins,
   and the pack step leaves such a pack alone (it already stores that figure);
2. the country's table entry (`iso2`), at most CAP (her 12-12; the table only, local figures stay as they are), else 0;
   plus `local_work`, the farm and family workers who work where they live (T-7041), for a country listed in
   borders.json `vulnerable_at_home`: that fraction of ILO's vulnerable employment share (her 12-18: a half). Its farm
   workers go to the country's packs by rural people, the rest evenly (her 12-22; T-7440: shopkeepers and drivers live
   in cities). Rural is by a density cut that holds the country's own rural share, `rural_cut`, since one cut fails
   where villages are dense. The pack's total is at most MAX_SHARE. A local figure counts every worker who does not
   travel, so it takes no local_work on top.
A config with `at_home` (Japan) sets the share per cell; its callers do not ask, and the pack step leaves it alone.

An entry is Eurostat's "usually" and "sometimes" per cent (the days rule below, T-289) or a `share` taken whole from a
census or survey. The share is one number per pack (per country outside the listed ones), so a re-solve with it is
the old solve with each pack's commute ends x k = (1 - share) / (1 - its stored share): exactly x k inside a country
with one share, a rebalance where the listed packs' k differ. The farm and family share is per pack, not per cell,
because a solved pack is put at its share by one factor on its commute and zone arrays; per cell would need a re-solve.

    python pipeline/work_from_home.py <ids>        put these packs at their country's share (a pack at it: unchanged)
    python pipeline/work_from_home.py --differs <ids>   the ids whose pack would change, as a RESULT line
"""
import json
import os
import re
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE = os.path.join(HERE, "work_from_home.json")
CAP = 0.20
# a worker "usually" at home is home at about 0.6 of their days, one "sometimes" at about 0.2: judgements (T-289)
USUALLY_DAYS, SOMETIMES_DAYS = 0.6, 0.2
# tier0.work_rule's line for a plain build; a pack with any other work rule (the US hand-made packs, Toronto, Japan) keeps its own
PLAIN = "tier 0 jobs x (1 - {:.3f} working at home)"
_PLAIN = re.compile(r"tier 0 jobs x \(1 - [0-9.]+ working at home\)")
MAX_SHARE = 0.9  # a judgement: some of the most rural pack's workers still commute
_table = None
_rural = {}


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


def listed(iso2):
    """The fraction of ILO's vulnerable employment share borders.json `vulnerable_at_home` gives the country, or 0."""
    import borders
    return borders.load().get("vulnerable_at_home", {}).get((iso2 or "").upper(), 0)


def grid(h3, pop):
    """(people, people per km2) of a pack's cells on the res-8 grid (about 0.74 km2)."""
    import h3 as h3lib
    import numpy as np
    h3, pop = np.asarray(h3, np.uint64), np.asarray(pop, np.float64)
    res = (h3 >> np.uint64(52)) & np.uint64(15)
    parent = (h3 & ~np.uint64(15 << 52)) | np.uint64(8 << 52) | np.uint64((1 << 21) - 1)  # digits 9-15 unused
    cells, at = np.unique(np.where(res > 8, parent, h3), return_inverse=True)
    people = np.bincount(at, weights=pop, minlength=len(cells))
    area = np.empty(len(cells))
    for r in np.unique(cells >> np.uint64(52) & np.uint64(15)):  # one area per resolution: a pack is small on the globe
        of = (cells >> np.uint64(52) & np.uint64(15)) == r
        area[of] = h3lib.cell_area(h3lib.int_to_str(int(cells[of][0])), "km^2")
    return people, people / area


def rural_people(h3, pop, cut):
    """The pack's people in rural cells: under the country's density cut, and its part of the cells at the cut."""
    people, density = grid(h3, pop)
    below, at = people[density < cut[0]].sum(), people[density == cut[0]].sum()
    return float(below + cut[1] * at)


def _res9_copy(stem, header):
    import built_dirs
    pack = Path(stem)
    if "merged" in header and pack.parent.match("data/packs"):
        original = built_dirs.res9(pack.parents[2]) / pack.name
        if original.with_suffix(".json").exists():
            return str(original)
    return None


def pack_cells(stem, header):
    """Use the same population before and after a merge, which can move people across res-8 boundaries."""
    import numpy as np
    from read_pack import DTYPES
    if original := _res9_copy(stem, header):
        stem = original
        with open(stem + ".json", encoding="utf-8") as f:
            header = json.load(f)
    a = {x["name"]: x for x in header["arrays"]}
    return tuple(np.fromfile(stem + ".bin", DTYPES[a[n]["dtype"]], a[n]["count"], offset=a[n]["offset"]) for n in ("h3", "pop"))


def rural_cut(iso2):
    """(density cut in people per km2, the part of the cells at it that is rural, the rural share), or None: over the
    res-8 cells of the country's built packs that take its share (a local figure takes none), the least dense are
    rural until they hold the World Bank's rural share of their people. None without that figure or any pack.
    Memoised: a pack step changes no pack's people."""
    if iso2 not in _rural:
        import numpy as np
        import build_city as b
        import plan_config
        share_r = plan_config.rural_share(iso2)
        rows = [r for r in plan_config.load()[0] if r.get("iso2") == iso2 and r.get("status") in ("built", "gated", "shipped")]
        people, density = [], []
        for r in rows if share_r is not None else ():
            stem, cfg = os.path.join(b.PACKS, r["id"]), b.CITIES.get(r["id"]) or {}
            if cfg.get("wfh") is not None or cfg.get("at_home") or not os.path.exists(stem + ".json"):
                continue
            with open(stem + ".json", encoding="utf-8") as f:
                p, d = grid(*pack_cells(stem, json.load(f)))
            people.append(p)
            density.append(d)
        _rural[iso2] = density_cut(np.concatenate(people), np.concatenate(density), share_r) if people else None
    return _rural[iso2]


def density_cut(people, density, share_r):
    """The cut that makes the least dense cells hold `share_r` of the people exactly, the cells at it in part."""
    import numpy as np
    order = np.argsort(density, kind="stable")
    p, d = people[order], density[order]
    target, cum = share_r * p.sum(), np.cumsum(p)
    i = min(int(np.searchsorted(cum, target)), len(d) - 1)
    lo, hi = np.searchsorted(d, d[i], "left"), np.searchsorted(d, d[i], "right")
    below, at = (cum[lo - 1] if lo else 0.0), p[lo:hi].sum()
    part = min(max((target - below) / at, 0.0), 1.0) if at else 1.0
    return float(d[i]), float(part), share_r


def local_work(iso2, cells):
    """The share of a pack's jobs held by own-account and family workers who work where they live (T-7041): the
    country's listed fraction of ILO's vulnerable share. Its farm part (every farm worker taken as vulnerable, up to
    that share) goes by rural people (pack's rural share / the country's), the rest evenly, so the country's total
    holds; 0 for a country not listed. `cells()` gives the pack's (h3, pop)."""
    f = listed(iso2)
    if not f:
        return 0.0
    import plan_config
    v = plan_config.vulnerable_share(iso2)
    if v is None:
        return 0.0
    cut = rural_cut(iso2)
    import numpy as np
    h3, pop = cells()
    total = float(np.sum(pop, dtype=np.float64))
    # no rural figure, or a country's first build with no packs to rank: even, until its solve puts each pack at its share
    rural = rural_people(h3, pop, cut) / total / cut[2] if cut and cut[2] and total else 1.0
    farm = min(plan_config.farm_share(iso2) or 0.0, v)
    return f * (farm * rural + v - farm)


def share(cfg, cells=None):
    """The pack's share; `cells()` gives its (h3, pop), needed only for a listed country."""
    w = cfg.get("wfh")
    if callable(w):  # a share the module reads from a census table (T-1016)
        w = cfg["wfh"] = w()
    if w is not None:
        return w
    iso2 = cfg.get("iso2")
    base = national(iso2) or 0.0
    if not listed(iso2):
        return base
    if cells is None:
        raise ValueError(f"{iso2}: a listed country's share is per pack and needs the pack's cells")
    # rounded so a rebuild elsewhere in the country that moves its rural share a hair costs no pack step
    return round(base + min(local_work(iso2, cells), MAX_SHARE - base), 3)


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
    new, old = share(cfg, lambda: pack_cells(stem, header)), header["commute"]["region_share"]
    k = (1 - new) / (1 - old)
    if abs(k - 1) < 1e-9:
        return None
    totals = header["totals"]
    before = totals["commute_work"]
    if dry:
        return before, int(round(before * k))
    if live and _res9_copy(stem, header):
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
    def batch(module, ids, *flags):
        return run("work_from_home", module, [*ids, *flags], share_packs=len(ids))

    off = run("work_from_home", "work_from_home", ["--differs", *members], share_packs=len(members), quiet=True)
    if not off:
        return
    back = [i for i in off if i in res9]
    if back:
        batch("merge_cells", back, "--undo")
    # Keep the whole batch in one process so rural_cut reads each country's packs just once.
    batch("work_from_home", off)
    if back:
        batch("merge_cells", back)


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
