"""T-4692: which packs were solved at a seamless factor that borders.json has since changed.

joint_gravity writes the seamless factors it read into each solved pack's header (`gravity.joint.seamless`: the other
pack's id and the factor, for each listed pair whose two packs the solve loaded; `gravity.joint.packs` lists what it
loaded). This compares them with `borders.json` now:

    python pipeline/seam_record.py [--ids a,b] [--root DIR]     read-only; one line a pack

- STALE: the pack's last solve loaded its partner and read another factor (a pair absent then or now reads as the
  line's ordinary one). A join (world_run.py) names these; `join --reseam --ids ...` solves them again.
- unrecorded: a pack in a listed pair whose last solve was before the factors were written, so its factor is unknown.
- unjoined: its last solve did not load the partner (a pair of two packs solved apart); no solve to compare.
"""
import json
import sys
from pathlib import Path

import borders
import shared_lock

ROOT = Path(__file__).resolve().parents[1]


def _joint(packs, pid):
    """(packs loaded, {other: factor} or None, country, taper_km, net_commuting) of the pack's last
    solve; None for no pack or no joint solve."""
    try:
        h = shared_lock.read_json(packs / f"{pid}.json")
    except (OSError, ValueError):
        return None
    g = h.get("gravity") or {}
    j = g.get("joint")
    if not j:
        return None
    return (
        set(j.get("packs", ())),
        j.get("seamless"),
        (h.get("country") or "").upper(),
        float(j.get("taper_km") or 0.0),
        {k: float(v) for k, v in (j.get("net_commuting") or {}).items()},
    )


def check(packs, borders_path, ids=None, net_commuting=None):
    """{"stale": {pack: [(other, was, now)]}, "unrecorded": [pack], "unjoined": [(pack, other)]} over the packs of
    `ids` (default every pack file in `packs`). A factor of None is the line's ordinary one."""
    packs = Path(packs)
    borders_path = Path(borders_path)
    bdata = json.loads(borders_path.read_text(encoding="utf-8"))
    net_path = Path(net_commuting) if net_commuting is not None else borders_path.with_name("net_commuting.json")
    net_data = borders.load_net_commuting(net_path)
    net_rows = [
        (borders.net_row_key(r), float(r["workers"]), set(r.get("hubs", ())), (r.get("from_country") or "").upper())
        for r in (net_data.get("rows") or [])
    ]
    now = {}
    for p in bdata.get("seamless", []):
        now[(p["a"], p["b"])] = now[(p["b"], p["a"])] = p["factor"]
    want_taper = float(bdata.get("domestic_taper_km") or 0.0)
    taper_off = {c.upper() for c in bdata.get("domestic_taper_off", ["US"])} | {"US"}
    have = {p.stem for p in packs.glob("*.json") if "." not in p.stem}
    mine = sorted(have if ids is None else set(ids) & have)
    out = {"stale": {}, "unrecorded": [], "unjoined": []}
    for x in mine:
        j = _joint(packs, x)
        partners = {b for a, b in now if a == x}
        if j is None:
            out["unrecorded"] += [x] if partners else []
            continue
        loaded, rec, cc, pack_taper, pack_net = j
        if cc not in taper_off and abs(pack_taper - want_taper) > 1e-6:
            out["stale"].setdefault(x, []).append(("taper_km", pack_taper, want_taper))
        pack_want = {
            rk: w for rk, w, hubs, from_cc in net_rows
            if x in hubs or (cc == from_cc and (loaded & hubs))
        }
        for rk in sorted(set(pack_want) | set(pack_net)):
            was, want = pack_net.get(rk), pack_want.get(rk)
            if (was is None) != (want is None) or (want is not None and abs(was - want) > 1e-6):
                out["stale"].setdefault(x, []).append((f"net:{rk}", was, want))
        if rec is None:
            if partners:
                out["unrecorded"].append(x)
            continue
        for y in sorted(partners | set(rec)):
            if y not in have:
                continue  # a partner that is gone (a replan's old id) leaves nothing to solve against
            if y not in loaded:
                if y in partners:
                    out["unjoined"].append((x, y))
                continue
            was, f = rec.get(y), now.get((x, y))
            if (was is None) != (f is None) or (f is not None and abs(was - f) > 1e-6):
                out["stale"].setdefault(x, []).append((y, was, f))
    return out


def stale_ids(res):
    """The packs of a `check` result to solve again, sorted."""
    return sorted(res["stale"])


def lines(res):
    fmt = lambda v: "ordinary" if v is None else f"{v:g}"  # noqa: E731
    out = [
        f"STALE {x}: " + ", ".join(
            f"taper_km solved at {fmt(w)}, now {fmt(f)}" if y == "taper_km"
            else f"{y} solved at {fmt(w)}, now {fmt(f)}" if y.startswith("net:")
            else f"{x}-{y} solved at {fmt(w)}, now {fmt(f)}"
            for y, w, f in rows
        )
        for x, rows in res["stale"].items()
    ]
    if res["unrecorded"]:
        out.append(f"unrecorded ({len(res['unrecorded'])} packs solved before the factors were written): {' '.join(res['unrecorded'])}")
    if res["unjoined"]:
        out.append(f"unjoined ({len(res['unjoined'])}): " + " ".join(f"{x}-{y}" for x, y in res["unjoined"]))
    return out


def main(argv):
    root = Path(argv[argv.index("--root") + 1]) if "--root" in argv else ROOT
    ids = argv[argv.index("--ids") + 1].split(",") if "--ids" in argv else None
    res = check(root / "data/packs", root / "pipeline/borders.json", ids)
    for ln in lines(res):
        print(ln)
    print(f"{len(res['stale'])} packs stale" + (f": --ids {','.join(stale_ids(res))}" if res["stale"] else ""))


if __name__ == "__main__":
    main(sys.argv[1:])
