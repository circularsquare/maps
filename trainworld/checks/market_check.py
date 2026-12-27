r"""Verify every registered market pack (T-2775). Run before and after a join (docs/adding-a-country.md 8).

    market_check.py [--tw <trainworld folder>] [--cells] [--only id,id] [--save <file>] [--against <file>]

Reads app/src/game/registry.json and data/packs/<id>.market.json (read only) and fails (exit 1) for a pack whose
file market_pack would refuse or whose neighbours would read it wrongly:
  - a registered zone with no market file, or a file for a zone the registry no longer holds
  - parallel arrays of different lengths (zones, sites, commutes, outings)
  - a commute or outing whose home zone, place or zone index is out of range, or whose place has no file
    ("invalid commute between zones", T-2702)
  - zones that the file's own sites do not give (the 6 km squares in first-seen order)
  - a `near_open` (T-7797) missing, or not over 0 and at most 1
  - a market row missing its domestic far rate (`fh`)
  - holiday fields (T-6846: `hol`, `hol_sq`, `zone_nh`) missing, of the wrong shape, made from another rooms file or list than today's (`hol_key`), or a
    `hol` that doesn't add up to its place's extras (pipeline/holiday_places.py) or agree with the row's faraway and nearby shares
  - with those, a row of pipeline/holiday_places.csv that is left out, whose point is in another place than its id
    says, or whose place's people are over 20% off the row's
With --cells the zones are also worked out from the pack's cells as a later run without a rewrite would do
(slower: reads every pack); a file written under older code then differs (thl: 159 zones against its file's 158).
--save writes each pack's zone count and row counts; --against compares to such a file and lists packs that changed,
so a join's effect is the list printed after it.
"""
import argparse
import json
import math
import os
import sys

TW = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZONE_M = 6000
PAIRS = (("commute", ("home", "place", "work", "trips")), ("everyday", ("home", "place", "zone", "kind", "trips", "walk")))


def zone_keys(sites):
    keys = {}
    for s in sites:
        keys.setdefault((math.floor(s[0] / ZONE_M), math.floor(s[1] / ZONE_M)), len(keys))
    return [list(k) for k in keys]


def holiday_faults(m, H, cid, filled, files):
    """What is wrong with a file's holiday fields against its place's extras, `H` being pipeline/holiday_places.py's."""
    if "hol_key" not in m:
        return [f"no holiday fields, which {filled} of {files} files have (market_zones.py --holidays)"]
    gone = [k for k in ("hol", "hol_sq", "zone_nh") if k not in m]
    if gone:
        return [f"hol_key without {', '.join(gone)} (market_zones.py --holidays --full)"]
    out = []
    if m["hol_key"] != H.key:
        out.append("its near sums are from another rooms file or holiday list than today's (market_zones.py --holidays)")
    z = [h[0] for h in m["hol"]]
    if any(len(h) != 4 or min(h[1:]) < 0 for h in m["hol"]) or z != sorted(set(z)) or z and not 0 <= z[0] <= z[-1] < len(m["zones"]):
        return out + ["hol is not one [zone, faraway, nearby, visits] for each of its own zones"]
    sq = [s for s, _ in m["hol_sq"]]
    if sq != sorted(set(sq)) or sq and not 0 <= sq[0] <= sq[-1] < len(m["sites"]):
        out.append("hol_sq names a site that does not exist, or one twice")
    for k, (name, want) in enumerate(zip(("faraway", "nearby", "visits"), H.totals(cid)), 1):
        got = sum(h[k] for h in m["hol"])
        if abs(got - want) > 1 + 1e-4 * want:
            out.append(f"hol {name} adds up to {got:,.0f}, its place's extras to {want:,.0f} (market_zones.py --holidays)")
    return out


def load(tw):
    with open(os.path.join(tw, "app/src/game/registry.json"), encoding="utf8") as f:
        reg = json.load(f)
    return reg, {c["id"]: c for c in reg["cities"] if c.get("place") is not None}


def check(tw, cells=False, only=None):
    reg, live = load(tw)
    packs = os.path.join(tw, "data/packs")
    files = {}
    bad = []
    for cid in live:
        p = os.path.join(packs, f"{cid}.market.json")
        if not os.path.exists(p):
            bad.append((cid, "no market file"))
            continue
        with open(p, encoding="utf8") as f:
            files[cid] = json.load(f)
    for n in sorted(os.listdir(packs)):
        if n.endswith(".market.json") and n[:-12] not in live:
            bad.append((n[:-12], "market file of a zone not in the registry"))
    sys.path.insert(0, os.path.join(tw, "pipeline"))
    import market_rows
    rows = market_rows.load(tw)
    totals = {}
    for cid, row in rows.items():
        th, ta = row.get("th", 1), row.get("ta", 0)
        if not th > 0:
            bad.append((cid, "domestic far draw th must be positive"))
        country = row["country"]
        if country not in reg["market"]["rule"].get("border_table", {}):
            bad.append((cid, f"{country} missing from border_table"))
        if fault := market_rows.abroad_fault(row):
            bad.append((cid, fault))
        base, adjusted = totals.get(country, (0, 0))
        totals[country] = base + ta, adjusted + ta * th
    for country, (base, adjusted) in totals.items():
        if base > 0 and abs(adjusted / base - 1) > 1e-5:
            bad.append((country, f"domestic far draw changed from {base} to {adjusted}"))
    import holiday_places
    filled = sum("hol_key" in m for m in files.values())
    H = holiday_places.load(reg, rows)
    bad += [("holiday_places.csv", why) for why in H.misplaced()]
    nz = {m["place"]: len(m["zones"]) for m in files.values()}
    snap = {}
    own = None
    if cells:
        import market_zones as mz
        own = mz
    for cid, m in files.items():
        if only and cid not in only:
            continue
        if m["place"] != live[cid]["place"]:
            bad.append((cid, f"place {m['place']} in the file, {live[cid]['place']} in the registry"))
        if "fh" not in rows.get(cid, {}):
            bad.append((cid, "market row missing fh (market_zones.py --rows)"))
        if not 0 < m.get("near_open", 0) <= 1:
            bad.append((cid, f"near_open {m.get('near_open', 'missing')}, not over 0 and at most 1 (market_zones.py --holidays)"))
        faults = holiday_faults(m, H, cid, filled, len(files))
        bad += [(cid, why) for why in faults]
        if not faults and cid in rows:
            row = rows[cid]
            s = min(m["inc"], 1) ** reg["market"]["rule"]["eps"]
            far = sum(h[1] for h in m["hol"]) * s
            near = sum(h[2] for h in m["hol"]) * s
            if abs(row.get("hh", 0) * row["ta"] - far) > 0.001 * row["ta"]:
                bad.append((cid, "faraway holiday share hh differs from hol (market_zones.py --rows)"))
            if abs(row["a"] - row["pop"] * s - near) > 0.001 * row["a"]:
                bad.append((cid, "nearby holiday share differs from hol (market_zones.py --rows)"))
        z = len(m["zones"])
        for k in ("zone_nh", "zone_parts"):
            if k in m and len(m[k]) != z:
                bad.append((cid, f"{k} has {len(m[k])} entries for {z} zones"))
        ns = len(m["sites"])
        for k in ("site_park", "cell_pop", "site_part"):
            if k in m and len(m[k]) != ns:
                bad.append((cid, f"{k} has {len(m[k])} entries for {ns} sites"))
        for pre, cols in PAIRS:
            arrs = {c: m.get(f"{pre}_{c}", []) for c in cols}
            lens = {c: len(a) for c, a in arrs.items()}
            if len(set(lens.values())) > 1:
                bad.append((cid, f"{pre} arrays differ in length {lens}"))
                continue
            zc = "work" if pre == "commute" else "zone"
            n = 0
            for h, p, w in zip(arrs["home"], arrs["place"], arrs[zc]):
                if h < 0 or h >= z or p not in nz or w < 0 or w >= nz[p]:
                    n += 1
            if n:
                bad.append((cid, f"{n} of {len(arrs['home'])} {pre} rows name a zone or place that does not exist"))
        if zone_keys(m["sites"]) != [list(k) for k in m["zones"]]:
            bad.append((cid, f"zones differ from its own sites ({z} in the file, {len(zone_keys(m['sites']))} from sites)"))
        if own is not None:
            o = live[cid]["origin"]
            ks = own.zones_of(own.own_sites(cid, {"kind": "equirect", "lon": o["lon"], "lat": o["lat"]})[0])[0]
            if [list(k) for k in ks] != [list(k) for k in m["zones"]]:
                bad.append((cid, f"zones from cells {len(ks)} against the file's {z}"))
        snap[cid] = {"zones": z, "sites": ns, "commute": len(m.get("commute_home", [])), "everyday": len(m.get("everyday_home", []))}
    return bad, snap


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tw", default=TW)
    ap.add_argument("--cells", action="store_true")
    ap.add_argument("--only", help="comma-separated ids to check (the rest still serve as places)")
    ap.add_argument("--save", metavar="FILE")
    ap.add_argument("--against", metavar="FILE")
    a = ap.parse_args()
    bad, snap = check(os.path.abspath(a.tw), a.cells, set(a.only.split(",")) if a.only else None)
    for cid, why in bad[:60]:
        print("BAD", cid, why)
    if len(bad) > 60:
        print("...", len(bad) - 60, "more")
    print(len(snap), "market packs read,", len(bad), "problems")
    if a.save:
        with open(a.save, "w") as f:
            json.dump(snap, f)
        print("saved", a.save)
    if a.against:
        with open(a.against) as f:
            old = json.load(f)
        new = [k for k in snap if k not in old]
        gone = [k for k in old if k not in snap]
        diff = [k for k in snap if k in old and snap[k] != old[k]]
        print(f"against {a.against}: {len(new)} new, {len(gone)} gone, {len(diff)} changed")
        for k in diff[:30]:
            print("  changed", k, old[k], "->", snap[k])
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
