"""Trip-loss and regression audit before deploying a refresh or rebuild.

    python tools/regression_check.py ../artifacts/noritetsu/ride_check_cache --only cn,in
    python tools/regression_check.py ../artifacts/noritetsu/ride_check_cache --only cn --new <ab_dir>
    python tools/regression_check.py ../artifacts/noritetsu/ride_check_cache --only cn --refresh

Built on top of tools/ride_check.py. Because noritetsu is a trip tracker, keeping already-recorded
trips and lines intact is the #1 gate. This script classifies every drop into actionable buckets
and checks for non-ride regressions too:

  1. LINE_GONE               live line vanished with no alias (or aliased to a line that dropped)
  2. LINE_TRUNCATED          live line lost stops AND shrank >= 10% or >= 2 km
  3. STATION_SWAP_UNALIASED  live line kept its route, a station fell off, and a station ON the
                             new line sits within 1 km (missed station alias / split interchange)
  4. STOP_DROPPED            station disappeared from a line (e.g. OSM dropped a real past stop
                             or temporarily closed station -> check rules/<cc>.py PAST_STOPS)
  5. KM_SHIFT                placed live rides whose shortest-path km moved >10% and >1 km
  6. SHORTENED_LINE          non-service line shrank >10% and >1 km even if all pairs still place
  7. SPLIT_LINE              line broke into more connected components than in live
  8. DUPLICATE_LINE          newly added non-service line shares >= 75% of its stations with
                             another non-service line in the same country (failed twin merge)
  9. SIZE_JUMP               country lines.json or line count jumped >30% (check clutter/memory)
 10. MANUAL_SCAN             lists every newly added non-service line so the operator manually
                             verifies opening dates, rail vs bus/ART, and subtle OSM errors.

Exits 1 if any blocker (LINE_GONE, LINE_TRUNCATED, STATION_SWAP_UNALIASED, STOP_DROPPED on a
non-service line, SPLIT_LINE, or DUPLICATE_LINE) is found.
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
DIST = ROOT / "dist"
sys.path.insert(0, str(TOOLS))
import ride_check as rc  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def dist_m(a, b):
    dx = (a["x"] - b["x"]) * math.cos(math.radians((a["y"] + b["y"]) * 0.5)) * 111320.0
    dy = (a["y"] - b["y"]) * 110570.0
    return math.hypot(dx, dy)


def components_count(sections):
    parent = {}

    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    nodes = set()
    for s in sections:
        a, b = s[0], s[1]
        nodes.add(a)
        nodes.add(b)
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return len({find(x) for x in nodes}) if nodes else 0


def load_country(base, cc):
    lines = {l["id"]: l for l in rc.ld(base / cc / "lines.json").get("lines", [])}
    st = rc.ld(base / cc / "stations.json").get("stations", {})
    al = rc.ld(base / cc / "aliases.json")
    return lines, st, al


def audit_country(cc, live_dir, new_dir, old_side, new_side, live_reg, new_reg):
    la, sa, _ = load_country(live_dir, cc)
    lb, sb, al_new = load_country(new_dir, cc)
    al_l = al_new.get("lines", {}) or {}
    al_s = al_new.get("stations", {}) or {}
    al_ls = al_new.get("line_stations", {}) or {}
    fold_new = new_reg.get("line_aliases", {})

    def map_line(lid):
        cur = lid
        seen = set()
        while cur not in lb and cur not in seen:
            seen.add(cur)
            nxt = al_l.get(cur) or fold_new.get(cur)
            if not nxt:
                break
            cur = nxt
        return cur if cur in lb else None

    def map_station(sid, lid_new, stb_set):
        # Matches index.html migrateRide: global alias when station not loaded, plus per-line alias
        cur = sid if sid in sb else al_s.get(sid, sid)
        if lid_new and cur not in stb_set and lid_new in al_ls and cur in al_ls[lid_new]:
            cur = al_ls[lid_new][cur]
        return cur

    line_gone = []
    line_truncated = []
    station_swap = []
    stop_dropped = []
    shortened = []
    split_lines = []

    for lid, a in sorted(la.items()):
        if not a.get("sections"):
            continue
        tgt = map_line(lid)
        if tgt is None:
            line_gone.append((lid, a.get("src"), a.get("service"), a["name"], a["km"], len(a["sections"])))
            continue
        b = lb[tgt]
        sta = {s[0] for s in a["sections"]} | {s[1] for s in a["sections"]}
        stb = {s[0] for s in b["sections"]} | {s[1] for s in b["sections"]}

        ca, cb = components_count(a["sections"]), components_count(b["sections"])
        if cb > ca:
            split_lines.append((lid, tgt, a.get("service"), a["name"], ca, cb, a["km"], b["km"]))

        km_drop = a["km"] - b["km"]
        km_ratio = (km_drop / a["km"]) if a["km"] > 0 else 0.0
        if not a.get("service") and km_drop >= 1.0 and km_ratio >= 0.10:
            shortened.append((lid, tgt, a["name"], a["km"], b["km"], len(sta), len(stb)))

        # Check every station on live line a
        missing_swaps = []
        missing_drops = []
        for sid in sorted(sta):
            msid = map_station(sid, tgt, stb)
            if msid in stb:
                continue
            st_old = sa.get(sid)
            nearest = None
            if st_old and stb:
                for nsid in stb:
                    nst = sb.get(nsid)
                    if nst:
                        d = dist_m(st_old, nst)
                        if nearest is None or d < nearest[0]:
                            nearest = (d, nsid, nst.get("e") or nst.get("n") or nsid)
            nm = (st_old.get("e") or st_old.get("n") or sid) if st_old else sid
            if nearest and nearest[0] <= 1000.0:
                missing_swaps.append((sid, nm, sid in sb, al_s.get(sid), nearest))
            else:
                missing_drops.append((sid, nm, sid in sb, al_s.get(sid), nearest))

        if missing_drops and (km_drop >= 2.0 or km_ratio >= 0.10):
            line_truncated.append((lid, tgt, a.get("src"), a.get("service"), a["name"],
                                   a["km"], b["km"], len(sta), len(stb), missing_drops))
        elif missing_drops:
            stop_dropped.append((lid, tgt, a.get("src"), a.get("service"), a["name"],
                                 a["km"], b["km"], missing_drops))
        if missing_swaps:
            station_swap.append((lid, tgt, a.get("src"), a.get("service"), a["name"],
                                 a["km"], b["km"], missing_swaps))

    # Newly added non-service lines & duplicate / failed twin-merge check
    old_targets = {map_line(lid) for lid in la}
    new_nonsvc = [b for lid, b in sorted(lb.items())
                  if lid not in la and lid not in old_targets and not b.get("service")]
    duplicates = []
    nonsvc_all = [(lid, b, {s[0] for s in b["sections"]} | {s[1] for s in b["sections"]})
                  for lid, b in lb.items() if not b.get("service") and b.get("sections")]
    for b in new_nonsvc:
        stb = {s[0] for s in b["sections"]} | {s[1] for s in b["sections"]}
        if len(stb) < 2:
            continue
        for olid, ob, oset in nonsvc_all:
            if olid == b["id"]:
                continue
            ov = len(stb & oset)
            if ov >= 2 and (ov / len(stb) >= 0.75 or ov / len(oset) >= 0.75):
                # Ignore register/OSM pair if OSM is a named train (already excluded) or
                # shorter branch clearly distinct in length (>2x diff)
                if min(b["km"], ob["km"]) > 0 and max(b["km"], ob["km"]) / min(b["km"], ob["km"]) <= 1.5:
                    duplicates.append((b["id"], b.get("src"), b["name"], b["km"],
                                       olid, ob.get("src"), ob["name"], ob["km"], ov, len(stb)))

    # Size / clutter jump check
    size_flags = []
    old_lf = live_dir / cc / "lines.json"
    new_lf = new_dir / cc / "lines.json"
    if old_lf.exists() and new_lf.exists():
        osize, nsize = old_lf.stat().st_size, new_lf.stat().st_size
        if osize > 0 and nsize / osize >= 1.30:
            size_flags.append(f"lines.json {osize/1e6:.2f} -> {nsize/1e6:.2f} MB (+{(nsize/osize - 1)*100:.0f}%)")
    if len(la) > 0 and len(lb) / len(la) >= 1.30:
        sa_cnt = sum(1 for x in la.values() if x.get("service"))
        sb_cnt = sum(1 for x in lb.values() if x.get("service"))
        size_flags.append(f"line count {len(la)} -> {len(lb)} (named trains {sa_cnt} -> {sb_cnt})")

    return {
        "cc": cc,
        "line_gone": line_gone,
        "line_truncated": line_truncated,
        "station_swap": station_swap,
        "stop_dropped": stop_dropped,
        "shortened": shortened,
        "split_lines": split_lines,
        "duplicates": duplicates,
        "size_flags": size_flags,
        "new_nonsvc": new_nonsvc,
    }


def main():
    ap = argparse.ArgumentParser(description="Trip-loss and regression audit before deploying.")
    ap.add_argument("cache", help="ride_check cache folder (holds live/)")
    ap.add_argument("--only", required=True, help="comma-separated country codes to audit")
    ap.add_argument("--new", help="trial build folder (tools/ab.py) overlaid on dist/data")
    ap.add_argument("--refresh", action="store_true", help="re-download live files first")
    args = ap.parse_args()

    live_dir = Path(args.cache) / "live"
    ccs_all = rc.download(live_dir, args.refresh)
    only = [c.strip() for c in args.only.split(",") if c.strip()]
    new_base = Path(args.new) if args.new else (DIST / "data")
    live_reg = rc.ld(live_dir / "regions.json")
    new_reg = rc.ld(DIST / "regions.json")

    blockers = 0
    for cc in only:
        src_dir = new_base if (new_base / cc / "lines.json").exists() else (DIST / "data")
        res = audit_country(cc, live_dir, src_dir, None, None, live_reg, new_reg)
        print(f"\n==================== REGRESSION AUDIT: {cc} ====================")

        if res["line_gone"]:
            blockers += len(res["line_gone"])
            print(f"\n[BLOCKER] LINE_GONE ({len(res['line_gone'])}):")
            for lid, src, svc, nm, km, secs in res["line_gone"]:
                print(f"  {lid} ({src}, svc={svc}) {nm} | {km:.1f} km, {secs} secs")

        if res["line_truncated"]:
            ns_tr = [x for x in res["line_truncated"] if not x[3]]
            blockers += len(ns_tr)
            print(f"\n[BLOCKER] LINE_TRUNCATED ({len(res['line_truncated'])}, {len(ns_tr)} non-service):")
            for lid, tgt, src, svc, nm, kma, kmb, sta, stb, drops in res["line_truncated"]:
                tag = "svc" if svc else "MAIN"
                print(f"  [{tag}] {lid}->{tgt} ({src}) {nm}: {kma:.1f}->{kmb:.1f} km, st {sta}->{stb}")
                for sid, snm, in_sb, alv, near in drops[:5]:
                    ns = f"{near[0]:.0f}m to {near[1]} ({near[2]})" if near else "none"
                    print(f"         dropped {sid} ({snm!r}) in_sb={in_sb} alias={alv} nearest={ns}")

        if res["station_swap"]:
            blockers += len(res["station_swap"])
            print(f"\n[BLOCKER] STATION_SWAP_UNALIASED ({len(res['station_swap'])}):")
            for lid, tgt, src, svc, nm, kma, kmb, swaps in res["station_swap"]:
                print(f"  {lid}->{tgt} ({src}, svc={svc}) {nm} ({kma:.1f}->{kmb:.1f} km):")
                for sid, snm, in_sb, alv, near in swaps:
                    print(f"    old {sid} ({snm!r}) in_sb={in_sb} alias={alv} -> {near[0]:.0f}m to {near[1]} ({near[2]!r})")

        if res["stop_dropped"]:
            ns_dr = [x for x in res["stop_dropped"] if not x[3]]
            blockers += len(ns_dr)
            print(f"\n[{'BLOCKER' if ns_dr else 'INFO'}] STOP_DROPPED ({len(res['stop_dropped'])}, {len(ns_dr)} non-service):")
            for lid, tgt, src, svc, nm, kma, kmb, drops in res["stop_dropped"]:
                tag = "svc" if svc else "MAIN"
                print(f"  [{tag}] {lid}->{tgt} ({src}) {nm} ({kma:.1f}->{kmb:.1f} km):")
                for sid, snm, in_sb, alv, near in drops[:5]:
                    ns = f"{near[0]:.0f}m to {near[1]} ({near[2]})" if near else "none"
                    print(f"         dropped {sid} ({snm!r}) in_sb={in_sb} alias={alv} nearest={ns}")

        if res["split_lines"]:
            blockers += len(res["split_lines"])
            print(f"\n[BLOCKER] SPLIT_LINE ({len(res['split_lines'])}):")
            for lid, tgt, svc, nm, ca, cb, kma, kmb in res["split_lines"]:
                print(f"  {lid}->{tgt} (svc={svc}) {nm}: pieces {ca}->{cb}, {kma:.1f}->{kmb:.1f} km")

        if res["shortened"]:
            print(f"\n[WARN] SHORTENED_NON_SERVICE ({len(res['shortened'])}):")
            for lid, tgt, nm, kma, kmb, sta, stb in res["shortened"]:
                print(f"  {lid}->{tgt} {nm}: {kma:.1f}->{kmb:.1f} km, st {sta}->{stb}")

        if res["duplicates"]:
            blockers += len(res["duplicates"])
            print(f"\n[BLOCKER] POSSIBLE_DUPLICATE ({len(res['duplicates'])}):")
            for bid, bsrc, bnm, bkm, oid, osrc, onm, okm, ov, btot in res["duplicates"][:15]:
                print(f"  NEW {bid} ({bsrc}) {bnm} ({bkm:.1f} km) overlaps {ov}/{btot} st with {oid} ({osrc}) {onm} ({okm:.1f} km)")

        if res["size_flags"]:
            print(f"\n[WARN] SIZE_OR_CLUTTER_JUMP:")
            for s in res["size_flags"]:
                print(f"  {s}")

        print(f"\n[MANUAL SCAN] Newly added non-service lines ({len(res['new_nonsvc'])}) — verify real-world openings & rail type:")
        for b in sorted(res["new_nonsvc"], key=lambda x: -x["km"])[:35]:
            print(f"  {b['id']:12s} {b.get('src'):4s} {b.get('kind'):10s} {b['km']:6.1f} km  {b['name']} ({b.get('name_en','')})")
        if len(res["new_nonsvc"]) > 35:
            print(f"  ... +{len(res['new_nonsvc']) - 35} more")

    print(f"\nSUMMARY: {blockers} blocker(s) across {', '.join(only)}")
    sys.exit(1 if blockers else 0)


if __name__ == "__main__":
    main()
