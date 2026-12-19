"""Malaysia's rules for build_model.py (build_model.country_rules lists what it reads)."""
import re

# KTM's intercity trains are a brand over the West Coast Line, as Korea's KTX is over its
# lines: OSM maps them as "ETS Gold (Padang Besar - Gemas)", "ETS Gold (KL Sentral - Ipoh)",
# network "KTM ETS". Named trains: their track counts through the register line it lies on.
# KTM Komuter's lines (Seremban Line, Port Klang Line, Butterworth - Padang Besar...) and the
# KLIA Ekspres (non-stop every 15-20 minutes) are what riders use as lines and stay lines.
# KTM's Intercity trains (Ekspres Rakyat Timuran, Shuttle Timur, Shuttle Tebrau) are mapped
# only as route=railway relations, which build_model does not read.
ETS = re.compile(r"^ETS\b")
# The Skypark Link (KL Sentral - Terminal Skypark) has been suspended since 2023-02-15; OSM
# still has its route relations (Eastbound, Westbound), but tags the branch railway=disused, so
# the OSM line came out as KL Sentral - Subang Jaya over the Port Klang branch, drawn as
# running. The register's Skypark branch is greyed (suspended); the two routes are left out
# (was a named-train stopgap until SKIP_ROUTES existed, 2026-10-04). OSM has since deleted
# both (gone from the 2026-12-16 extract); the ids stay in case they come back.
# The ECRL's one OSM route (12852777, Kota Bharu - Terminal Bersepadu Gombak) is the register's
# Laluan Rel Pantai Timur again (518.9 km against 518.6, 15 of its 16 stations), but the twin
# test matches on the register's Malay name, which OSM's English one never meets: left out
# (2026-12-17). A new ECRL route in a later extract needs adding here too.
SKIP_ROUTES = {8391024, 9985660, 12852777}


# PAST STOPS KEPT FOR RIDERS. ETS stopped at Padang Rengas until 2024-08-01 (en.wikipedia
# "Padang Rengas railway station"; train36.com: "ETS ... no longer stops here"; KTM's GTFS for
# 2026-08-18 to 2026-12-25 has only Komuter Utara there). OSM's ETS Gold routes listed it until
# the 2026-12-16 extract. Riders may have saved ETS rides from it, so it stays a stop of the
# ETS Gold routes that pass it (Anita, 2026-12-17): station name -> route relation ids.
PAST_STOPS = {"Padang Rengas": {2893526, 14979747, 15094258, 15094259}}
PAST_STOP_M = 400          # the stop node: the route's nearest node to the station, this close


def extra_route_stops(ways, rels, stops, coords, stations, resolved, log):
    import math
    import numpy as np
    out = {}
    for name, rids in PAST_STOPS.items():
        sids = [k for k, s in stations.items() if s.get("name") == name]
        for rid in rids:
            if rid not in rels or not sids:
                log(f"MY rules: past stop {name}: route {rid} or the station is missing")
                continue
            members = rels[rid][1]
            if any(resolved.get(r) in sids for ty, r, _role in members if ty == "n"):
                continue                             # OSM lists it again: nothing to add
            rw = [r for ty, r, _ in members if ty == "w" and r in ways]
            if not rw:
                continue
            nodes = np.unique(np.concatenate([np.asarray(ways[w][1], dtype=np.int64)
                                              for w in rw]))
            pos, ok = coords.many(nodes)
            nodes, pos = nodes[ok], pos[ok]
            x, y = coords.x[pos] / 1e7, coords.y[pos] / 1e7
            best = None
            for sid in sids:
                s = stations[sid]
                d = np.hypot((x - s["lon"]) * math.cos(math.radians(s["lat"])) * 111320,
                             (y - s["lat"]) * 110570)
                j = int(np.argmin(d))
                if d[j] <= PAST_STOP_M and (best is None or d[j] < best[0]):
                    best = (float(d[j]), sid, int(nodes[j]))
            if best is not None:
                out.setdefault(rid, {})[best[1]] = {best[2]}
    if out:
        log(f"MY rules: past stops kept on {len(out)} routes ({', '.join(PAST_STOPS)})")
    return out


def looks_like_service(tags, name, name_en):
    return (tags.get("network") or "").strip() == "KTM ETS" or bool(ETS.match(name or ""))


# OSM writes the station codes into the name: "KA07 Kepong Sentral", "AG7 SP7 KJ13 Masjid
# Jamek", "KJ15 KL Sentral". The name is what follows them.
PLATFORM_SUFFIX = re.compile(r"^(?:[A-Z]{1,3}\d{1,2}[A-Z]?\s+)+")
