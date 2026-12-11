"""T-276: the registry's zones (docs/zones.md).

    python pipeline/zones.py            register built non-city zones, then every zone's local trips
    python pipeline/zones.py --trips    only the local trips

1. Every `build_city.CITIES` entry with `"kind": "zone"` whose pack is built and that the registry
   lacks is appended to `app/src/game/registry.json`: a market place (ids are positions: append
   only) and a `cities` entry with `"kind": "zone"`.
2. Each registered zone's local trip legs a day with no rail (`localTrips`: commutes kept in the
   pack and every everyday purpose, both legs; the sim crate's `zone_summary`, in chunks over the
   step's cores), which sizes the far-zoomed bubble of a zone the game has not opened.

Run after building a zone pack and after pipeline/intercity.py (the joint gravity changes what each
pack keeps), then pipeline/market_zones.py (T-377).
"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from build_city import CITIES
import shared_lock
import simbin
import zone_boxes

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "app/src/game/registry.json"
SPLITS = ROOT / "app/src/game/local-splits.json"


def register(reg):
    have = {c["id"] for c in reg["cities"]}
    added = []
    for cid, cfg in CITIES.items():
        # tier 0 zones (Japan's): pipeline/register.py adds them
        if cfg.get("kind") != "zone" or cfg.get("tier0") or cid in have or not (ROOT / f"data/packs/{cid}.json").exists():
            continue
        lon, lat = cfg["origin"]
        reg["market"]["places"].append({"name": cfg["name"], "regionName": cfg["name"]})
        reg["cities"].append({"id": cid, "name": cfg["name"], "kind": "zone", "origin": {"lon": lon, "lat": lat},
                              "center": [lon, lat], "zoom": 10.5,
                              # T-309: whole-hour standard offset; the longitude's if the config has none
                              "utcOffset": cfg.get("utc_offset", round(lon / 15)),
                              "market": -1, "place": len(reg["market"]["places"]) - 1})
        added.append(cid)
    return added


def local_trips(reg, jobs=None):
    ids = [c["id"] for c in reg["cities"] if (ROOT / f"data/packs/{c['id']}.json").exists()]
    trips = {}
    if ids:
        workers = max(1, int(os.environ.get("OMP_NUM_THREADS") or 1) if jobs is None else int(jobs))
        # names relative to data/packs: 590 absolute paths passed Windows' 32k command line (T-788), and in chunks: 3,719
        # relative names passed it too (T-2695); 4 chunks per worker balances uneven pack sizes
        size = max(1, min(1500, -(-len(ids) // (workers * 4))))
        chunks = [[f"{i}.json" for i in ids[k:k + size]] for k in range(0, len(ids), size)]
        exe = simbin.exe(ROOT, "zone_summary")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        packs = str(ROOT / "data/packs")

        def _run(names):
            out = subprocess.run([str(exe), *names], cwd=packs, capture_output=True, text=True,
                                 creationflags=flags)
            if out.returncode:
                tail = "\n".join(out.stderr.splitlines()[-20:])
                raise SystemExit(f"zone_summary failed on chunk from {names[0]} (exit {out.returncode}):\n{tail}")
            return json.loads(out.stdout)

        t0 = time.time()
        done = 0
        with ThreadPoolExecutor(min(workers, len(chunks))) as pool:
            for chunk, part in zip(chunks, pool.map(_run, chunks)):
                trips.update(part)
                done += len(chunk)
                print(f"zone_summary {done}/{len(ids)} packs, {time.time() - t0:.0f} s", flush=True)
    for c in reg["cities"]:
        if c["id"] in trips:
            c["localTrips"] = trips[c["id"]][0]
    # T-5451: the average day's bare split by id, which the Cities tab's country rows add for unbuilt cities;
    # written with the trips so the two cannot drift apart
    shared_lock.write_atomic(SPLITS, json.dumps({i: v[1:] for i, v in trips.items()}, separators=(",", ":")) + "\n")
    return {i: v[0] for i, v in trips.items()}


if __name__ == "__main__":
    with shared_lock.held("registry", "zones.py"):  # T-786
        reg = shared_lock.read_json(REG)
        if "--trips" not in sys.argv[1:]:
            print("registered:", register(reg) or "none")
        print("local trips:", local_trips(reg))
        for c in reg["cities"]:
            c["box"] = zone_boxes.box(c["id"])  # T-302
        shared_lock.write_atomic(REG, json.dumps(reg, indent=2, ensure_ascii=False) + "\n")
