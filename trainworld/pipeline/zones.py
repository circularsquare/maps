"""T-276: the registry's zones (docs/zones.md).

    python pipeline/zones.py            register built non-city zones, then every zone's local trips
    python pipeline/zones.py --trips    only the local trips
    python pipeline/zones.py --inter    only every zone's trips with other places (`inter_trips`), after `world_run.py step @corridors`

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
from register import entry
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
        city = entry(cid, cfg)
        places = reg["market"]["places"]
        city["place"] = len(places)
        places.append({"name": city["name"], "regionName": city["name"]})
        reg["cities"].append(city)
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


def inter_trips(reg):
    """T-3077: each registered zone's trips a day with other places with no rail (`interTrips`: [longer trips and commutes,
    everyday outings], tools/inter_trips.mjs). The whole world each time, about 20 s: a rebuilt zone moves its neighbours' too."""
    r = subprocess.run(["node", str(ROOT / "tools/inter_trips.mjs")], stdout=subprocess.PIPE, encoding="utf-8",
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode:
        raise SystemExit(f"inter_trips.mjs failed (exit {r.returncode})")
    trips = json.loads(r.stdout)
    for c in reg["cities"]:
        c["interTrips"] = trips[c["id"]]
    return trips


if __name__ == "__main__":
    only_inter = "--inter" in sys.argv[1:]
    if only_inter:
        shared_lock.wait_app(ROOT)  # it loads app/ and the demand WASM
    with shared_lock.held("registry", "zones.py"):  # T-786
        reg = shared_lock.read_json(REG)
        if only_inter:
            print(f"{len(inter_trips(reg))} zones' interTrips")
        else:
            if "--trips" not in sys.argv[1:]:
                print("registered:", register(reg) or "none")
            print("local trips:", local_trips(reg))
            for c in reg["cities"]:
                c["box"] = zone_boxes.box(c["id"])  # T-302
        shared_lock.write_atomic(REG, json.dumps(reg, indent=2, ensure_ascii=False) + "\n")
