"""Freight, abandoned and under-construction rail tiles and extra stations for trainworld's Real world network "All" setting (T-3464, T-4853).

noritetsu's per-region tiles are passenger rail only (build_tiles.py drops yards, sidings and
freight-only track, extract.py never reads railway=abandoned, disused or construction), so this writes a
second, lighter archive per region, `<cc>_extra.pmtiles`, and `<cc>_extra_stations.json`, that the game
adds only when Settings > Real world network is All. Passenger never loads them. noritetsu's own files are read
(its tile writer is imported) and never changed.

    python real_extra.py --region us --pbf illinois.osm.pbf --bbox -88.3,41.5,-87.3,42.2 --outdir <dir>

One track layer, `k` = "freight", "abandoned" or "construction". What goes in (DECISIONS.md, T-3464, T-4853):
  freight       railway=rail with usage=freight or industrial, or railway:traffic_mode=freight, or
                service=yard, siding or spur. Zooms: usage=freight 7, industrial 9, spur 10,
                yard and siding 12.
  abandoned     railway=abandoned or railway=disused, or lifecycle-prefixed abandoned:railway=* /
                disused:railway=* for rail kinds (the line is still on the ground or its course is
                mapped). Not razed, dismantled or proposed. Zoom 10.
  construction  railway=construction (track kinds or unspecified) or construction:railway=* for rail
                kinds. Zoom 9 (10 with service=*).
Passenger-served track that also carries freight is not needed here: the game draws this layer
under the passenger layer, so overlap is hidden.

Extra stations (`<cc>_extra_stations.json`, listed under `_stations` in `extra.json`): abandoned, disused and
under-construction stations/halts/tram stops (nodes and closed station ways, named via name/old_name).
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OSMIUM_POOL_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import osmium
from pmtiles.tile import Compression, TileType, zxy_to_tileid
from pmtiles.writer import Writer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checkout  # noqa: E402
import shared_lock  # noqa: E402

NORITETSU = checkout.MAPS / "noritetsu"
sys.path.insert(1, str(NORITETSU))
import build_tiles as bt  # noqa: E402  (tile maths and the MVT encoder, read only)

TRACK_KINDS = {"rail", "light_rail", "subway", "tram", "monorail", "funicular", "narrow_gauge", "preserved"}
STATION_KINDS = {"station", "halt", "tram_stop"}
FILTER_KEYS = ("railway", "abandoned:railway", "disused:railway", "construction:railway")


def classify(tags):
    """(kind, minzoom) for a way worth drawing here, else None."""
    if tags.get("area") == "yes" or tags.get("building"):
        return None
    rw = tags.get("railway")
    if rw == "construction":
        sub = tags.get("construction")
        if sub is None or sub == "yes" or sub in TRACK_KINDS:
            return "construction", 10 if tags.get("service") else 9
        return None
    if rw in ("abandoned", "disused"):
        sub = tags.get(rw)
        if sub is None or sub == "yes" or sub in TRACK_KINDS:
            return "abandoned", 10
        return None
    if rw not in TRACK_KINDS:
        if tags.get("construction:railway") in TRACK_KINDS:
            return "construction", 10 if tags.get("service") else 9
        if tags.get("abandoned:railway") in TRACK_KINDS or tags.get("disused:railway") in TRACK_KINDS:
            return "abandoned", 10
    if rw != "rail":
        return None
    service, usage = tags.get("service"), tags.get("usage")
    if tags.get("railway:traffic_mode") == "passenger":
        return None
    if service in ("yard", "siding"):
        return "freight", 12
    if service == "spur":
        return "freight", 10
    if usage == "freight" or tags.get("railway:traffic_mode") == "freight":
        return "freight", 7
    if usage == "industrial":
        return "freight", 9
    return None


def classify_station(tags):
    """'abandoned' or 'construction' for an extra station node/way, else None."""
    rw = tags.get("railway")
    if rw in ("abandoned_station", "disused_station"):
        return "abandoned"
    if rw in ("abandoned", "disused") and tags.get(rw) in STATION_KINDS:
        return "abandoned"
    if rw == "construction" and tags.get("construction") in STATION_KINDS:
        return "construction"
    if rw in STATION_KINDS:
        if tags.get("construction") == "yes" or tags.get("state") == "construction":
            return "construction"
        if tags.get("abandoned") == "yes" or tags.get("disused") == "yes" or tags.get("state") in ("abandoned", "disused"):
            return "abandoned"
        return None
    if tags.get("construction:railway") in STATION_KINDS:
        return "construction"
    if tags.get("abandoned:railway") in STATION_KINDS or tags.get("disused:railway") in STATION_KINDS:
        return "abandoned"
    return None


def station_names(tags):
    """(local, english) station name, falling back to old_name for closed stations."""
    n = tags.get("name") or tags.get("old_name") or ""
    e = tags.get("name:en") or tags.get("old_name:en") or ""
    return n, e


def read(pbf, bbox, log):
    ways, st_ways, need = {}, {}, []
    fp = osmium.FileProcessor(pbf, osmium.osm.WAY).with_filter(osmium.filter.KeyFilter(*FILTER_KEYS))
    for obj in fp:
        c = classify(obj.tags)
        if c:
            nodes = np.fromiter((n.ref for n in obj.nodes), dtype=np.int64)
            if nodes.size >= 2:
                ways[obj.id] = (c, obj.tags.get("name:en") or obj.tags.get("name") or "", nodes)
                need.append(nodes)
            continue
        sk = classify_station(obj.tags)
        if sk:
            n, e = station_names(obj.tags)
            if n or e:
                nodes = np.fromiter((nd.ref for nd in obj.nodes), dtype=np.int64)
                if nodes.size >= 2:
                    st_ways[obj.id] = (sk, n, e, nodes)
                    need.append(nodes)
    log(f"pass 1: {len(ways)} ways, {len(st_ways)} station ways")
    stations = []
    fp_st = osmium.FileProcessor(pbf, osmium.osm.NODE).with_filter(osmium.filter.KeyFilter(*FILTER_KEYS))
    for obj in fp_st:
        sk = classify_station(obj.tags)
        if not sk or not obj.location.valid():
            continue
        lon, lat = obj.location.lon, obj.location.lat
        if bbox and not (bbox[0] <= lon <= bbox[2] and bbox[1] <= lat <= bbox[3]):
            continue
        n, e = station_names(obj.tags)
        if not (n or e):
            continue
        stations.append({"n": n, "e": e, "x": round(lon, 6), "y": round(lat, 6), "k": sk})
    log(f"pass 1b: {len(stations)} station nodes")
    feats = []
    if need:
        ids = np.unique(np.concatenate(need))
        cid = np.empty(ids.size, np.int64); cx = np.empty(ids.size, np.int32); cy = np.empty(ids.size, np.int32)
        i = 0
        fp = osmium.FileProcessor(pbf, osmium.osm.NODE).with_filter(osmium.filter.IdFilter(ids.tolist()))
        for obj in fp:
            if i == cid.size:
                break
            cid[i], cx[i], cy[i] = obj.id, obj.location.x, obj.location.y
            i += 1
        o = np.argsort(cid[:i], kind="stable")
        cid, cx, cy = cid[:i][o], cx[:i][o], cy[:i][o]
        log(f"pass 2: {i} coordinates")
        if cid.size:
            for wid, ((kind, mz), name, nodes) in ways.items():
                pos = np.clip(np.searchsorted(cid, nodes), 0, cid.size - 1)
                ok = cid[pos] == nodes
                if not ok.all():
                    idx = np.flatnonzero(np.diff(np.concatenate(([0], ok.view(np.int8), [0]))))
                    s, e = idx[0::2], idx[1::2]
                    if s.size == 0:
                        continue
                    b = np.argmax(e - s)
                    pos = pos[s[b]:e[b]]
                    if pos.size < 2:
                        continue
                lon, lat = cx[pos] / 1e7, cy[pos] / 1e7
                if bbox and not ((lon >= bbox[0]) & (lon <= bbox[2]) & (lat >= bbox[1]) & (lat <= bbox[3])).any():
                    continue
                x, y = bt.merc(lon, lat)
                feats.append({"wid": wid, "nodes": nodes, "kind": kind, "rank": 0, "pax": 0, "c": "",
                              "n": 0, "minzoom": mz, "name": name, "xy": np.column_stack([x, y])})
            # Index node stations by (k, name) so closed station buildings don't duplicate a station node nearby
            seen_st = {}
            for s in stations:
                seen_st.setdefault((s["k"], s["n"] or s["e"]), []).append((s["x"], s["y"]))
            for sk, n, e, nodes in st_ways.values():
                pos = np.clip(np.searchsorted(cid, nodes), 0, cid.size - 1)
                pos = pos[cid[pos] == nodes]
                if pos.size == 0:
                    continue
                lon, lat = float(np.mean(cx[pos] / 1e7)), float(np.mean(cy[pos] / 1e7))
                if bbox and not (bbox[0] <= lon <= bbox[2] and bbox[1] <= lat <= bbox[3]):
                    continue
                key = (sk, n or e)
                if any(abs(lon - sx) < 0.0025 and abs(lat - sy) < 0.002 for sx, sy in seen_st.get(key, ())):
                    continue
                seen_st.setdefault(key, []).append((lon, lat))
                stations.append({"n": n, "e": e, "x": round(lon, 6), "y": round(lat, 6), "k": sk})
    for s in stations:
        if not s["e"]:
            del s["e"]
    n = {k: sum(1 for f in feats if f["kind"] == k) for k in ("freight", "abandoned", "construction")}
    sn = {k: sum(1 for s in stations if s["k"] == k) for k in ("abandoned", "construction")}
    log(f"geometries: {n}; extra stations: {sn}")
    return feats, stations


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", required=True)
    ap.add_argument("--pbf", required=True)
    ap.add_argument("--bbox", help="west,south,east,north: keep only ways touching it")
    ap.add_argument("--outdir", default=str(NORITETSU / "dist" / "data"))
    ap.add_argument("--max-zoom", type=int, default=bt.MAXZ)
    a = ap.parse_args()
    t0 = time.time()
    log = lambda m: print(f"[{time.time()-t0:6.1f}s] {m}", flush=True)
    bbox = [float(v) for v in a.bbox.split(",")] if a.bbox else None
    feats, stations = read(a.pbf, bbox, log)
    if not feats and not stations:
        log("nothing to draw; no file written")
        return
    if feats:
        chains = bt.merged_chains(feats, log)
        out = Path(a.outdir) / f"{a.region}_extra.pmtiles"
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        allxy = np.concatenate([f["xy"] for f in feats])
        lon0, lon1 = allxy[:, 0].min() * 360 - 180, allxy[:, 0].max() * 360 - 180
        lat_of = lambda y: math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y))))
        lat1, lat0 = lat_of(allxy[:, 1].min()), lat_of(allxy[:, 1].max())
        with open(tmp, "wb") as fh:
            w = Writer(fh)
            for z in range(bt.MINZ, a.max_zoom + 1):
                tiles = bt.tile_features(z, feats, chains, [])
                n = 0
                for (tx, ty) in sorted(tiles, key=lambda t: zxy_to_tileid(z, t[0], t[1])):
                    blob = bt.encode_tile(tiles[(tx, ty)][0], [], z)
                    if blob:
                        w.write_tile(zxy_to_tileid(z, tx, ty), blob)
                        n += 1
                log(f"  z{z:<2} {n:>7,} tiles")
            w.finalize(
                {"tile_type": TileType.MVT, "tile_compression": Compression.GZIP, "min_zoom": bt.MINZ,
                 "max_zoom": a.max_zoom, "min_lon_e7": int(lon0 * 1e7), "min_lat_e7": int(lat0 * 1e7),
                 "max_lon_e7": int(lon1 * 1e7), "max_lat_e7": int(lat1 * 1e7), "center_zoom": 6,
                 "center_lon_e7": int((lon0 + lon1) / 2 * 1e7), "center_lat_e7": int((lat0 + lat1) / 2 * 1e7)},
                {"name": f"trainworld extra {a.region}",
                 "vector_layers": [{"id": "track", "fields": {"k": "String", "r": "Number", "p": "Number",
                                                              "w": "Number", "nm": "String"}}]})
        shared_lock.replace_atomic(tmp, out)
        # extra.json lists the regions that have a file, so the game asks only for those
        man = Path(a.outdir) / "extra.json"
        cur = json.loads(man.read_text(encoding="utf-8")) if man.exists() else {}
        cur[a.region] = out.stat().st_size
        shared_lock.write_atomic(man, json.dumps(dict(sorted(cur.items()))))
        log(f"wrote {out.name} ({out.stat().st_size/1e6:.2f} MB)")
    if stations:
        sout = Path(a.outdir) / f"{a.region}_extra_stations.json"
        sout.parent.mkdir(parents=True, exist_ok=True)
        stmp = sout.with_suffix(".tmp")
        stmp.write_text(json.dumps({"stations": stations}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        shared_lock.replace_atomic(stmp, sout)
        man = Path(a.outdir) / "extra.json"
        cur = json.loads(man.read_text(encoding="utf-8")) if man.exists() else {}
        st_map = cur.get("_stations") if isinstance(cur.get("_stations"), dict) else {}
        st_map[a.region] = len(stations)
        cur["_stations"] = dict(sorted(st_map.items()))
        shared_lock.write_atomic(man, json.dumps(dict(sorted(cur.items()))))
        log(f"wrote {sout.name} ({len(stations):,} stations, {sout.stat().st_size/1e3:.1f} KB)")


if __name__ == "__main__":
    main()
