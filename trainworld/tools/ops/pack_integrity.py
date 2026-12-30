"""T-5435: does a registry + market-rows pair fit a packs folder? The one check behind snap8800.py, check_resources.py,
freeze.py and deploy.py's preflight (read only).

    venv\\Scripts\\python.exe trainworld/tools/ops/pack_integrity.py [--commit REV | --game DIR] [--packs DIR] [--drives FILE]

Defaults: the game json as committed at the main tree's HEAD, data/packs, and that folder's market-drives.bin (a build
reads the drives from TW_MARKET_DRIVES when set, as snapbuild-frozen.cmd does). --game is a folder holding registry.json
and market-rows.json (app/src/game, or a freeze's game/). Exit 1 when anything below fails, naming the zones.

The rule: every zone the registry lists ships whole and agrees with its market row. So each zone has its five files in
packs/ (freeze.ZONE_FILES), its .json header's arrays lie inside its .bin, it has a market row, and its .market.json
names it, the registry's market place and as many zones as its row. Commute and everyday home indices must fit the
pack's own zones, and each destination must name a market row's place and a zone below that row's zone count.
market-rows.json holds no zone the registry lacks. market-drives.bin lists every row with a position, with the
market-zones.bin it indexes beside it. A Barcelona whose .market.json was gone built with 0 intercity
trips and "No route." and nothing said so (T-5435).
"""
import argparse
import hashlib
import json
import math
import re
import struct
import sys
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path

TW = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TW / "pipeline"))
import market_rows  # noqa: E402
import freeze  # noqa: E402

ZONE_FILES = freeze.ZONE_FILES
DTYPE = {"u8": 1, "i8": 1, "u16": 2, "i16": 2, "u32": 4, "i32": 4, "f32": 4, "u64": 8, "i64": 8, "f64": 8}
SHOWN = 20
TRIPS = ((b"commute_home", b"commute_place", b"commute_work"),
         (b"everyday_home", b"everyday_place", b"everyday_zone"))
TRIP_KEYS = {key for group in TRIPS for key in group}
_ZONE = re.compile(rb'[{,]\s*"zone"\s*:\s*"([^"]*)"')
_PLACE = re.compile(rb'[{,]\s*"place"\s*:\s*(-?\d+)')
_ZONES = re.compile(rb'[{,]\s*"zones"\s*:\s*\[\s*')


@dataclass
class Report:
    zones: int = 0
    missing: dict = field(default_factory=dict)  # file suffix -> [zone ids]
    mismatch: list = field(default_factory=list)  # "id: what disagrees"

    def ok(self):
        return not self.missing and not self.mismatch

    def lines(self):
        """The loud summary: one line per missing suffix and the mismatches, each naming its zones."""
        out = []
        for ext, ids in sorted(self.missing.items(), key=lambda x: -len(x[1])):
            out.append(f"MISSING {ext}: {len(ids)} of {self.zones} zones: {' '.join(ids[:SHOWN])}{' ...' if len(ids) > SHOWN else ''}")
        if self.mismatch:
            out.append(f"MISMATCH: {len(self.mismatch)}: " + "; ".join(self.mismatch[:SHOWN]) + (" ..." if len(self.mismatch) > SHOWN else ""))
        return out

    def short(self):
        return (f"{self.zones} zones fit their packs" if self.ok() else
                f"{sum(len(v) for v in self.missing.values())} files missing over "
                f"{len({i for v in self.missing.values() for i in v})} zones, {len(self.mismatch)} mismatches")


def market_head(b):
    """(zone, place, number of zones) from a .market.json."""
    n = None
    if m := _ZONES.search(b):
        if b.startswith(b"]", m.end()):
            n = 0
        elif (end := b.find(b"]]", m.end())) >= 0:
            n = b.count(b"[", m.end(), end + 1)
    zone, place = _ZONE.search(b), _PLACE.search(b)
    return (zone.group(1).decode("utf-8") if zone else None, int(place.group(1)) if place else None, n)


def trip_fault(data, place, n, destinations):
    arrays = market_rows.trip_arrays(data, TRIP_KEYS)
    for home, target, away in TRIPS:
        trips = zip_longest(arrays.get(home, ()), arrays.get(target, ()), arrays.get(away, ()))
        for i, (h, p, z) in enumerate(trips):
            if h is not None and not 0 <= h < n:
                return f"{home.decode()}[{i}] is {h} for home place {place} ({n} zones)"
            if p is None:
                continue
            if p not in destinations:
                return f"{target.decode()}[{i}] names place {p} with no market row"
            cid, count = destinations[p]
            if z is not None and not 0 <= z < count:
                return f"{away.decode()}[{i}] is {z} for place {p} ({cid}, {count} zones)"


def drives_table(b):
    """(zone ids in the table's order, the bytes after its ferries) of a market-drives.bin. Raises ValueError unless it
    is one whole table that far, as marketRule.ts setMarketDrives reads it (pipeline/market_drives.py write_table):
    TWD1, u32 n, n x (u8 len, id), u16 counts[n], 4 bytes per drive, u32 nf, 7 bytes per ferry. A cut table must not
    pass as one listing fewer or shorter ids."""
    if b[:4] != b"TWD1":
        raise ValueError("not a TWD1 table")
    at = 4

    def take(k):
        nonlocal at
        if at + k > len(b):
            raise ValueError(f"cut at byte {len(b)}, short of byte {at + k}")
        at += k
        return b[at - k:at]

    n = struct.unpack("<I", take(4))[0]
    ids = [take(take(1)[0]).decode("utf-8") for _ in range(n)]
    take(4 * sum(struct.unpack(f"<{n}H", take(2 * n))))
    take(7 * struct.unpack("<I", take(4))[0])
    return ids, b[at:]


def zones_index(b):
    """T-7520: {zone id: (offset, length)} of its block in market-zones.bin, zones with none left out, from a
    market-drives.bin. Raises ValueError unless the table's tail is a u32 0, the offset and length of each id (u32s), and
    the zones file's u32 length and SHA-256."""
    ids, tail = drives_table(b)
    if len(tail) != 4 + 8 * len(ids) + 36 or struct.unpack("<I", tail[:4])[0]:
        raise ValueError("it doesn't end in the index of market-zones.bin")
    return {k: at for k, at in zip(ids, struct.iter_unpack("<II", tail[4:4 + 8 * len(ids)])) if at[1]}


def drives_pair(path):
    """(the zone ids the market-drives.bin at `path` lists, why the market-zones.bin beside it is not the one it indexes:
    None when it is). (None, None) when there is no table. Raises ValueError as `zones_index`."""
    path = Path(path)
    try:
        b = path.read_bytes()
    except OSError:
        return None, None
    zones_index(b)  # refuses a table with no index
    ids, why = set(drives_table(b)[0]), None
    try:
        z = path.with_name("market-zones.bin").read_bytes()
    except OSError:
        z = None
    if z is None or struct.pack("<I", len(z)) + hashlib.sha256(z).digest() != b[-36:]:
        why = (f"market-zones.bin is {'missing' if z is None else 'not the one market-drives.bin indexes'}: "
               "pipeline/market_drives.py build writes both")
    return ids, why


def check(reg, rows, packs, drives=None):
    """reg: registry.json parsed; rows: market-rows.json parsed; packs: the folder a build copies; drives: the
    market-drives.bin it ships (default packs/market-drives.bin)."""
    packs = Path(packs)
    r = Report(zones=len(reg["cities"]))
    table = reg.get("market", {}).get("rule", {}).get("border_table")
    if not isinstance(table, dict) or not table:
        r.mismatch.append("market rule has no border_table")
    else:
        for cid, row in rows.items():
            if row.get("country") in table and (fault := market_rows.abroad_fault(row)):
                r.mismatch.append(f"{cid}: {fault}")
    destinations = {row["place"]: (cid, row.get("zones", 0)) for cid, row in rows.items() if "place" in row}
    ids = set()
    for c in reg["cities"]:
        cid = c["id"]
        ids.add(cid)
        gone = [x for x in ZONE_FILES if not (packs / (cid + x)).is_file()]
        for x in gone:
            r.missing.setdefault(x, []).append(cid)
        if ".json" not in gone and ".bin" not in gone:
            try:
                h = json.loads((packs / (cid + ".json")).read_text(encoding="utf-8"))
                end = max((a["offset"] + a["count"] * DTYPE.get(a["dtype"], 8) for a in h.get("arrays", [])), default=0)
                size = (packs / (cid + ".bin")).stat().st_size
                if end > size:
                    r.mismatch.append(f"{cid}.json reaches byte {end} of a {size}-byte {cid}.bin")
            except (OSError, ValueError, KeyError, TypeError) as e:
                r.mismatch.append(f"{cid}.json unreadable ({e})")
        row = rows.get(cid)
        if row is None:
            r.mismatch.append(f"{cid} has no market row")
        elif row.get("place") != c.get("place"):
            r.mismatch.append(f"{cid} is place {c.get('place')} in the registry, {row.get('place')} in its row")
        if ".market.json" in gone:
            continue
        try:
            data = (packs / (cid + ".market.json")).read_bytes()
            zone, place, n = market_head(data)
            if n is not None and (fault := trip_fault(data, place, n, destinations)):
                r.mismatch.append(f"{cid}.market.json {fault}")
        except (OSError, ValueError) as e:
            r.mismatch.append(f"{cid}.market.json unreadable ({e})")
            continue
        if zone != cid or place != c.get("place"):
            r.mismatch.append(f"{cid}.market.json is zone {zone} place {place}, the registry's is place {c.get('place')}")
        if row is not None and n != row.get("zones"):
            r.mismatch.append(f"{cid}.market.json has {n} zones, its row {row.get('zones')}")
    extra = sorted(set(rows) - ids)
    if extra:
        r.mismatch.append(f"{len(extra)} market rows of zones the registry lacks: {' '.join(extra[:SHOWN])}")
    want = {k for k, v in rows.items() if all(isinstance(v.get(x), (int, float)) and math.isfinite(v[x]) for x in ("lon", "lat"))}
    try:
        have, why = drives_pair(drives or packs / "market-drives.bin")
    except ValueError as e:
        r.mismatch.append(f"market-drives.bin unreadable ({e})")
        return r
    if have is None:
        r.missing.setdefault("market-drives.bin", []).append("(the table)")
    elif want - have:
        lack = sorted(want - have)
        r.mismatch.append(f"market-drives.bin lacks {len(lack)} market rows: {' '.join(lack[:SHOWN])}")
    if why:
        r.mismatch.append(why)
    return r


def load_game(commit=None, game=None, repo=TW):
    """(registry, rows): from a folder, or as committed at `commit` in `repo` (a trainworld folder)."""
    if game:
        g = Path(game)
        return (json.loads((g / "registry.json").read_text(encoding="utf-8")),
                json.loads((g / "market-rows.json").read_text(encoding="utf-8")))
    reg = freeze.git_json(repo, commit, "app/src/game/registry.json")
    rows = freeze.git_json(repo, commit, "app/src/game/market-rows.json")
    if reg is None or rows is None:
        raise SystemExit(f"git cannot show {commit}'s registry.json and market-rows.json in {repo}")
    return reg, rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--commit", default="HEAD", help="the game json as committed at this rev (default HEAD)")
    src.add_argument("--game", help="a folder with registry.json and market-rows.json")
    ap.add_argument("--packs", default=str(freeze.ROOT / "data" / "packs"), help="the packs folder (default the main tree's data/packs)")
    ap.add_argument("--drives", help="market-drives.bin (default the packs folder's)")
    a = ap.parse_args(argv)
    reg, rows = load_game(a.commit, a.game, freeze.ROOT)
    r = check(reg, rows, a.packs, a.drives)
    print(f"{a.game or a.commit} against {a.packs}: {r.short()}")
    for line in r.lines():
        print(line)
    return 0 if r.ok() else 1


if __name__ == "__main__":
    sys.exit(main())
