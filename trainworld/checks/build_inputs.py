"""The files a production build copies for the registry (app/vite.config.ts `writeBundle`), checked without a build:
each registered pack's five files, the world's terrain blocks' index, the world water mask, the outlines, the real
networks and their graphs, and the market's routed drives, both files, holding a place for every zone (a zone without
one takes the drive rule; the build only warns when the table is missing; the join makes them, T-2054). One FLAG line per gap, exit 1
if any.

    venv\\Scripts\\python.exe -I trainworld\\checks\\build_inputs.py [--list]     (--list: every id, not the first 20)
"""
import collections
import json
import sys
from pathlib import Path

TW = Path(__file__).resolve().parents[1]
PACKS, TERRAIN, TERRAIN_WORLD = TW / "data" / "packs", TW / "data" / "terrain", TW / "data" / "terrain-world-v2"
sys.path.insert(0, str(TW / "tools" / "ops"))
import pack_integrity  # noqa: E402

EXTS = pack_integrity.ZONE_FILES


def main():
    full = "--list" in sys.argv
    reg = json.loads((TW / "app/src/game/registry.json").read_text(encoding="utf-8"))
    cities = reg["cities"]
    flags = []

    def flag(what, rows, fix):
        if rows:
            ids = [c["id"] for c in rows]
            by = dict(collections.Counter(c.get("country", "?") for c in rows))
            flags.append(f"FLAG {len(rows)} {what} {by}: {' '.join(ids if full else ids[:20])}"
                         f"{'' if full or len(ids) <= 20 else ' ...'}; {fix}")

    for ext in EXTS:
        flag(f"packs without {ext}", [c for c in cities if not (PACKS / (c["id"] + ext)).exists()],
             "the runner's register step or build_city/places/market_zones")
    # T-2054: terrain is the world's blocks (T-2901), the same for every zone, so a zone needs no terrain file of its own
    for f, fix in ((TERRAIN_WORLD / "index.bin", "pipeline/world_terrain.py build"),
                   (TERRAIN / "world.water", "pipeline/world_water.py build"), (PACKS / "outlines.json", "pipeline/zone_outlines.py"),
                   (PACKS / "real", "pipeline/realnet.py ship"), (PACKS / "realgraph", "pipeline/realgraph.py <regions>")):
        if not f.exists():
            flags.append(f"FLAG {f.relative_to(TW)} missing: {fix}")
    try:
        have, why = pack_integrity.drives_pair(PACKS / "market-drives.bin")
    except ValueError as e:
        have, why = set(), f"market-drives.bin unreadable ({e})"
    if why:
        flags.append(f"FLAG {why}")
    if have is None:
        flags.append("FLAG data/packs/market-drives.bin missing: pipeline/market_drives.py build")
    else:
        flag("zones with no place in the routed drives", [c for c in cities if c["id"] not in have],
             "pipeline/market_drives.py build (routes the new places only)")
    for line in flags:
        print(line)
    print(f"{len(cities)} registry rows; {len(flags)} flags")
    return 1 if flags else 0


if __name__ == "__main__":
    sys.exit(main())
