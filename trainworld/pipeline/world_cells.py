"""T-8615: where people live, city by city, for the pinned isochrone map: `app/src/game/world-cells.bin`.

    python pipeline/world_cells.py --tree    from the newest freeze, into a worktree's own app/src/game

The cells with people of data/built/world_field.npz (H3 resolution 5, about 17 km across), each in the city whose outline
holds its center. A city too small to hold one is left out: a neighbor has its cell.

The file, every number a varint (7 bits a byte, low bits first, the high bit set on all but the last byte):
  the number of cities
  a city: the length of its id, the id in ASCII, its number of cells
  then city by city its cells, sorted: the first one's number, and from there the steps
A cell's number is bits 30 to 51 of its H3 index, its base cell and five digits:
  index = 1 << 59 | 5 << 52 | number << 30 | (1 << 30) - 1
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[1]
NAME = "world-cells.bin"
FIELD = ROOT / "data/built/world_field.npz"
SHIFT = 30


def cells_by_city(ids, outlines, field):
    """{city id: sorted H3 indexes}, cities in the order of `ids`, the ones without a cell left out."""
    import geom
    import numpy as np
    import shapely

    shapes = []
    for z in ids:
        rings = [np.cumsum(np.array(r, float).reshape(-1, 2), axis=0) / outlines["q"] for r in outlines["zones"].get(z, [])]
        shapes.append(geom.unite([shapely.make_valid(shapely.polygons(r)) for r in rings if len(r) >= 3]))
    cells = field["h3"].astype(np.uint64)
    point, shape = shapely.STRtree(shapes).query(shapely.points(field["lon"].astype(float), field["lat"].astype(float)), predicate="intersects")
    city = np.full(len(cells), len(ids))
    np.minimum.at(city, point, shape)  # a center on a shared border goes to the first city
    out = {z: [] for z in ids}
    for c, k in zip(cells.tolist(), city.tolist()):
        if k < len(ids):
            out[ids[k]].append(c)
    return {z: sorted(got) for z, got in out.items() if got}


def pack(cities):
    out = bytearray()

    def put(v):
        while v >= 0x80:
            out.append(v & 0x7F | 0x80)
            v >>= 7
        out.append(v)

    put(len(cities))
    for z, cells in cities.items():
        put(len(z))
        out.extend(z.encode("ascii"))
        put(len(cells))
    for cells in cities.values():
        last = 0
        for c in cells:
            n = c >> SHIFT & (1 << 22) - 1
            put(n - last)
            last = n
    return bytes(out)


def write(game, packs, out):
    """The file of the registry in the folder `game` and the outlines in `packs`, into the folder `out`. Returns the cells by city."""
    import numpy as np
    import shared_lock

    read = lambda f: json.loads(f.read_text(encoding="utf-8"))
    ids = [c["id"] for c in read(game / "registry.json")["cities"]]
    with np.load(FIELD, allow_pickle=True) as field:
        cities = cells_by_city(ids, read(packs / "outlines.json"), {k: field[k] for k in ("h3", "lon", "lat")})
    shared_lock.write_atomic(out / NAME, pack(cities))
    return cities


def main(argv):
    if argv != ["--tree"]:
        sys.exit(__doc__)
    if (ROOT.parent / ".git").is_dir():
        sys.exit("--tree writes a worktree's own copy")
    import freeze

    frozen, game = freeze.pick(ROOT), ROOT / "app/src/game"
    cities = write(frozen / "game", frozen / "packs", game)
    print(f"{game / NAME} from {frozen.name}: {len(cities)} cities, {sum(map(len, cities.values()))} cells, {(game / NAME).stat().st_size / 1000:.0f} KB")


if __name__ == "__main__":
    main(sys.argv[1:])
