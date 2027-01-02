"""The zones near an attraction share its visitors (docs/demand-rules.md M37a): the `shares` of `app/src/game/attractions.json`.

    python pipeline/attraction_shares.py --tree    into a worktree's own list, from the newest freeze's packs (never landed)

`freeze._freeze` calls `write` on the list it has copied, with its own packs and registry, so a list and its shares are always
of one freeze. `"shares": {"<row id>": ["ram", 622, "jer", 378]}`: thousandths of the row's visitors, adding to 1,000, for every
row with two or more zones near it; a zone near it and not named sends nobody. A row without an entry gets all its visitors
from its one zone.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[1]
NAME = "attractions.json"
REACH_M = 3000  # the sim's ATTRACTION_REACH_M (trip.rs): from the nearest home or job, in the pack's frame
HALVES_M = 5000  # M37's draw
# Visits to sights cross here more freely than commutes do. border_pairs.json is an input of the commute solves, so it can't hold this.
SIGHT_PAIRS = {("jer", "ram"): 0.5}
ROWS_AT_ONCE = 256


def near_zones(rows, packs, cities):
    """{row's place in `rows`: {zone: (metres to its nearest home or job, [people, leisure jobs], the two as the row draws
    them)}} of every zone within reach."""
    import numpy as np
    from read_pack import R_EARTH, load_pack
    lon, lat = np.radians(np.array([r[2:4] for r in rows], float).reshape(-1, 2)).T
    out = {}
    for n, c in enumerate(cities, 1):
        header, a = load_pack(c["id"], packs)
        if n % 1000 == 0:
            print(f"    attraction shares: {n} of {len(cities)} zones read", flush=True)
        if "errand_jobs" not in a or not header["cells"]:
            continue  # no everyday layer, so nobody visits anything
        lon0, lat0 = np.radians([header["origin"]["lon"], header["origin"]["lat"]])
        x, y = R_EARTH * (lon - lon0) * np.cos(lat0), R_EARTH * (lat - lat0)
        cx, cy = a["x_m"].astype(float), a["y_m"].astype(float)
        who = np.stack([a["pop"], a.get("leisure_jobs", np.zeros(len(cx)))], 1).astype(float)
        boxed = np.flatnonzero((x > cx.min() - REACH_M) & (x < cx.max() + REACH_M) & (y > cy.min() - REACH_M) & (y < cy.max() + REACH_M))
        for some in np.split(boxed, range(ROWS_AT_ONCE, len(boxed), ROWS_AT_ONCE)):
            d = np.hypot(x[some, None] - cx, y[some, None] - cy)
            m = d.min(1) if len(some) else []
            drawn = 0.5 ** (d / HALVES_M) @ who
            for k, i in enumerate(some):
                if m[k] <= REACH_M:
                    out.setdefault(int(i), {})[c["id"]] = float(m[k]), who.sum(0), drawn[k]
    return out


class Borders:
    """What is left of a draw from one zone to a sight in another (M9, M10)."""

    def __init__(self, cities, pipeline):
        import shared_lock
        self.country = {c["id"]: c.get("country") or "" for c in cities}
        self.national = shared_lock.read_json(Path(pipeline) / "borders.json")
        self.named = {tuple(sorted((p["a"], p["b"]))): p["factor"]
                      for p in shared_lock.read_json(Path(pipeline) / "border_pairs.json")["pairs"]} | SIGHT_PAIRS

    def factor(self, a, b):
        import borders
        if a == b:
            return 1.0
        named = self.named.get(tuple(sorted((a, b))))
        return named if named is not None else borders.national(self.country[a], self.country[b], self.national)


class Boundaries:
    def __init__(self, packs, cities):
        self.packs, self.boxes, self.shapes = Path(packs), {c["id"]: c["box"] for c in cities if c.get("box")}, {}

    def holds(self, zone, point):
        import shapely
        from shapely.geometry import shape
        import shared_lock
        if zone not in self.shapes:
            features = shared_lock.read_json(self.packs / f"{zone}.boundary.geojson")["features"]
            self.shapes[zone] = [shapely.make_valid(shape(f["geometry"])) for f in features]
            shapely.prepare(self.shapes[zone])
        return bool(shapely.contains_xy(self.shapes[zone], *point).any())

    def zone_of(self, point, near):
        """The zone whose boundary holds `point`, else the first of `near`, the zones in reach from the nearest on."""
        lon, lat = point
        boxed = [z for z, (w, s, e, n) in self.boxes.items() if w <= lon <= e and s <= lat <= n and z not in near]
        return next((z for z in (*near, *boxed) if self.holds(z, point)), near[0])


def split(near, factors):
    """[zone, thousandths, ...], largest first: people and leisure jobs half each, as the sim weighs the homes and leisure jobs
    of one zone."""
    import numpy as np
    total = sum(whole for _, whole, _ in near.values())
    draw = np.array([(drawn / np.maximum(total, 1)).sum() for _, _, drawn in near.values()])
    # a border moves a sight's visitors to another zone; it never takes them away
    weight = next(w for w in (draw * factors, draw, np.ones(len(near))) if w.sum() > 0)
    parts = np.rint(1000 * weight / weight.sum()).astype(int)
    parts[weight.argmax()] += 1000 - parts.sum()
    ranked = sorted(zip(near, parts.tolist()), key=lambda p: (-p[1], p[0]))
    return [x for zone, part in ranked if part for x in (zone, part)]


def shares(rows, packs, cities, pipeline):
    ids = [r[0] for r in rows]
    if len(set(ids)) < len(ids):
        raise ValueError(f"{NAME} has two rows of one id, and the shares go by id")
    borders, boundaries, out = Borders(cities, pipeline), Boundaries(packs, cities), {}
    for i, near in sorted(near_zones(rows, packs, cities).items()):
        if len(near) > 1:
            home = boundaries.zone_of(rows[i][2:4], sorted(near, key=lambda z: near[z][0]))
            out[str(ids[i])] = split(near, [borders.factor(z, home) for z in near])
    return out


def write(path, packs, registry, pipeline, missing):
    """Work out the list's shares again and write them into it, in place of any it has. A zone with one of the files a forced
    freeze is `missing` shares in nothing."""
    import shared_lock
    lacking = {f.split(".")[0] for f in missing}
    got, cities = shared_lock.read_json(path), [c for c in shared_lock.read_json(registry)["cities"] if c["id"] not in lacking]
    got["shares"] = shares(got["rows"], packs, cities, pipeline)
    shared_lock.write_atomic(Path(path), json.dumps(got, ensure_ascii=False, separators=(",", ":")))


def main(argv):
    if argv != ["--tree"]:
        sys.exit(__doc__)
    if (ROOT.parent / ".git").is_dir():
        sys.exit("--tree writes a worktree's own copy; master's comes from a freeze")
    import freeze
    frozen, path = freeze.pick(ROOT), ROOT / "app/src/game" / NAME
    write(path, frozen / "packs", frozen / "game/registry.json", ROOT / "pipeline", freeze.read_manifest(frozen)["missing"])
    print(f"{path} from {frozen.name}: {len(json.loads(path.read_text(encoding='utf-8'))['shares'])} attractions shared")


if __name__ == "__main__":
    main(sys.argv[1:])
