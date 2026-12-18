"""Directed census commuter counts. Only between() converts them to trips on a working day."""
import json
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW = ROOT / "data/raw"
TIER = RAW / "tier0"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def registered(cc, root=ROOT):
    cities = read(root / "app/src/game/registry.json")["cities"]
    return sorted(c["id"] for c in cities if c.get("country") == cc.upper())


@cache
def _units():
    import plan_config
    rows, _ = plan_config.load()
    return {r["id"]: r["units"] for r in rows if r.get("id") and r.get("units")}


def pack_units(pid, iso):
    """Plan units in this territory (a registry country can include overseas territories)."""
    if pid not in _units() and iso == "GBR":
        features = read(TIER / f"{pid}_itl3.geojson")["features"]
        return [p.get("ITL325CD") or p["code"] for p in (f["properties"] for f in features)]
    return _units().get(pid, {}).get(iso, [])


def target_data(cc):
    return read(HERE / f"{cc.lower()}.json")


def load(cc, root=ROOT):
    target = target_data(cc)
    if "pairs" in target and set(target["packs"]) != set(registered(cc, root)):
        raise ValueError(f"{cc} registered packs changed, run census_targets/write.py {cc.lower()} again")
    return target


def away_share(pid):
    """Fraction travelling to work, at the share in effect when this pack was solved."""
    import build_city
    import work_from_home
    cfg = build_city.CITIES[pid]
    if cfg.get("at_home"):
        # Japan's table already separates workers whose workplace is home.
        return 1 - cfg["telework"]
    if work_from_home.listed(cfg.get("iso2")):
        # this census places home workers at their workplace, but a farm or family worker's workplace is home, so the
        # pack's share would take them out of a figure that never had them
        raise ValueError(f"{pid}: a census counting home workers needs the pack's farm and family share stored apart")
    commute = read(Path(build_city.PACKS) / f"{pid}.json")["commute"]
    share = commute.get("region_share")
    return 1 - (work_from_home.share(cfg) if share is None else share)


def between(cc, packs, *, target=None):
    """Count commuters with both ends in the caller's subset of the country's packs."""
    if target is None:
        target = load(cc)
    ids = set(packs)
    if unknown := ids - set(target["packs"]):
        raise ValueError(f"packs outside {cc}: {sorted(unknown)}")
    by_work = {}
    for key, count in target["pairs"].items():
        home, work = key.split(">")
        if home in ids and work in ids:
            by_work[work] = by_work.get(work, 0) + count
    if target["counts_home_workers"]:
        return sum(n * away_share(work) for work, n in by_work.items())
    return sum(by_work.values())
