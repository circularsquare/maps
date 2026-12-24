"""Measure average-day trips and cross-zone commuting for tools/fitboard.

python pipeline/fit_board.py measure JP
python pipeline/fit_board.py measure IT --root STAGE --label "No cut"
python pipeline/fit_board.py yes IT
python pipeline/fit_board.py settle --before FILE
python pipeline/fit_board.py refresh     (every country whose packs changed since its measure)

trip_bands counts a country's packs on OMP_NUM_THREADS threads.
"""
import argparse
import csv
import json
import os
import subprocess
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import borders
import census_targets as census
from shared_lock import held as lock, is_held, write_atomic
import progress  # tools/, which shared_lock puts on the path
import run_report
import simbin
import survey_targets as survey

ROOT = Path(__file__).resolve().parents[1]
BOARD = Path("tools/fitboard/fit.json")
BAR = .4
REGIONS = census.read(Path(__file__).with_name("fit_ranges.json"))
RANGES = {cc: region["ranges"] for region in REGIONS.values() for cc in region["countries"]}
DEFAULT_RANGES = {**REGIONS["Europe"]["ranges"], "between": [0.6, 10]}
# national GDP per head and cars per 1,000 people, the traits a country's row shows beside its fit
WB_GDP = "https://api.worldbank.org/v2/country/all/indicator/NY.GDP.PCAP.PP.KD?format=json&per_page=400&mrnev=1"
EUROSTAT_CARS = "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/road_eqs_carhab?format=SDMX-CSV&startPeriod=2015"


def national_file(name, url):
    """data/raw/t562/<name>, fetched first if it is not on disk."""
    path = census.RAW / "t562" / name
    if not path.exists():
        import netget
        path.parent.mkdir(parents=True, exist_ok=True)
        content = netget.request(url, timeout=600).content  # before the .part file, so a failure leaves none
        tmp = f"{path}.{os.getpid()}.part"  # fits at once may fetch the same file
        with open(tmp, "wb") as f:
            f.write(content)
        netget.settle(tmp, str(path), url)
    return path


def records(root=ROOT):
    path = root / BOARD
    return census.read(path)["records"] if path.exists() else []


def default_reach(cc):
    data = borders.load()
    if cc not in data["commute_reach_km"]:
        return data.get("commute_reach_default_km")


def save(root, rows):
    for row in rows:
        row["default_reach"] = default_reach(row["country"])
        row["held"] = bool(reasons(row))
        row["drift"] = drift(row) if row["held"] and not row.get("error") else []
        row["ranges"] = ranges(row)
        row["off"] = list(misses(row, row["live"]))
    write_atomic(root / BOARD, json.dumps(dict(bar=BAR, records=rows), ensure_ascii=False,
                                          indent=2, allow_nan=False) + "\n")


def comparable(row, key):
    return key != "between" or len(row.get("packs", {})) > 1


def ranges(row):
    bounds = DEFAULT_RANGES | RANGES.get(row["country"], {})
    return {key: bounds[key] for key, number in row["live"].items()
            if key in bounds and number["real"] is None and comparable(row, key)}


def interval(number, fallback=None):
    real = number["real"]
    if real is None:
        return fallback
    if real:
        return {"national": (real, real), "at least": (real, float("inf")), "at most": (0, real)}[number["kind"]]


def off(number, fallback=None):
    if not number or not (bounds := interval(number, fallback)):
        return False
    return outside(number["model"], *bounds)


def outside(value, low, high):
    # Keep decimal endpoints inclusive even for products like 11.1 × 1.4.
    model, low, high, bar = (Decimal(str(v)) for v in (value, low, high, BAR))
    return model < low * (1 - bar) or model > high * (1 + bar)


def ratio(row, key):
    number = row["live"][key]
    bounds = interval(number, ranges(row).get(key))
    if not bounds:
        return None
    low, high = bounds
    model = number["model"]
    reference = min(high, max(low, model))
    return model / reference if reference else None


def misses(row, numbers):
    targets = ranges(row)
    for key, number in numbers.items():
        if not comparable(row, key):
            continue
        if number["real"] is None and key not in targets:
            yield "no survey"
        elif off(number, targets.get(key)):
            yield key


def drift(row):
    trips = row["live"].get("trips", {})
    if trips.get("real") is not None and trips.get("kind") == "national":
        return []
    return [key for key, previous in row.get("approved", {}).get("models", {}).items()
            if key in row["live"] and comparable(row, key) and outside(row["live"][key]["model"], previous, previous)]


def reasons(row):
    if row["state"] != "live":
        return []
    if row.get("error"):
        return [row["error"]]
    switched = row.get("chosen") and not row.get("accepted_chosen", row["chosen"])
    baseline = {} if switched else row["accepted"]
    accepted = set(misses(row, baseline))
    why = [key for key in misses(row, row["live"]) if key not in accepted]
    why.extend(f"{key} moved more than {BAR:.0%} since approval" for key in drift(row))
    return why


def held(root=ROOT):
    return {r["country"]: why for r in records(root) if (why := reasons(r))}


def accept(row):
    row["accepted"] = row["live"]
    row["accepted_chosen"] = row.get("chosen", False)


def update(rows, row):
    def key(r):
        base = r["country"], r["state"]
        return base + (r.get("packs_reach"),) if r["state"] == "candidate" else base

    old = next((r for r in rows if key(r) == key(row)), None)
    if row["state"] == "live":
        # A failed first attempt has no baseline. A failed refresh retains its last good measurement.
        baseline = old if old and old.get("live") else {}
        if "approved" in baseline:
            row["approved"] = baseline["approved"]
        if baseline and baseline["packs"] != row["packs"]:
            # packs_reach is copied only when the baseline has it: a row measured before it existed
            # has no record of its packs' own reach, and the page says so rather than guess.
            row["before"] = {k: baseline.get(k) for k in ("live", "measured", "reach", "chosen", "label")}
            if "packs_reach" in baseline:
                row["before"]["packs_reach"] = baseline["packs_reach"]
        elif old and "before" in old:
            row["before"] = old["before"]
        row["accepted"] = baseline.get("accepted", {} if row.get("chosen") else row["live"])
        row["accepted_chosen"] = baseline.get("accepted_chosen", baseline.get("chosen", False))
        if not reasons(row):
            accept(row)
    if old:
        rows[rows.index(old)] = row
    else:
        rows.append(row)


def yes(cc, root=ROOT):
    rows = records(root)
    for row in rows:
        if row["country"] == cc and row["state"] == "live":
            if row.get("error"):
                raise ValueError(row["error"])
            accept(row)
            row["approved"] = dict(at=datetime.now(timezone.utc).isoformat(),
                                   models={key: n["model"] for key, n in row["live"].items()})
            save(root, rows)
            return
    raise ValueError(f"no live measure for {cc}")


def geography(cc, root=ROOT, *, window=False, ids=None):
    data = survey.load()
    starts = [r for r in data["targets"] if r["country"] == cc and not r.get("region")
              and r["scope"] != "international" and r["band"][0] == 0]
    scope, card = None, {}
    if starts:
        first, = starts
        scope, card = first["scope"], data["sources"][first["source"]]
    # A changed registry must still be stampable so the measurement can report a stale census.
    if ids is None:
        ids = census.registered(cc, root)
    target = None
    if (census.HERE / f"{cc.lower()}.json").exists():
        target = census.target_data(cc) if window else census.load(cc, root)
    if window and target is None:
        return ids, target, scope, card, None
    bank = next((r for r in census.read(national_file("worldbank_NY.GDP.PCAP.PP.KD.json", WB_GDP))[1]
                 if r["country"]["id"] == cc), None)
    if target is None:
        if not ids and not window:
            raise ValueError(f"{cc}: no registered packs")
        return ids, target, scope, card, bank
    area = card.get("area", target.get("area"))
    # Hand-built metros can have census flows but no plan units. Overseas territories
    # share a registry country with the mainland but have their own ISO3 codes.
    mapped = {pid for pair in target.get("pairs", ()) for pid in pair.split(">")}

    def inside(pid):
        if not area:
            return True
        units = census.pack_units(pid, bank["countryiso3code"]) if bank else []
        if not units:
            return pid in mapped and "area" not in card
        return all(u.startswith(tuple(area)) for u in units)

    ids = sorted(filter(inside, ids))
    if not ids and not window:
        raise ValueError(f"{cc}: no packs in survey area")
    return ids, target, scope, card, bank


def stamps(folder, ids, *, window=False):
    def stamp(pid):
        paths = [folder / (pid + ext) for ext in (".json", ".bin", ".market.json")]
        if window:
            return [[(s := p.stat()).st_size, s.st_mtime_ns] if p.exists() else None for p in paths]
        files = [p.stat() for p in paths]
        return [sum(s.st_size for s in files), max(s.st_mtime_ns for s in files)]
    return {pid: stamp(pid) for pid in ids}


def traits(cc, bank, headers, folder):
    import numpy as np
    dense = total = 0
    for pid, h in headers.items():
        arrays = {a["name"]: a for a in h["arrays"]}

        def load(name, dtype):
            a = arrays[name]
            return np.fromfile(folder / f"{pid}.bin", dtype, count=a["count"], offset=a["offset"])

        zones = np.bincount(load("zone", np.uint32), weights=load("pop", np.float32))
        dense += zones[zones >= 1500 * (h["gravity"]["zone_m"] / 1000) ** 2].sum()
        total += zones.sum()
    with national_file("eurostat_road_eqs_carhab.csv", EUROSTAT_CARS).open(encoding="utf-8") as f:
        cars = {int(r["TIME_PERIOD"]): float(r["OBS_VALUE"]) for r in csv.DictReader(f)
                if r["geo"].replace("UK", "GB") == cc and r["OBS_VALUE"]}
    year = min(cars, key=lambda y: abs(y - 2019), default=None)
    return dict(gdp=bank and bank["value"], gdp_year=bank and bank["date"], dense=dense / total,
                cars=cars.get(year), cars_year=year)


def commuters(folder, ids, report):
    members = set(ids)
    if report:
        r = census.read(report)
        if not members.issubset(r["solved"]):
            raise ValueError("candidate did not solve the whole survey area")
        at = [i for i, p in enumerate(r["packs"]) if p in members]
        return sum(r["by_pack"][i * len(r["packs"]) + j] for i in at for j in at if i != j)
    markets = [census.read(folder / f"{pid}.market.json") for pid in ids]
    places = {m["place"] for m in markets}
    total = 0
    for m in markets:
        # Never-joined packs omit both commute arrays.
        destinations, trips = m.get("commute_place", []), m.get("commute_trips", [])
        if len(destinations) != len(trips):
            raise ValueError("market commute places and counts have different lengths")
        total += sum(t for p, t in zip(destinations, trips) if p in places and p != m["place"])
    return total


def build_trip_bands(root, sim=None, target=None):
    return simbin.build(root, "trip_bands", sim=sim, target=target, jobs=os.environ.get("TW_CORES", "1"))[0]


def trip_bands(root, folder, ids, binary):
    exe = binary or build_trip_bands(root)
    result = subprocess.run([exe, "--packs-dir", folder, "--day", "average", "--json", *ids],
                            env=dict(os.environ, TW_GAME_JSON=str(root / "app/src/game")),
                            capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        raise ValueError(f"trip_bands exited {result.returncode}: {result.stderr[-500:].decode(errors='replace')}")
    return json.loads(result.stdout)


def numbers(cc, doc, scope, card, target, population, model, ids):
    if sorted(p["id"] for p in doc["packs"]) != ids:
        raise ValueError(f"{cc}: trip bands cover a different area")
    edges = survey.edges_of(doc["bands"])
    game = survey.counts(doc, cc)[scope or "both"]["per_resident"]["total"]
    data = survey.load()

    def figures(scope, region=None):
        tiles = survey.tiling(survey.rows(cc, scope, edges=edges, day=doc["day"], region=region, data=data))
        trips = sum(r["value"] for r in tiles)
        kind = "at least" if all(r["bound"] == "floor" for r in tiles) else "national"
        far = None
        if trips and kind == "national" and any(r["band"][0] == 10 for r in tiles):
            far = sum(r["value"] for r in tiles if r["band"][0] >= 10) / trips
        return trips, far, kind

    trips, far, kind = figures(scope) if scope else (None, None, None)
    cities = [dict(place=place, real=figures(local_scope, place)[0], source=local["name"], year=local["year"])
              for place, local_scope, local in survey.regions(cc, data=data)]
    source = dict(source=card.get("name"), year=card.get("year"))
    census_data = target or {}
    between = (100 * census.between(cc, ids, target=target) / population if "pairs" in census_data
               else census_data.get("per_100"))
    return dict(trips=dict(real=trips, model=sum(game), kind=kind, cities=cities, **source),
                far=dict(real=far, model=sum(game[edges.index(10):]) / sum(game),
                         kind=kind if far is not None else None, **source),
                between=dict(real=between, model=100 * model / population, source=census_data.get("source"),
                             year=census_data.get("year"),
                             kind=census_data.get("kind", "national") if between is not None else None))


def pack_headers(folder, ids):
    return {pid: census.read(folder / f"{pid}.json") for pid in ids}


def reach_of(headers):
    curves = [h["gravity"] for h in headers.values()]
    # Never-joined islands have no cut to remove and keep their old curves.
    joined = [g for g in curves if g.get("joint")]
    reaches = {g.get("decay_km") if g.get("decay_pow") == 1 and not g.get("decay_flat_km")
               and g.get("border_factor", 1) == 1 else None for g in joined or curves}
    return reaches.pop() if len(reaches) == 1 else None


def uses_reach(headers, reach):
    return reach is not None and reach_of(headers) == reach


def measure(cc, root=ROOT, *, candidate=None, label="", binary=None, bands=None):
    ids, target, scope, card, bank = geography(cc, root)
    # Archived solves can retain only their report and trip bands. Their population
    # and gravity grid are unchanged from the live inputs.
    folder = (root if bands else candidate or root) / "data/packs"
    packs = stamps(folder, ids)
    headers = pack_headers(folder, ids)
    reach = borders.commute_reach(cc)
    packs_reach = reach if bands else reach_of(headers)
    report = candidate / "report.json" if candidate else None
    model = commuters(folder, ids, report if report and report.exists() else None)
    doc = census.read(bands) if bands else trip_bands(root, folder, ids, binary)
    pop = sum(h["totals"]["pop"] for h in headers.values())
    live = numbers(cc, doc, scope, card, target, pop, model, ids)
    axes = traits(cc, bank, headers, folder)
    if packs != stamps(folder, ids):
        raise ValueError(f"{cc}: packs changed during measurement")
    return dict(country=cc, name=card.get("area_name") or (bank["country"]["value"] if bank else cc),
                state="candidate" if candidate else "live", label=label, reach=reach, packs_reach=packs_reach,
                chosen=reach is not None and packs_reach == reach,
                measured=datetime.now(timezone.utc).isoformat(),
                packs=dict.fromkeys(ids) if bands else packs,
                live=live, traits=axes)


def country_stamps(root, only=None):
    result = {}
    countries = {r["country"]: [] for r in records(root) if r["state"] == "live"}
    registry = root / "app/src/game/registry.json"
    if registry.exists():
        for city in census.read(registry)["cities"]:
            if cc := city.get("country"):
                countries.setdefault(cc, []).append(city["id"])
    for cc, registered in countries.items():
        if only is not None and cc not in only:
            continue
        try:
            ids = geography(cc, root, window=True, ids=registered)[0]
            result[cc] = stamps(root / "data/packs", ids, window=True)
        except (Exception, SystemExit):
            # A persistent input error belongs to the freeze, not every job between freezes.
            result[cc] = None
    return result


def write_stamps(root, path, only=None):
    write_atomic(path, json.dumps(country_stamps(root, only)))


def settle(root, before, only=None):
    start = census.read(before)
    own = {cc for cc, packs in country_stamps(root, only).items() if start.get(cc) != packs}
    holds = measure_stale(root, only=own)
    return {"fit_measured": sorted(own), "fit_held_job": sorted(own & holds.keys())}


def held_words(rows):
    return {r["country"]: [describe(r, key) for key in why] for r in rows if (why := reasons(r))}


def measure_stale(root=ROOT, only=None, *, sim=None, target=None):
    rows = records(root)
    folder = root / "data/packs"
    measured, errors, stale = [], {}, []
    options = {}
    live = {r["country"]: r for r in rows if r["state"] == "live"}
    for cc in live if only is None else sorted(only):
        run_report.check_stop()
        try:
            # The window compares individual files, finer than the board's compact pack stamps.
            if only is None and not (row := live[cc]).get("error"):
                ids = geography(cc, root)[0]
                if row["packs"] == stamps(folder, ids):
                    reach = borders.commute_reach(cc)
                    if row.get("reach") != reach:
                        chosen = uses_reach(pack_headers(folder, ids), reach)
                        measured.append(dict(row, reach=reach, chosen=chosen))
                    continue
            stale.append(cc)
        except (Exception, SystemExit) as exc:
            errors[cc] = f"{cc}: {exc}"
    with progress.Progress("fit board measuring", total=len(stale)) as status:
        for cc in stale:
            run_report.check_stop()
            status.step(cc)
            try:
                if sim and not options:
                    options["binary"] = build_trip_bands(root, sim, target)
                measured.append(measure(cc, root, **options))
            except (Exception, SystemExit) as exc:
                errors[cc] = f"{cc}: {exc}"
    run_report.check_stop()
    if measured or errors or any(row.get("ranges") != ranges(row) or
                                 row.get("default_reach") != default_reach(row["country"])
                                 for row in rows):
        # Keep approvals made while trip_bands was running.
        with lock("registry", "fit board refresh", root=root):
            rows = records(root)
            for row in measured:
                update(rows, row)
            current = {r["country"]: r for r in rows if r["state"] == "live"}
            for cc, error in errors.items():
                if cc in current:
                    current[cc]["error"] = error
                else:
                    rows.append(dict(country=cc, state="live", name=cc, reach=borders.commute_reach(cc),
                                     measured=datetime.now(timezone.utc).isoformat(),
                                     chosen=False, live={}, traits={}, packs={}, accepted={}, error=error))
            save(root, rows)
    return held_words(rows)


def describe(row, key):
    if key not in row["live"]:
        return key
    names = {"trips": "trips per person", "far": "share over 10 km", "between": "commuters to another zone"}
    return f"{names.get(key, key)} {ratio(row, key):.2f}x"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    commands.add_parser("yes").add_argument("cc", type=str.upper)
    commands.add_parser("refresh")
    for name in ("stamps", "settle"):
        sub = commands.add_parser(name)
        sub.add_argument("--countries", type=lambda s: set(s.split(",")))
        if name == "stamps":
            sub.add_argument("path", type=Path)
        else:
            sub.add_argument("--before", type=Path, required=True)
    m = commands.add_parser("measure")
    m.add_argument("cc", nargs="+", type=str.upper)
    m.add_argument("--root", type=Path, help="candidate solve root")
    m.add_argument("--label", default="")
    m.add_argument("--binary", type=Path, help="already built trip_bands")
    m.add_argument("--bands", type=Path, help="archived candidate trip_bands JSON")
    args = parser.parse_args()
    if args.command == "stamps":
        return write_stamps(ROOT, args.path, args.countries)
    if args.command == "settle":
        print("RESULT " + json.dumps(settle(ROOT, args.before, args.countries)), flush=True)
        return
    if args.command == "refresh":
        print("RESULT " + json.dumps({"fit_held": sorted(measure_stale(ROOT))}), flush=True)
        return
    if args.command == "yes":
        import freeze
        with lock("registry", "fit board approval", root=ROOT):
            yes(args.cc, ROOT)
        if freeze.live_runs(ROOT) or is_held("packs", ROOT):
            print("Approved. The next freeze will include this approval.")
        else:
            freeze.freeze(ROOT, f"fit board yes {args.cc}")
        return
    if args.bands and (not args.root or not (args.root / "report.json").exists()):
        parser.error("--bands requires a candidate --root with report.json")
    for cc in args.cc:
        with lock("registry", "fit board measure", root=ROOT):
            rows = records()
            row = measure(cc, candidate=args.root, label=args.label, binary=args.binary, bands=args.bands)
            update(rows, row)
            save(ROOT, rows)
        print(cc, row["state"], {k: round(r, 3) if (r := ratio(row, k)) is not None else None
                                 for k in row["live"]}, flush=True)


if __name__ == "__main__":
    main()
