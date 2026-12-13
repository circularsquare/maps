"""Measure average-day trips and cross-zone commuting for tools/fitboard.

python pipeline/fit_board.py measure JP
python pipeline/fit_board.py measure IT --root STAGE --label "No cut"
python pipeline/fit_board.py yes IT
"""
import argparse
import csv
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import borders
import census_targets as census
from shared_lock import write_atomic
import simbin
import survey_targets as survey

ROOT = Path(__file__).resolve().parents[1]
BOARD = Path("tools/fitboard/fit.json")
BAR = .4


def records(root=ROOT):
    path = root / BOARD
    return census.read(path)["records"] if path.exists() else []


def save(root, rows):
    write_atomic(root / BOARD, json.dumps(dict(bar=BAR, records=rows), ensure_ascii=False,
                                          indent=2, allow_nan=False) + "\n")


def off(number):
    ratio = number["model"] / number["real"]
    return ratio < 1 - BAR or (not number["lower_bound"] and ratio > 1 + BAR)


def reasons(row):
    if row["state"] != "live":
        return []
    if row.get("error"):
        return [row["error"]]
    return [key for key, value in row["live"].items()
            if off(value) and not off(row["accepted"][key])]


def held(root=ROOT):
    return {r["country"]: why for r in records(root) if (why := reasons(r))}


def update(rows, row):
    old = next((r for r in rows if (r["country"], r["state"]) == (row["country"], row["state"])), None)
    if row["state"] == "live":
        row["accepted"] = old["accepted"] if old else row["live"]
        if not reasons(row):
            row["accepted"] = row["live"]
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
            row["accepted"] = row["live"]
            save(root, rows)
            return
    raise ValueError(f"no live measure for {cc}")


def geography(cc):
    target = census.load(cc)
    data = survey.load()
    first, = [r for r in data["targets"] if r["country"] == cc and not r.get("region")
              and r["scope"] != "international" and r["band"][0] == 0]
    scope = first["scope"]
    card = data["sources"][first["source"]]
    bank = next(r for r in census.read(census.RAW / "t562/worldbank_NY.GDP.PCAP.PP.KD.json")[1]
                if r["country"]["id"] == cc)
    area = card.get("area", target["area"])
    # Hand-built metros can have census flows but no plan units. Overseas territories
    # share a registry country with the mainland but have their own ISO3 codes.
    mapped = {pid for pair in target["pairs"] for pid in pair.split(">")}

    def inside(pid):
        if not area:
            return True
        units = census.pack_units(pid, bank["countryiso3code"])
        if not units:
            return pid in mapped and "area" not in card
        return all(u.startswith(tuple(area)) for u in units)

    ids = sorted(filter(inside, target["packs"]))
    if not ids:
        raise ValueError(f"{cc}: no packs in survey area")
    return ids, target, scope, card, bank


def stamps(folder, ids):
    def stamp(pid):
        files = [(folder / (pid + ext)).stat() for ext in (".json", ".bin", ".market.json")]
        return [sum(s.st_size for s in files), max(s.st_mtime_ns for s in files)]
    return {pid: stamp(pid) for pid in ids}


def traits(cc, bank, headers, folder):
    dense = total = 0
    for pid, h in headers.items():
        arrays = {a["name"]: a for a in h["arrays"]}

        def load(name, dtype):
            a = arrays[name]
            return np.fromfile(folder / f"{pid}.bin", dtype, count=a["count"], offset=a["offset"])

        zones = np.bincount(load("zone", np.uint32), weights=load("pop", np.float32))
        dense += zones[zones >= 1500 * (h["gravity"]["zone_m"] / 1000) ** 2].sum()
        total += zones.sum()
    with (census.RAW / "t562/eurostat_road_eqs_carhab.csv").open(encoding="utf-8") as f:
        cars = {int(r["TIME_PERIOD"]): float(r["OBS_VALUE"]) for r in csv.DictReader(f)
                if r["geo"].replace("UK", "GB") == cc and r["OBS_VALUE"]}
    year = min(cars, key=lambda y: abs(y - 2019), default=None)
    return dict(gdp=bank["value"], gdp_year=bank["date"], dense=dense / total,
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
    if any(len(m["commute_place"]) != len(m["commute_trips"]) for m in markets):
        raise ValueError("market commute places and counts have different lengths")
    places = {m["place"] for m in markets}
    return sum(t for m in markets for p, t in zip(m["commute_place"], m["commute_trips"])
               if p in places and p != m["place"])


def trip_bands(root, folder, ids, binary):
    exe = binary or simbin.exe(root, "trip_bands")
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
    tiles = survey.tiling(survey.rows(cc, scope, edges=edges, day=doc["day"]))
    split = [r["band"][0] for r in tiles].index(10)
    game = survey.counts(doc, cc)[scope]["per_resident"]["total"]
    real = [r["value"] for r in tiles]
    source = dict(source=card["name"], year=card["year"], lower_bound=False)
    return dict(trips=dict(real=sum(real), model=sum(game), **source),
                far=dict(real=sum(real[split:]) / sum(real), model=sum(game[edges.index(10):]) / sum(game), **source),
                between=dict(real=100 * census.between(cc, ids) / population, model=100 * model / population,
                             source=target["source"], year=target["year"], lower_bound=target.get("lower_bound", False)))


def measure(cc, root=ROOT, *, candidate=None, label="", binary=None, bands=None):
    ids, target, scope, card, bank = geography(cc)
    # Archived solves can retain only their report and trip bands. Their population
    # and gravity grid are unchanged from the live inputs.
    folder = (root if bands else candidate or root) / "data/packs"
    packs = stamps(folder, ids)
    headers = {pid: census.read(folder / f"{pid}.json") for pid in ids}
    reach = borders.commute_reach(cc)
    curves = [h["gravity"] for h in headers.values()]
    chosen = reach is not None and all(g.get("decay_km") == reach and g.get("decay_pow") == 1 for g in curves)
    if candidate and not bands and not chosen:
        raise ValueError(f"{cc}: candidate does not use the chosen reach of {reach} km")
    report = candidate / "report.json" if candidate else None
    model = commuters(folder, ids, report if report and report.exists() else None)
    doc = census.read(bands) if bands else trip_bands(root, folder, ids, binary)
    pop = sum(h["totals"]["pop"] for h in headers.values())
    live = numbers(cc, doc, scope, card, target, pop, model, ids)
    axes = traits(cc, bank, headers, folder)
    if packs != stamps(folder, ids):
        raise ValueError(f"{cc}: packs changed during measurement")
    return dict(country=cc, name=card.get("area_name", bank["country"]["value"]),
                state="candidate" if candidate else "live", label=label, reach=reach, chosen=chosen or bool(bands),
                measured=datetime.now(timezone.utc).isoformat(timespec="seconds"), packs={} if bands else packs,
                live=live, traits=axes)


def measure_stale(root=ROOT):
    rows = records(root)
    for row in rows:
        if row["state"] != "live":
            continue
        cc = row["country"]
        try:
            if (not row.get("error") and row.get("reach") == borders.commute_reach(cc)
                    and row["packs"] == stamps(root / "data/packs", geography(cc)[0])):
                continue
            update(rows, measure(cc, root))
        except (Exception, SystemExit) as exc:
            row["error"] = f"{cc}: {exc}"
        save(root, rows)
    return held(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    commands.add_parser("yes").add_argument("cc", type=str.upper)
    m = commands.add_parser("measure")
    m.add_argument("cc", nargs="+", type=str.upper)
    m.add_argument("--root", type=Path, help="candidate solve root")
    m.add_argument("--label", default="")
    m.add_argument("--binary", type=Path, help="already built trip_bands")
    m.add_argument("--bands", type=Path, help="archived candidate trip_bands JSON")
    args = parser.parse_args()
    if args.command == "yes":
        yes(args.cc)
        return
    if args.bands and (not args.root or not (args.root / "report.json").exists()):
        parser.error("--bands requires a candidate --root with report.json")
    rows = records()
    for cc in args.cc:
        row = measure(cc, candidate=args.root, label=args.label, binary=args.binary, bands=args.bands)
        update(rows, row)
        save(ROOT, rows)
        print(cc, row["state"], {k: round(v["model"] / v["real"], 3) for k, v in row["live"].items()}, flush=True)


if __name__ == "__main__":
    main()
