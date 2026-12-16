"""T-5976: the one reader of survey_targets.json, the survey figures every fit and check uses, stored once in
the game's trip (one-way legs per resident, all ages, the average day of the year, straight-line km, one scope).

    python pipeline/survey_targets.py compare <trip_bands.json> --country JP --scope domestic

`rows()` refuses a row that doesn't count what its caller counts, naming the row and the field, so no
caller converts a survey figure where it uses it. `pairs()` (T-5960) does the same for counts between two places,
hand rows and pair sets' rows alike (`every_pair`), and refuses a row of fewer modes as an anchor. `compare` reads `trip_bands --json` output; it exits 1
when the game is under a floor.

T-6742: long trips by purpose. `rows(..., purpose=...)` gives the rows of one purpose (`by_purpose`), and without a
purpose the all-purpose rows (`targets`) as before; `shares()` gives the sources that publish only each purpose's
share of their trips. A purpose key is one of PURPOSES, or several joined by "+" where a survey's category holds
them together; a share's key may also name "other" (trips of no long-trip purpose, such as study)."""
import argparse
import json
import sys
from pathlib import Path

FILE = Path(__file__).with_name("survey_targets.json")
SCOPES = ("domestic", "international", "both")
PURPOSES = ("social", "business", "tourism", "outings")


class Mismatch(ValueError):
    """A caller asked for survey rows that count something other than its own figure."""


def load(path=FILE):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def label(r):
    lo, hi = r["band"]
    return f'{r["id"]} ({r["source"]}, {lo:g}{"+" if hi is None else f"-{hi:g}"} km)'


def purpose_key(key, extra=()):
    """`key` when it names purposes of PURPOSES (and `extra`) joined by "+" in that order, else ValueError."""
    names = PURPOSES + tuple(extra)
    parts = key.split("+")
    if not all(p in names for p in parts) or parts != sorted(set(parts), key=names.index):
        raise ValueError(f"purpose {key!r} is not one of {names}, or several of them joined by '+' in that order")
    return key


def rows(country, scope, *, edges, modes="all", day="average", region=None, by_dest=False, purpose=None, data=None):
    """The rows for one country (and region; None is the whole country) in the caller's scope.

    `edges` are the caller's band edges, None last for an open top band; a row's band must be a run of
    whole caller bands. A row whose modes differ from the caller's may only be a floor, and only of a
    caller counting all of its modes. A row of one destination (`dest`) needs a caller split by
    destination (`by_dest`). `purpose` (a key, see purpose_key) picks the rows of that purpose; None,
    the rows of every purpose together."""
    if day != "average":
        raise Mismatch(f"day: every survey row is the average day of the year, the caller counts {day}")
    if scope not in SCOPES:
        raise ValueError(f"scope {scope!r} is not one of {SCOPES}")
    key = None if purpose is None else purpose_key(purpose)
    data = data or load()
    pool = data["targets"] if key is None else [r for r in data.get("by_purpose", []) if r["purpose"] == key]
    mine = [r for r in pool if r["country"] == country and r.get("region") == region]
    out = [r for r in mine if r["scope"] == scope]
    where = country + (f" region {region}" if region else "") + (f" {purpose}" if purpose else "")
    if not out:
        held = "; ".join(f'{label(r)} is {r["scope"]}' for r in mine)
        raise Mismatch(f"scope: no {where} rows in scope {scope}" + (f" ({held})" if held else ""))
    for r in out:
        lo, hi = r["band"]
        if lo not in edges or hi not in edges:
            raise Mismatch(f"band: {label(r)} is not a run of the caller's bands, edges {edges}")
        if r["modes"] != modes and not (r["bound"] == "floor" and within_modes(r["modes"], modes)):
            raise Mismatch(f'modes: {label(r)} counts {r["modes"]}, the caller {modes}; only a floor of fewer modes may differ')
        if "dest" in r and not by_dest:
            raise Mismatch(f'dest: {label(r)} counts trips to {r["dest"]} only, the caller all destinations')
    return out


def shares(country, scope, *, data=None):
    """T-6742: one country's share rows in the caller's scope, each a source's trips split by purpose: `shares` maps a
    purpose key to its share, the shares summing to 1. They have no rate, so they check a split, never a level.
    Refuses a scope the country has no share rows in, naming the scopes it has, as `rows()` does."""
    if scope not in SCOPES:
        raise ValueError(f"scope {scope!r} is not one of {SCOPES}")
    data = data or load()
    mine = [r for r in data.get("purpose_shares", []) if r["country"] == country]
    out = [r for r in mine if r["scope"] == scope]
    if not out:
        held = "; ".join(f'{r["id"]} is {r["scope"]}' for r in mine)
        raise Mismatch(f"scope: no {country} share rows in scope {scope}" + (f" ({held})" if held else ""))
    return out


def regions(country, *, data=None):
    data = data or load()
    for r in data["targets"]:
        if r["country"] == country and r.get("region") and r["band"][0] == 0:
            yield r["region"], r["scope"], data["sources"][r["source"]]


def tiling(rows):
    """Select a single chain from zero to the open top, preferring complete counts to floors, from one survey: the
    source of the row at zero (another survey's band row is a floor beside the chain, never a link of it)."""
    starts = {r["source"] for r in rows if r["band"][0] == 0}
    if len(starts) != 1:
        raise Mismatch(f"tiling at 0 km: expected one survey, got {sorted(starts)}")
    rows = [r for r in rows if r["source"] in starts]
    tiles = []
    edge = 0
    while edge is not None:
        options = [r for r in rows if r["band"][0] == edge]
        choices = [r for r in options if r["bound"] == "within"] or options
        if len(choices) != 1:
            raise Mismatch(f"tiling at {edge} km: expected one band, got {[r['id'] for r in choices]}")
        row, = choices
        end = row["band"][1]
        if end is not None and end <= edge:
            raise Mismatch(f"tiling: invalid band {row['band']}")
        tiles.append(row)
        edge = end
    return tiles


PAIR_SCOPES = ("domestic", "international")


def pair_label(r):
    ends = " - ".join("+".join(e) for e in r["places"])
    return f'{r["id"]} ({", ".join(r["source"])}, {ends})'


def every_pair(data=None):
    """Every pair row: the hand rows, then each pair set's rows with the set's card, scope, modes and purposes
    (a set's file is written by pipeline/pair_counts.py). Ids are unique across both."""
    data = data or load()
    out = list(data.get("pairs", []))
    for s in data.get("pair_sets", []):
        doc = json.loads((FILE.parent / s["file"]).read_text(encoding="utf-8"))
        if doc["set"] != s["id"]:
            raise ValueError(f"pair set {s['id']}: its file {s['file']} holds set {doc['set']}")
        out += [{**r, "source": [s["source"]], "scope": s["scope"], "modes": s["modes"], "purposes": s["purposes"],
                 "bound": "floor", "set": s["id"]} for r in doc["rows"]]
    seen = set()
    for r in out:
        if r["id"] in seen:
            raise ValueError(f"pair row id {r['id']} twice")
        seen.add(r["id"])
    return out


def pairs(scope, *, anchor=False, ids=None, modes="all", day="average", data=None):
    """T-5960: the pair rows in the caller's scope (trips a day between two places, both ways), every one a floor.

    A row whose modes differ from the caller's may only be a floor of a caller counting all of its modes, as in
    `rows()`. `anchor`: the caller sets a knob on these rows (the least value meeting them), so each must count
    every mode; a row of fewer modes is refused, naming it: it stays a floor the fit reports. `ids` picks rows by id."""
    if day != "average":
        raise Mismatch(f"day: every pair row is the average day of the year, the caller counts {day}")
    if scope not in PAIR_SCOPES:
        raise ValueError(f"scope {scope!r} is not one of {PAIR_SCOPES}")
    every = every_pair(data)
    if ids is not None:
        unknown = sorted(set(ids) - {r["id"] for r in every})
        if unknown:
            raise ValueError(f"no pair rows {unknown}")
        every = [r for r in every if r["id"] in ids]
    out = [r for r in every if r["scope"] == scope]
    if ids is not None and len(out) != len(every):
        held = "; ".join(f'{pair_label(r)} is {r["scope"]}' for r in every if r["scope"] != scope)
        raise Mismatch(f"scope: the caller counts {scope} trips ({held})")
    for r in out:
        if anchor and (r["modes"] != "all" or modes != "all"):
            raise Mismatch(f'anchor: {pair_label(r)} counts {r["modes"]}; only a row of all modes anchors a fit, a row of fewer is a floor')
        if r["modes"] != modes and not (r["bound"] == "floor" and within_modes(r["modes"], modes)):
            raise Mismatch(f'modes: {pair_label(r)} counts {r["modes"]}, the caller {modes}; only a floor of fewer modes may differ')
    return out


def within_modes(row, caller):
    """Whether every mode a row counts is one the caller counts too."""
    return caller == "all" or (row != "all" and set(row) <= set(caller))


def edges_of(names):
    """trip_bands' band names ("0-2" ... "300+") as edges, None for the open top."""
    out = [float(names[0].split("-")[0])]
    for n in names:
        lo, _, hi = n.rstrip("+").partition("-")
        if float(lo) != out[-1]:
            raise ValueError(f"band {n} does not start where the one before it ends")
        out.append(float(hi) if hi else None)
    return out


def counts(doc, country):
    """The one count in a trip_bands file: its combined block, or its only pack."""
    others = sorted({p["country"] for p in doc["packs"]} - {country})
    if others:
        raise Mismatch(f"country: the trip_bands file holds packs of {others}, the compare is {country}")
    return doc["combined"] if len(doc["packs"]) > 1 else doc["packs"][0]


def compare(doc, country, scope, data=None, out=print):
    """Game against survey per row; True when every floor holds. Elsewhere (trips to unzoned cells, split
    by destination country with `trip_bands --country-parts`) has no band: a row of every distance adds
    its scope's elsewhere to the game figure, any other row prints it as its own `no band` line. Every
    row then prints what the split leaves out, each on its own line: `over-counted` (countries whose
    places draw more than the world field sends there, named) and `no country`."""
    edges = edges_of(doc["bands"])
    pk = counts(doc, country)
    game = pk[scope]["per_resident"]["total"]
    elsewhere = pk[scope]["totals_per_resident"]["elsewhere"]
    both = pk["both"]["totals_per_resident"]
    # (0.0 minus, not unary minus: a short of 0.0 would print as -0.00000)
    over, unknown = 0.0 - both["elsewhere_short"], both["elsewhere_unknown"]
    over_by = ", ".join(f"{c} {-v:.5f}" for c, v in sorted(pk["elsewhere_short_by_country"].items(), key=lambda e: e[1]))
    ok = True
    for r in rows(country, scope, edges=edges, day=doc["day"], data=data):
        lo, hi = r["band"]
        g = sum(game[edges.index(lo):edges.index(hi)])
        every = lo == edges[0] and hi is None
        if every:
            g += elsewhere
        v = r["value"]
        verdict = ""
        if r["bound"] == "floor":
            verdict = "floor pass" if g >= v else "floor FAIL"
            ok = ok and g >= v
        out(f"{label(r):<44} game {g:.5f}  survey {v:.5f}  ratio {g / v:.2f}  {verdict}".rstrip())
        share = lambda x: f"{x / g:.1%} of the game figure" if g > 0 else "the game figure is 0"
        if not every:
            out(f"{'':<44} no band {elsewhere:.5f} elsewhere, {share(elsewhere)}")
        out(f"{'':<44} over-counted {over:.5f} elsewhere, {share(over)}" + (f" ({over_by})" if over_by else ""))
        out(f"{'':<44} no country {unknown:.5f} elsewhere, {share(unknown)}")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare", help="game (trip_bands --json) against the survey rows")
    c.add_argument("trip_bands_json")
    c.add_argument("--country", required=True)
    c.add_argument("--scope", required=True, choices=SCOPES)
    a = ap.parse_args(argv)
    doc = json.loads(Path(a.trip_bands_json).read_text(encoding="utf-8"))
    return 0 if compare(doc, a.country, a.scope) else 1


if __name__ == "__main__":
    sys.exit(main())
