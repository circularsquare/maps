"""Every registered zone's names from its place list (`data/packs/<id>.places.json`, OSM via
places.py). Writes two files bundled with the app, beside the hand-edited zone-names.json, which this
never touches (docs/zones.md "Names"):

- app/src/game/zone-aliases.json ({zone id: [names]}, T-825): search aliases, the biggest cities and
  towns with their other names, so "The Hague" or "Den Haag" finds the zone holding it.
- app/src/game/zone-shown.json ({zone id: name}, T-8027): the everyday name a zone shows where that
  is not its registry name and no name is set by hand.

Rerun after a join adds zones or after editing zone-names.json (seconds):

    ..\\venv\\Scripts\\python.exe pipeline\\zone_aliases.py
"""
import json
import math
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shared_lock  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = ROOT / "app" / "src" / "game" / "registry.json"
PACKS = ROOT / "data" / "packs"
OUT = ROOT / "app" / "src" / "game" / "zone-aliases.json"
SHOWN = ROOT / "app" / "src" / "game" / "zone-shown.json"
HAND = ROOT / "app" / "src" / "game" / "zone-names.json"

KINDS = {"city", "town"}
MIN_POP = 20_000  # a town people would name a start after
MAX_PLACES = 6  # per zone, biggest first; keeps the bundled file about 60 bytes a zone
# OSM alt names that are jokes or vandalism rather than names anyone searches by
NOT_NAMES = {"Swiftkirchen"}
# A kind of authority, which no everyday name carries. County, parish, borough, Kreis and "X City"
# are left out: somewhere each is what people call the place (Kern County, Batangas City).
AUTHORITY = re.compile(r"\b(district|rayon|raion|rajon|okrug|municipality|municipal|resort town|city of|town of|governorate|oblast)\b", re.I)


def fold(s):
    s = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in s if not unicodedata.combining(ch)).casefold().strip()


def towns(zone_id):
    """The cities and towns of a zone's place list, rows as places.py writes them."""
    path = PACKS / f"{zone_id}.places.json"
    if not path.exists():
        return []
    f = shared_lock.read_json(path)
    return [p for p in f["places"] if f["kinds"][p[1]] in KINDS]


def other_names(row):
    return row[5] if len(row) > 5 and row[5] else []


def aliases(places, own_name):
    rows = sorted((p for p in places if p[4] >= MIN_POP), key=lambda p: -p[4])
    seen, out = {fold(own_name)}, []
    for p in rows[:MAX_PLACES]:
        for name in [p[0], *other_names(p)]:
            k = fold(name)
            if name in NOT_NAMES or not k or k in seen:
                continue
            seen.add(k)
            out.append(name)
    return out


def latin(name):
    """Whether every letter is Latin; modifier letters (the okina) count as punctuation."""
    letters = [ch for ch in name if ch.isalpha() and unicodedata.category(ch) != "Lm"]
    return bool(letters) and all("LATIN" in unicodedata.name(ch, "") for ch in letters)


def bare(raw):
    """A registry name without GHSL's bracketed second city and NUTS's suffixes."""
    s = re.sub(r"\s*\[[^\]]*\]", "", raw)
    s = re.sub(r"\s*\([^)]*\)\s*$", "", s)
    s = re.sub(r" CC\b", "", s)
    return re.sub(r"\s+", " ", s).strip() or raw


def shown_name(zone, places, kept=None):
    """The everyday name of one zone with no hand-set name. `kept`: the name the last run wrote."""
    raw = zone["name"]
    if not AUTHORITY.search(raw):
        return bare(raw)
    lon, lat = zone["center"]
    pulls = {}
    for p in places:
        name = next((n for n in [p[0], *other_names(p)] if latin(n)), None)
        if not name or p[4] <= 0:
            continue
        km = 111.2 * math.hypot((p[2] - lon) * math.cos(math.radians(lat)), p[3] - lat)
        pulls[name] = max(pulls.get(name, 0), p[4] / (10 + km))
    # a written name stays while its town does, so new populations alone never rename a zone
    if kept in pulls:
        return kept
    if pulls:
        return max(pulls, key=pulls.get)
    return re.sub(r"\s+", " ", AUTHORITY.sub("", bare(raw))).strip(" ,") or raw


def shown_names(cities, hand, kept, places):
    """(zone-shown.json's table, a line for every zone left its registry name by a clash).
    `places`: {zone id: rows}. No two zones of a country get the same name."""
    same = {}  # (country, name folded) -> [(written by the rule, zone, name)]
    for c in cities:
        name = hand.get(c["id"], {}).get("name")
        written = False
        if not name:
            name = shown_name(c, places.get(c["id"], []), kept.get(c["id"]))
            written = name != c["name"]
        same.setdefault((c.get("country"), fold(name)), []).append((written, c, name))
    table, clashes = {}, []
    for group in same.values():
        fixed = any(not written for written, _, _ in group)
        ranked = sorted((g for g in group if g[0]), key=lambda g: -(g[1].get("localTrips") or 0))
        for i, (_, c, name) in enumerate(ranked):
            if fixed or i:
                clashes.append(f"{c['id']}: {name!r} is taken in {c.get('country')}, so {c['name']!r} shows; set a name in zone-names.json")
            else:
                table[c["id"]] = name
    return {c["id"]: table[c["id"]] for c in cities if c["id"] in table}, clashes


def write_table(path, table):
    """A JSON object, one entry a line."""
    text = "{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}" for k, v in table.items()) + "\n}\n"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return len(text.encode())


def main():
    cities = json.loads(REGISTRY.read_text(encoding="utf-8"))["cities"]
    places = {c["id"]: towns(c["id"]) for c in cities}
    table = {c["id"]: a for c in cities if (a := aliases(places[c["id"]], c["name"]))}
    size = write_table(OUT, table)
    print(f"{len(table)} of {len(cities)} zones with aliases, {sum(map(len, table.values()))} names, {size:,} bytes -> {OUT}")
    hand = json.loads(HAND.read_text(encoding="utf-8"))
    kept = json.loads(SHOWN.read_text(encoding="utf-8")) if SHOWN.exists() else {}
    shown, clashes = shown_names(cities, hand, kept, places)
    write_table(SHOWN, shown)
    for line in clashes:
        print(line)
    print(f"{len(shown)} zones shown by an everyday name -> {SHOWN}")


if __name__ == "__main__":
    main()
