"""Language for Iran's provinces, counties, districts and level-4 parts -> countries/iran/composition.json.

Two sources, both used as references (README "Language pies"):

  * The Atlas of the Languages of Iran (ALI; Anonby, Taheri-Ardali et al., Geomatics and
    Cartographic Research Centre, Carleton University; iranatlas.net, "Materials are under
    copyright"). Its public CouchDB holds, for every settlement of the provinces it has
    surveyed, the 2016 (or 2011) census population and the share of its people speaking each
    language variety: field researchers' estimates (2014-2024), not counts. Fetched once with
    --fetch into data/iran/raw/ali/.
  * maps/languagedots' Iran figure (READ-ONLY; its record is sources/ir.md): World Values
    Survey 2005 and 2020, language at home, about 4,200 adults pooled per province.

Method, per district (level 3). Each ALI settlement with a language distribution is placed in
a district: settlements in ALI's newer schema by their 1395 census codes (province + county +
district, as helper1m's bakhsh_units.csv holds them), the rest by their point in helper1m's
district polygons, and the ones with neither by their 1390 census code through carry_1390.csv.
A settlement's "mixed" and "unknown" shares, and its varieties ALI could not name, count as
not covered. A district's covered fraction is its covered settlement people over its own
census population of the same year, capped at 1. Its pie is, on its 2016 population:
covered fraction x ALI's mix of the district + the rest x its province's WVS shares. So
provinces ALI has surveyed move off WVS; the others stay on it.

ALI's varieties are grouped into helper1m's language groups (VARIETY below). Persian-type
local varieties (Bandari, Bushehri, Dashtestani, Dehkordi, the Isfahan and Kashan Persian
dialects, Larestani) count as Persian, as WVS respondents filed them. Luri and Bakhtiari are
one group, as in WVS. Southern Kurdish (Kalhuri, Ilami and the other Kermanshah and Ilam
varieties) joins WVS's undivided Kurdish; Central Kurdish (Sorani) gets its own group; Laki
and Hawrami (Gorani) get groups of their own here, since languagedots has no node for them.

Level 4: a district's whole unit (code-00) copies its pie; the parts of a split district each
get the district's pie on their 2016 population.

    C:\\Python39\\python.exe helper1m\\scripts\\iran\\language.py [--fetch]
"""
import argparse
import json
import re
import sys
import time
import unicodedata
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import language_common as lc  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

POP_2016 = 79_926_270          # languagedots' countries/ir.py, the 1395 census total
YEAR = "2016"

RAW = lc.HELPER / "data" / "iran" / "raw" / "ali"
DATA = lc.HELPER / "data" / "iran"
ALI_FIND = "https://iranatlas.net/db/_find"
P1, P2 = "populated_place", "iranatlas_populated_place2"

IR = "indoeuropean.iranian"
PERSIAN, LURI, KURD = f"{IR}.persian", f"{IR}.luri", f"{IR}.kurdish"
KURD_C, KURD_N = f"{IR}.kurdish.central", f"{IR}.kurdish.northern"
GILAKI, TALYSH = f"{IR}.gilaki", f"{IR}.talysh"
AZ, ARABIC, BALOCHI = "turkic.azerbaijani", "afroasiatic.arabic", f"{IR}.balochi"
LAKI, HAWRAMI = "laki", "hawrami"          # helper1m groups: no languagedots node
OTHER = "other"
NOT_COVERED = None

# ALI variety (name_roman, accents folded) -> group. Every variety the atlas uses must be here.
VARIETY = {}
for names, key in [
    # Persian and Persian-type local varieties
    ("standard type persian|tehrani type persian|persian|persian fars province type|"
     "esfahan persian group|esfahani|kashan area persian|sedeh persian group|falavarjuni group|"
     "khuzestani persian|hemedani|hamadan province persian|kermashani persian|nejebbadi|"
     "ghomshei|lenjani|mobarakei|golpayeguni|tiruni|semiromi|varnosfaderani|dehi of kashan|"
     "biyabanak persian|kupai|taghuni|shushtari|desfili|bebehoni|dehkordi|urban charmahali|"
     "rural charmahali|ghahfarrokhi|urjeni|jidi|judeo-hamadani|judeo-borujerdi|"
     # Hormozgan and Bushehr coast and islands
     "banderi of bandar abbas|minowi|keshmi|rudoni|fini|khamiri|buchiri|gawdei|ruydari|dashtini|"
     "rukhonei|hormuzi|gavbandi|faramarzi|kerman rudbari|banzarki|kemeshki|koshkonari|jansi|"
     "chahvazi|rariki|glangli|heshnizi|hormozgan pahlavani|kahnuji|bastaki|"
     "dashtesuni|genavei|bushehri|kanguni|tangesiri|jami|bardesuni|khormuji|dilomi|dashtiyati|"
     "bordekhuni|khenesiri|khayizi|ahrami|"
     # Larestani (Achomi), filed as Persian in WVS
     "ashomi|evazi|lari|lamerdi|ashkanuni", PERSIAN),
    # Luri and Bakhtiari
    ("bakhtiari|northern lori|southern lori|boyerahmadi|lori-bakhtiari of esfahan province|bahmei|"
     "silakhori|tayyebi|bauyi|tsorumi|doshmanziyari|dehyashti|bala gerevei|vuriyerdi|gapelei|"
     "borborudi|menjoi|rumezi|qanavati|amlei", LURI),
    ("laki of lorestan|laki|kermashani laki", LAKI),
    ("central kurdish", KURD_C),
    ("northern kurdish", KURD_N),
    ("southern kurdish|kalhuri|kurdali|malegshay|elami|kermashani kurdish|khezeli of aseman abad|"
     "khezeli of karazan|chardaweli|bayray|arkawazi|sherwani|hinimini|zanganay|shuhani", KURD),
    ("horami|gorani", HAWRAMI),
    ("western gilaki|eastern gilaki|galesh gilaki|rubar gilaki|rubari|central caspian", GILAKI),
    ("central taleshi|southern taleshi|northern taleshi|north-central taleshi", TALYSH),
    ("turkic|esfahan province turkic|ghashghai", AZ),
    ("khuzestani arabic|arabic|gulf arabic|mesopotamian arabic|rudbar arabic|shihhi arabic", ARABIC),
    ("southern balochi|koroshi", BALOCHI),
    ("armenian", "indoeuropean.armenian"),
    ("aramaic", "afroasiatic.aramaic"),
    ("neo-mandaic", "afroasiatic.aramaic.mandaic"),
    ("hazaragi", f"{IR}.persian.hazaragi"),
    # Central Plateau and other small languages, Bashkardi-area varieties, Kholosi, Georgian
    ("raji|rudashti|gazi|naini|natanzi|gargui of esfahan|gargui of zavvareh|meyma group|"
     "borzavand group|ardestan group|biyabanaki group|anaraki|tudeshki|khunsari persian|"
     "central tati|jirandeh group|marzi gal|molki gal|korta|shahrichi|jashk shahrichi|kholosi|"
     "phereydnuli georgian|batui", OTHER),
    ("mixed|unknown|uninhabited", NOT_COVERED),
]:
    for n in names.split("|"):
        VARIETY[n] = key

EXTRA = {   # key: (name, title, colour; language_colors.csv wins if it has the key)
    LAKI: ("Laki", "Laki, from the Atlas of the Languages of Iran (Lorestan, Ilam, Hamadan, "
                   "Kermanshah); outside the atlas's provinces the survey has no Laki answer",
           "#9b7bb0"),
    HAWRAMI: ("Hawrami (Gorani)", "Hawrami and Gorani, from the Atlas of the Languages of Iran "
                                  "(Kurdistan and Kermanshah)", "#5f9e8f"),
}
NAMES = {KURD: "Kurdish (Southern, or not specified)", KURD_C: "Central Kurdish (Sorani)"}
ATLAS = "Atlas of the Languages of Iran estimates where it has surveyed, World Values Survey elsewhere"
TITLES = {
    PERSIAN: f"Persian, with Persian-type local varieties (Bandari, Bushehri, Dehkordi, "
             f"Larestani and others). {ATLAS}",
    AZ: f"Azerbaijani, with Iran's other Turkic languages such as Qashqai. {ATLAS}",
    KURD: "Kurdish: Southern Kurdish (Kalhuri, Ilami and others) where the atlas has surveyed; "
          "the survey's single 'Kurdish' answer elsewhere",
    KURD_C: "Central Kurdish (Sorani), from the Atlas of the Languages of Iran (Kurdistan, "
            "Kermanshah); outside them it is inside 'Kurdish'",
    LURI: f"Luri and Bakhtiari, one group. {ATLAS}",
    "other": "Languages too small for a colour of their own, and the survey's bare 'other' "
             "(half of Golestan, where Turkmen was not on the 2020 card)",
}


def fold(s):
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s.lower().replace("ē", "e").replace("ō", "o")).strip()


# ---------------------------------------------------------------------------- fetch

def _find(selector, fields, page=2000):
    docs, bookmark = [], None
    while True:
        body = {"selector": selector, "fields": fields, "limit": page}
        if bookmark:
            body["bookmark"] = bookmark
        req = urllib.request.Request(ALI_FIND, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json",
                                              "User-Agent": "Mozilla/5.0"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    res = json.load(r)
                break
            except Exception as e:  # noqa: BLE001
                if attempt == 3:
                    raise
                lc.log(f"ALI: {e}; retrying")
                time.sleep(10)
        got = res.get("docs", [])
        docs += got
        bookmark = res.get("bookmark")
        if len(got) < page:
            return docs


def fetch_ali():
    """ALI's public CouchDB (Mango _find with a field list): language varieties, and every place
    in its two place schemas with its language distribution, population, codes and point."""
    RAW.mkdir(parents=True, exist_ok=True)
    v = _find({"nunaliit_schema": "language_variety"},
              ["_id", "language_variety.name_roman", "language_variety.type",
               "language_variety.ethnologue_code", "language_variety.name_persian"])
    lc.log(f"ALI: {len(v)} language varieties")
    f2 = [f"{P2}.{k}" for k in ("language_distribution", "population_2016", "population_2011",
                                "hierarchy_code_2016", "province_code_2016",
                                "shahrestan_code_2016", "bakhsh_code_2016", "dehestan_code_2016",
                                "city_code_2016", "settlement_code_2016", "ShahrTop_2016",
                                "province_roman_2016", "shahrestan_roman_2016",
                                "settlement_roman_2016", "language_distribution_source")]
    p2 = _find({"nunaliit_schema": P2}, ["_id", "nunaliit_geom.wkt"] + f2)
    lc.log(f"ALI: {len(p2):,} places in {P2}")
    f1 = [f"{P1}.{k}" for k in ("language_distribution", "population", "census_2011_unique_ID",
                                "province_roman", "shahrestan_roman", "settlement_roman",
                                "city_roman", "language_distribution_source")]
    p1 = _find({"nunaliit_schema": P1}, ["_id", "nunaliit_geom.wkt", "nunaliit_layers"] + f1)
    lc.log(f"ALI: {len(p1):,} places in {P1}")
    for name, data in (("varieties", v), ("places2", p2), ("places1", p1)):
        path = RAW / f"{name}.json"
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        lc.log(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


# ---------------------------------------------------------------------------- ALI settlements

def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def _pad(x, n):
    if x in (None, ""):
        return None
    s = str(x).strip()
    if not s.isdigit():
        return None
    return s.zfill(n)


def ali_settlements():
    """One row per settlement with a language distribution: id, schema, year of its population,
    population, point (lon, lat or None), codes, {group: share of its people}."""
    var = {d["_id"]: d.get("language_variety", {}) for d in
           json.loads((RAW / "varieties.json").read_text("utf-8"))}
    unmapped = {}
    rows = []

    def shares(ld, pop):
        out = {}
        for x in ld:
            name = fold(var.get(x.get("doc"), {}).get("name_roman"))
            if name not in VARIETY:
                unmapped[name] = unmapped.get(name, 0) + pop * _num(x.get("percent")) / 100
                continue
            key = VARIETY[name]
            if key is NOT_COVERED:
                continue
            out[key] = out.get(key, 0.0) + _num(x.get("percent")) / 100
        return out

    def point(d):
        wkt = (d.get("nunaliit_geom") or {}).get("wkt") or ""
        m = re.search(r"(-?\d+\.?\d*)\s+(-?\d+\.?\d*)", wkt)
        return (float(m.group(1)), float(m.group(2))) if m else None

    for d in json.loads((RAW / "places2.json").read_text("utf-8")):
        a = d.get(P2) or {}
        ld = a.get("language_distribution") or []
        if not ld:
            continue
        hier = str(a.get("hierarchy_code_2016") or "")
        if hier not in ("5", "6", "8"):
            continue           # province/county/district/dehestan totals
        # ShahrTop is filled on Lorestan's two zoned cities (Khorramabad, Borujerd), on their
        # total rows; the atlas has no zone rows with a distribution, so nothing counts twice.
        pop = _num(a.get("population_2016"))
        rows.append({"id": d["_id"], "schema": 2, "year": "2016", "pop": pop, "pt": point(d),
                     "ost": _pad(a.get("province_code_2016"), 2),
                     "cty": _pad(a.get("shahrestan_code_2016"), 2),
                     "bkh": _pad(a.get("bakhsh_code_2016"), 2), "c90": None,
                     "sh": shares(ld, pop)})
    for d in json.loads((RAW / "places1.json").read_text("utf-8")):
        a = d.get(P1) or {}
        ld = a.get("language_distribution") or []
        if not ld:
            continue
        pop = _num(a.get("population"))
        rows.append({"id": d["_id"], "schema": 1, "year": None, "pop": pop, "pt": point(d),
                     "ost": None, "cty": None, "bkh": None,
                     "c90": (str(a.get("census_2011_unique_ID") or "").strip() or None),
                     "sh": shares(ld, pop)})
    if unmapped:
        big = sorted(unmapped.items(), key=lambda kv: -kv[1])
        sys.exit("ALI varieties not in VARIETY: " + ", ".join(f"{k!r} ({v:,.0f})" for k, v in big))
    return rows


# ---------------------------------------------------------------------------- placing

def place(rows, comp):
    """Give every settlement a level-3 code: 1395 codes, else point, else 1390 code."""
    import geopandas as gpd
    units = pd.read_csv(DATA / "bakhsh_units.csv", dtype=str)
    by_sci = {}
    for r in units.itertuples():
        for c in re.findall(r"\d{6}", r.sci_districts):
            by_sci[c] = r.code
    how = {"code": 0, "point": 0, "1390": 0, "none": 0}
    for r in rows:
        r["d"] = None
        if r["ost"] and r["cty"] and r["bkh"]:
            r["d"] = by_sci.get(r["ost"] + r["cty"] + r["bkh"])
            if r["d"]:
                how["code"] += 1

    todo = [r for r in rows if r["pt"]]
    adm3 = gpd.read_file(lc.HELPER / "countries" / "iran" / "adm3.geojson")[["code", "geometry"]]
    if todo:
        pts = gpd.GeoDataFrame({"i": range(len(todo))},
                               geometry=gpd.points_from_xy([r["pt"][0] for r in todo],
                                                           [r["pt"][1] for r in todo]), crs=4326)
        j = gpd.sjoin(pts, adm3, how="left", predicate="within")
        j = j[~j.index.duplicated()]
        miss = j["code"].isna()
        if miss.any():
            near = gpd.sjoin_nearest(pts[miss.values].to_crs(32639), adm3.to_crs(32639),
                                     how="left", max_distance=5_000)
            near = near[~near.index.duplicated()]
            j.loc[near.index, "code"] = near["code"]
        for i, code in zip(j["i"], j["code"]):
            if isinstance(code, str):
                todo[i]["d_pt"] = code
        both = [r for r in rows if r["d"] and r.get("d_pt")]
        same_d = sum(r["pop"] for r in both if r["d"] == r["d_pt"])
        same_c = sum(r["pop"] for r in both if r["d"][:8] == r["d_pt"][:8])
        tot = sum(r["pop"] for r in both) or 1
        lc.log(f"settlements with both codes and a point: {len(both):,}; same district "
               f"{same_d / tot:.1%} of their people, same county {same_c / tot:.1%}")
        for r in rows:
            if r["d"] is None and r.get("d_pt"):
                r["d"] = r["d_pt"]
                how["point"] += 1

    # 1390 code: province + county + district of 1390 -> the 1395 district most of its people
    # went to (carry_1390.csv, helper1m's own carry of the 2011 census).
    carry = pd.read_csv(DATA / "carry_1390.csv", dtype=str)
    best = {}
    for r in carry.itertuples():
        key = (r.ost, r.cty90, r.bkh90)
        p = _num(r.pop1390)
        for part in re.split(r"[;| ,]+", str(r._8)):
            if ":" not in part:
                continue
            cb, w = part.split(":")
            best.setdefault(key, {})
            best[key][cb] = best[key].get(cb, 0) + p * _num(w)
    sci_of = {}
    for r in units.itertuples():
        for c in re.findall(r"\d{6}", r.sci_districts):
            sci_of[(c[:2], c[2:4] + "-" + c[4:6])] = r.code
    for r in rows:
        if r["d"] is None and r["c90"] and len(r["c90"]) >= 6:
            c = r["c90"]
            tgt = best.get((c[:2], c[2:4], c[4:6]))
            if tgt:
                cb = max(tgt, key=tgt.get)
                r["d"] = sci_of.get((c[:2], cb))
                if r["d"]:
                    how["1390"] += 1
        if r["d"] is None:
            how["none"] += 1
    lc.log("ALI settlements placed: " + ", ".join(f"{k} {v:,}" for k, v in how.items()))
    unplaced = sum(r["pop"] for r in rows if r["d"] is None)
    lc.log(f"  {unplaced:,.0f} people in settlements that could not be placed (dropped)")
    return [r for r in rows if r["d"]]


# ---------------------------------------------------------------------------- build

def largest_remainder(values, total):
    values = np.asarray(values, dtype=float)
    if total <= 0 or values.sum() <= 0:
        return np.zeros(len(values), dtype=np.int64)
    exact = values / values.sum() * total
    base = np.floor(exact).astype(np.int64)
    left = int(total - base.sum())
    if left > 0:
        base[np.argsort(-(exact - base))[:left]] += 1
    return base


def wvs_shares(comp):
    ir2020 = lc.ld_module("ir2020")
    df = pd.read_csv(lc.LD_NORM / "ir.csv")
    if df["geo_id"].nunique() != 31 or int(df["count"].sum()) != POP_2016:
        sys.exit(f"ir.csv: {df['geo_id'].nunique()} provinces, {df['count'].sum():,} people; "
                 f"expected 31 and {POP_2016:,}")
    code = {p["name"]: c for c, p in comp.feat[1].items()}
    if set(df["geo_id"]) != set(code):
        sys.exit(f"province names differ: {sorted(set(df['geo_id']) ^ set(code))}")
    out = {}
    for r in df.itertuples():
        node = ir2020.resolve(r.source_category)
        if node:
            d = out.setdefault(code[r.geo_id], {})
            d[node] = d.get(node, 0) + int(r.count)
    for c, d in out.items():
        t = sum(d.values())
        out[c] = {k: v / t for k, v in d.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true", help="refetch the atlas's places")
    ap.add_argument("--verbose", action="store_true", help="list poorly covered districts")
    args = ap.parse_args()
    if args.fetch or not (RAW / "places2.json").exists():
        fetch_ali()

    comp = lc.Composition("iran")
    wvs = wvs_shares(comp)
    d3 = comp.feat[3]
    rows = place(ali_settlements(), comp)

    # Which census year is schema 1's population? Compare per district with 2011 and 2016.
    s1 = {}
    for r in rows:
        if r["schema"] == 1:
            s1[r["d"]] = s1.get(r["d"], 0) + r["pop"]
    tot = sum(s1.values())
    p11 = sum(d3[c]["populations"]["2011"] for c in s1)
    p16 = sum(d3[c]["populations"]["2016"] for c in s1)
    yr1 = "2011" if abs(tot / p11 - 1) < abs(tot / p16 - 1) else "2016"
    lc.log(f"older-schema settlements: {tot:,.0f} people in {len(s1)} districts holding "
           f"{p11:,} (2011) / {p16:,} (2016): read as {yr1}")
    for r in rows:
        if r["schema"] == 1:
            r["year"] = yr1

    # Per district: covered fraction and ALI's mix.
    cov, mix = {}, {}
    for r in rows:
        named = sum(r["sh"].values())
        if named <= 0 or r["pop"] <= 0:
            continue
        dp = d3[r["d"]]["populations"][r["year"]] or 0
        if dp <= 0:
            continue
        cov[r["d"]] = cov.get(r["d"], 0.0) + r["pop"] * named / dp
        m = mix.setdefault(r["d"], {})
        for k, s in r["sh"].items():
            m[k] = m.get(k, 0.0) + r["pop"] * s
    over = sorted((v, c) for c, v in cov.items() if v > 1.05)
    if over:
        lc.log(f"{len(over)} districts read over 105% covered (capped at 100%); highest: "
               + ", ".join(f"{d3[c]['name']} {v:.2f}" for v, c in over[-5:]))

    covered_people = 0
    for code, p in d3.items():
        pop = int(p["populations"][YEAR])
        prov = code[:5]
        c = min(cov.get(code, 0.0), 1.0)
        pie = {k: (1 - c) * s for k, s in wvs[prov].items()}
        if c > 0:
            m = mix[code]
            t = sum(m.values())
            for k, v in m.items():
                pie[k] = pie.get(k, 0.0) + c * v / t
        covered_people += c * pop
        keys = sorted(pie)
        counts = largest_remainder([pie[k] for k in keys], pop)
        district_pie = {k: int(n) for k, n in zip(keys, counts) if n}
        p["_pie"] = district_pie
    lc.log(f"atlas covers {covered_people:,.0f} of {POP_2016:,} people "
           f"({covered_people / POP_2016:.1%}); the rest is on WVS province shares")

    # Level 4 rows from the district pies.
    d4 = comp.feat[4]
    kids = {}
    for c, p in d4.items():
        kids.setdefault(p["parent_code"], []).append(c)
    if set(kids) != set(d3):
        sys.exit(f"level-4 parents differ from level 3: {sorted(set(kids) ^ set(d3))[:10]}")
    for dist, parts in kids.items():
        pie = d3[dist]["_pie"]
        if len(parts) == 1:
            for k, v in pie.items():
                comp.add(4, parts[0], k, v)
            continue
        ppop = np.array([d4[c]["populations"][YEAR] for c in parts], dtype=float)
        for k, v in pie.items():
            for c, n in zip(parts, largest_remainder(ppop, v)):
                comp.add(4, c, k, int(n))

    # Province coverage report.
    for pc, pp in sorted(comp.feat[1].items()):
        dd = [c for c in d3 if c[:5] == pc]
        cp = sum(min(cov.get(c, 0), 1) * d3[c]["populations"][YEAR] for c in dd)
        tp = sum(d3[c]["populations"][YEAR] for c in dd)
        if cp > 0:
            lc.log(f"  {pp['name']:<28} atlas {cp / tp:6.1%} of {tp:,}")
            if args.verbose and cp / tp > 0.3:
                for c in dd:
                    v = cov.get(c, 0)
                    if v < 0.5:
                        lc.log(f"      low: {c} {d3[c]['name']} {v:.2f} of "
                               f"{d3[c]['populations'][YEAR]:,}")

    for k, (en, title, color) in EXTRA.items():
        comp.add_extra(k, en, title, color)
    comp.write(
        label="Language at home",
        year="2005-24",
        titles=TITLES,
        names=NAMES,
        pop_year=int(YEAR),
        source=(
            "Atlas of the Languages of Iran (Anonby, Taheri-Ardali et al., Carleton University, "
            "iranatlas.net; under copyright, used as a reference with credit): field researchers' "
            "estimates of each settlement's languages (2014-2024) for Bushehr, Chaharmahal and "
            "Bakhtiari, Gilan, Hamadan, Hormozgan, Ilam, Isfahan, Kermanshah (part), Khuzestan, "
            "Kohgiluyeh and Boyer-Ahmad, Kurdistan and Lorestan. Elsewhere, and for the people "
            "of those provinces the atlas does not cover, maps/languagedots' World Values Survey "
            "2005 and 2020 province shares (about 4,200 adults). On the 1395 (2016) census "
            "population, by district. Persian-type local varieties count as Persian."),
    )


if __name__ == "__main__":
    main()
