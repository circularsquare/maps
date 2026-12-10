"""Place the 2023 census localities (localities.py) on the map, for level 4 (level4.py).

    C:\\Python39\\python.exe helper1m\\scripts\\pakistan\\geocode.py

PBS publishes no coordinates or maps for mauzas, dehs or villages, so each locality is found
by name among the named places inside its own tehsil (its helper1m level-3 outline, 5 km wider):
  GeoNames PK (download.geonames.org/export/dump/PK.zip, CC BY 4.0): 150,000 populated places,
      mostly from the US NGA gazetteer, with romanised alternate names. Fetched to
      data/pakistan/raw/geonames_PK.zip.
  OpenStreetMap place nodes (data/pakistan/raw/osm_pk_places.json, fetched 2026-10-02 for
      prep_boundaries): their name:en / Latin names.
Matching, best first:
  chak  a canal-colony village by number and branch: PBS "CHAK 313/JB TAQQIPUR" is GeoNames
        "Chak Three Hundred Thirteen Jhang Branch" (JB, GB, RB... are the branch initials).
        Number alone when only one place in the tehsil has it.
  name  the same letters (case, spacing, accents aside), or the same consonants in order
        ("TAQQIPUR" = "Taqipur"), or difflib ratio >= 0.86, trying the name, the part before
        a bracket, the bracket's content, and each side of "/" or "ALMAROOF".
Then by group: a match far from the other matches of its patwar / tapedar circle (> 15 km
from their median, with 3 or more matches) is dropped as a namesake, and every locality
without a match takes the median of its circle's matches, else of its qanungo halqa's
(Sindh: supervising tapedar circle), else none (level4.py spreads those by GHSL).
Urban localities (Table 2) are matched the same way on their name without the type words
(MC, TC, Municipal Corporation, Cantonment), preferring GeoNames towns (PPLA*, PPLC) and OSM
city/town nodes.

Writes data/pakistan/rural_points.csv and urban_points.csv (row = the row of
rural_localities.csv / urban_localities.csv; lon, lat; how).
"""
import difflib
import io
import json
import os
import re
import sys
import unicodedata
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import shapely

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DATA = os.path.join(REPO, "helper1m", "data", "pakistan")
RAW = os.path.join(DATA, "raw")
GEONAMES_URL = "https://download.geonames.org/export/dump/PK.zip"
BUFFER_DEG = 0.05            # search 5 km beyond the tehsil outline
OUTLIER_KM = 15
RATIO = 0.86

NUM = {w: i for i, w in enumerate(
    "ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE TEN ELEVEN TWELVE THIRTEEN FOURTEEN "
    "FIFTEEN SIXTEEN SEVENTEEN EIGHTEEN NINETEEN".split())}
NUM.update({w: 10 * (i + 2) for i, w in enumerate(
    "TWENTY THIRTY FORTY FIFTY SIXTY SEVENTY EIGHTY NINETY".split())})
NUM.update({"FOURTY": 40, "EIGHTH": 8, "EIGTH": 8, "NINTH": 9, "FIFTH": 5})


def fold(s):
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^A-Z0-9]+", " ", s.upper()).strip()


def latin(s):
    return bool(s) and all(ord(c) < 0x250 or unicodedata.combining(c) for c in str(s))


def compact(s):
    return fold(s).replace(" ", "")


def skeleton(s):
    c = compact(s)
    if not c:
        return ""
    c = c.replace("Q", "K").replace("W", "V").replace("PH", "F")
    body = re.sub(r"[AEIOUYH]", "", c[1:])
    out = c[0] + body
    return re.sub(r"(.)\1+", r"\1", out)


def words_number(tokens):
    """Leading number words -> (value, tokens used); ("THREE","HUNDRED","TEN") -> 310."""
    total, cur, used = 0, 0, 0
    for t in tokens:
        parts = t.split("-")
        if all(p in NUM for p in parts):
            cur += sum(NUM[p] for p in parts)
        elif t == "HUNDRED":
            cur = (cur or 1) * 100
        elif t == "THOUSAND":
            total += (cur or 1) * 1000
            cur = 0
        elif t == "AND" and used:
            pass
        else:
            break
        used += 1
    return (total + cur, used) if used else (None, 0)


PBS_CHAK = [
    re.compile(r"\b(\d{1,4})(?:-([A-Z]))?\s*/\s*((?:\d-?)?[A-Z](?:[\s-]?[A-Z]){0,3})\b"),
    re.compile(r"\b(\d{1,4})\s*-\s*((?:\d-?)?[A-Z](?:[\s-]?[A-Z]){0,3})\b"),
]


def chak_pbs(name):
    """PBS chak name -> (number, letter, branch initials) or None."""
    s = re.sub(r"\s+", " ", str(name).upper().replace(".", "")).strip()
    s = re.sub(r"\s*\bP\s*C\s*$|\s*PC$", "", s)
    m = PBS_CHAK[0].search(s)
    if m:
        return int(m.group(1)), m.group(2) or "", re.sub(r"[\s-]", "", m.group(3))
    m = PBS_CHAK[1].search(s)
    if m and ("CHAK" in s or re.match(r"^\d", s)):
        return int(m.group(1)), "", re.sub(r"[\s-]", "", m.group(2))
    m = re.match(r"^CHAK\s*(?:NO\s*)?(\d{1,4})\b", s)
    if m:
        return int(m.group(1)), "", ""
    return None


def chak_gn(name):
    """GeoNames / OSM chak name -> (number, letter, branch initials) or None."""
    toks =re.sub(r"[^A-Z0-9\- ]", " ", str(name).upper()).split()
    if not toks or toks[0] != "CHAK":
        return None
    rest = toks[1:]
    while rest and rest[0] in ("NUMBER", "NO", "NUM"):
        rest = rest[1:]
    if not rest:
        return None
    if re.fullmatch(r"\d{1,4}(-[A-Z])?", rest[0]):
        n, _, letter = rest[0].partition("-")
        n, used = int(n), 1
    else:
        n, used = words_number(rest)
        letter = ""
        if n is None:
            return None
    rest = rest[used:]
    if rest and re.fullmatch(r"[A-Z]", rest[0]) and not letter:
        letter, rest = rest[0], rest[1:]
    branch = ""
    if "BRANCH" in rest:
        k = rest.index("BRANCH")
        branch = "".join(w[0] for w in rest[:k + 1] if w not in ("CANAL",))
    elif rest and re.fullmatch(r"[A-Z]{1,4}", rest[0]):
        branch = rest[0]
    return n, letter, branch


def variants(name):
    s = str(name).upper()
    s = re.sub(r"\bALMAROOF\b|\bURF\b|\bAL-MAROOF\b", "/", s)
    out = {s}
    out.add(re.sub(r"\(.*?\)", " ", s))
    out.update(re.findall(r"\(([^)]*)\)", s))
    for part in re.split(r"/", re.sub(r"\(.*?\)", " ", s)):
        out.add(part)
    out = {fold(v) for v in out}
    return [v for v in out if len(v.replace(" ", "")) >= 3]


# ---- places ---------------------------------------------------------------------------

def geonames():
    path = os.path.join(RAW, "geonames_PK.zip")
    if not os.path.exists(path):
        r = requests.get(GEONAMES_URL, timeout=600)
        r.raise_for_status()
        open(path, "wb").write(r.content)
    with zipfile.ZipFile(path) as z:
        txt = z.read("PK.txt").decode("utf-8")
    rows = []
    for line in txt.splitlines():
        f = line.split("\t")
        if len(f) < 15 or not f[7].startswith("PPL"):
            continue
        names = {f[1], f[2]} | {a for a in f[3].split(",") if latin(a)}
        town = f[7] in ("PPLA", "PPLA2", "PPLA3", "PPLA4", "PPLC") or int(f[14] or 0) >= 10000
        rows.append(dict(src="gn", names=[n for n in names if n], lon=float(f[5]),
                         lat=float(f[4]), town=town, suburb=f[7] == "PPLX"))
    return rows


def osm_places():
    js = json.load(open(os.path.join(RAW, "osm_pk_places.json"), encoding="utf-8"))
    rows = []
    for e in js["elements"]:
        t = e.get("tags", {})
        names = {v for k, v in t.items()
                 if (k in ("name", "name:en", "alt_name", "old_name", "official_name",
                           "alt_name:en", "short_name") and latin(v))}
        names = {x for v in names for x in v.split(";")}
        if not names or "lat" not in e:
            continue
        rows.append(dict(src="osm", names=list(names), lon=e["lon"], lat=e["lat"],
                         town=t.get("place") in ("city", "town"),
                         suburb=t.get("place") in ("suburb", "neighbourhood", "quarter")))
    return rows


class Area:
    """The places inside one tehsil's search area, indexed by name forms."""

    def __init__(self, places, idx):
        self.places = [places[i] for i in idx]
        self.by_compact, self.by_skel, self.by_chak, self.by_num = {}, {}, {}, {}
        self.names = {}
        for j, p in enumerate(self.places):
            for nm in p["names"]:
                c = compact(nm)
                if len(c) < 3:
                    continue
                self.by_compact.setdefault(c, set()).add(j)
                sk = skeleton(nm)
                if len(sk) >= 3:
                    self.by_skel.setdefault(sk, set()).add(j)
                self.names.setdefault(fold(nm), set()).add(j)
                ck = chak_gn(nm)
                if ck:
                    self.by_chak.setdefault(ck, set()).add(j)
                    self.by_num.setdefault(ck[0], set()).add(j)
        self.namelist = list(self.names)

    def find(self, name, prefer_town=False):
        """-> (set of place indexes, how) for the best rule that finds anything."""
        ck = chak_pbs(name)
        if ck:
            n, letter, branch = ck
            hits = set()
            for (gn, gl, gb), js in self.by_chak.items():
                if gn == n and (not letter or not gl or gl == letter) and (
                        branch and gb and gb == branch):
                    hits |= js
            if hits:
                return hits, "chak"
            if len(self.by_num.get(n, ())) and len({j for j in self.by_num[n]}) == 1:
                cands = self.by_num[n]
                # a branch on both sides that disagrees is not this chak
                if not any(gb and branch and gb != branch
                           for (gn, gl, gb), js in self.by_chak.items() if gn == n):
                    return set(cands), "chak number"
        for v in variants(name):
            c = v.replace(" ", "")
            if c in self.by_compact:
                return self.by_compact[c], "name"
        for v in variants(name):
            sk = skeleton(v)
            if len(sk) >= 4 and sk in self.by_skel:
                return self.by_skel[sk], "consonants"
        for v in variants(name):
            close = difflib.get_close_matches(v, self.namelist, n=3, cutoff=RATIO)
            if close:
                hits = set()
                for cl in close[:1]:
                    hits |= self.names[cl]
                return hits, "similar"
        if prefer_town:
            # towns: "NANKANA" is Nankana Sahib, "HAVELI LAKHA WASAWEWALA" is Haveli Lakha
            c = compact(name)
            hits = {j for k, js in self.by_compact.items() for j in js
                    if self.places[j]["town"] and len(c) >= 5 and len(k) >= 5
                    and (k.startswith(c) or c.startswith(k))}
            if hits:
                return hits, "town prefix"
        return set(), ""


def pick(area, hits, near=None, prefer_town=False):
    pts = [area.places[j] for j in hits]
    if prefer_town:
        towns = [p for p in pts if p["town"]]
        pts = towns or pts
    if near is not None and len(pts) > 1:
        d = [(p["lon"] - near[0]) ** 2 + (p["lat"] - near[1]) ** 2 for p in pts]
        return pts[int(np.argmin(d))]
    # several namesakes and nothing to choose by: GeoNames first, then the first
    pts.sort(key=lambda p: (p["src"] != "gn", p["suburb"]))
    return pts[0]


def km(a, b):
    lat = np.radians((a[1] + b[1]) / 2)
    return 111.2 * np.hypot((a[0] - b[0]) * np.cos(lat), a[1] - b[1])


def run():
    r = pd.read_csv(os.path.join(DATA, "rural_localities.csv"), dtype=str, keep_default_na=False)
    u = pd.read_csv(os.path.join(DATA, "urban_localities.csv"), dtype=str, keep_default_na=False)
    cw = pd.read_csv(os.path.join(DATA, "crosswalk.csv"))
    cw = cw[cw.source == "pbs_table1"]
    adm3_of = {(a.province, a.district, a.unit): a.adm3 for a in cw.itertuples()}
    g = gpd.read_file(os.path.join(DATA, "boundaries", "adm3.gpkg")).set_index("code")
    places = geonames() + osm_places()
    print(f"  places: {len(places):,} ({sum(p['src'] == 'gn' for p in places):,} GeoNames)")
    xy = np.array([[p["lon"], p["lat"]] for p in places])
    tree = shapely.STRtree(shapely.points(xy))
    areas = {}

    def area(code):
        if code not in areas:
            poly = g.loc[code].geometry.buffer(BUFFER_DEG)
            idx = tree.query(poly, predicate="contains")
            areas[code] = Area(places, idx)
        return areas[code]

    out = []
    for key, grp in r.groupby(["province", "district", "unit"], sort=False):
        code = adm3_of.get(key)
        if code is None or code not in g.index:
            for i in grp.index:
                out.append((i, None, None, "no unit"))
            continue
        a = area(code)
        found = {}
        for i, row in grp.iterrows():
            hits, how = a.find(row["name"])
            if hits:
                found[i] = (hits, how)
        # second pass: namesakes resolved towards the circle's other matches
        loc = {}
        for i, (hits, how) in found.items():
            loc[i] = (pick(a, hits), how)
        grp_path = grp["groups"]
        circles = {}
        for i in grp.index:
            circles.setdefault(grp_path[i], []).append(i)
        for path, idx in circles.items():
            pts = [(loc[i][0]["lon"], loc[i][0]["lat"]) for i in idx if i in loc]
            if len(pts) >= 3:
                med = np.median(np.array(pts), axis=0)
                for i in idx:
                    if i in loc:
                        p = pick(a, found[i][0], near=med)
                        if km((p["lon"], p["lat"]), med) > OUTLIER_KM:
                            del loc[i]
                        else:
                            loc[i] = (p, loc[i][1])
        # unmatched: median of the circle's matches, else of the next group up
        def med_of(prefix):
            pts = [(loc[i][0]["lon"], loc[i][0]["lat"]) for i in grp.index
                   if i in loc and (grp_path[i] == prefix or grp_path[i].startswith(prefix + " > "))]
            return np.median(np.array(pts), axis=0) if pts else None
        cache = {}
        for i in grp.index:
            if i in loc:
                p, how = loc[i]
                out.append((i, p["lon"], p["lat"], how))
                continue
            parts = grp_path[i].split(" > ") if grp_path[i] else []
            got = None
            for k in range(len(parts), 0, -1):
                prefix = " > ".join(parts[:k])
                if prefix not in cache:
                    cache[prefix] = med_of(prefix)
                if cache[prefix] is not None:
                    got = (cache[prefix], f"group {len(parts) - k + 1} up" if k < len(parts)
                           else "group")
                    break
            if got:
                out.append((i, got[0][0], got[0][1], got[1]))
            else:
                out.append((i, None, None, "none"))
    rp = pd.DataFrame(out, columns=["row", "lon", "lat", "how"]).sort_values("row")
    rp.to_csv(os.path.join(DATA, "rural_points.csv"), index=False)
    pop = r.pop23.astype(int)
    hw = rp.set_index("row").how.reindex(r.index)
    summ = pop.groupby(hw.str.replace(r" \d up", " up", regex=True)).sum()
    print("  rural localities by how they were placed (people):")
    for k, v in summ.sort_values(ascending=False).items():
        print(f"    {k:14s} {v:>12,}  {v / pop.sum():6.1%}")

    # urban localities
    uo = []
    for i, row in u.iterrows():
        code = adm3_of.get((row.province, row.district, row.unit))
        if code is None or code not in g.index:
            uo.append((i, None, None, "no unit"))
            continue
        a = area(code)
        up_name = row["name"].upper()
        base = re.sub(r"\(PART OF.*?\)", " ", up_name)
        base = re.sub(r"\b(DISTRICT MUNICIPAL CORPORATION|METROPOLITAN CORPORATION|MUNICIPAL "
                      r"CORPORATION|MUNICIPAL COMMITTEE|TOWN COMMITTEE|MCORP|M CORP|MC|TC|"
                      r"CANTONMENT|CANTT|CANT)\b", " ", base)
        base = re.sub(r"\s+", " ", base).strip()
        hits, how = set(), ""
        # a corporation's part in one sub-division / taluka / tehsil: that part's own
        # name first ("... KARACHI CENTRAL (Part of Gulberg Sub-Division)" is Gulberg,
        # "LAHORE ... (Part of Model Town Tehsil)" Model Town), then the town's
        m = re.search(r"\(PART OF (.*?)\s*(SUB-DIVISION|TALUKA|TEHSIL)\)", up_name)
        if m:
            hits, how = a.find(m.group(1))
            how = how and how + " (part)"
        if not hits and base:
            hits, how = a.find(base, prefer_town=True)
        if not hits and base:
            # a cantonment or corporation part named after a town in the next tehsil
            # (Multan Cantonment): that town, 30 km around; level4.py moves the seed into
            # the unit's own densest built-up cells
            wide = Area(places, tree.query(g.loc[code].geometry.buffer(0.3), predicate="contains"))
            hits, how = wide.find(base, prefer_town=True)
            how = how and how + " nearby"
            a = wide
        if hits:
            p = pick(a, hits, prefer_town=True)
            uo.append((i, p["lon"], p["lat"], how))
        else:
            uo.append((i, None, None, "none"))
    up = pd.DataFrame(uo, columns=["row", "lon", "lat", "how"])
    up.to_csv(os.path.join(DATA, "urban_points.csv"), index=False)
    upop = u.pop23.astype(int)
    print(f"  urban localities placed: {(up.how != 'none').sum()} of {len(up)} "
          f"({upop[up.how.values != 'none'].sum() / upop.sum():.1%} of people)")
    miss = u[up.how.values == "none"].assign(p=upop).sort_values("p", ascending=False)
    print("  biggest unplaced towns:", [(n, int(p)) for n, p in zip(miss.name[:15], miss.p[:15])])
    return rp, up


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    run()
