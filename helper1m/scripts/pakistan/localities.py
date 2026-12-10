"""2023 census localities below the tehsil, for level 4 (level4.py).

    C:\\Python39\\python.exe helper1m\\scripts\\pakistan\\localities.py     fetch + parse + checks

Sources (PBS, 7th Population and Housing Census 2023, "Detailed Results (Excel Format)",
https://www.pbs.gov.pk/result-excel/, one workbook per province under
https://www.pbs.gov.pk/wp-content/uploads/2020/07/):
  table_31_<province>.xlsx  "Selected population statistics of individual rural localities":
      every mauza / deh / village with its 2023 count, under its district, tehsil, qanungo
      halqa (QH; Sindh: supervising tapedar circle, STC) and patwar circle (PC; Sindh:
      tapedar circle, TC; elsewhere union council UC, or tribe and section in ex-FATA).
  table_2_<province>.xlsx   "Urban localities by population size ...": every municipal
      corporation, committee, town committee and cantonment, with its 2023 count and its
      2017 count, by tehsil. A corporation spread over several tehsils has one row per tehsil.
Writes data/pakistan/rural_localities.csv and data/pakistan/urban_localities.csv.

Checks, per census tehsil unit (census_units.csv, from Table 1): the rural localities add up
to the tehsil's row in Table 31, and that to Table 1's rural count (total minus urban); the
urban localities add up to Table 1's urban count.
"""
import os
import re
import sys

import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DATA = os.path.join(REPO, "helper1m", "data", "pakistan")
RAW = os.path.join(DATA, "raw")
BASE = "https://www.pbs.gov.pk/wp-content/uploads/2020/07/"
PROVINCES = {"Punjab": "punjab_districts", "Sindh": "sindh_districts",
             "Khyber Pakhtunkhwa": "kp_districts", "Balochistan": "balochistan_districts",
             "Islamabad": "islamabad"}
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"}

# Table 31 rows that group localities, by the type word in the name ("BADIN TC",
# "MANGOPIR TC I", "LANDHI-II TC (KHANTO-I)", "272/G.B.PC"; a KP sub-division can hold
# tehsils the census does not count apart, "SAMARBAGH (BARWA) TEHSIL"). Lower ranks
# hold higher ones.
GROUP_RANK = {"TEHSIL": 1, "SUB-TEHSIL": 1, "SUB-DIVISION": 1, "QH": 2, "STC": 2,
              "TRIBE": 2, "PC": 3, "TC": 3, "UC": 3, "SECTION": 3, "CIRCLE": 4}
GROUP_RE = re.compile(r"(?:^|[\s.)/\-])(SUB-TEHSIL|SUB-DIVISION|TEHSIL|QH|Q\.H|STC|TRIBE|PC|"
                      r"P\.C|TC|UC|SECTION|CIRCLE)\.?(?:[\s\-]*[IVX]+)?(?:\s*\([^)]*\))?\s*$")
GROUP_RE2 = re.compile(r"\bSECTION-[IVXL]+(?:\s*\(PART\))?$|^SECTION NO\b")
# Table 31 district rows written differently from Table 1
DISTRICT_ALIAS = {"MALAKAND PROTECTED AREA": "MALAKAND DISTRICT"}


def key(s):
    """Name key that survives Table 1's PDF text, which drops "lla" (ALLAI -> AI, KALLAR -> KAR)."""
    return re.sub(r"[^A-Z0-9]", "", str(s).upper().replace("LLA", ""))


def group_rank(up):
    m = GROUP_RE.search(up)
    if m:
        return GROUP_RANK[m.group(1).replace(".", "")]
    if GROUP_RE2.search(up):
        return 3
    return 9


def fetch():
    os.makedirs(RAW, exist_ok=True)
    for t in (31, 2):
        for f in PROVINCES.values():
            name = f"table_{t}_{f}.xlsx"
            dest = os.path.join(RAW, name)
            if os.path.exists(dest) and os.path.getsize(dest) > 5000:
                continue
            r = requests.get(BASE + name, headers=UA, timeout=600)
            r.raise_for_status()
            if r.content[:2] != b"PK":
                raise SystemExit(f"{name}: not an xlsx")
            open(dest, "wb").write(r.content)
            print(f"  fetched {name} ({len(r.content):,} bytes)")


def num(v):
    s = str(v).replace(",", "").strip()
    if s in ("", "-", "nan", "None"):
        return None
    try:
        return int(round(float(s)))
    except ValueError:
        return None


def clean(s):
    return re.sub(r"\s+", " ", str(s)).strip()


def units():
    cu = pd.read_csv(os.path.join(DATA, "census_units.csv"))
    cu["rural23"] = cu.pop23 - cu.urban23
    return cu


def parse_block(rows):
    """One tehsil's Table 31 rows (name, hadbast, pop) after its own row, listed in
    pre-order: every group row is followed by its members, and its count is their sum.
    Returns [(path of group names, row)] for the localities, or None if no reading of
    the rows adds up.

    Which rows are groups is mostly in the name (QH, PC, TC, UC, ...), but not always:
    some groups have no type word ("PANJGUR" under PANJGUR SUB-DIVISION, "DIR TEHSIL"
    under DIR SUB-DIVISION, TOHMULK UC holding other UCs), and a group can hold one
    locality with its own count. So each row is read as a group or as a locality,
    whichever makes every count add up. A row can be a group if it has a type word,
    or if it has the same count as the row before it or as the tehsil (the wrappers
    above), and never if it has a hadbast number; a row with a type word is read as a
    group when both readings add up."""
    n = len(rows)
    memo = {}
    can = []

    def ends(i, cap):
        # every j such that rows i..j-1 are whole subtrees adding up to exactly cap
        if cap == 0:
            return frozenset([i])
        if i >= n or rows[i][2] > cap:
            return frozenset()
        k = (i, cap)
        if k not in memo:
            name, had, pop = rows[i]
            out = set(ends(i + 1, cap - pop))                 # a locality
            if can[i]:                                        # a group
                for j in ends(i + 1, pop):
                    out |= ends(j, cap - pop)
            memo[k] = frozenset(out)
        return memo[k]

    def build(i, cap, end, path):
        out = []
        while cap:
            name, had, pop = rows[i]
            grp = group_rank(name.upper()) < 9
            leaf_ok = end in ends(i + 1, cap - pop)
            mids = [] if not can[i] else sorted(
                j for j in ends(i + 1, pop) if end in ends(j, cap - pop))
            if mids and (grp or not leaf_ok):
                j = mids[0]           # a group closes as soon as its count is reached
                out += build(i + 1, pop, j, path + (name,))
                i, cap = j, cap - pop
            elif leaf_ok:
                out.append((path, rows[i]))
                i, cap = i + 1, cap - pop
            else:
                raise AssertionError("no reading")
        assert i == end
        return out

    class TooBig(Exception):
        pass

    def greedy(cap, tolerant=False):
        # one pass: a row belongs to the innermost group with room for it; type-word rows
        # open groups, and so does the tehsil's first row when it has the tehsil's whole
        # count and the row after it is smaller (a wrapper, not a tehsil of one locality).
        # tolerant: for a tehsil whose counts do not add up anywhere, a type-word row
        # closes the open groups of its own rank or below, and a row too big for its group
        # closes groups until one has room (or lands in the tehsil)
        stack = [[(), cap, True, cap, 0]]    # path, room left, no member yet, count, rank
        out = []
        for i, (name, had, pop) in enumerate(rows):
            rank = group_rank(name.upper()) if not had else 9
            while len(stack) > 1 and (stack[-1][1] == 0 or (
                    tolerant and (pop > stack[-1][1] or (rank < 9 and stack[-1][4] >= rank)))):
                stack.pop()
            top = stack[-1]
            if pop > top[1] and not tolerant:
                return None
            wrapper = (len(stack) == 1 and top[2] and pop == top[3] and i + 1 < n
                       and rows[i + 1][2] < pop)
            top[1] -= pop
            top[2] = False
            if not had and pop > 0 and (rank < 9 or wrapper):
                stack.append([top[0] + (name,), pop, True, pop, rank if rank < 9 else 0.5])
            else:
                out.append((top[0], rows[i]))
        if any(s[1] for s in stack) and not tolerant:
            return None
        return out

    def solve(cap, tolerant=False):
        if tolerant:
            return greedy(cap, tolerant=True)
        res = greedy(cap)
        if res is not None:
            return res
        for i, (name, had, pop) in enumerate(rows):
            can.append(not had and pop > 0 and (
                group_rank(name.upper()) < 9 or pop == cap
                or (i > 0 and rows[i - 1][2] == pop)))
        try:
            return build(0, cap, n, ()) if n in ends(0, cap) else None
        except TooBig:
            return None

    _ends = ends

    def ends(i, cap):          # noqa: F811  the search, with a budget
        if len(memo) > 200_000:
            raise TooBig
        return _ends(i, cap)

    return solve


def rural(cu):
    """Table 31 -> one row per locality: province, district, unit, groups (outermost
    first, " > "-joined: QH > PC, STC > TC, tribe > section, ...), name, hadbast, pop23."""
    sys.setrecursionlimit(100000)
    out, problems = [], []
    for prov, f in PROVINCES.items():
        df = pd.read_excel(os.path.join(RAW, f"table_31_{f}.xlsx"), header=None, dtype=str)
        dists = {key(n): n for n in cu[(cu.province == prov) & (cu.level == "district")].name}
        tehs = cu[(cu.province == prov) & (cu.level == "tehsil")]
        teh_of = {d: {key(n): n for n in g.name} for d, g in tehs.groupby("district")}
        blocks = []          # (district, unit, unit row pop, [rows])
        district = None
        for name, had, pop in zip(df[0], df[1], df[2]):
            name, pop = clean(name), num(pop)
            if not name or name == "nan" or pop is None or re.fullmatch(r"\d+", name):
                continue
            name = DISTRICT_ALIAS.get(name.upper(), name)
            k = key(name)
            if k in dists and not (district and k in teh_of.get(district, ())):
                district = dists[k]
                continue
            if district and k in teh_of.get(district, ()):
                blocks.append((district, teh_of[district][k], pop, []))
                continue
            if not blocks or blocks[-1][0] != district:
                problems.append(f"{prov} / {district}: row before any tehsil: {name} {pop}")
                continue
            h = clean(had)
            blocks[-1][3].append((name, "" if h == "nan" else h, pop))
        for district, unit, upop, rows in blocks:
            res = parse_block(rows)(upop)
            if res is None:
                # the counts do not add up whatever is read as a group (PBS's own sums
                # are off in these): groups by type word alone
                problems.append(f"{prov} / {district} / {unit}: rows do not add up to the "
                                f"tehsil's {upop:,}; groups read by type word")
                res = parse_block(rows)(upop, tolerant=True)
            for path, (name, had, pop) in res:
                out.append(dict(province=prov, district=district, unit=unit,
                                groups=" > ".join(path), name=name, hadbast=had, pop23=pop))
    return pd.DataFrame(out), problems


def urban(cu):
    """Table 2 -> one row per urban locality and tehsil: province, district, unit, name,
    pop23, pop17 (None where the 2017 column is blank: a locality new since 2017)."""
    out = []
    for prov, f in PROVINCES.items():
        df = pd.read_excel(os.path.join(RAW, f"table_2_{f}.xlsx"), header=None, dtype=str)
        dists = {key(n): n for n in cu[(cu.province == prov) & (cu.level == "district")].name}
        tehs = cu[(cu.province == prov) & (cu.level == "tehsil")]
        teh_of = {d: {key(n): n for n in g.name} for d, g in tehs.groupby("district")}
        district = None
        for row in df.itertuples(index=False):
            name = clean(row[0])
            name = DISTRICT_ALIAS.get(name.upper(), name)
            if key(name) in dists and num(row[2]) is None:
                district = dists[key(name)]
                continue
            p23 = num(row[2])
            if p23 is None or not district:
                continue
            u = clean(row[1]).upper()
            d = district
            if key(u) not in teh_of.get(d, {}):
                # a district header Table 2 writes differently (Malakand's): the tehsil
                # name alone, when only one district of the province has it
                hits = [x for x, m in teh_of.items() if key(u) in m]
                if len(hits) == 1:
                    d = hits[0]
            out.append(dict(province=prov, district=d, unit=teh_of.get(d, {}).get(key(u), u),
                            name=name, pop23=p23, pop17=num(row[6])))
    return pd.DataFrame(out)


def check(cu, r, u, problems):
    bad = list(problems)
    t = cu[cu.level == "tehsil"].set_index(["province", "district", "name"])
    rs = r.groupby(["province", "district", "unit"]).pop23.sum()
    us = u.groupby(["province", "district", "unit"]).pop23.sum()
    for key, row in t.iterrows():
        got_r = int(rs.get(key, 0))
        got_u = int(us.get(key, 0))
        if got_r != row.rural23:
            bad.append(f"rural {key}: localities {got_r:,} vs Table 1 {row.rural23:,}")
        if got_u != row.urban23:
            bad.append(f"urban {key}: localities {got_u:,} vs Table 1 {row.urban23:,}")
    extra = set(rs.index) - set(t.index) | set(us.index) - set(t.index)
    for k in sorted(extra):
        bad.append(f"no census unit {k}")
    return bad


def build():
    cu = units()
    r, problems = rural(cu)
    u = urban(cu)
    bad = check(cu, r, u, problems)
    for b in bad[:80]:
        print("  CHECK:", b)
    print(f"  rural localities {len(r):,} ({r.pop23.sum():,} people), "
          f"urban localities {len(u):,} ({u.pop23.sum():,}); {len(bad)} check failures")
    r.to_csv(os.path.join(DATA, "rural_localities.csv"), index=False, encoding="utf-8")
    u.to_csv(os.path.join(DATA, "urban_localities.csv"), index=False, encoding="utf-8")
    return r, u, bad


def run_deep(fn):
    """parse_block recurses once per row of a tehsil; give it a deep stack."""
    import threading
    threading.stack_size(256 * 1024 * 1024 - 4096)
    box = {}
    t = threading.Thread(target=lambda: box.setdefault("r", fn()))
    t.start()
    t.join()
    return box.get("r")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    fetch()
    run_deep(build)
