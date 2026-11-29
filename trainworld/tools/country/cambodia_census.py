"""T-2000, T-2107: Cambodia's 2019 census by district for admin_totals "KH", from citypopulation.de (no open
machine-readable district table exists, research/next-countries-data.md), folded onto COD-AB KHM's 2018 districts. Its
admin page lists every district and commune with the 1998, 2008 and 2019 counts (household population) under NIS codes,
which COD-AB's pcodes repeat after "KH". Since 2018 five districts were made (0609, 1213, 1214, 1507, 1906) and Tbong
Khmum's seven renumbered, so each 2019 commune is matched to a COD-AB commune and its people go to that commune's 2018
district. Each district's figure is checked against the sum of its communes on the same page; a province row and the
national row are sums of communes, for admin_totals' parent check.

    python tools/country/cambodia_census.py [out.csv]

Writes data/raw/admin_totals/KH/kh_districts_2019.csv (code, name, pop) and keeps the page beside it.
"""
import difflib
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict

TW = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(TW, "pipeline"))
DIR = os.path.join(TW, "data", "raw", "admin_totals", "KH")
URL = "https://www.citypopulation.de/en/cambodia/admin/"
PAGE = os.path.join(DIR, "citypopulation_khm_admin.html")
OUT = os.path.join(DIR, "kh_districts_2019.csv")
# 2019 communes no spelling rule reaches: Oulampik (Boeng Keng Kang) is COD-AB's Olympic (then Chamkar Mon)
SAME = {"121304": "120105"}
ZERO_WIDTH = "[" + chr(0x200B) + "-" + chr(0x200D) + "]"


def norm(name):
    s = re.sub(ZERO_WIDTH, "", name).lower()
    s = re.sub(r"\b(sangkat|sngkat|lek)\b", "", s).replace("phnum", "phnom")
    return re.sub(r"[^a-z]", "", s)


def page_units():
    """{code: (name, 2019 people)} for every district (4 digits) and commune (6) on the page. Communes split since
    2008 are one row, coded as the first part with an "x" ("120908x" Kakab Ti Muoy, incl. Kakab Ti Muoy and Ti Pir)."""
    os.makedirs(DIR, exist_ok=True)
    if not os.path.exists(PAGE):
        subprocess.run(["curl", "-sS", "-L", "--fail", "-A", "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "-o", PAGE, URL], check=True)
    html = open(PAGE, encoding="utf-8", errors="replace").read()
    out = {}
    for tr in re.findall(r'<tr [^>]*AdministrativeArea.*?</tr>', html, flags=re.S):
        m = re.search(r'id="i(\d+x?)"', tr)
        if not m:
            continue
        pops = [int(p.replace(",", "")) for p in re.findall(r'<td class="rpop[^"]*">([\d,]+)</td>', tr)]
        out[m.group(1)] = (re.search(r'<span itemprop="name">(.*?)</span>', tr, flags=re.S).group(1), pops[-1])
    return out


def codab_communes():
    """{commune code: (name, district code)} and {district code: name} of COD-AB KHM (2018), codes without "KH"."""
    import pyogrio
    import admin_totals
    path = admin_totals.source_path(admin_totals.CONFIGS["KH"]["polygons"])
    a3 = pyogrio.read_dataframe(path, layer="khm_admin3", columns=["adm3_pcode", "adm3_name", "adm2_pcode", "adm2_name"],
                                read_geometry=False)
    comm = {r.adm3_pcode[2:]: (r.adm3_name, r.adm2_pcode[2:]) for r in a3.itertuples()}
    return comm, {r.adm2_pcode[2:]: r.adm2_name for r in a3.itertuples()}


def fold(units, old, old_dist):
    """{2019 commune: 2018 district} and the communes each rule matched. The rules in order: the same code and name;
    the only COD-AB commune of the province with its name (a split row's also without its "Ti Muoy"); the same code spelt a little differently; SAME; else the
    commune's own district, when 2018 has it (a commune made since inside one district)."""
    named = defaultdict(list)
    for c, (n, _) in old.items():
        named[c[:2], norm(n)].append(c)
    to, how, onto = {}, defaultdict(list), Counter()
    for c, (n, _) in sorted(units.items()):
        if len(c.rstrip("x")) != 6:
            continue
        names = [n] + ([re.sub(r" Ti (Muoy|Pir|Bei|Buon)$", "", n)] if c.endswith("x") else [])
        hit = next((h for h in (named.get((c[:2], norm(m)), []) for m in names) if len(h) == 1), [])
        if c in old and norm(old[c][0]) == norm(n):
            rule, t = "same", c
        elif len(hit) == 1:
            rule, t = "name", hit[0]
        elif c in old and difflib.SequenceMatcher(None, norm(old[c][0]), norm(n)).ratio() >= 0.7:
            rule, t = "spelling", c
        elif c in SAME:
            rule, t = "SAME", SAME[c]
        elif c[:4] in old_dist:
            rule, t = "own district", None
        else:
            raise SystemExit(f"{c} {n}: no COD-AB commune and its district {c[:4]} is not in COD-AB")
        to[c] = old[t][1] if t else c[:4]
        how[rule].append(c)
        onto[t] += t is not None
    twice = [t for t, k in onto.items() if k > 1]
    if twice:
        raise SystemExit(f"COD-AB communes matched twice: {twice}")
    return to, how


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else OUT
    units = page_units()
    dist = {c: v for c, v in units.items() if len(c) == 4}
    comm = {c: v[1] for c, v in units.items() if len(c.rstrip("x")) == 6}
    by_dist = defaultdict(int)
    for c, p in comm.items():
        by_dist[c[:4]] += p
    bad = [(c, v[1], by_dist.get(c)) for c, v in dist.items() if v[1] != by_dist.get(c)]
    if bad or not dist:
        raise SystemExit(f"{len(dist)} districts; a district unequal to its communes: {bad}")
    old, old_dist = codab_communes()
    to, how = fold(units, old, old_dist)
    pop = defaultdict(int)
    for c, d in to.items():
        pop[d] += comm[c]
    empty = sorted(set(old_dist) - set(pop))
    if empty:
        raise SystemExit(f"COD-AB districts with no 2019 commune: {empty}")
    moved = Counter()
    for c, d in to.items():
        if d != c[:4]:
            moved[c[:4], d] += comm[c]
    print(", ".join(f"{k} {len(v)}" for k, v in how.items()), "communes by rule; own district:", " ".join(how["own district"]))
    for (new, d), p in sorted(moved.items()):
        print(f"  {new} {dist[new][0]} -> {d} {old_dist[d]}: {p:,}")
    with open(out + ".part", "w", encoding="utf-8", newline="\n") as f:
        f.write("code,name,pop\n")
        f.write(f"KH,Cambodia,{sum(comm.values())}\n")
        for p in sorted({d[:2] for d in old_dist}):
            f.write(f"KH{p},province {p},{sum(v for d, v in pop.items() if d[:2] == p)}\n")
        for d in sorted(old_dist):
            f.write(f'KH{d},"{old_dist[d]}",{pop[d]}\n')
    os.replace(out + ".part", out)
    print(f"{len(old_dist)} COD-AB districts from {len(dist)} of 2019, {sum(comm.values()):,} people -> {out}")


if __name__ == "__main__":
    main()
