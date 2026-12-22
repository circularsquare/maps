"""T-536, pipeline stage 4 (notes/T-535.md): the world plan. Which metros get a pack, in what order,
and which whole admin units each one holds.

    python pipeline/world_plan.py           plan, write pipeline/world_plan.json
    python pipeline/world_plan.py check     the same, then the eight-pack test and the next-50 picture
    python pipeline/world_plan.py row <pack> <out.json>
                                            one existing pack's metro planned as if the pack did not
                                            exist, as a one-row plan file (T-537's test build)
    python pipeline/world_plan.py metros --countries US
                                            a FUA country's metro rows planned alone (T-1015), no
                                            other row touched
    python pipeline/world_plan.py zones --countries ES[,PT] [--out <plan.json>] [--replan] [--redo-hand]
                                            whole-country cover (T-723): the country's zone rows,
                                            every unit no row or pack holds (docs/zones.md 2);
                                            with --out, a dry run written there; with --replan,
                                            its built zone rows regrouped too (T-1189); with
                                            --redo-hand, rows drawn by hand too (T-2300)
    python pipeline/world_plan.py airports  airports over 1M passengers in another zone than the city
                                            they serve (airport_misfits), read only; the list in
                                            artifacts/trainworld/airport-zones.json
    python pipeline/world_plan.py refill [--jobs N] [--out <state.pkl>]
                                            the plan state's geoBoundaries units gap-filled again by
                                            today's rule and stamped (T-7282), after a GB_CACHE bump;
                                            written to --out, else in place after a backup to
                                            data/work/pre-refill/

The rules are docs/world-run.md "The world plan". Per-country tables live in pipeline/country_rules.py,
source and unit readers in pipeline/plan_sources.py, and whole-country zoning in pipeline/plan_zones.py
(T-4651). Downloads land in data/raw/worldplan/ when missing; state in data/built/worldplan/.
Everything is computed in Mollweide metres on GHS-POP's 1 km grid (2025 epoch), a pixel counted where
its centre falls; distances that rules name on the ground (T-2094).
"""
import collections
import json
import math
import os
import pickle
import shutil
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pyogrio  # noqa: E402
import shapely  # noqa: E402
import shapely.ops  # noqa: E402
from shapely import STRtree, contains_xy  # noqa: E402
from shapely.geometry import mapping, shape  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # its siblings under -I too, as the rebuild queue runs it
import plan_sources  # noqa: E402  (its STATE read at call time, so a driver can point it at a scratch copy)
import shared_lock  # noqa: E402
from geom import overlay, polygonal, unite  # noqa: E402
from country_rules import (  # noqa: E402
    ABSORB as ABSORB,
    ALONE_MIN as ALONE_MIN,
    ARCHETYPE as ARCHETYPE,
    COMMUTE_FLOWS as COMMUTE_FLOWS,
    CORRIDORS as CORRIDORS,
    COUNTRY_TZ as COUNTRY_TZ,
    COUNTY_ISO as COUNTY_ISO,
    DE_FACTO as DE_FACTO,
    DE_FACTO_TAKE as DE_FACTO_TAKE,
    FUA_COUNTRIES as FUA_COUNTRIES,
    GAP_FILL as GAP_FILL,
    GB_SPLIT_FAR as GB_SPLIT_FAR,
    LEFT_OUT as LEFT_OUT,
    LINES as LINES,
    METRO_EDITS as METRO_EDITS,
    METRO_NAMES as METRO_NAMES,
    MIN_DENSITY as MIN_DENSITY,
    NE_FIX as NE_FIX,
    NE_INSIDE as NE_INSIDE,
    NE_PART as NE_PART,
    NE_REPLACE as NE_REPLACE,
    NUTS_STRAY as NUTS_STRAY,
    SOLVE_REGIONS as SOLVE_REGIONS,
    ZONE_RULES as ZONE_RULES,
)
from plan_sources import (  # noqa: E402
    ARCHIPELAGO_KM as ARCHIPELAGO_KM,
    CAP as CAP,
    CENSUS_PRE_SHARE as CENSUS_PRE_SHARE,
    COUNTIES as COUNTIES,
    FUA_SHARE as FUA_SHARE,
    FWD as FWD,
    GB_CACHE as GB_CACHE,
    INV as INV,
    ITL3 as ITL3,
    MIN_POP as MIN_POP,
    NE as NE,
    NUTS as NUTS,
    OUT as OUT,
    PACKS as PACKS,
    RAW as RAW,
    REGISTRY as REGISTRY,
    ROOT as ROOT,
    UNIT_SHARE as UNIT_SHARE,
    WORK as WORK,
    Land as Land,
    Pop as Pop,
    Unit as Unit,
    artifacts as artifacts,
    bridge_metro as bridge_metro,
    census_isos as census_isos,
    countries as countries,
    country_units as country_units,
    de_facto as de_facto,
    europe_isos as europe_isos,
    extracts as extracts,
    far_parts as far_parts,
    fetch as fetch,
    gb_level as gb_level,
    gb_units as gb_units,
    geofabrik as geofabrik,
    held_row as held_row,
    iso2s as iso2s,
    land_pieces as land_pieces,
    latin as latin,
    left_out as left_out,
    load_fua as load_fua,
    load_nuts as load_nuts,
    load_state as load_state,
    load_ucdb as load_ucdb,
    log as log,
    make_id as make_id,
    ne_replace as ne_replace,
    packs as packs,
    refill_state as refill_state,
    retired_ids as retired_ids,
    solve_region as solve_region,
    state_lost as state_lost,
    state_units as state_units,
    std_offset as std_offset,
    territory_units as territory_units,
    territory_whole as territory_whole,
    to_ll as to_ll,
    to_moll as to_moll,
    ucdb as ucdb,
    units_of_state as units_of_state,
    unresolved as unresolved,
)
from plan_zones import (  # noqa: E402
    FAR_SHARE as FAR_SHARE,
    FUA_CUT_SHARE as FUA_CUT_SHARE,
    FUA_WHOLE as FUA_WHOLE,
    SCATTER_KM as SCATTER_KM,
    SCATTER_PEOPLE as SCATTER_PEOPLE,
    WATER_GAP_KM as WATER_GAP_KM,
    ZONE_ALONE_MIN as ZONE_ALONE_MIN,
    assign_free_metros as assign_free_metros,
    far_towns as far_towns,
    fua_centres as fua_centres,
    plan_zones as plan_zones,
    splice as splice,
    zone_groups as zone_groups,
    zone_name as zone_name,
)

SAT_GAP = 3000           # m: a smaller urban centre this close to a metro's centres joins it (T-556)
COUNTRY_SHARE = 0.02     # a country lends units to a metro holding this share of its area's people
TESTS = ["tor", "lon", "par", "ber", "seo", "mum", "lag", "sao"]


# ---------------------------------------------------------------- metros and their areas

def fua_metros(pop, fua, fgeom, isos, census=()):
    """The functional urban areas over MIN_POP people of these countries, as metros."""
    out = []
    for i in range(len(fua)):
        iso = fua.Cntry_ISO[i]
        pre = CENSUS_PRE_SHARE * MIN_POP if pop.census and iso in census else 0.5 * MIN_POP
        if iso in isos and fua.FUA_p_2015[i] >= pre:
            _, _, p = pop.inside(fgeom[i])
            if p.sum() >= MIN_POP:
                out.append({"key": f"fua{int(fua.eFUA_ID[i])}", "name": fua.eFUA_name[i], "iso": iso,
                            "region": "uk" if iso == "GBR" else ("world" if iso in FUA_COUNTRIES else "europe"),
                            "source": {"fua": [int(fua.eFUA_ID[i])]}, "alt_names": [], "area": fgeom[i]})
    return out


def ucdb_metros(pop, uc, cen, uc_iso, fua, fgeom, isos=None, skip=(), census=()):
    """Urban centres (UCDB R2024A) over MIN_POP people with the FUAs they hold half of (and the FUA
    around their centroid), centres sharing a FUA merged. For countries in `census` (T-5058), people are
    measured from `pop` (census-scaled) inside each centre's built-up polygon rather than UCDB's satellite
    count. Returns (metro dicts, set of qualifying UCDB ids)."""
    ftree = STRtree(fgeom)
    ids = uc.ID_UC_G0.to_numpy()
    pops = uc.GC_POP_TOT_2025.to_numpy()
    names = list(uc.GC_UCN_MAI_2025)
    geoms = list(uc.geometry)
    world, big_ids = [], set()
    for k in range(len(ids)):
        iso = uc_iso[k]
        if (isos is not None and iso not in isos) or iso in skip:
            continue
        gc_pop = float(pops[k])
        if pop.census and iso in census:
            if gc_pop < CENSUS_PRE_SHARE * MIN_POP:
                continue
            ug = polygonal(geoms[k])
            n = float(pop.inside(ug)[2].sum())
            if n < MIN_POP:
                continue
        else:
            if gc_pop < MIN_POP:
                continue
            ug = polygonal(geoms[k])
            n = gc_pop
        uid = int(ids[k])
        big_ids.add(uid)
        pt = cen[uid]
        joined = []
        for i in ftree.query(ug, predicate="intersects"):
            x, y, p = pop.inside(fgeom[i])
            share = p[contains_xy(ug, x, y)].sum() / max(p.sum(), 1)
            if fgeom[i].contains(pt) or share >= FUA_SHARE:
                joined.append(int(i))
        world.append({"uc": uid, "name": names[k], "iso": iso, "pop": n, "geom": ug, "fua": joined})
    # merge centres that share a FUA
    parent = list(range(len(world)))

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    owner = {}
    for k, w in enumerate(world):
        for i in w["fua"]:
            if i in owner:
                parent[root(k)] = root(owner[i])
            else:
                owner[i] = k
    groups = collections.defaultdict(list)
    for k in range(len(world)):
        groups[root(k)].append(world[k])
    out = []
    for ws in groups.values():
        ws.sort(key=lambda w: -w["pop"])
        fu = sorted({i for w in ws for i in w["fua"]})
        area = polygonal(unite([w["geom"] for w in ws] + [fgeom[i] for i in fu]))
        out.append({"key": f"uc{ws[0]['uc']}", "name": ws[0]["name"], "iso": ws[0]["iso"], "region": "world",
                    "source": {"ucdb": [w["uc"] for w in ws], "fua": [int(fua.eFUA_ID[i]) for i in fu]},
                    "alt_names": [w["name"] for w in ws[1:]] + [fua.eFUA_name[i] for i in fu], "area": area})
    return out, big_ids


def measure(pop, out):
    for m in out:
        x, y, p = pop.inside(m["area"])
        m["px"] = (x, y, p)
        m["pop_area"] = float(p.sum())
        i = int(np.argmax(p))
        m["peak"] = shapely.Point(x[i], y[i])
        shapely.prepare(m["area"])


def country_metros(pop, ne, iso):
    """A FUA country's metros (FUA_COUNTRIES, T-1015): its FUAs over 1M, with its smaller centres
    as satellites."""
    census = {iso} if pop.census and iso in census_isos() else set()
    fua, fgeom = load_fua()
    out = fua_metros(pop, fua, fgeom, {iso}, census)
    log(f"{iso}: {len(out)} functional urban areas over {MIN_POP:,}")
    uc, cen, uc_iso = load_ucdb(ne)
    satellites(out, uc, cen, uc_iso, only=iso)
    measure(pop, out)
    return out


def metros(pop, ne, europe):
    """Candidate metros, each with the area its units are judged against: in Europe a functional
    urban area over 1M people; elsewhere an urban centre over 1M with the FUAs it holds half of (and
    the FUA around its population-weighted centre), centres sharing a FUA merged. The FUA countries
    outside Europe are planned alone (country_metros)."""
    census = set(census_isos()) if pop.census else set()
    fua, fgeom = load_fua()
    out = fua_metros(pop, fua, fgeom, europe, census)
    log(f"Europe: {len(out)} functional urban areas over {MIN_POP:,}")

    uc, cen, uc_iso = load_ucdb(ne)
    world, big_ids = ucdb_metros(pop, uc, cen, uc_iso, fua, fgeom, skip=europe | FUA_COUNTRIES, census=census)
    out += world
    log(f"elsewhere: {len(big_ids)} urban centres over {MIN_POP:,} outside Europe and the FUA countries, "
        f"{len(world)} metros after merging")
    satellites(out, uc, cen, uc_iso, big_ids=big_ids)
    measure(pop, out)
    return out


def satellites(out, uc, cen, uc_iso, only=None, big_ids=None):
    """A smaller urban centre outside every metro's area, within SAT_GAP of a metro's own centres,
    joins the nearest such metro's area: GHSL gives Ikorodu (0.86M, 2.2 km from Lagos) a FUA of
    its own (T-556). With `only` (a FUA country's metros), that country's centres alone; otherwise
    the FUA countries' centres are left out."""
    if not out:
        return
    ids = [int(i) for i in uc.ID_UC_G0]
    geom = [polygonal(g) for g in uc.geometry]
    cpts = [cen[i] for i in uc.ID_UC_G0]
    atree = STRtree([m["area"] for m in out])
    pi, mi = atree.query(cpts, predicate="within")
    inside = set(pi.tolist())
    own = collections.defaultdict(list)
    for a, k in zip(pi, mi):
        if "ucdb" not in out[k]["source"] or ids[a] in out[k]["source"]["ucdb"]:
            own[int(k)].append(geom[a])
    centres = [unite(own[k]) if own[k] else shapely.Polygon() for k in range(len(out))]
    ctree = STRtree(centres)
    add = collections.defaultdict(list)
    for a in range(len(ids)):
        is_big = ids[a] in big_ids if big_ids is not None else uc.GC_POP_TOT_2025[a] >= MIN_POP
        if a in inside or is_big or (uc_iso[a] != only if only else uc_iso[a] in FUA_COUNTRIES):
            continue
        near = ctree.query(geom[a], predicate="dwithin", distance=SAT_GAP)
        if not len(near):
            continue
        k = int(min(near, key=lambda j: geom[a].distance(centres[j])))
        add[k].append(geom[a])
        out[k]["source"].setdefault("satellites", []).append(ids[a])
        out[k]["alt_names"].append(uc.GC_UCN_MAI_2025[a])
    for k, gs in add.items():
        out[k]["area"] = polygonal(unite([out[k]["area"]] + gs))
    log(f"satellites: {sum(len(m['source'].get('satellites', [])) for m in out)} smaller centres join {len(add)} metros")


def metro_countries(m, ne, netree):
    x, y, p = m["px"]
    tot = max(p.sum(), 1)
    out = {m["iso"]}
    for i in netree.query(m["area"], predicate="intersects"):
        iso, g = ne[i]
        if iso in out:
            continue
        if p[contains_xy(g, x, y)].sum() / tot >= COUNTRY_SHARE:
            out.add(iso)
    return out


# ---------------------------------------------------------------- shares and metro assignment

def shares(units, ms, pk):
    """Each near unit's share of people inside each metro area and each existing pack."""
    mtree = STRtree([m["area"] for m in ms])
    ptree = STRtree([q["geom"] for q in pk])
    for q in pk:
        shapely.prepare(q["geom"])
    for u in units:
        if u.px is None or u.pop <= 0:
            continue
        x, y, p = u.px
        for i in mtree.query(u.geom, predicate="intersects"):
            f = p[contains_xy(ms[i]["area"], x, y)].sum() / u.pop
            if f > 0:
                u.share[ms[i]["key"]] = float(f)
        for i in ptree.query(u.geom, predicate="intersects"):
            f = p[contains_xy(pk[i]["geom"], x, y)].sum() / u.pop
            if f > 0:
                u.pshare[pk[i]["id"]] = float(f)


def densest(units, taken):
    """The densest populated pixel of these units outside the taken packs: (x, y, unit)."""
    best = (-1.0, None)
    for u in units:
        if u.px is None:
            continue
        x, y, p = u.px
        ok = np.ones(len(x), bool)
        for pid in u.pshare:
            if pid in taken:
                ok &= ~contains_xy(taken[pid]["geom"], x, y)
        if ok.any():
            i = int(np.argmax(np.where(ok, p, -1)))
            if p[i] > best[0]:
                best = (float(p[i]), (float(x[i]), float(y[i]), u))
    return best[1]


def assign(ms, units, taken, bridge=True):
    """Units to metros (free units with half their people in a metro's area, the larger share
    winning), metros with none taking the unit at their area's densest free pixel."""
    owner, out, dropped = {}, collections.defaultdict(list), []
    tk = lambda u: sum(f for pid, f in u.pshare.items() if pid in taken)  # noqa: E731
    for u in units:
        if u.px is None or not u.share or tk(u) >= UNIT_SHARE:
            continue
        key, f = max(u.share.items(), key=lambda kv: kv[1])
        if f >= UNIT_SHARE:
            owner[u.id] = key
            out[key].append(u)
    if bridge:  # T-3012: a metro is one piece of land
        others = Land([(u.id, u.geom) for u in units])
        for key in [k for k, v in out.items() if len(v) > 1]:
            add, back = bridge_metro(key, out[key], [u for u in units if u.id not in owner and u.px is not None
                                                     and tk(u) < UNIT_SHARE], others)
            for u in add:
                owner[u.id] = key
            for u in back:
                owner.pop(u.id, None)
            if add or back:
                out[key] = [u for u in out[key] if u.id not in {b.id for b in back}] + add
                log(f"  {key}: in pieces, {len(add)} units bridge it ({', '.join(u.name for u in add)}), "
                    f"{len(back)} given back ({', '.join(u.name for u in back)})")
    for m in ms:
        if out.get(m["key"]):
            continue
        x, y, p = m["px"]
        ok = np.ones(len(x), bool)
        for q in taken.values():
            if q["geom"].intersects(m["area"]):
                ok &= ~contains_xy(q["geom"], x, y)
        if p[ok].sum() < 0.1 * p.sum():
            dropped.append((m, "inside existing packs"))
            continue
        i = int(np.argmax(np.where(ok, p, -1)))
        cand = [u for u in m["units_near"] if u.px is not None and u.geom.contains(shapely.Point(x[i], y[i]))]
        if not cand:
            dropped.append((m, "no admin unit at its densest point"))
            continue
        u = cand[0]
        if tk(u) >= UNIT_SHARE:
            dropped.append((m, "its densest unit is in an existing pack"))
        elif u.id in owner:
            dropped.append((m, f"its densest unit is in {owner[u.id]}"))
        else:
            owner[u.id] = m["key"]
            out[m["key"]].append(u)
    return out, dropped


def people(us, taken):
    return sum(u.pop * (1 - sum(f for pid, f in u.pshare.items() if pid in taken)) for u in us)


def split(us, taken, peak):
    """Pieces of at most CAP people along the coarsest parent units that fit, grown by adjacency,
    the first from the group nearest the metro's densest square km (so the core keeps its
    suburbs: T-556's Jakarta), the rest from the most populous left."""
    def leaves(group, depth):
        if people(group, taken) <= CAP or depth >= len(group[0].parents):
            if people(group, taken) <= CAP or len(group) == 1:
                return [group]
            return [[u] for u in group]
        by = collections.defaultdict(list)
        for u in group:
            by[u.parents[depth]].append(u)
        out = []
        for g in by.values():
            out += leaves(g, depth + 1)
        return out
    ls = leaves(us, 0)
    if len(ls) == 1:
        return [us]
    geo = [unite([u.geom for u in l]).buffer(1500) for l in ls]
    pp = [people(l, taken) for l in ls]
    free = set(range(len(ls)))
    pieces = []
    first = min(range(len(ls)), key=lambda i: min(u.geom.distance(peak) for u in ls[i]))
    while free:
        seed = first if first in free else max(free, key=lambda i: pp[i])
        free.discard(seed)
        piece, tot, g = [seed], pp[seed], geo[seed]
        while True:
            nb = [i for i in free if tot + pp[i] <= CAP and geo[i].intersects(g)]
            if not nb:
                break
            i = max(nb, key=lambda i: pp[i])
            free.discard(i)
            piece.append(i)
            tot += pp[i]
            g = overlay(g, "union", geo[i])
        pieces.append(piece)
    # a piece under MIN_POP joins the touching piece with the fewest people that still fits
    while True:
        tot = [sum(pp[i] for i in pc) for pc in pieces]
        small = [k for k in range(len(pieces)) if tot[k] < MIN_POP]
        moved = False
        for k in small:
            g = unite([geo[i] for i in pieces[k]])
            nb = [j for j in range(len(pieces)) if j != k and tot[j] + tot[k] <= CAP
                  and unite([geo[i] for i in pieces[j]]).intersects(g)]
            if nb:
                j = min(nb, key=lambda j: tot[j])
                pieces[j] += pieces[k]
                del pieces[k]
                moved = True
                break
        if not moved:
            break
    return [[u for i in pc for u in ls[i]] for pc in pieces]


def piece_name(us):
    """A name for a split piece or a pack's remainder: the named second-level parent (a district or
    prefecture, not a province) holding most of its people, else its most populous unit."""
    for depth in range(1, len(us[0].parents)):
        tot = collections.Counter()
        for u in us:
            tot[u.parents[depth]] += u.pop
        (_, name), _ = tot.most_common(1)[0]
        if name:
            return name
    return max(us, key=lambda u: u.pop).name


# ---------------------------------------------------------------- main plan & metros

def build(taken_ids=None, quiet=False):
    """Everything up to the units' shares; cached for the test runs."""
    pop = Pop()
    europe, meta = europe_isos()
    ne = countries()
    netree = STRtree([g for _, g in ne])
    pk = packs()
    ms = metros(pop, ne, europe)
    nuts = load_nuts(europe)
    need = collections.defaultdict(list)
    for m in ms:
        m["countries"] = sorted(metro_countries(m, ne, netree) - FUA_COUNTRIES)
        for iso in m["countries"]:
            need[iso].append(m["area"])
    for q in pk.values():
        for iso in {ne[i][0] for i in netree.query(q["geom"], predicate="intersects")}:
            if iso in need:
                need[iso].append(q["geom"])
    units, sources = [], {}
    for iso in sorted(need):
        whole = unite([g for i, g in ne if i == iso])
        us, src = country_units(iso, meta, nuts, pop, unite(need[iso]), whole)
        if not us:
            log(f"  {iso}: no units")
            continue
        sources[iso] = src
        units += us
        pop.cache.clear()
        log(f"  {iso}: {src['kind']} {src['level']}, {len(us)} units, {sum(u.px is not None for u in us)} near")
    shares(units, ms, list(pk.values()))
    link_near(ms, units)
    return {"ms": ms, "units": units, "sources": sources, "packs": pk, "europe": europe, "pop": pop,
            "gb_cache": GB_CACHE}


def link_near(ms, units):
    """Each metro's `units_near` (which assign reads): the units with a share of its people."""
    near = collections.defaultdict(list)
    for u in units:
        for key in u.share:
            near[key].append(u)
    for m in ms:
        m["units_near"] = near[m["key"]]


def refill(st, jobs):
    """Plan state `st` gap-filled again by today's rule (refill_state), the moved units' shares redone (T-7282)."""
    changed = refill_state(st, jobs)
    for u in changed:
        u.share, u.pshare = {}, {}
    shares(changed, st["ms"], list(st["packs"].values()))
    link_near(st["ms"], st["units"])
    log(f"refill: {len(changed):,} units moved, their shares redone")


def plan(st, taken):
    """Rows for the metros, given the existing packs that are taken."""
    ms, units = st["ms"], st["units"]
    owned, dropped = assign(ms, units, taken)
    rows = []
    for m in ms:
        us = owned.get(m["key"])
        if not us:
            continue
        n = people(us, taken)
        if n < MIN_POP:
            dropped.append((m, f"{n / 1e6:.2f}M people outside existing packs"))
            continue
        pieces = split(us, taken, m["peak"]) if n > CAP else [us]
        lost_core = any(q["geom"].contains(m["peak"]) for q in taken.values())
        # the piece nearest the area's densest square km keeps the metro's name
        near = min(range(len(pieces)), key=lambda k: min(u.geom.distance(m["peak"]) for u in pieces[k]))
        for k, pc in enumerate(pieces):
            name = m["name"] if k == near and not lost_core else piece_name(pc)
            if not latin(name):
                name = next((s for s in m["alt_names"] + [max(pc, key=lambda u: u.pop).name] if latin(s)), name)
            if people(pc, taken) < MIN_POP:
                dropped.append((m, f"a split piece ({name}) of {people(pc, taken) / 1e6:.2f}M fits no neighbour"))
                continue
            rows.append({"metro": m, "units": pc, "people": people(pc, taken), "core": densest(pc, taken),
                         "name": name, "split": len(pieces) > 1})
    return rows, dropped


def outline_of(us, taken, before):
    g = unite([u.geom for u in us])
    cut = [q["geom"] for q in taken.values() if q["geom"].intersects(g)] + [b for b in before if b.intersects(g)]
    if cut:
        g = overlay(g, "difference", unite(cut))
    return polygonal(g)


def keep_order(rows, prev, start=0):
    """(order, id) for each row. A row keeps the order and id of the previous plan's row it shares
    the most people with (each used once, the largest shares first); the others follow the last,
    or `start` when that is later."""
    old = {}
    for j, o in enumerate(prev):
        for us in o["units"].values():
            for uid in us:
                old[uid] = j
    pairs = collections.Counter()
    for i, r in enumerate(rows):
        for u in r["units"]:
            if u.id in old:
                pairs[i, old[u.id]] += u.pop
    got, taken_j = {}, set()
    for (i, j), _ in pairs.most_common():
        if i not in got and j not in taken_j:
            got[i] = (prev[j]["order"], prev[j]["id"])
            taken_j.add(j)
    n = max(max((o["order"] for o in prev), default=0), start)
    out = []
    for i in range(len(rows)):
        if i not in got:
            n += 1
            got[i] = (n, None)
        out.append(got[i])
    gone = [prev[j]["name"] for j in range(len(prev)) if j not in taken_j]
    if gone:
        log(f"previous rows with no successor (their order and id stay unused): {gone}")
    return out


def metro_lead(iso, units):
    return max((u for u in units if u.iso == iso), key=lambda u: u.pop)


def finish(st, rows, taken=None, prev=(), others=()):
    """Order, ids, names, origins, time zones, extracts, archetypes; the rows as JSON. `prev`, the
    previous plan's rows, keeps their order and ids (keep_order); `others`, rows that stay beside
    them, keep theirs (new rows follow their last order and take no id of theirs)."""
    from timezonefinder import TimezoneFinder
    tf = TimezoneFinder()
    ex, kids = geofabrik()
    a2 = iso2s()
    taken = st["packs"] if taken is None else taken
    rank = {"uk": 0, "europe": 1, "world": 2}
    rows.sort(key=lambda r: (rank[r["metro"]["region"]], -r["people"]))
    keep = keep_order(rows, prev, max((o.get("order") or 0 for o in others), default=0))
    rows = [r for _, r in sorted(zip(keep, rows), key=lambda kr: kr[0][0])]
    keep.sort()
    used = set(st["packs"]) | {c["id"] for c in json.loads(REGISTRY.read_text(encoding="utf-8"))["cities"]}
    used |= {o["id"] for o in prev} | {o["id"] for o in others}
    used |= retired_ids()
    out, feats, before = [], [], []
    for (n, cid), r in zip(keep, rows):
        m = r["metro"]
        g = outline_of(r["units"], taken, before)
        before.append(g)
        x, y, _ = r["core"]
        lon, lat = INV.transform(x, y)
        tz = tf.timezone_at(lng=lon, lat=lat) or tf.closest_timezone_at(lng=lon, lat=lat)
        ll = to_ll(g)
        isos = sorted({u.iso for u in r["units"]})
        by = collections.Counter()
        for u in r["units"]:
            by[u.iso] += u.pop
        main_iso = by.most_common(1)[0][0]
        arch, module = ARCHETYPE.get(main_iso, ("D", None))
        if module == "england" and not all(u.id[:3] in ("TLC", "TLD", "TLE", "TLF", "TLG", "TLH", "TLI", "TLJ", "TLK")
                                           for u in r["units"]):
            arch, module = "D", None
        cid = cid or make_id(r["name"], used)
        row = {"order": n, "id": cid, "name": r["name"], "status": "planned", "region": m["region"],
               "countries": isos, "iso2": a2.get(main_iso), "people": round(r["people"]),
               "origin": [round(lon, 4), round(lat, 4)], "tz": tz, "utc_offset": std_offset(tz),
               "extracts": extracts(ll, ex, kids), "archetype": arch, "module": module,
               "units": {iso: [u.id for u in r["units"] if u.iso == iso] for iso in isos},
               "bbox": [round(v, 3) for v in ll.bounds], "source": m["source"]}
        sr = solve_region(main_iso, metro_lead(main_iso, r["units"]))
        if sr:
            row["solve_region"] = sr
        if r["split"]:
            row["split_of"] = m["name"]
        out.append(row)
        feats.append({"type": "Feature", "properties": {"order": n, "id": cid, "name": r["name"], "people": row["people"]},
                      "geometry": mapping(shapely.set_precision(ll, 1e-5))})
    return out, feats


def alone_row(r):
    """A metro row of a FUA country, planned alone (plan_metros)."""
    return r.get("kind") != "zone" and bool(r.get("units")) and set(r.get("countries", ())) <= FUA_COUNTRIES


def write(st, out, dropped):
    built = [{"id": q["id"], "name": q["name"], "status": "built"} for q in st["packs"].values()]
    old = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    # plan_zones' rows and the FUA countries' (plan_metros) stay as they are
    zone_rows = [r for r in old.get("metros", []) if r.get("kind") == "zone" or alone_row(r)]
    built = [b for b in built if b["id"] not in {r["id"] for r in zone_rows}]
    doc = {"note": "T-536, pipeline stage 4: written by pipeline/world_plan.py; the rules are in docs/world-run.md",
           "built": str(datetime.now().date()),
           "unit_sources": {**old.get("unit_sources", {}), **st["sources"]},
           "metros": out + zone_rows + built,
           "dropped": [{"name": m["name"], "source": m["source"], "reason": why} for m, why in dropped]
           + [d for d in old.get("dropped", []) if d.get("country") in FUA_COUNTRIES]}
    if "zones" in old:
        doc["zones"] = old["zones"]
    shared_lock.write_atomic(OUT, json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    regions = collections.Counter(r["region"] for r in out)
    log(f"{len(out)} planned metros ({dict(regions)}), {len(dropped)} dropped; {OUT}")


def test(st):
    """Plan each test pack's metro as if the pack did not exist."""
    res = {}
    for pid in TESTS:
        taken = {k: v for k, v in st["packs"].items() if k != pid}
        rows, _ = plan(st, taken)
        q = st["packs"][pid]
        ppl_pack = sum(u.pop * u.pshare.get(pid, 0) for u in st["units"])
        # the pack's people from the grid itself (units can miss pixels at coasts)
        _, _, p = st["pop"].inside(q["geom"])
        tot = float(p.sum())
        best = max(rows, key=lambda r: sum(u.pop * u.pshare.get(pid, 0) for u in r["units"]))
        inside = sum(u.pop * u.pshare.get(pid, 0) for u in best["units"])
        res[pid] = {"pack_people": round(tot), "planned": best["name"], "planned_people": round(best["people"]),
                    "coverage": round(inside / tot, 3), "pack_people_in_units": round(ppl_pack),
                    "units": len(best["units"])}
        log(f"  {pid}: {best['name']} {inside / tot:.1%} of the pack's {tot / 1e6:.2f}M; planned {best['people'] / 1e6:.2f}M "
            f"in {len(best['units'])} units")
    return res


def overlaps(feats, pk):
    """The largest overlap (km2) between any two of these extents, or one and an existing pack."""
    gs = [polygonal(to_moll(shape(f["geometry"]))) for f in feats] + [q["geom"] for q in pk.values()]
    tree = STRtree(gs)
    worst = 0.0
    for i in range(len(feats)):
        for j in tree.query(gs[i], predicate="intersects"):
            if j != i:
                worst = max(worst, overlay(gs[i], "intersection", gs[j]).area / 1e6)
    return worst


def picture(feats, pk, n=50):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    land = pyogrio.read_dataframe(f"zip://{NE}", columns=[])
    nxt = feats[:n]
    fig, axes = plt.subplots(1, 2, figsize=(22, 10), gridspec_kw={"width_ratios": [1.6, 1]})
    tab = plt.get_cmap("tab20")
    cols = [tab(i) for i in range(20) if i not in (14, 15)]  # tab20's greys read as existing packs
    cmap = lambda i: cols[i % len(cols)]  # noqa: E731
    for ax, box in zip(axes, [(-180, -58, 180, 80), (-11, 35, 45, 66)]):
        land.plot(ax=ax, color="#e8e6e1", edgecolor="#c9c6bf", linewidth=0.3)
        for q in pk.values():
            for g in shapely.get_parts(q["ll"]):
                ax.fill(*g.exterior.xy, color="#77736b", linewidth=0)
        for k, f in enumerate(nxt):
            g = shape(f["geometry"])
            for part in shapely.get_parts(g):
                ax.fill(*part.exterior.xy, color=cmap(k % 20), alpha=0.85, linewidth=0.4, edgecolor="#333")
            c = g.representative_point()
            if box[0] <= c.x <= box[2] and box[1] <= c.y <= box[3]:
                ax.annotate(f"{f['properties']['order']} {f['properties']['name']}" if ax is axes[1] else str(f["properties"]["order"]),
                            (c.x, c.y), fontsize=7 if ax is axes[1] else 6, ha="center", va="center")
        ax.set_xlim(box[0], box[2])
        ax.set_ylim(box[1], box[3])
        ax.set_aspect(1 / math.cos(math.radians((box[1] + box[3]) / 2)) if ax is axes[1] else 1)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].set_title(f"The next {len(nxt)} planned packs (colours, by order) and existing packs (grey)", fontsize=11)
    axes[1].set_title("Europe", fontsize=11)
    fig.tight_layout()
    path = artifacts() / "t536-next50.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    log(f"picture: {path}")


# An airport belongs to the zone of the city it serves; plan edits move the cases this lists. The city it serves is
# the zone, centre within AIR_SERVE_KM, with the most people over distance squared (distance floored at
# AIR_NEAR_KM, so an airport a few km from a small town's centre does not pick that town); a zone holding it that is
# not that city's, and has under 1/AIR_CITY_RATIO of its people, is listed.
AIR_PAX, AIR_SERVE_KM, AIR_NEAR_KM, AIR_CITY_RATIO = 1e6, 60.0, 10.0, 2.0


def km_between(lon1, lat1, lon2, lat2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 12742.0 * math.asin(math.sqrt(a))


def airport_misfits(ports, zones):
    """Airports over AIR_PAX passengers whose point is in another zone than the city they serve. `ports`
    [(code, name, lon, lat, passengers)], `zones` {id: {"name", "people", "origin": (lon, lat), "ll": outline}}.
    Returns [{airport, name, passengers, zone, zone_name, zone_people, city, city_name, city_people, km}], km from the
    airport to the city's centre, biggest airport first; an airport in no zone is not listed."""
    ids = list(zones)
    tree = STRtree([zones[i]["ll"] for i in ids])
    out = []
    for code, name, lon, lat, pax in sorted(ports, key=lambda p: -p[4]):
        if pax < AIR_PAX:
            continue
        held = [ids[j] for j in tree.query(shapely.Point(lon, lat), predicate="intersects")]
        if not held:
            continue
        zone = max(held, key=lambda i: zones[i]["people"])  # a point on a shared line: the bigger side
        best, pull = None, 0.0
        for i, z in zones.items():
            d = km_between(lon, lat, *z["origin"])
            if d <= AIR_SERVE_KM and z["people"] / max(d, AIR_NEAR_KM) ** 2 > pull:
                best, pull = i, z["people"] / max(d, AIR_NEAR_KM) ** 2
        if best is None or best == zone or zones[best]["people"] < AIR_CITY_RATIO * zones[zone]["people"]:
            continue
        z, c = zones[zone], zones[best]
        out.append({"airport": code, "name": name, "passengers": round(pax), "zone": zone, "zone_name": z["name"],
                    "zone_people": z["people"], "city": best, "city_name": c["name"], "city_people": c["people"],
                    "km": round(km_between(lon, lat, *c["origin"]), 1)})
    return out


AIR_ORPHAN_KM = 10.0


def airport_orphans(ports, zones):
    """Airports over AIR_PAX passengers that no zone takes (enrich_airports.owners_of's rule) with a zone within
    AIR_ORPHAN_KM: the ones a few hundred metres of coast or a border left out. `ports` [(code, name, lon, lat,
    passengers, country)], `zones` {id: {"country", "ll": outline}}. Returns [{airport, name, passengers, zone, km}]
    with the nearest zone, biggest airport first."""
    import enrich_airports as ea
    out = []
    for code, name, lon, lat, pax, country in sorted(ports, key=lambda p: -p[4]):
        if pax < AIR_PAX or ea.owners_of(lon, lat, country, {i: (z["country"], z["ll"]) for i, z in zones.items()}):
            continue
        p = shapely.Point(lon, lat)
        gaps = {i: km_between(lon, lat, *shapely.ops.nearest_points(z["ll"], p)[0].coords[0]) for i, z in zones.items()}
        zone = min(gaps, key=gaps.get)
        if gaps[zone] <= AIR_ORPHAN_KM:
            out.append({"airport": code, "name": name, "passengers": round(pax), "zone": zone, "km": round(gaps[zone], 1)})
    return out


def airport_check():
    """Every registered pack's outline against OurAirports' scheduled large and medium airports with FR24 passengers
    (market_zones' sources), listed as airport_misfits; written to artifacts/trainworld/airport-zones.json."""
    from market_zones import OURAIRPORTS_CSV, flights
    import csv
    pax = collections.Counter()
    f = json.loads(flights().read_text(encoding="utf-8"))
    fr = {k: (v[0], v[1]) for k, v in f["airports"].items()}
    for a, b, n, *_ in f["routes"]:
        pax[a] += n
        pax[b] += n
    ports = []
    with open(OURAIRPORTS_CSV, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["scheduled_service"] != "yes" or r["type"] not in ("large_airport", "medium_airport") or not r["iata_code"]:
                continue
            lon, lat = float(r["longitude_deg"]), float(r["latitude_deg"])
            # FR24 keeps some old codes (Berlin's BER is SXF): its airports within 5 km stand in
            n = pax[r["iata_code"]] or sum(pax[k] for k, (x, y) in fr.items() if abs(y - lat) < 0.1
                                           and km_between(lon, lat, x, y) <= 5.0)
            ports.append((r["iata_code"], r["name"], lon, lat, n, r["iso_country"]))
    pk = packs()
    country = {c["id"]: c["country"] for c in json.loads(REGISTRY.read_text(encoding="utf-8"))["cities"]}
    rows = {r["id"]: r for r in json.loads(OUT.read_text(encoding="utf-8"))["metros"]}
    zones = {i: {"name": q["name"], "people": rows[i]["people"], "origin": tuple(rows[i]["origin"]), "ll": q["ll"]}
             for i, q in pk.items() if i in rows and rows[i].get("people") and rows[i].get("origin")}
    found = airport_misfits([p[:5] for p in ports], zones)
    orphans = airport_orphans(ports, {i: {"country": country[i], "ll": q["ll"]} for i, q in pk.items() if i in country})
    for m in orphans:
        log(f"  {m['airport']} {m['name']} ({m['passengers'] / 1e6:.1f}M): in no zone, {m['km']} km from {m['zone']}")
    log(f"{len(orphans)} airports over {AIR_PAX / 1e6:.0f}M passengers in no zone, with a zone within {AIR_ORPHAN_KM:g} km")
    for m in found:
        log(f"  {m['airport']} {m['name']} ({m['passengers'] / 1e6:.1f}M): in {m['zone']} {m['zone_name']} "
            f"({m['zone_people'] / 1e6:.2f}M), serves {m['city']} {m['city_name']} ({m['city_people'] / 1e6:.2f}M, "
            f"{m['km']} km)")
    log(f"{len(found)} airports over {AIR_PAX / 1e6:.0f}M passengers in another zone than their city's, "
        f"of {sum(p[4] >= AIR_PAX for p in ports)}; {len(zones)} zones")
    artifacts().mkdir(parents=True, exist_ok=True)
    (artifacts() / "airport-zones.json").write_text(json.dumps({"misfits": found, "orphans": orphans}, indent=1, ensure_ascii=False), encoding="utf-8")
    return found


def test_row(st, pid, out):
    """The row an existing pack's metro gets when planned as if the pack did not exist, written as
    a one-row plan file. `test_of` names the pack, so its outline is not cut along it."""
    taken = {k: v for k, v in st["packs"].items() if k != pid}
    rows, _ = plan(st, taken)
    best = max(rows, key=lambda r: sum(u.pop * u.pshare.get(pid, 0) for u in r["units"]))
    done, _ = finish(st, rows, taken)
    row = next(r for r in done if r["name"] == best["name"] and r["people"] == round(best["people"]))
    row["test_of"] = pid
    doc = {"note": f"T-537: pack {pid}'s metro planned as if the pack did not exist (world_plan.py row)",
           "built": str(datetime.now().date()),
           "unit_sources": {iso: st["sources"][iso] for iso in row["countries"]}, "metros": [row]}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"{pid}: {row['name']} as {row['id']}, {row['people'] / 1e6:.2f}M people, "
        f"{sum(len(v) for v in row['units'].values())} units; {out}")


def metro_edits(iso, units, taken, rows):
    """METRO_EDITS' rows for plan(): each from its listed units, which no planned row may hold."""
    by = {u.id: u for u in units}
    held = {u.id for r in rows for u in r["units"]}
    out = []
    for name, ids in METRO_EDITS.get(iso, []):
        if held & set(ids):
            raise SystemExit(f"{iso}: the edit {name} takes units a metro holds: {sorted(held & set(ids))}")
        us = [by[i] for i in ids]
        m = {"key": f"edit-{name}", "name": name, "iso": iso, "region": "world", "alt_names": [],
             "source": {"plan_edit": "T-1004"}}
        out.append({"metro": m, "units": us, "people": people(us, taken), "core": densest(us, taken),
                    "name": name, "split": False})
    return out


def plan_metros(isos3):
    """A FUA country's metro rows planned alone (FUA_COUNTRIES, T-1015): its FUAs over 1M against
    its own units (no other country's lent, none of its lent to others), with METRO_EDITS, written
    beside every other row, which stay as they are. A rerun keeps each earlier row's order and id
    (keep_order), and a row the runner moved on its status while its units are the same."""
    import plan_config
    pop = Pop()
    ne = countries()
    pk = packs()
    doc = json.loads(OUT.read_text(encoding="utf-8"))
    rows = doc["metros"]
    for iso in isos3:
        if iso not in FUA_COUNTRIES:
            raise SystemExit(f"{iso} is not a FUA country (FUA_COUNTRIES)")
        ms = country_metros(pop, ne, iso)
        units, src = country_units(iso, None, None, pop, shapely.Polygon())
        shares(units, ms, list(pk.values()))
        link_near(ms, units)
        st = {"ms": ms, "units": units, "packs": pk}
        planned, dropped = plan(st, pk)
        planned += metro_edits(iso, units, pk, planned)
        for r in planned:
            r["name"] = METRO_NAMES.get(iso, {}).get(r["name"], r["name"])
        mine = [r for r in rows if alone_row(r) and r["countries"] == [iso]]
        others = [r for r in rows if r not in mine]
        out, _ = finish(st, planned, pk, prev=[r for r in mine if plan_config.is_plan_row(r) or held_row(r)],
                        others=others)
        was = {r["id"]: r for r in mine}
        for r in out:
            o = was.get(r["id"])
            if o and o["units"] == r["units"]:
                for k in ("status", "run", "gate_relax"):
                    if k in o:
                        r[k] = o[k]
            elif o and held_row(o):
                r["status"] = "held"
            log(f"  {r['order']:>4} {r['id']} {r['name']}: {r['people'] / 1e6:.2f}M, {len(r['units'][iso])} units, "
                f"{r.get('solve_region')}, extracts {r['extracts']}")
        gone = [r["id"] for r in mine if r["id"] not in {o["id"] for o in out}]
        if gone:
            log(f"  earlier rows with no successor, removed: {gone}")
        for m, why in dropped:
            log(f"  dropped {m['name']}: {why}")
        rows[:] = others + out
        doc["unit_sources"][iso] = src
        doc["dropped"] = [d for d in doc.get("dropped", []) if d.get("country") != iso] + [
            {"name": m["name"], "source": m["source"], "reason": why, "country": iso} for m, why in dropped]
        log(f"{iso}: {len(out)} metro rows, {sum(r['people'] for r in out) / 1e6:.1f}M people; {len(dropped)} dropped")
    shared_lock.write_atomic(OUT, json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    log(f"written {OUT}")


def main(argv):
    if argv and argv[0] == "metros":
        a3 = {v: k for k, v in iso2s().items() if k in FUA_COUNTRIES}
        return plan_metros([a3.get(c, c) for c in argv[argv.index("--countries") + 1].split(",")])
    if argv and argv[0] == "airports":
        return airport_check()
    if argv and argv[0] == "zones":
        have = json.loads(OUT.read_text(encoding="utf-8"))["unit_sources"]
        # several territories share an alpha-2 in Natural Earth (FR: France and Clipperton, T-779)
        a3 = {v: k for k, v in sorted(iso2s().items(), key=lambda kv: kv[0] in have)}
        cs = argv[argv.index("--countries") + 1].split(",")
        return plan_zones([a3[c] for c in cs], argv[argv.index("--out") + 1] if "--out" in argv else None,
                          "--replan" in argv, "--redo-hand" in argv)
    cache = plan_sources.STATE  # the units and their shares; --fresh rebuilds it
    if argv and argv[0] == "refill":
        st = load_state(check=False)
        out = Path(argv[argv.index("--out") + 1]).resolve() if "--out" in argv else cache
        if out == cache:
            keep = ROOT / "data/work/pre-refill" / f"state.{st.get('gb_cache')}.pkl"
            keep.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cache, keep)
            log(f"backed up to {keep}")
        refill(st, int(argv[argv.index("--jobs") + 1]) if "--jobs" in argv else 1)
        shared_lock.write_atomic(out, pickle.dumps(st))
        return log(f"written {out}")
    if cache.exists() and "--fresh" not in argv:
        st = load_state()
        st["pop"] = Pop()
    else:
        st = build()
        lack = unresolved(st)
        if lack:
            raise SystemExit("state.pkl not written: rows hold units this state lacks (T-5776): " + "; ".join(
                f"{iso} {len(ids)} ({', '.join(ids[:5])}{' ...' if len(ids) > 5 else ''})" for iso, ids in lack.items()))
        shared_lock.write_atomic(cache, pickle.dumps({k: v for k, v in st.items() if k != "pop"}))
    if argv and argv[0] == "row":
        return test_row(st, argv[1], argv[2])
    rows, dropped = plan(st, st["packs"])
    import plan_config
    have = json.loads(OUT.read_text(encoding="utf-8"))["metros"] if OUT.exists() else []
    prev = [r for r in have if (plan_config.is_plan_row(r) or held_row(r)) and not alone_row(r)]
    out, feats = finish(st, rows, prev=prev, others=[r for r in have if r.get("kind") == "zone" or alone_row(r)])
    # T-540: a row the runner moved on keeps its status and record while its units are the same
    was = {r["id"]: r for r in prev}
    for r in out:
        o = was.get(r["id"])
        if o and "gate_relax" in o and o["units"] == r["units"]:  # T-725: a per-row gate override (pack_gate.py)
            r["gate_relax"] = o["gate_relax"]
        if o and o["status"] != "planned" and o["units"] == r["units"]:
            r["status"] = o["status"]
            if "run" in o:
                r["run"] = o["run"]
        elif o and held_row(o):  # T-774: a hold is on the place, whatever its units became
            r["status"] = "held"
    write(st, out, dropped)
    if "check" in argv:
        log(f"largest overlap between planned extents or with a pack: {overlaps(feats, st['packs']):.3f} km2")
        picture(feats, st["packs"])
        res = test(st)
        artifacts().mkdir(parents=True, exist_ok=True)
        (artifacts() / "t536-coverage.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)  # logs go to cp1252 files under -I; unit names are not
    if sys.argv[1:2] in (["zones"], ["airports"]):  # zones takes the lock only to write (T-1088), airports never writes the plan
        main(sys.argv[1:])
    else:  # a replan rewrites the plan whole while runners set row statuses (T-786)
        with shared_lock.held("plan", "world_plan.py " + " ".join(sys.argv[1:])[:200]):
            main(sys.argv[1:])
