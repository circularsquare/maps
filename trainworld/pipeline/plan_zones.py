"""Whole-country zone planning for world_plan (T-723, T-4651; docs/zones.md 2).

Run through `python pipeline/world_plan.py zones --countries ES[,PT] [--out <plan.json>] [--replan] [--redo-hand]`.
"""
import collections
import difflib
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pyogrio
import shapely
from shapely import STRtree, contains_xy, union_all
from shapely.geometry import mapping, shape

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ground_detour  # noqa: E402
from country_rules import (  # noqa: E402
    ABSORB,
    ALONE_MIN,
    ARCHETYPE,
    COMMUTE_FLOWS,
    CORRIDORS,
    COUNTRY_TZ,
    DE_FACTO_TAKE,
    FUA_COUNTRIES,
    GAP_FILL,
    LEFT_OUT,
    MIN_DENSITY,
    ZONE_RULES,
)
from plan_sources import (  # noqa: E402
    ARCHIPELAGO_KM,
    CAP,
    CENSUS_PRE_SHARE,
    FUA_SHARE,
    FWD,
    INV,
    MIN_POP,
    NE_PLACES,
    OUT,
    REGISTRY,
    TOUCH_M,
    UCDB,
    UNIT_SHARE,
    WORK,
    ZONE_NAMES,
    Land,
    Pop,
    Unit,
    absorb,
    ascii_name,
    bridge_metro,
    census_isos,
    corridor_units,
    countries,
    country_units,
    de_facto,
    europe_isos,
    extracts,
    geofabrik,
    ground_km,
    ground_length,
    ground_near,
    ground_within,
    held_row,
    iso2s,
    land_pieces,
    latin,
    left_out,
    load_fua,
    load_nuts,
    load_state,
    load_ucdb,
    log,
    make_id,
    ne_cached,
    packs,
    polygonal,
    retired_ids,
    solve_region,
    state_lost,
    std_offset,
    taken_units,
    territory_whole,
    to_ll,
    to_moll,
)

# whole-country zones (T-723, docs/zones.md 2)
ZONE_MIN_POP = 100_000   # a zone under this joins a neighbouring zone of its region
ZONE_MIN_DENSITY = 20.0  # people a km2: an emptier unit stays dead space
ISLAND_KM = 150.0        # an island under ZONE_MIN_POP joins the most populous zone of its region this near
ZONE_FLOOR = 500_000     # zones grow to this within their region (Anita, 2026-10-20, T-788)
ZONE_CAP = 1_500_000     # a zone of ZONE_MIN_POP or more prefers neighbours keeping it within this
DEAD_KEEP = 0.8          # a unit under the density floor holding this share of the zone floor is a zone anyway (T-903: Bergen)
WRAP_HULL = 0.5          # zone A wraps B when this share of B's area lies in A's convex hull (T-1005)
WRAP_BORDER = 0.5        # and A holds this share of B's border with zones, metros and packs
RING_ROUNDS = 3          # ring cuts, each followed by a regroup of the halves (T-1087)
SHED_SHARE = 0.1         # an arm a wrapping zone sheds before halving holds at most this share of its people (T-1375)
# the merge rule (Anita, 2026-10-24, T-1140): a join passes when the neighbour gets this share of the
# zone's travel with its biggest partner, or else when the joined shape fills COMPACT_HULL of its
# convex hull (or no less than the bigger part's own share less COMPACT_SLACK)
PARTNER_SHARE = 0.5
COMPACT_HULL = 0.75
COMPACT_SLACK = 0.05
# T-4687: a join by shape alone also keeps the joined zone's people detour on the ground
# (ground_detour.py) within this of its flatter part's own, so no zone joins across a mountain range
MOUNTAIN_RISE = 0.30
# travel without commuting data (T-1140): GHSL people on GRAVITY_KM cells, people x people x the zone
# curve d^-0.8 exp(-d/30 km), pairs within GRAVITY_REACH_KM
GRAVITY_KM = 20.0
GRAVITY_REACH_KM = 200.0
# the floor relaxed for very big regions (Anita, 2026-10-24, T-1140): a zone covering this much holds
# enough at ZONE_MIN_POP (splits Montana in two, Fairbanks from Anchorage; Colorado as without it)
BIG_ZONE_KM2 = 100_000.0
# two zones each holding a GHSL urban centre of this many people (its centroid) join only as travel
# partners, never by shape alone (T-1191: Saskatoon's zone took Regina's, 240 km off, by shape)
CITY_POP = 100_000
# a country's `reach` rule (km, people), T-1191: a unit whose own centre has fewer people than this
# within this distance (GHS-POP, every country's, on REACH_CELL_KM cells) is dead space
REACH_CELL_KM = 5.0
# where commuting data exists, an unbuilt metro row takes a neighbouring free unit sending at least
# this share of its resident workers into it (T-1088; the US's own outlying-county rule)
BELT_SHARE = 0.25
# zone rows planned before the floor (T-723 to T-786) used ZONE_MIN_POP as theirs; a replan of those
# countries would regroup their unbuilt rows only
EUROPE_BOX = (-32.0, 27.0, 45.0, 72.0)  # lon/lat: a European country's units outside it (France's overseas départements) are not zoned (T-779)
GAP_JOIN_KEYS = ("gap", "corridor")  # the picks gap_join may hand to a built zone
# a zone's parts touch by land or across at most this much water (a bridge, a narrow strait): the
# `contiguous` rule of zone_groups (Anita, 2026-10-22: no exclaves)
WATER_GAP_KM = 10.0
# a zone holding fewer people once grouped is dead space, in every country (T-1984): such zones parked on their own
# figures (Vietnam's Muong Nhe, 40,000, and Con Dao, 6,800, T-1744; Whyalla, 24,000 between dead LGAs, T-1857)
ZONE_ALONE_MIN = 50_000
# T-1999: an island or exclave with no land neighbour in its region can merge with nothing, so it stays a zone down to
# this (Vieques with Culebra 10,600, Nantucket, Aland, Ceuta, Gorazde shipped); islets below it stay dead space (T-897)
CUT_OFF_MIN = 10_000
CUT_OFF_TOUCH_M = 100.0  # units this near count as land neighbours (slivers between boundary files)
# a GHS-FUA whose units (FUA_SHARE of their free people in it) hold this many free people is one zone, over the cap
# if need be, when zones each holding FUA_CUT_SHARE of its main urban centre's people split it (T-1984: the cap had cut
# Adelaide in two; the Red River and Mekong deltas' big FUAs are countryside round smaller centres, not cut)
FUA_WHOLE = 1_000_000
FUA_CUT_SHARE = 0.2
# a zone with a GHSL urban centre of this many people (centroid in it) is named after the biggest one (T-1995)
CENTRE_NAME_MIN = 100_000
SAME_PLACE = 0.85
# a zone's unit (not its most populous) with this many free people in pieces over SCATTER_KM from the rest of the
# zone is dead space (T-1984: "Unincorporated NT" put Yulara, Nhulunbuy and Alyangula in Darwin's zone, T-1857)
SCATTER_KM = 100.0
SCATTER_PEOPLE = 1_000
FAR_SHARE = 0.5  # and this share of the unit's own people
# gate checks whose relaxation describes the ground or the country's data, so a regrouped zone on the
# same units inherits it (T-1307); the rest are about the row's own figures (pop_vs_plan, a town's jobs
# share, the browser's test line, a named station) and stay with it
CARRY_RELAX = ("drive_factor_median", "water_points_in_water", "university_rate", "mean_commute_km")
# a big zone's long commutes: carried only to a zone of at least as many units as the old row
CARRY_IF_NO_SMALLER = ("mean_commute_km",)
# T-3375: a unit no row holds, empty or under the density floor (a port, an airport, an industrial estate with no
# residents: Singapore's Tuas and Pioneer), joins the metro holding this share of its land border, coast not counted
METRO_FILL_SHARE = 0.5
# T-4743 (her rule 11-29): a replan never leaves land a shipped zone holds in no zone, since players will have built
# there. A shipped zone row's units skip the density and reach tests, keep_zoned hands any still left over to a zone,
# and lost_cover measures what of each regrouped shipped row's old extent no row or pack covers after the splice. A unit left
# out on purpose (LEFT_OUT, de facto lines, zoned_only, outside Europe) is refused, not rezoned: it needs a look.
_REFUSED = []
LOST_KM2, LOST_PEOPLE = 1.0, 50  # slivers under both are boundary noise between unit sources


def unit_borders(simple):
    """{unit: {neighbour: its border along it, m}} for shapes within 1 km of each other."""
    ids = list(simple)
    tree = STRtree([simple[i] for i in ids])
    adj = {i: {} for i in ids}
    for a, i in enumerate(ids):
        near = simple[i].buffer(1000)
        for b in tree.query(near, predicate="intersects"):
            j = ids[b]
            if b > a:
                ln = simple[i].boundary.intersection(simple[j].buffer(1000)).length
                if ln > 0:
                    adj[i][j] = adj[j][i] = ln
    return adj


def zone_groups(units, free, region, floor=ZONE_MIN_POP, cap=ZONE_CAP, contiguous=False, fixed=(), flows=None,
                fixed_units=None, big_km2=0.0, cities=(), join_km=0.0, whole=None, core=None, fua_zones=None,
                alone_min=ZONE_ALONE_MIN, takers=(), arms_to=None):
    """Free units (ids) grouped into zones, smallest first, until each holds `floor` people, or
    ZONE_MIN_POP over `big_km2` (T-1140, docs/zones.md 2). A zone under ZONE_MIN_POP joins the zone of
    its region it travels with most (`flows`; the longest border breaking ties) whose union wraps
    nothing, or the first when every one does (T-1191). A bigger one joins a
    neighbour of its region keeping the two within `cap` that passes `accept`: a travel partner
    first, by nearest people centre, and only when none is one, a compact join, never between two
    zones each holding a unit of `cities`, nor (with `join_km`) between people centres farther apart
    (T-1191); the first whose union
    wraps no other zone and no `fixed` area (`wraps`, T-1087). With none within the cap, the smallest
    passing neighbour, unless it holds 80% of `floor`, when it stays as it is. Under 80% of `floor`
    with no neighbour of its region passing, another region's neighbour that passes. Nothing passing,
    it stays as it is. When every join wraps, one holding 80% of `floor` stays; a smaller one joins
    anyway and the ring cut takes it apart.
    With no neighbour left in its region (a small region, or Osttirol cut off from Tirol) it joins one
    of another region, unless it already holds 80% of `floor` (by land or across water). An island
    (no land border with any unit) joins the most populous zone of its region within ISLAND_KM, or
    within 10 km once it holds ZONE_MIN_POP (the Isle of Wight stays alone). One that can join nothing
    stays as it is (Ceuta). With `contiguous` (T-897), a zone with no land neighbour left joins the
    nearest zone within WATER_GAP_KM across water instead of the island rule, so every zone's parts
    touch, and islands of one region within ARCHIPELAGO_KM join as one.
    Then each zone still wrapping something sheds its smallest arm that ends the wrap when the arm has
    a home (`shed`, `home`, T-1375: the wrapped row, one of `takers`, which `arms_to` gets {row id:
    [units]}; a zone; or alone over `alone_min`), else is cut in two across it (`cut`), and the pieces
    regroup, a half whose every join wraps staying as it is, RING_ROUNDS times at most. Last, the zones each
    holding FUA_CUT_SHARE of a big GHS-FUA's main urban centre (`core`, big_fuas) are made one whatever
    the cap, though while over it its biggest piece outside the FUA's units (`whole`) holding
    ZONE_ALONE_MIN and under FUA_CUT_SHARE of the centre is shed, and the shed pieces under the floor
    regroup by the merge rule, never into a reunited city (`barred`, T-1994); `fua_zones` gets
    {lead: FUA} of each (T-1984). `fixed`: the metro rows and built packs, [{id, name, geom (Mollweide),
    xy (people centre)}]. `flows`: {key: {key: n}}, travel both ways between units (or a fixed area's
    own key); `fixed_units`: {fixed id: [units or keys]}, the fixed areas' shares of `flows`. Returns
    ({lead id: [units]}, [log lines])."""
    by = {u.id: u for u in units}
    # simplifying can leave invalid rings, which the unions below fail on (T-897, China's counties)
    simple = {u.id: polygonal(u.geom.simplify(500)) for u in units}
    adj = unit_borders(simple)
    cen = {}  # each free unit's people centre
    for i in free:
        x, y, p = by[i].px
        s = float(p.sum())
        c = simple[i].representative_point() if s <= 0 else None
        cen[i] = (c.x, c.y) if c is not None else (float((x * p).sum()) / s, float((y * p).sum()) / s)
    zones = {i: [i] for i in free}
    owner = {i: i for i in free}
    lines, shapes = [], {}

    def ppl(z):
        return sum(by[i].free for i in zones[z])

    def centre(z):
        n = ppl(z)
        if n <= 0:
            return cen[zones[z][0]]
        return (sum(cen[i][0] * by[i].free for i in zones[z]) / n, sum(cen[i][1] * by[i].free for i in zones[z]) / n)

    def geo(z):  # a zone's lead and unit count name its shape (a cut's halves drop theirs)
        k = (z, len(zones[z]))
        if k not in shapes:
            shapes[k] = union_all([simple[i] for i in zones[z]])
        return shapes[k]

    def nbrs(z):
        out = {}
        for i in zones[z]:
            for j, ln in adj[i].items():
                o = owner.get(j)
                if o is not None and o != z:
                    out[o] = out.get(o, 0.0) + ln
        return out

    km2 = {i: simple[i].area / 1e6 for i in free}

    def full(z):
        n = ppl(z)
        return n >= floor or (big_km2 and n >= ZONE_MIN_POP and sum(km2[i] for i in zones[z]) >= big_km2)

    farea = {k: ("f", f) for f, ks in (fixed_units or {}).items() for k in ks}
    flows = flows or {}

    def travel(z, ids=None):
        """{area: travel} between zone z (or units `ids`) and every other zone (("z", lead)), fixed area
        (("f", id)) and dead space as one area (("d",), T-1191: else a city ringed by dead space has its one
        far neighbour as its biggest partner, Regina Saskatoon's)."""
        ids = zones[z] if ids is None else ids
        to, mine = {}, set(ids)
        for i in ids:
            for j, n in flows.get(i, {}).items():
                if j in mine:
                    continue
                a = ("z", owner[j]) if j in owner else farea.get(j, ("d",))
                to[a] = to.get(a, 0.0) + n
        return to

    def hull(g):
        h = g.convex_hull.area
        return g.area / h if h else 1.0

    detours = {}

    def detour(ids):
        k = frozenset(ids)
        if k not in detours:
            ps = [by[i].px for i in ids if by[i].px is not None]
            detours[k] = ground_detour.people_detour(*(np.concatenate([q[j] for q in ps]) for j in range(3)), INV) if ps else None
        return detours[k]

    def mountains(z, o):
        """How much the joined zone's people detour exceeds the flatter part's own (T-4687)."""
        u, a, b = detour(zones[z] + zones[o]), detour(zones[z]), detour(zones[o])
        return 0.0 if None in (u, a, b) else u - min(a, b)

    def accept(z, o):
        """(passes, how): o gets PARTNER_SHARE of z's travel with its biggest partner, or the union of
        the two is compact (T-1140)."""
        if join_km and ground_km(centre(z), centre(o)) > join_km:
            return False, f"centres {ground_km(centre(z), centre(o)):.0f} km apart"
        to = travel(z)
        top = max((v for a, v in to.items() if a[0] != "z" or a[1] not in barred), default=0.0)  # T-1994
        r = to.get(("z", o), 0.0) / top if top else 0.0
        if r >= PARTNER_SHARE:
            return True, f"partner {r:.2f}"
        if cities and any(i in cities for i in zones[z]) and any(i in cities for i in zones[o]):
            return False, f"partner {r:.2f}, two cities"
        bigger = max((geo(z), geo(o)), key=lambda g: g.area)
        c = hull(union_all([geo(z), geo(o)]))
        if c >= min(COMPACT_HULL, hull(bigger) - COMPACT_SLACK):
            rise = mountains(z, o)
            if rise > MOUNTAIN_RISE:
                return False, f"partner {r:.2f}, compact {c:.2f}, mountains {rise:.2f}"
            return True, f"compact {c:.2f}"
        return False, f"partner {r:.2f}, compact {c:.2f}"

    # each fixed area's border with the free units and the other fixed areas (its land border), and
    # each free unit's border along it
    fx = [dict(f) for f in fixed]
    ftree = STRtree([simple[i] for i in free]) if free else None
    for f in fx:
        f["near"] = f["geom"].buffer(1000)
        f["units"] = {}
        for b in (ftree.query(f["near"], predicate="intersects") if ftree else ()):
            i = free[b]
            ln = simple[i].boundary.intersection(f["near"]).length
            if ln > 0:
                f["units"][i] = ln
    for f in fx:
        land = 0.0
        if f["units"]:
            land = f["geom"].boundary.intersection(union_all([simple[i] for i in f["units"]]).buffer(1000)).length
        for o in fx:
            if o is not f and o["geom"].intersects(f["near"]):
                land += f["geom"].boundary.intersection(o["near"]).length
        f["land"] = land
    fx = [f for f in fx if f["land"] > 0]

    def wrapped(gq, land, hull, near, b):
        c0, c1, c2, c3 = gq.bounds
        if c0 > b[2] or c2 < b[0] or c1 > b[3] or c3 < b[1] or not land or not gq.intersects(near):
            return False
        return gq.intersection(hull).area >= WRAP_HULL * gq.area and gq.boundary.intersection(near).length >= WRAP_BORDER * land

    def wraps(z, o):
        """T-1005, T-1087: whether the union of z and o wraps another zone or a fixed area: half of its
        area in the union's convex hull, the union holding half of its border with zones and fixed
        areas (coast, dead space and other countries do not count)."""
        return bool(wrapped_by(union_all([geo(z), geo(o)]), (z, o), first=True))

    def wrapped_by(m, skip=(), skip_f=None, first=False):
        """The zones (("z", lead)) and fixed areas (("f", index)) that shape m wraps, but those in `skip`
        and fixed area `skip_f`; with `first`, at most the first found."""
        hull, near = m.convex_hull, m.buffer(1000)
        b = near.bounds
        out = set()
        for q in zones:
            if q not in skip:
                gq = geo(q)
                c0, c1, c2, c3 = gq.bounds
                if c0 > b[2] or c2 < b[0] or c1 > b[3] or c3 < b[1]:
                    continue
                land = sum(nbrs(q).values()) + sum(f["units"].get(i, 0.0) for f in fx for i in zones[q])
                if wrapped(gq, land, hull, near, b):
                    out.add(("z", q))
                    if first:
                        return out
        for n, f in enumerate(fx):
            if n != skip_f and wrapped(f["geom"], f["land"], hull, near, b):
                out.add(("f", n))
                if first:
                    return out
        return out

    barred = set()  # zones nothing joins: a reunited city, while its shed pieces regroup (T-1994)

    def merge(only=None):
        done = set()
        while True:
            small = sorted((ppl(z), z) for z in zones if z not in done and (only is None or z in only) and not full(z))
            if not small:
                break
            n, z = small[0]
            g = geo(z)
            nb = {o: ln for o, ln in nbrs(z).items() if o not in barred}
            same = [o for o in zones if o != z and region[o] == region[z] and o not in barred]
            border = {o: ln for o, ln in nb.items() if region[o] == region[z]}
            # T-788: Rijeka and Istria (0.46M) took all of Slavonia across the region line, a zone 460 km
            # long; one near the floor stays as it is rather than join another region's
            if not border and n < 0.8 * floor:
                border = dict(nb)
            island = all(j in zones[z] for i in zones[z] for j in adj[i])
            into, how, why = None, "", "no zone beside it"
            if border and n < ZONE_MIN_POP:
                to = travel(z)
                # T-1191: the biggest partner whose union wraps nothing, else the biggest (remnants of a
                # gun round Gwangju built a ring that the cut then split between Mokpo and Muan)
                cand = sorted(border, key=lambda o: (to.get(("z", o), 0.0), border[o]), reverse=True)
                into = next((o for o in cand if not wraps(z, o)), cand[0])
                km = ground_length(g.boundary.intersection(geo(into).buffer(1000))) / 1000
                how = f"biggest partner{' that wraps nothing' if into != cand[0] else ''}, shared border {km:.0f} km"
            elif border:
                c = centre(z)
                fit = sorted((o for o in border if n + ppl(o) <= cap), key=lambda o: math.dist(c, centre(o)))
                how = "nearest centre"
                if not fit and n >= 0.8 * floor:
                    why = "no neighbour within the cap"
                elif not fit:  # nothing fits: the smallest, so no zone grows far past the cap
                    fit = sorted(border, key=lambda o: (ppl(o), -border[o]))
                    how = "smallest neighbour, none within the cap"
                ok = {o: accept(z, o) for o in fit}
                good = [o for o in fit if ok[o][0]]
                if fit and not good and n < 0.8 * floor:
                    # T-1140: as when its region has no zone left, another region's neighbour (Kootenai
                    # ID with Spokane)
                    other = sorted((o for o in nb if o not in border and n + ppl(o) <= cap), key=lambda o: math.dist(c, centre(o)))
                    ok.update({o: accept(z, o) for o in other})
                    good = [o for o in other if ok[o][0]]
                    if good:
                        how += ", none of its region passing"
                part = [o for o in good if ok[o][1].startswith("partner")]
                if fit and not good:
                    why = "no neighbour is a partner or makes a compact zone"
                fit = part or good
                if fit:
                    into = next((o for o in fit if not wraps(z, o)), None)
                    if into is not None:
                        how += (" that wraps nothing" if into != fit[0] else "") + f", {ok[into][1]}"
                    elif into is None and n < 0.8 * floor and only is None:
                        into, how = fit[0], "every join wraps; left to the ring cut"
                    elif into is None:  # a cut's half joining anyway would only rebuild the ring
                        why = "every join would wrap"
            elif contiguous:
                # T-897 (Anita, 2026-10-22): no exclaves; across water only as far as a bridge or a narrow
                # strait reaches, to the nearest zone, its own region's first; another region's only under
                # 80% of the floor, as by land (T-1015: South Jersey took Delaware's zone across the bay)
                pools = [same] + ([[o for o in zones if o != z and region[o] != region[z] and o not in barred]]
                                  if n < 0.8 * floor else [])
                for pool in pools:
                    near = [(d, pool[k]) for k, d in ground_near(g, [geo(o) for o in pool], WATER_GAP_KM * 1000).items()]
                    if near:
                        into = min(near)[1]
                        how = f"across water, {min(near)[0] / 1000:.0f} km"
                        break
                if into is None and island:
                    # an archipelago is one zone (Penghu, Kinmen, Matsu): an island joins the nearest
                    # island zone of its region within ARCHIPELAGO_KM, never the mainland's
                    def alone(o):
                        return all(j in zones[o] for i in zones[o] for j in adj[i])
                    isles = [o for o in same if alone(o)]
                    near = sorted((d, isles[k]) for k, d in ground_near(g, [geo(o) for o in isles], ARCHIPELAGO_KM * 1000).items())
                    if near:
                        into = near[0][1]
                        how = f"archipelago, {near[0][0] / 1000:.0f} km"
            elif island:
                reach = ISLAND_KM if n < ZONE_MIN_POP else 10.0
                gap = {same[k]: d for k, d in ground_near(g, [geo(o) for o in same], reach * 1000).items()} if same else {}
                if gap:
                    into = max(gap, key=lambda o: (ppl(o), o))
                    how = f"island, {gap[into] / 1000:.0f} km"
            if into is None:
                done.add(z)
                lines.append(f"  {by[z].name} ({n:,.0f}) stays as it is: {'an island with no zone within reach' if island else why}")
                continue
            if region[into] != region[z]:
                how += ", another region"
            lines.append(f"  {by[z].name} ({n:,.0f}) joins {by[into].name} ({how})")
            for i in zones[z]:
                owner[i] = into
            zones[into] += zones.pop(z)

    def rings():
        """[(strength, zone, (kind, what))]: each zone wrapping a zone ("z", lead) or a fixed area
        ("f", index), the strongest first."""
        shp = [("z", k) for k in zones] + [("f", n) for n in range(len(fx))]
        gs = [geo(k) if t == "z" else fx[k]["geom"] for t, k in shp]
        nears = [g.buffer(1000) for g in gs]
        tree = STRtree(gs)
        nb = [{} for _ in shp]  # a: {b: b's border along a}
        for a in range(len(shp)):
            for b in tree.query(nears[a], predicate="intersects"):
                if b != a:
                    nb[a][int(b)] = gs[b].boundary.intersection(nears[a]).length
        out = []
        for a, (t, k) in enumerate(shp):
            if t != "z":
                continue
            hull = gs[a].convex_hull
            for b, ln in nb[a].items():
                land = sum(nb[x].get(b, 0.0) for x in nb[b])
                if not land or not gs[b].area:
                    continue
                ih = gs[b].intersection(hull).area / gs[b].area
                if ih >= WRAP_HULL and ln / land >= WRAP_BORDER:
                    out.append((ih + ln / land, k, shp[b]))
        return sorted(out, reverse=True)

    def around(z, c):
        """Zone z's units by direction from point c, the circle opened at the widest gap, and the links
        that hold them together."""
        ang = sorted((math.atan2(cen[i][1] - c[1], cen[i][0] - c[0]), i) for i in zones[z])
        gaps = [(ang[(a + 1) % len(ang)][0] - ang[a][0]) % (2 * math.pi) for a in range(len(ang))]
        start = (max(range(len(gaps)), key=lambda a: gaps[a]) + 1) % len(ang)
        order = [ang[(start + a) % len(ang)][1] for a in range(len(ang))]
        links = {i: set(adj[i]) for i in order}
        if contiguous:  # the zone's own joins across water hold it together too
            gs = [simple[i] for i in order]
            t = STRtree(gs)
            for i in order:
                for b in ground_near(simple[i], gs, WATER_GAP_KM * 1000, t):
                    links[i].add(order[b])
        return order, links

    def shed(z, t, b, c):
        """T-1375: the fewest people at one end of zone z's circle round c, under ZONE_MIN_POP and
        SHED_SHARE of z's (an arm), whose loss leaves the rest of z in one piece and no longer wrapping b:
        (rest, arm), or None. Whistler and Pemberton round Vancouver's row made the even cut split
        Abbotsford from Chilliwack."""
        order, links = around(z, c)
        if t == "f":
            gb, land = fx[b]["geom"], fx[b]["land"]
        else:
            gb = geo(b)
            land = sum(nbrs(b).values()) + sum(f["units"].get(i, 0.0) for f in fx for i in zones[b])
        ends = [(order[:s], order[s:]) for s in range(1, len(order))]
        ends += [(order[s:], order[:s]) for s in range(1, len(order))]
        best, most = None, min(ZONE_MIN_POP, SHED_SHARE * ppl(z))
        for arm, rest in ends:
            n = sum(by[i].free for i in arm)
            if n >= most or (best and n >= best[0]):
                continue
            if not (one_piece(arm, links) and one_piece(rest, links)):
                continue
            m = union_all([simple[i] for i in rest])
            near = m.buffer(1000)
            if not wrapped(gb, land, m.convex_hull, near, near.bounds):
                best = (n, sorted(rest, key=lambda i: i != z), arm)  # the rest keeps z's lead
        return best[1:] if best else None

    def home(z, t, b, arm):
        """Where an arm shed from zone z round b goes (T-1375), or None, when z is halved instead (no rule
        may leave its people dark): ("f", b), the fixed area b itself when it is a plan row in `takers`,
        the arm touches it, it is the arm's biggest travel partner and the two wrap nothing b alone
        does not (Whistler and Pemberton to Vancouver); else ("z", o), a zone it touches whose union with
        it wraps nothing, its biggest partner first; else ("alone",) when it holds `alone_min`."""
        ag = union_all([simple[i] for i in arm])
        to = travel(z, arm)
        if t == "f" and fx[b]["id"] in takers and any(fx[b]["units"].get(i, 0.0) > 0 for i in arm):
            if max(to, key=to.get, default=None) == ("f", fx[b]["id"]):
                g = fx[b]["geom"]
                if not wrapped_by(union_all([g, ag]), (z,), b) - wrapped_by(g, (z,), b):
                    return ("f", b)
        near = {owner[j] for i in arm for j in adj[i] if j in owner and owner[j] != z}
        for o in sorted(near, key=lambda o: to.get(("z", o), 0.0), reverse=True):
            if not wrapped_by(union_all([ag, geo(o)]), (z, o), first=True):
                return ("z", o)
        if sum(by[i].free for i in arm) >= alone_min:
            return ("alone",)
        return None

    def cut(z, c):
        """Zone z's units by direction from point c, the circle opened at the widest gap, split where the
        two halves' people are most even with both in one piece; None when no split is."""
        order, links = around(z, c)
        tot, run, best = sum(by[i].free for i in order), 0.0, None
        for s in range(1, len(order)):
            run += by[order[s - 1]].free
            if best is None or abs(run - tot / 2) < best[0]:
                a, b = order[:s], order[s:]
                if one_piece(a, links) and one_piece(b, links):
                    best = (abs(run - tot / 2), a, b)
        return best[1:] if best else None

    def one_piece(ids, links):
        ids = set(ids)
        start = next(iter(ids))
        seen, front = {start}, [start]
        while front:
            nxt = []
            for i in front:
                for j in links[i]:
                    if j in ids and j not in seen:
                        seen.add(j)
                        nxt.append(j)
            front = nxt
        return len(seen) == len(ids)

    def name(t, k):
        return by[k].name if t == "z" else fx[k]["name"]

    merge()
    arms_to = {} if arms_to is None else arms_to
    for rnd in range(RING_ROUNDS):
        rs = rings()
        if not rs:
            break
        touched = set()
        for _, a, (t, b) in rs:
            if a in touched or a not in zones or (t == "z" and (b not in zones or b in touched)):
                continue
            c = fx[b]["xy"] if t == "f" else centre(b)
            got = shed(a, t, b, c) if len(zones[a]) > 1 else None
            to = home(a, t, b, got[1]) if got else None
            if to:
                rest, arm = got
                zones.pop(a)
                zones[rest[0]] = rest
                shapes.pop((rest[0], len(rest)), None)
                for i in rest:
                    owner[i] = rest[0]
                touched.add(rest[0])
                where = name(*to[:2]) if to[0] != "alone" else "a zone of its own"
                lines.append(f"  ring cut {rnd + 1}: {by[a].name} wraps {name(t, b)}, sheds {by[arm[0]].name} "
                             f"({len(arm)} units, {sum(by[i].free for i in arm):,.0f}) to {where}")
                if to[0] == "f":
                    for i in arm:
                        owner.pop(i)
                        farea[i] = ("f", fx[b]["id"])
                    arms_to.setdefault(fx[b]["id"], []).extend(arm)
                else:
                    lead = to[1] if to[0] == "z" else arm[0]
                    zones[lead] = zones.get(lead, []) + arm
                    shapes.pop((lead, len(zones[lead])), None)
                    for i in arm:
                        owner[i] = lead
                    # an arm standing alone stays out of the regroup, which would only rejoin it to the rest
                    touched.add(lead if to[0] == "z" else rest[0])
                continue
            got = cut(a, c) if len(zones[a]) > 1 else None
            if not got and t == "z" and ppl(a) + ppl(b) <= cap:
                # one unit round a city (Wrocławski round Wrocław) takes what it wraps
                lines.append(f"  ring cut {rnd + 1}: {by[a].name} wraps {by[b].name}, joined")
                for i in zones[b]:
                    owner[i] = a
                zones[a] += zones.pop(b)
                touched |= {a, b}
                continue
            if not got:
                lines.append(f"  ring cut {rnd + 1}: {by[a].name} wraps {name(t, b)}, no cut keeps both halves in one piece")
                continue
            zones.pop(a)
            for h in got:
                zones[h[0]] = list(h)
                shapes.pop((h[0], len(h)), None)
                for i in h:
                    owner[i] = h[0]
                touched.add(h[0])
            lines.append(f"  ring cut {rnd + 1}: {by[a].name} wraps {name(t, b)}, cut into {by[got[0][0]].name} "
                         f"({len(got[0])} units) and {by[got[1][0]].name} ({len(got[1])})")
        merge(only=touched)
    for _, a, (t, b) in rings():
        lines.append(f"  ring left: {by[a].name} wraps {name(t, b)}")
    shed_all = set()
    for f, cu in sorted((core or {}).items()):
        held = {z: sum(cu.get(i, 0.0) for i in ids) for z, ids in zones.items()}
        tot = sum(held.values())
        mostly = sorted((z for z, n in held.items() if tot and n >= FUA_CUT_SHARE * tot), key=lambda z: -held[z])
        if len(mostly) < 2:
            continue
        ids = [i for z in mostly for i in zones.pop(z)]
        rest, seen, pieces = {i for i in ids if whole.get(i) != f}, set(), []
        for s in sorted(rest):
            if s in seen:
                continue
            piece, front = {s}, [s]
            while front:
                front = [j for i in front for j in adj[i] if j in rest and j not in piece]
                piece.update(front)
            seen |= piece
            pieces.append(sorted(piece, key=lambda i: -by[i].free))
        # over the cap only by the FUA itself: its biggest outlying piece that can be a zone goes, until it fits
        n, shed = sum(by[i].free for i in ids), []
        for p in sorted(pieces, key=lambda p: -sum(by[i].free for i in p)):
            m = sum(by[i].free for i in p)
            if n <= cap or m < ZONE_ALONE_MIN:
                break
            if sum(cu.get(i, 0.0) for i in p) >= FUA_CUT_SHARE * tot:  # part of the centre, which stays whole
                continue
            shed.append(p)
            n -= m
        out = {i for p in shed for i in p}
        keep = sorted((i for i in ids if i not in out), key=lambda i: -(by[i].free if whole.get(i) == f else -1))
        for grp in [keep] + shed:
            zones[grp[0]] = grp
            for i in grp:
                owner[i] = grp[0]
        fua_zones[keep[0]] = f
        barred.add(keep[0])
        shed_all |= {p[0] for p in shed}
        lines.append(f"  {f[1]}'s functional urban area: the {len(mostly)} zones its centre was split between made one, {sum(by[i].free for i in keep):,.0f} "
                     f"people" + "".join(f"; {by[p[0]].name} ({sum(by[i].free for i in p):,.0f}) outside it shed"
                                         for p in shed))
    # a shed piece under the floor regroups by the merge rule, never back into a reunited city
    merge(only=shed_all)
    return zones, lines


def zone_name(s, iso=None, parents=()):
    """A unit's name without its kind ("Rostock, Kreisfreie Stadt", "Arr. Leuven", "Aksaray merkez", "City of Masbate")
    or second language. `parents`: the unit's (id, name) parents; a Philippine city named like one keeps its kind
    ("Tarlac City" in Tarlac province)."""
    if "Ã" in s:  # T-1191: geoBoundaries' Canadian names are UTF-8 read as Latin-1 ("QuÃ©bec")
        for enc in ("latin-1", "cp1252"):
            try:
                s = s.encode(enc).decode("utf-8")
                break
            except UnicodeError:
                pass
    s = s.split("/")[0].strip().rstrip("*")  # geoBoundaries cuts Canada's long names with a "*"
    s = re.sub(r",\s*(Kreisfreie Stadt|Landkreis|Stadtkreis|Kreis)$", "", s)
    if iso == "CHN":  # T-897: "Xinhui District", "Weichang Manchu and Mongol Autonomous County"
        s = re.sub(r"\s+((\w+ )*(and \w+ )?Autonomous (County|Banner)|County|District|City|Banner|New Area|Forest Area|Special District)$", "", s)
    s = re.sub(r"^(Landkreis|Kreis|Regionalverband|Arr\.|Arrondissement|Bezirk)\s+", "", s)
    if iso in ("USA", "PRI"):  # census_units' "Kern County, CA"
        s = re.sub(r", [A-Z]{2}$", "", s)
    if iso == "KOR":  # T-1191: "Cheongju-si", "Nam-gu [South District]"; a gu keeps its kind ("Jung-gu")
        s = re.sub(r"\s*\[[^\]]*\]$", "", s)
        s = re.sub(r"-(si|gun)$", "", s)
    if iso == "TUR":  # T-5057: an il's central ilce ("Niğde (merkez)", "Afyonkarahisar (Merkez İlçe)", "Rize merkezi")
        s = re.sub(r"\s+(\([Mm]erkez( İlçe)?\)|[Mm]erkezi?|District)$", "", s)
    if iso == "THA":  # T-5057: a province's capital amphoe ("Mueang Chiang Mai")
        s = re.sub(r"^Mueang\s+", "", s)
    if iso == "BGD":  # T-5057: a district's capital upazila ("Feni Sadar")
        s = re.sub(r"\s+Sadar$", "", s)
    if iso == "PHL":  # T-5057: PSGC's "City of Masbate", "Iligan City"
        bare = re.sub(r"^City of\s+|\s+City$", "", s)
        key = lambda t: "".join(c for c in ascii_name(t).lower() if c.isalpha())  # noqa: E731
        if bare != s:  # its province's name it keeps as people write it ("Tarlac City")
            s = f"{bare} City" if key(bare) in {key(p[1]) for p in parents if p and p[1]} else bare
    if iso == "MAR":  # T-2897: "Province de Nador إقليم الناظور", "Préfecture d'Oujda-Angad ...", "Tata Province"
        s = re.sub(r"[؀-ۿⴰ-⵿].*$", "", s).strip()
        s = re.sub(r"^(Province|Pr[ée]fecture)\s+(de\s+|d')", "", s)
        s = re.sub(r"\s+(Province|Prefecture)$", "", s)
    return s.strip()


def carried_names(iso, old, by, groups):
    """T-5057: {unit id: (name, old row id)}: for each replaced zone row, the unit its shown name (zone-names.json's,
    else its plan name) belongs to, its place: its unit named alike (City of Masbate for Masbate), else the one holding
    its origin. A new zone led by that unit (its most populous) takes the name, so a zone keeps the name players know
    where its city goes (Trabzon, which the plan named Ortahisar), unless an urban centre of another name names the new
    zone (Vigan's, led by Candon). Rows whose units recur keep their own."""
    hand = json.loads(ZONE_NAMES.read_text(encoding="utf-8")) if ZONE_NAMES.exists() else {}
    recur = {tuple(sorted(ids)) for ids in groups.values()}
    out = {}
    for r in old:
        us = [i for i in r["units"][iso] if i in by]
        if not us or tuple(sorted(r["units"][iso])) in recur:
            continue
        name = (hand.get(r["id"]) or {}).get("name") or r["name"]  # as the game shows it, its own cleaning to come
        place = next((i for i in us if same_place(zone_name(name, iso), zone_name(by[i].name, iso, by[i].parents))), None)
        if place is None and r.get("origin"):
            pt = shapely.Point(*FWD.transform(*r["origin"]))
            place = next((i for i in us if by[i].geom.contains(pt)), None)
        out[us[0] if place is None else place] = (name, r["id"])
    return out


def commute_flows(iso):
    """{home unit: {work unit: workers}} from COMMUTE_FLOWS, or None for a country without. The ACS
    table gives Connecticut by planning region, which matches no 2020 county."""
    path = COMMUTE_FLOWS.get(iso)
    if not path:
        return None
    import pandas as pd
    t = pd.read_excel(path, header=None, skiprows=8, dtype=str).iloc[:, [0, 1, 4, 5, 8]]
    t.columns = ["hs", "hc", "ws", "wc", "n"]
    t = t.dropna(subset=["hs", "hc", "ws", "wc"])
    out = collections.defaultdict(dict)
    for h, w, n in zip(t.hs.str.zfill(2) + t.hc.str.zfill(3), t.ws.str[-2:] + t.wc.str.zfill(3),
                       pd.to_numeric(t.n, errors="coerce").fillna(0)):
        out[h][w] = out[h].get(w, 0.0) + float(n)
    return out


def both_ways(flows, ids):
    """Home-to-work `flows` as travel between distinct units of `ids`, both directions summed."""
    ids = set(ids)
    out = collections.defaultdict(dict)
    for h, row in flows.items():
        if h not in ids:
            continue
        for w, n in row.items():
            if w != h and w in ids and n:
                out[h][w] = out[h].get(w, 0.0) + n
                out[w][h] = out[w].get(h, 0.0) + n
    return out


def gravity_flows(points):
    """Travel both ways between distinct keys of {key: (x, y, people)} (Mollweide m): people summed on
    GRAVITY_KM cells, people x people x d^-0.8 exp(-d/30 km) over cell pairs within GRAVITY_REACH_KM,
    d at least 2 km (T-1140)."""
    from scipy.spatial import cKDTree
    keys = [k for k, (_, _, p) in points.items() if len(p) and float(p.sum()) > 0]
    xs, ys, ps, us = [], [], [], []
    m = GRAVITY_KM * 1000.0
    for n, k in enumerate(keys):
        x, y, p = points[k]
        _, inv = np.unique(np.floor(x / m) * 1e7 + np.floor(y / m), return_inverse=True)
        s = np.bincount(inv, weights=p)
        xs.append(np.bincount(inv, weights=x * p) / s)
        ys.append(np.bincount(inv, weights=y * p) / s)
        ps.append(s)
        us.append(np.full(len(s), n, np.int64))
    out = collections.defaultdict(dict)
    if not keys:
        return out
    x, y, p, u = (np.concatenate(a) for a in (xs, ys, ps, us))
    t = cKDTree(np.c_[x, y])
    d = t.sparse_distance_matrix(t, GRAVITY_REACH_KM * 1000.0, output_type="coo_matrix")
    a, b, dist = d.row, d.col, d.data
    keep = u[a] != u[b]
    a, b, dist = a[keep], b[keep], np.maximum(dist[keep] / 1000.0, 2.0)
    w = p[a] * p[b] * dist ** -0.8 * np.exp(-dist / 30.0)
    pair, inv = np.unique(u[a] * len(keys) + u[b], return_inverse=True)
    for k, v in zip(pair, np.bincount(inv, weights=w)):
        out[keys[k // len(keys)]][keys[k % len(keys)]] = float(v)
    return out


def reach_centre(pop, g, rule):
    """Where a unit's reach is measured from: its centroid, or with `reach_from_people` its people's centre
    (T-2897: Oued Ed-Dahab's centroid lies 300 km inland of Dakhla, its one town, so the centroid had 4,091
    people within reach and Dakhla's 194,000 were dead space; Marsa Matruh's 282,000 the same)."""
    if rule.get("reach_from_people"):
        x, y, p = pop.inside(g)
        if p.sum() > 0:
            return float((x * p).sum() / p.sum()), float((y * p).sum() / p.sum())
    return g.centroid.coords[0]


def reach_people(pop, pts, km):
    """People within `km` of each Mollweide point: GHS-POP of every country, summed on REACH_CELL_KM
    cells (T-1191), by great-circle distance as `ground_km`: Mollweide's own run up to 1.9x long away from
    longitude 0 (T-1738)."""
    from scipy.spatial import cKDTree
    pts = np.asarray(pts, float)
    m = 3 * km * 1000.0  # the pixel box in Mollweide metres, wide enough for its stretch
    x, y, p = pop.pixels((pts[:, 0].min() - m, pts[:, 1].min() - m, pts[:, 0].max() + m, pts[:, 1].max() + m))
    if not len(p):
        return np.zeros(len(pts))
    c = REACH_CELL_KM * 1000.0
    _, inv = np.unique(np.floor(x / c) * 1e7 + np.floor(y / c), return_inverse=True)
    s = np.bincount(inv, weights=p)

    def sphere(mx, my):
        lon, lat = (np.radians(v) for v in INV.transform(mx, my))
        return np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    t = cKDTree(sphere(np.bincount(inv, weights=x * p) / s, np.bincount(inv, weights=y * p) / s))
    chord = 2 * math.sin(km / 6371.0 / 2)
    return np.array([s[n].sum() for n in t.query_ball_point(sphere(pts[:, 0], pts[:, 1]), chord)])


def city_units(units, ids, city_pop=None):
    """The units of `ids` holding the centroid of a GHSL urban centre (UCDB R2024A) of `city_pop`
    (CITY_POP) or more people (T-1191)."""
    lay = "GHS_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A"
    uc = pyogrio.read_dataframe(UCDB, layer=lay, columns=["ID_UC_G0", "GC_POP_TOT_2025"], read_geometry=False)
    big = set(uc.ID_UC_G0[uc.GC_POP_TOT_2025 >= (city_pop or CITY_POP)])
    cen = pyogrio.read_dataframe(UCDB, layer="UC_centroids")
    pts = [g for i, g in zip(cen.ID_UC_G0, cen.geometry) if i in big]
    if not ids or not pts:
        return set()
    by = {u.id: u for u in units}
    _, hit = STRtree([by[i].geom for i in ids]).query(pts, predicate="within")
    return {ids[int(k)] for k in hit}


def city_fuas(zby, ids, city_pop=None):
    """T-1239: the units of `ids` with FUA_SHARE of their free people in the GHSL functional urban area
    of a city, the biggest urban centre (UCDB R2024A) inside it, of `city_pop` (CITY_POP) or more:
    {unit: (the FUA's name, the centre's centroid)}. Mission is in Abbotsford's."""
    lay = "GHS_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A"
    uc = pyogrio.read_dataframe(UCDB, layer=lay, columns=["ID_UC_G0", "GC_POP_TOT_2025"], read_geometry=False)
    upop = dict(zip(uc.ID_UC_G0, uc.GC_POP_TOT_2025))
    cen = pyogrio.read_dataframe(UCDB, layer="UC_centroids")
    cid, cpt = list(cen.ID_UC_G0), list(cen.geometry)
    ctree = STRtree(cpt)
    fua, fgeom = load_fua()
    ftree = STRtree(fgeom)
    city, out = {}, {}
    for i in ids:
        u = zby[i]
        x, y, p = u.px if u.px is not None else (np.zeros(0),) * 3
        if not p.sum():
            continue
        for f in ftree.query(u.geom, predicate="intersects"):
            f = int(f)
            if f not in city:
                inside = [(upop.get(cid[int(c)], 0), int(c)) for c in ctree.query(fgeom[f], predicate="contains")]
                top = max(inside, default=(0, None))
                city[f] = (fua.eFUA_name[f], cpt[top[1]]) if top[0] >= (city_pop or CITY_POP) else None
            if city[f] and p[contains_xy(fgeom[f], x, y)].sum() >= FUA_SHARE * p.sum():
                out[i] = city[f]
                break
    return out


def far_towns(by, ids):
    """T-1984: the units of zone `ids` other than its most populous whose pieces reached from the rest of the zone
    only by a step over SCATTER_KM hold SCATTER_PEOPLE free people (geoBoundaries' "Unincorporated NT": Yulara,
    Nhulunbuy and Alyangula in Darwin's zone)."""
    out = []
    if len(ids) < 2:
        return out
    top = max(ids, key=lambda i: by[i].free)
    for i in ids:
        g = by[i].geom
        b = g.bounds
        if i == top or shapely.get_num_geometries(g) < 2 or ground_km(b[:2], b[2:]) < SCATTER_KM:
            continue
        parts = list(shapely.get_parts(g))
        others = [by[j].geom for j in ids if j != i]
        tree, m = STRtree(parts), SCATTER_KM * 1000
        seen = {k for o in others for k in ground_near(o, parts, m, tree)}
        front = list(seen)
        while front:
            front = list({k for p in front for k in ground_near(parts[p], parts, m, tree)} - seen)
            seen.update(front)
        far = [parts[k] for k in range(len(parts)) if k not in seen]
        if far and by[i].px is not None:
            x, y, p = by[i].px
            n = sum(float(p[contains_xy(f, x, y)].sum()) for f in far)
            # a unit mostly near its zone keeps its far islets (Kota Ternate, 248,000, with 2,200 on islands
            # 110 km off; T-1738)
            if n >= SCATTER_PEOPLE and n >= FAR_SHARE * float(p.sum()):
                out.append(i)
    return out


def fua_centres(iso, least, min_fua=None):
    """Country `iso`'s GHS-FUAs of `min_fua` (default `least`) people or more (2015) and each one's biggest
    urban centre (UCDB R2024A, its centroid in the FUA): [(FUA index, FUA name, FUA people, centre name,
    centre polygon)], Mollweide."""
    floor = least if min_fua is None else min_fua
    fua, fgeom = load_fua()
    lay = "GHS_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A"
    uc = pyogrio.read_dataframe(UCDB, layer=lay, columns=["ID_UC_G0", "GC_UCN_MAI_2025", "GC_POP_TOT_2025"])
    ug = {i: (n, p, polygonal(g)) for i, n, p, g in zip(uc.ID_UC_G0, uc.GC_UCN_MAI_2025, uc.GC_POP_TOT_2025, uc.geometry)}
    cen = pyogrio.read_dataframe(UCDB, layer="UC_centroids")
    cid, ctree = list(cen.ID_UC_G0), STRtree(list(cen.geometry))
    out = []
    for f in range(len(fua)):
        if fua.Cntry_ISO[f] != iso or fua.FUA_p_2015[f] < floor:
            continue
        inside = [ug[cid[int(c)]] for c in ctree.query(fgeom[f], predicate="contains") if cid[int(c)] in ug]
        if inside:
            n, _, g = max(inside, key=lambda t: t[1])
            out.append((f, str(fua.eFUA_name[f]), float(fua.FUA_p_2015[f]), str(n), g))
    return out


def same_place(a, b):
    """T-4689: two names of one place, ignoring case, accents, brackets and a suffix ("Barishal" and "Barisal", "Gangneung" and "Gangneung-si")."""
    k = ["".join(c for c in ascii_name(re.sub(r"\s*\[.*?\]", "", s)).lower() if c.isalpha()) for s in (a, b)]
    return len(k[0]) >= 3 and len(k[1]) >= 3 and (min(map(len, k)) >= 4 and (k[0] in k[1] or k[1] in k[0]) or difflib.SequenceMatcher(None, *k).ratio() >= SAME_PLACE)


def centre_label(centre, fua):
    """T-1995: an urban centre's name, its bracketed common name first (UCDB's "Bayamón [San Juan]"), else the
    FUA's name when the centre's has no Latin form."""
    return next((s for s in (*re.findall(r"\[(.+?)\]", centre), centre, fua) if latin(s)), fua)


_CENTRES = {}


def centre_name(geom, unit_name=""):
    """T-1995: (name, people, names of the FUAs holding it) of the biggest GHSL urban centre (UCDB R2024A) whose centroid lies in `geom`
    (Mollweide) and holds CENTRE_NAME_MIN people or more, else None. A zone named for its most populous unit shows a
    suburb (Newcastle as Lake Macquarie); the centre is the city. UCDB sometimes names a centre for a town in it
    (Dhaka's is "Savar", Townsville's "Thuringowa Central"): when `unit_name` already is the centre's name, its FUA's or
    its bracketed common name (or holds it, "Greater Geelong"), the unit's name stands (None). T-4689: a centre that no
    FUA holding it names alike is skipped. T-5057: a unit holding the centre's centroid gives way to it too, as a city's
    district does (Ortahisar to Trabzon); Townsville's centre is skipped by its FUA's name."""
    if not _CENTRES:
        lay = "GHS_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A"
        uc = pyogrio.read_dataframe(UCDB, layer=lay, columns=["ID_UC_G0", "GC_UCN_MAI_2025", "GC_POP_TOT_2025"], read_geometry=False)
        cen = pyogrio.read_dataframe(UCDB, layer="UC_centroids")
        info = {i: (str(n), float(p)) for i, n, p in zip(uc.ID_UC_G0, uc.GC_UCN_MAI_2025, uc.GC_POP_TOT_2025) if p >= CENTRE_NAME_MIN}
        pts = [(i, g) for i, g in zip(cen.ID_UC_G0, cen.geometry) if i in info]
        _CENTRES["info"] = [info[i] for i, _ in pts]
        _CENTRES["tree"] = STRtree([g for _, g in pts])
        _CENTRES["pts"] = [g for _, g in pts]
        fua, fgeom = load_fua()
        _CENTRES["fua"], _CENTRES["ftree"] = [str(n) for n in fua.eFUA_name], STRtree(fgeom)
    hit = sorted(_CENTRES["tree"].query(geom, predicate="contains"), key=lambda k: -_CENTRES["info"][int(k)][1])
    for k in hit:
        name, pop = _CENTRES["info"][int(k)]
        label = centre_label(name, "")
        if not label:
            continue
        fuas = [_CENTRES["fua"][int(j)] for j in _CENTRES["ftree"].query(_CENTRES["pts"][int(k)], predicate="within")]
        key = lambda s: "".join(c for c in ascii_name(s).lower() if c.isalpha())
        mine = key(unit_name)
        aliases = (label, name, *re.findall(r"\[(.+?)\]", name))
        for alias in (*aliases, *fuas):
            a = key(re.sub(r"\s*\[.*?\]", "", alias))
            if len(a) >= 3 and a in mine:
                return None
        # UCDB names a big centre for any small place in it, most of all in densely settled countryside (Bangladesh: Kazipur,
        # Afamolla): a centre is the zone's city only when a FUA holding it has
        # its name too (two sources agree; a unit's name is no check, a zone holds a unit named like any blob in it); else the unit's name stands
        if not any(same_place(a, f) for a in aliases for f in fuas):
            log(f"  centre {label} ({pop:,.0f}; FUA {'/'.join(fuas) or '-'}) does not name the zone: no FUA of its name (T-4689)")
            continue
        return label, pop, fuas
    return None


def big_fuas(zby, ids, iso, least=FUA_WHOLE, census=False):
    """T-1984: country `iso`'s GHS-FUAs of `least` people or more whose units (FUA_SHARE of their free people in it)
    among `ids` hold `least` free people too: ({unit: (FUA index, name)} of those units, {(FUA index, name): {unit:
    its free people in the FUA's biggest urban centre}} over `ids`); the name is the centre's, else the FUA's."""
    _, fgeom = load_fua()
    cs = fua_centres(iso, least, CENSUS_PRE_SHARE * least if census else least)
    centres = {f: g for f, _, _, _, g in cs}
    # the centre's name, its bracketed common name first (UCDB's "Bayamón [San Juan]"), else the FUA's
    label = {f: centre_label(c, n) for f, n, _, c, _ in cs}
    got, core = {}, {f: {} for f in centres}
    for i in ids:
        u = zby[i]
        x, y, p = u.px if u.px is not None else (np.zeros(0),) * 3
        s = float(p.sum())
        if not s:
            continue
        for f, g in centres.items():
            if g.intersects(u.geom):
                n = float(p[contains_xy(g, x, y)].sum())
                if n:
                    core[f][i] = n
            if i not in got and fgeom[f].intersects(u.geom) and p[contains_xy(fgeom[f], x, y)].sum() >= FUA_SHARE * s:
                got[i] = f
    tot = collections.Counter()
    for i, f in got.items():
        tot[f] += zby[i].free
    keep = {f for f in centres if tot[f] >= least}
    return {i: (f, label[f]) for i, f in got.items() if f in keep}, {(f, label[f]): core[f] for f in keep}


def group_units(units, free, level, gap_m):
    """T-1191: the free units grouped by their parent at `level` (an index into `parents`), a parent's
    units split into pieces that touch or lie within `gap_m` of each other: [(group, [unit ids])],
    each group a Unit named and numbered after its parent, its first-level parent the one holding
    most of its people. A unit with no parent at that level is a group of its own."""
    by = {u.id: u for u in units}
    pars = collections.defaultdict(list)
    for i in free:
        ps = by[i].parents
        par = ps[level] if len(ps) > level else None
        ok = par is not None and par[1] and not str(par[0]).startswith("none-")
        pars[par if ok else ("unit", i)].append(i)
    out = []
    for par, ids in pars.items():
        shp = [polygonal(by[i].geom.simplify(500)) for i in ids]
        root = list(range(len(ids)))

        def find(a):
            while root[a] != a:
                root[a] = root[root[a]]
                a = root[a]
            return a
        tree = STRtree(shp)
        for a in range(len(shp)):
            for b in ground_near(shp[a], shp, gap_m, tree):
                root[find(a)] = find(b)
        pieces = collections.defaultdict(list)
        for k in range(len(ids)):
            pieces[find(k)].append(ids[k])
        for n, mem in enumerate(sorted(pieces.values(), key=lambda m: -sum(by[i].free for i in m))):
            if par[0] == "unit":
                out.append((by[mem[0]], mem))
                continue
            first = collections.Counter()
            for i in mem:
                if by[i].parents:
                    first[tuple(by[i].parents[0])] += by[i].free
            g = Unit(par[0] if n == 0 else f"{par[0]}-{n + 1}", par[1], by[mem[0]].iso,
                     polygonal(union_all([by[i].geom for i in mem])),
                     ([first.most_common(1)[0][0]] if first else []) + [tuple(par)])
            px = [by[i].px for i in mem]
            g.px = tuple(np.concatenate([q[k] for q in px]) for k in range(3))
            g.free = sum(by[i].free for i in mem)
            g.pop = sum(by[i].pop for i in mem)
            out.append((g, mem))
    return out


def belts_share(flows, h, ids):
    """The share of unit h's resident workers working in units `ids`."""
    f, ids = flows.get(h, {}), set(ids)
    tot = sum(f.values())
    return sum(n for w, n in f.items() if w in ids) / tot if tot else 0.0


def metro_belts(flows, by, free, grow, areas, cap=CAP):
    """T-1088 (Anita, 2026-10-23: "we can let metros take neighboring counties but it doesnt have to
    be a hard rule"): a free unit sending at least BELT_SHARE of its resident workers to the metro it
    sends most to joins that metro, when the metro is one of `grow` (unbuilt rows), the unit touches it
    by land (or touches a unit joining it) and the metro stays within `cap`. A unit that cannot join
    stays free for the zones. `areas`: {unit: metro row or pack id} of every metro in the country.
    Returns {row id: [units added]}."""
    best = {}
    for h in free:
        f = flows.get(h, {})
        tot = sum(f.values())
        to = collections.Counter()
        for w, n in f.items():
            if w in areas and w != h:
                to[areas[w]] += n
        if tot and to:
            a, n = to.most_common(1)[0]
            if a in grow and n >= BELT_SHARE * tot:
                best[h] = a
    simple = {}

    def shp(i):
        if i not in simple:
            simple[i] = polygonal(by[i].geom.simplify(500))
        return simple[i]
    out = {}
    for a, r in grow.items():
        cand = sorted((i for i, b in best.items() if b == a), key=lambda i: -by[i].free)
        if not cand:
            continue
        reach = union_all([shp(i) for us in r["units"].values() for i in us if i in by]).buffer(1000)
        n, added = r["people"], []
        while True:
            nxt = [i for i in cand if i not in added and reach.intersects(shp(i))]
            nxt = [i for i in nxt if n + by[i].free <= cap]
            if not nxt:
                break
            for i in nxt:
                if n + by[i].free <= cap:
                    added.append(i)
                    n += by[i].free
            reach = union_all([reach] + [shp(i).buffer(1000) for i in nxt if i in added])
        if added:
            out[a] = added
    return out


def metro_remnants(zby, free, members, by, grow, fixed, fixed_units, travel, level, gap_m, fuas=None):
    """T-1191 (orchestrator, 2026-10-24, under Anita's "built cities are not fixed"): unbuilt metro rows
    take the remnants round them before zoning, where travel is gravity's. First, with a `level`, the
    free pieces of a city whose people the row mostly holds (its parent at `level`: Gwangsan-gu's rest
    with Gwangju), repeated so a piece beyond a piece that joined can follow. Then each free unit (or
    group) under ZONE_MIN_POP whose biggest travel partner is the row as it then stands (`travel`, every
    other unit, fixed area and dead space as one area), judged once and touching the row as it stood
    then, so that a grown row does not reach on from unit to unit. Each join only when the unit touches
    the row by land (an island: within `gap_m` across water) and the grown row wraps no other unit or
    fixed area it did not wrap before (`zone_groups`' wrap test), units under ZONE_MIN_POP it would
    enclose coming with it. A unit of `fuas` (city_fuas) never joins by gravity a row not holding its
    city's centre (T-1239: Mission stays with Abbotsford). Built rows and packs never grow; a unit that would join one is noted. `fixed` and
    `fixed_units` are updated in place. Returns ({row id: [units or groups]}, [log lines])."""
    ids = [f["id"] for f in fixed]
    shp = {i: polygonal(zby[i].geom.simplify(500)) for i in free}
    shp.update({("f", k): f["geom"] for k, f in zip(ids, fixed)})
    adj = unit_borders(shp)
    land = {k: sum(v.values()) for k, v in adj.items()}
    area_of = {key: ("f", k) for k, ks in fixed_units.items() for key in ks}
    names = {k: f["name"] for k, f in zip(ids, fixed)}

    def city(ps):
        p = ps[level] if level is not None and len(ps) > level else None
        return tuple(p) if p and p[1] and not str(p[0]).startswith("none-") else None
    held = collections.defaultdict(collections.Counter)  # city: {row: its people in the row}
    rest = collections.Counter()  # city: its free people
    for k, r in grow.items():
        for us in r["units"].values():
            for i in us:
                c = city(by[i].parents) if i in by else None
                if c:
                    held[c][k] += by[i].free
    for i in free:
        c = city(by[members[i][0]].parents)
        if c:
            rest[c] += zby[i].free

    def partner(i):
        to = collections.Counter()
        for j, n in travel.get(i, {}).items():
            if j != i:
                to[area_of.get(j, ("u", j) if j in shp else ("d",))] += n
        tot = sum(to.values())
        if not tot:
            return None, 0.0
        a, n = to.most_common(1)[0]
        return a, n / tot

    def wraps(k, js):
        """What row k grown by units `js` would wrap that k alone does not (Montreal's row already
        wraps Chambly): a key, or None."""
        r = shp[("f", k)]
        m = union_all([r] + [shp[j] for j in js])
        hull, near = m.convex_hull, m.buffer(1000)
        was = None

        def wrapped(g, q, hull, near):
            return g.intersection(hull).area >= WRAP_HULL * g.area and g.boundary.intersection(near).length >= WRAP_BORDER * land[q]
        for q, g in shp.items():
            if q == ("f", k) or q in js or not land.get(q) or not g.intersects(near) or not wrapped(g, q, hull, near):
                continue
            if was is None:
                was = (r.convex_hull, r.buffer(1000))
            if not wrapped(g, q, *was):
                return q
        return None
    left, out, lines, notes = list(free), collections.defaultdict(list), [], {}

    island = {i for i in free if not adj.get(i)}

    def join(i, k, how, near=None):
        """i into row k when it touches k (`near`: k's border and shape to judge by) and the two wrap
        nothing, taking along any unit under ZONE_MIN_POP they enclose (a town inside its rural
        municipality: Hussar in Wheatland County); whether it joined."""
        nb, g = near[k] if near else (adj[("f", k)], shp[("f", k)])
        if i not in nb and not (i in island and ground_within(shp[i], g, gap_m)):
            notes[i] = f"  {zby[i].name} ({zby[i].free:,.0f}) stays out of {names[k]} ({how}): it does not touch it"
            return False
        js = [i]
        while True:
            w = wraps(k, js)
            if w is None:
                break
            inside = sum(ln for j, ln in adj.get(w, {}).items() if j in js or j == ("f", k))
            if w in left and zby[w].free < ZONE_MIN_POP and inside >= 0.9 * land[w] and len(js) < 10:
                js.append(w)
                continue
            notes[i] = (f"  {zby[i].name} ({zby[i].free:,.0f}) stays out of {names[k]} ({how}): the two would wrap "
                        f"{names[w[1]] if isinstance(w, tuple) else zby[w].name}")
            return False
        for j in js:
            shp[("f", k)] = union_all([shp[("f", k)], shp[j]])
            for o, ln in adj.pop(j, {}).items():
                adj[o].pop(j, None)
                if o != ("f", k):
                    adj[o][("f", k)] = adj[("f", k)][o] = adj[("f", k)].get(o, 0.0) + ln
            shp.pop(j)
            out[k].append(j)
            left.remove(j)
            notes.pop(j, None)
        lines.append(f"  {zby[i].name} ({zby[i].free:,.0f}) joins the metro row {names[k]} ({how})"
                     + (f", with {', '.join(zby[j].name for j in js[1:])} inside it" if len(js) > 1 else ""))
        return True
    moved = True
    while moved:
        moved = False
        for i in sorted(left, key=lambda i: zby[i].free):
            c = city(by[members[i][0]].parents)
            if c and held.get(c) and i in left:
                k, n = held[c].most_common(1)[0]
                if n >= rest[c]:
                    moved |= join(i, k, f"{names[k]} holds {n / (n + rest[c]):.0%} of its city")
    for k in out:
        for i in out[k]:
            area_of[i] = ("f", k)
    best = {i: partner(i) for i in left if zby[i].free < ZONE_MIN_POP}
    near = {k: (dict(adj[("f", k)]), shp[("f", k)]) for k in grow if ("f", k) in shp}
    for i in sorted(best, key=lambda i: zby[i].free):
        a, share = best[i]
        if not a or a[0] != "f" or i not in left:  # gone with a unit enclosing it
            continue
        if a[1] in grow and i in (fuas or {}) and not near[a[1]][1].contains(fuas[i][1]):
            notes[i] = (f"  {zby[i].name} ({zby[i].free:,.0f}) stays out of {names[a[1]]} (biggest partner, {share:.0%}): "
                        f"it is in {fuas[i][0]}'s functional urban area")
        elif a[1] in grow:
            join(i, a[1], f"biggest partner, {share:.0%} of its travel", near)
        elif ("f", a[1]) in adj.get(i, {}):
            notes[i] = f"  {zby[i].name} ({zby[i].free:,.0f}): biggest partner the built {names[a[1]]} ({share:.0%}), which never grows here"
    for k, add in out.items():
        fixed_units[k] += add
    for f in fixed:
        if f["id"] in out:
            f["geom"] = shp[("f", f["id"])]
    return dict(out), lines + list(notes.values())


def mend_zones(groups, zby, pk, cap):
    """T-3012: every zone one piece of land. `groups` {lead: [group ids]} in place: each zone's pieces (land_pieces over its
    groups, cut by the packs) but the one with the most people move whole to the zone they touch with the longest border
    that stays within `cap`, else become a zone of their own. Lines for the plan's merge log."""
    cuts = [q["geom"] for q in pk.values()]
    ctree = STRtree(cuts) if cuts else None
    land = Land([(i, u.geom) for i, u in zby.items()] + [(("pack", k), g) for k, g in enumerate(cuts)])

    def cut(i):
        g = zby[i].geom
        hit = [cuts[int(k)] for k in ctree.query(g, predicate="intersects")] if ctree is not None else []
        return polygonal(g.difference(union_all(hit))) if hit else g
    geo = {i: cut(i) for ids in groups.values() for i in ids}
    out = []
    for i, g in geo.items():  # a pack cutting through one unit leaves it in parts that no move of whole units mends
        if g is not zby[i].geom and shapely.get_num_geometries(g) > 1:
            parts = {k: p for k, p in enumerate(shapely.get_parts(g)) if p.area > 1e6}
            if len(land_pieces(parts, land)) > 1:
                out.append(f"  {zby[i].name}: cut in pieces by a pack, which only a regroup of its zone mends (T-3012)")
    tot = {lead: sum(zby[i].free for i in ids) for lead, ids in groups.items()}
    for lead in list(groups):
        ids = [i for i in groups[lead] if not geo[i].is_empty]
        pcs = land_pieces({i: geo[i] for i in ids}, land)
        if len(pcs) < 2:
            continue
        pcs.sort(key=lambda pc: -sum(zby[i].free for i in pc))
        for pc in pcs[1:]:
            groups[lead] = [i for i in groups[lead] if i not in pc]
            n = sum(zby[i].free for i in pc)
            tot[lead] -= n
            g = union_all([geo[i] for i in pc]).buffer(TOUCH_M)
            best = None
            for other, oids in groups.items():
                if other == lead or tot[other] + n > cap:
                    continue
                b = g.intersection(union_all([geo[i] for i in oids if not geo[i].is_empty])).area if oids else 0.0
                if b > 0 and (best is None or b > best[0]):
                    best = (b, other)
            names = ", ".join(zby[i].name for i in pc[:3])
            if best:
                groups[best[1]] += pc
                tot[best[1]] += n
                out.append(f"  {zby[lead].name}: {names} ({n:,.0f}) apart from its zone, moved to {zby[best[1]].name} (T-3012)")
            else:
                new = max(pc, key=lambda i: zby[i].free)
                groups[new] = list(pc)
                tot[new] = n
                out.append(f"  {zby[lead].name}: {names} ({n:,.0f}) apart from its zone, touching no zone within {cap:,}: a zone of its own (T-3012)")
    return out


def cut_off(zunits, region, ids, dead=()):
    """T-1999: whether the zone of units `ids` touches no other unit of its region by land but `dead` space: an
    island, an exclave (Ceuta, Gorazde) or a town ringed by dead units (Trebinje); a unit any row or pack holds
    counts."""
    mine = set(ids)
    reg = {region[i] for i in ids}
    g = union_all([u.geom for u in zunits if u.id in mine])
    return not any(u.id not in mine and u.id not in dead and region.get(u.id) in reg
                   and u.geom.distance(g) <= CUT_OFF_TOUCH_M for u in zunits)


def gap_picks(iso, units, by, dead, free, held, pk):
    """{unit id: [why]} of the country's units dead by density that sit between built land (T-3287, gap_fill.pick).
    Built land: every pack, the units of plan rows and the country's free units; other land: other countries."""
    import gap_fill
    cand = [(d["unit"], by[d["unit"]].geom) for d in dead if "per_km2" in d and d["unit"] in by]
    if not cand:
        return {}
    box = union_all([g for _, g in cand]).buffer(gap_fill.PAIR_KM * 1000)
    built = [q["geom"] for q in pk.values() if q["geom"].intersects(box)]
    built += [u.geom for u in units if (u.id in held or u.id in set(free)) and u.geom.intersects(box)]
    land = [h for c, h in ne_cached()[0] if c != iso and h.intersects(box)]
    towns = [t for t in gap_fill.natural_earth_towns(NE_PLACES, FWD) if box.contains(shapely.Point(t[3], t[4]))]
    return gap_fill.pick(cand, built, towns, land, log=log)


def gap_join(iso, ids, by, kept):
    """The kept (built) zone row of the country whose units share the longest border with units `ids` (T-3287), or
    None."""
    g = union_all([by[i].geom for i in ids])
    best = (0.0, None)
    for r in kept:
        mine = [by[i].geom for i in r["units"].get(iso, []) if i in by]
        if not mine:
            continue
        km = g.boundary.intersection(union_all(mine).buffer(2500)).length / 1000
        if km > best[0]:
            best = (km, r)
    return best[1]


def metro_fill(cand, geoms, metros, land):
    """T-3375: ({unit: metro id}, [islands]) for the units `cand` sharing METRO_FILL_SHARE of their land border with one
    metro, in rounds, so a unit that reaches the metro only through another such unit follows it; an island (no land
    border) joins nothing and is listed. geoms: {unit: Mollweide geometry} of the candidates; metros: {id: geometry};
    land: [geometry] of every other land near them (units, packs, other countries)."""
    simple = {i: polygonal(geoms[i].simplify(500)) for i in cand}
    tree = STRtree(land) if land else None
    border, islands = {}, []
    for i in cand:
        near = simple[i].buffer(1000)
        nb = [shapely.intersection(land[k], near) for k in (tree.query(near, predicate="intersects") if tree else ())]
        nb += [shapely.intersection(simple[j], near) for j in cand if j != i and simple[j].intersects(near)]
        nb = [g for g in nb if not g.is_empty and g.area > 0]
        km = simple[i].boundary.intersection(union_all(nb).buffer(1000)).length if nb else 0.0
        if km > 0:
            border[i] = km
        else:
            islands.append(i)
    grown = {k: polygonal(g.simplify(500)).buffer(1000) for k, g in metros.items()}
    mtree_ids = list(grown)
    out = {}
    while True:
        mtree = STRtree([grown[k] for k in mtree_ids]) if mtree_ids else None
        new = {}
        for i, km in border.items():
            if i in out or mtree is None:
                continue
            share = {mtree_ids[b]: simple[i].boundary.intersection(grown[mtree_ids[b]]).length / km
                     for b in mtree.query(simple[i], predicate="intersects")}
            k, f = max(share.items(), key=lambda kv: kv[1], default=(None, 0.0))
            if f >= METRO_FILL_SHARE:
                new[i] = k
        if not new:
            return out, islands
        out.update(new)
        for k in set(new.values()):
            grown[k] = union_all([grown[k]] + [simple[i].buffer(1000) for i, kk in new.items() if kk == k])


def metro_fill_picks(iso, by, empty, dead, rows, pk):
    """metro_fill (T-3375) over the country's units that no row or pack holds, empty (`empty`, those with half their
    area in a pack left out) or dead by density or reach (`dead`), against its metro rows but held ones (each its units
    here with its pack): ({unit: metro id}, [islands])."""
    pks = list(pk.values())
    ptree = STRtree([q["geom"] for q in pks]) if pks else None

    def in_pack(g):
        return ptree is not None and sum(g.intersection(pks[k]["geom"]).area
                                         for k in ptree.query(g, predicate="intersects")) >= 0.5 * g.area
    cand = [i for i in empty if not in_pack(by[i].geom)]
    cand += [d["unit"] for d in dead if ("per_km2" in d or "within_reach" in d) and d["unit"] in by]
    if not cand:
        return {}, []
    box = union_all([by[i].geom.envelope for i in cand]).buffer(5000)
    metros = {}
    for r in rows:
        if r.get("kind") == "zone" or held_row(r) or iso not in (r.get("units") or {}):
            continue
        gs = [by[i].geom for i in r["units"][iso] if i in by] + ([pk[r["id"]]["geom"]] if r["id"] in pk else [])
        g = union_all(gs) if gs else None
        if g is not None and g.intersects(box):
            metros[r["id"]] = g
    if not metros:
        return {}, []
    mine = set(cand)
    land = [u.geom for i, u in by.items() if i not in mine and u.geom.intersects(box)]
    land += [q["geom"] for q in pks if q["geom"].intersects(box)]
    land += [h for c, h in ne_cached()[0] if c != iso and h.intersects(box)]
    own = union_all([by[i].geom for i in cand])
    land = [g for g in (shapely.intersection(g, box).difference(own) for g in land) if not g.is_empty and g.area > 0]
    out, islands = metro_fill(cand, {i: by[i].geom for i in cand}, metros, land)
    return out, [i for i in islands if any(by[i].geom.distance(g) < 5000 for g in metros.values())]


def carried_relax(units, iso, old):
    """A regrouped zone row's gate relaxations (T-1307): each CARRY_RELAX check that one of the `old`
    rows sharing any of its `units` had relaxed, with the reason of the one sharing the most (then the
    earlier in plan order)."""
    mine = set(units)
    out = {}
    for check in CARRY_RELAX:
        best = max(((len(mine & set(o["units"].get(iso, []))), -o.get("order", 0), o["id"], o) for o in old
                    if check in (o.get("gate_relax") or {})
                    and (check not in CARRY_IF_NO_SMALLER or len(mine) >= len(o["units"].get(iso, [])))),
                   key=lambda t: t[:3], default=None)
        if best and best[0]:
            n, _, oid, o = best
            why = o["gate_relax"][check].split(" (carried by")[0]
            out[check] = f"{why} (carried by a replan from {oid}, which shared {n} of this zone's {len(mine)} units)"
    return out


def refuse(iso, items):
    """Records shipped units the replan may not leave unzoned and may not rezone either: [(unit id, why)]."""
    for uid, why in items:
        log(f"  {iso} {uid}: in a shipped zone, but {why}; refused (T-4743)")
        _REFUSED.append((iso, uid, why))


def keep_zoned(iso, was_zoned, by, groups, lead_of, members, grown, joined, rows, held, in_pack, take, lines):
    """{unit: where it went} for the units of shipped zone rows (was_zoned: {unit: old row}) that the regrouping left in
    no zone, metro or pack: each joins the zone or grown metro holding the most of its old row's other units nearest
    it, else the old row's leftovers make a zone of their own. Edits groups (and grown or joined) in place."""
    placed = {i for ids in groups.values() for i in ids} | held | set(in_pack)
    owners = {("zone", lead): ids for lead, ids in groups.items()}
    for k, v in grown.items():
        owners[("metro", k)] = v[0]["units"][iso]
    for k, add in joined.items():
        r = next(x for x in rows if x["id"] == k)
        owners[("row", k)] = list(r["units"][iso]) + add
    for ids in owners.values():
        placed |= set(ids)
    lost = collections.defaultdict(list)
    for uid, k in was_zoned.items():
        if uid in by and uid not in placed and not any(uid == u for _, u, _ in _REFUSED):
            lost[k].append(uid)
    out = {}
    for k, ids in lost.items():
        mine = {uid for uid, kk in was_zoned.items() if kk == k}
        held_by = {o: [i for i in us if i in mine and i in by] for o, us in owners.items()}
        held_by = {o: us for o, us in held_by.items() if us}
        if not held_by:
            lead = max(ids, key=lambda i: by[i].free)
            groups[lead] = list(ids)
            lead_of[lead] = sorted((by[i] for i in ids), key=lambda u: -u.free)
            for i in ids:
                members.setdefault(i, [i])
                out[i] = f"its own zone, the rest of {k}"
            lines.append(f"  {', '.join(by[i].name for i in ids)}: shipped in {k}, which no new zone holds, kept as a zone (T-4743)")
            continue
        for i in ids:
            g = by[i].geom
            kind, key = min(held_by, key=lambda o: (min(g.distance(by[j].geom) for j in held_by[o]), -len(held_by[o])))
            if kind == "zone":
                groups[key].append(i)
            elif kind == "metro":
                take(key, [i], "kept_zoned", {"task": "T-4743"})
            else:
                joined[key].append(i)
            out[i] = key if kind != "zone" else f"zone of {lead_of[key][0].name}"
            lines.append(f"  {by[i].name}: shipped in {k}, kept zoned with {out[i]} (T-4743)")
    return out


def shipped_extents(ext, changes):
    """{row id: lon/lat outline} of the shipped zone rows the changes regroup, from the extents before the splice: a
    pack's own outline differs from its extent by thousands of people at the coast, so the two are not compared."""
    want = {k for c in changes for k in c.get("shipped", ())}
    return {f["properties"]["id"]: polygonal(shape(f["geometry"])) for f in ext["features"] if f["properties"]["id"] in want}


def lost_cover(ext, before, pk_all, changes, pop):
    """[(iso, row id, km2, people)] for each shipped zone row the changes regrouped: the part of its outline before
    (shipped_extents, else its pack's) that no row's extent or remaining pack covers once they are spliced in (T-4743)."""
    gone = {k for c in changes for k in c["old"]}
    feats = [polygonal(shape(f["geometry"])) for f in ext["features"]]
    feats += [q["ll"] for k, q in pk_all.items() if k not in gone]
    tree = STRtree(feats)
    out = []
    for c in changes:
        for k in c.get("shipped", ()):
            g = before.get(k) or (pk_all[k]["ll"] if k in pk_all else None)
            if g is None:
                continue
            near = [feats[i] for i in tree.query(g, predicate="intersects")]
            left = polygonal(g.difference(union_all(near))) if near else g
            if left is None or left.is_empty:
                out.append((c["iso"], k, 0.0, 0))
                continue
            m = polygonal(to_moll(left))
            out.append((c["iso"], k, m.area / 1e6, round(float(pop.inside(m)[2].sum()))))
    return out


def check_cover(ext, before, pk_all, changes, pop):
    """Logs lost_cover's rows and every refused unit; the reasons a replan may not be written (T-4743)."""
    bad = [f"{iso} {uid}: {why}" for iso, uid, why in _REFUSED]
    for iso, k, km2, ppl in lost_cover(ext, before, pk_all, changes, pop):
        over = km2 >= LOST_KM2 or ppl >= LOST_PEOPLE
        if km2 > 0.01 or ppl:
            log(f"  {iso} {k}: {km2:.2f} km2 and {ppl:,} people of its shipped land in no zone{' (over the limit)' if over else ''} (T-4743)")
        if over:
            bad.append(f"{iso} {k}: {km2:.1f} km2, {ppl:,} people of shipped land left in no zone")
    return bad


def densest_free(units):
    """(pop, x, y, unit id) of the densest free 1 km pixel across `units` (from each unit's `px`)."""
    best = None
    for u in units:
        x, y, p = u.px
        if len(p) and (best is None or p.max() > best[0]):
            i = int(np.argmax(p))
            best = (float(p[i]), x[i], y[i], u.id)
    return best


def assign_free_metros(cand, free_units, held_geoms, pk, all_units):
    """T-5058: assign free units to candidate 1M-by-census metros whose peak is not already inside a
    held unit or remaining pack, by the same UNIT_SHARE / peak fallback / bridge_metro rule as `assign`.
    Returns [(metro dict, [units], free people)] for each candidate holding at least MIN_POP free people."""
    covered = list(held_geoms) + [q["geom"] for q in pk.values()]
    ctree = STRtree(covered) if covered else None
    active = [m for m in cand if ctree is None or not len(ctree.query(m["peak"], predicate="intersects"))]
    if not active:
        return []
    owner, out = {}, collections.defaultdict(list)
    for u in free_units:
        u.share = {}
        if u.px is None or u.free <= 0:
            continue
        x, y, p = u.px
        best = (0.0, None)
        for m in active:
            if m["area"].intersects(u.geom):
                s = float(p[contains_xy(m["area"], x, y)].sum()) / u.free
                if s > 0:
                    u.share[m["key"]] = s
                if s > best[0]:
                    best = (s, m["key"])
        if best[0] >= UNIT_SHARE:
            owner[u.id] = best[1]
            out[best[1]].append(u)
    for m in active:
        if out.get(m["key"]):
            continue
        u = next((u for u in free_units if u.id not in owner and u.geom.contains(m["peak"])), None)
        if u is not None:
            owner[u.id] = m["key"]
            out[m["key"]].append(u)
    if any(len(v) > 1 for v in out.values()):
        others = Land([(u.id, u.geom) for u in all_units])
        for key in [k for k, v in out.items() if len(v) > 1]:
            add, back = bridge_metro(key, out[key], [u for u in free_units if u.id not in owner], others)
            for u in add:
                owner[u.id] = key
            for u in back:
                owner.pop(u.id, None)
            if add or back:
                out[key] = [u for u in out[key] if u.id not in {b.id for b in back}] + add
                log(f"  {key}: in pieces, {len(add)} units bridge it ({', '.join(u.name for u in add)}), "
                    f"{len(back)} given back ({', '.join(u.name for u in back)})")
    kept = []
    for m in active:
        us = out.get(m["key"])
        if not us:
            continue
        n = sum(u.free for u in us)
        if n >= MIN_POP:
            kept.append((m, sorted(us, key=lambda u: -u.free), n))
    return sorted(kept, key=lambda t: -t[2])


def plan_zones(isos3, out_path=None, replan=False, redo_hand=False):
    """Whole-country cover (T-723): for each country, its units held by no plan row and by no pack
    (half their people), those under ZONE_MIN_DENSITY (or out of the rule's `reach`) left as dead
    space; where COMMUTE_FLOWS has the country's commuting, its unbuilt metro rows take their belts
    (metro_belts, T-1088); the rest, taken by their parent where the rule has a `group_level`
    (group_units), grouped by zone_groups into zone rows (`kind` "zone"), written into the plan beside its metro
    rows. A country's earlier planned zone rows are replaced; one with the same units keeps its id
    and order. With `replan` (T-1189), its built zone rows too, their packs no longer counted as
    packs; a row with the same units also keeps its status. A row drawn by hand (`source.hand_edit`) is kept
    as a built row is, unless `redo_hand`. With `out_path`, the plan and its extents
    are written there instead (a dry run)."""
    import plan_config
    from timezonefinder import TimezoneFinder
    st = load_state()
    pop = Pop()
    doc = json.loads(OUT.read_text(encoding="utf-8"))
    rows = doc["metros"]
    pk = pk_all = packs()
    _REFUSED.clear()
    tf = TimezoneFinder()
    ex, kids = geofabrik()
    a2 = iso2s()
    used = set(pk) | {c["id"] for c in json.loads(REGISTRY.read_text(encoding="utf-8"))["cities"]}
    used |= {r["id"] for r in rows} | retired_ids()
    order = max(r.get("order", 0) for r in rows)
    census_set = set(census_isos()) if pop.census else set()
    ne = None
    changes = []
    took_all = {iso: taken_units(st, iso) for iso in isos3}  # before the loop sets the state's units on the de facto lines
    for iso in isos3:
        units = [u for u in st["units"] if u.iso == iso]
        # a country no metro reached, so not in the plan's state (T-788); or one with its own zone
        # rules, read afresh since the state's units predate gb_units' de facto lines and gaps (T-897)
        # (T-1191: `plan_units` keeps the state's: Natural Earth's land holds the Great Lakes, which
        # fill_gaps would hand to Canada's shore units)
        if not units or (iso in ZONE_RULES and not ZONE_RULES[iso].get("plan_units")):
            europe, meta = europe_isos()
            whole = territory_whole(iso)
            units, got = country_units(iso, meta, load_nuts(europe | {iso}), pop, shapely.Polygon(), whole)
            if not units:
                raise SystemExit(f"{iso}: no units at NUTS-3 or in geoBoundaries")
            doc["unit_sources"][iso] = got
        else:  # the state's units predate de_facto (T-897)
            for u in units:
                u.geom = de_facto(iso, u.geom)
            gone = [u.name for u in units if u.geom is None or u.geom.is_empty]
            units = [u for u in units if u.geom is not None and not u.geom.is_empty]
            if gone:
                log(f"{iso}: {len(gone)} units held by another country on the ground, left out: {', '.join(gone)}")
            lost = state_lost(st, iso, [(u.id, u.name, u.geom) for u in units], pop)  # the same as state_units
            if iso in ABSORB:  # the state predates ABSORB (T-2965)
                geo = {uid: g for uid, _, g in absorb(iso, [(u.id, u.name, u.geom) for u in units])}
                units = [u for u in units if u.id in geo]
                for u in units:
                    u.geom = geo[u.id]
            if lost:  # parents of the unit it shares the longest border with: its own point is in no first-level unit
                tree = STRtree([u.geom for u in units])
                for uid, name, g in lost:
                    k = min(tree.query_nearest(g, all_matches=True),
                            key=lambda k: -g.boundary.intersection(units[k].geom.buffer(100)).length)
                    t = Unit(uid, name, iso, g, units[int(k)].parents)
                    t.pop = float(pop.inside(g)[2].sum())
                    units.append(t)
        corridor = set()
        if iso in CORRIDORS:  # T-3287: the units a route crosses, cut along its strip, as state_units does
            cut, corridor = corridor_units(iso, [(u.id, u.name, u.geom) for u in units])
            old_u = {u.id: u for u in units}
            units = []
            for uid, nm, g in cut:
                src_u = old_u[uid.split("~r")[0]]
                if uid in old_u:
                    src_u.geom = g
                    units.append(src_u)
                else:
                    units.append(Unit(uid, nm, iso, g, src_u.parents))
            if corridor:
                log(f"{iso}: {len(corridor)} corridor units along {len(CORRIDORS[iso]['routes'])} route(s) (T-3287)")
        took = took_all[iso]
        if took:
            units = units + took
            log(f"{iso}: {len(took)} units of {', '.join(DE_FACTO_TAKE[iso])} it holds on the ground, taken (T-2344)")
        left = [u for u in units if left_out(iso, u.geom)]
        if left:
            units = [u for u in units if u not in left]
            log(f"{iso}: {len(left)} units mostly on land {LEFT_OUT[iso][0].name} leaves out, {sum(u.pop for u in left) / 1e6:.2f}M "
                "people, not zoned (T-2344)")
        src = doc["unit_sources"][iso]
        rule = ZONE_RULES.get(iso, {})
        floor, cap = rule.get("floor", ZONE_FLOOR), rule.get("cap", ZONE_CAP)
        min_density = rule.get("min_density", MIN_DENSITY.get(iso, ZONE_MIN_DENSITY))
        # a zone row the runner has moved on (built, gated, shipped, parked) keeps its units; only
        # planned ones are regrouped (T-788: Anita's 0.5M floor came mid-wave), all with `replan`. A row
        # drawn by hand (`source.hand_edit`, plan_edit) keeps its units either way unless `redo_hand`,
        # else a replan undoes the redraw (T-2300)
        old = {r["id"]: r for r in rows if r.get("kind") == "zone" and iso in r.get("units", {})
               and (redo_hand or not r.get("source", {}).get("hand_edit"))
               and ((replan and r.get("status") != "held") or r.get("status", "planned") == "planned")}
        kept = [r for r in rows if r.get("kind") == "zone" and iso in r.get("units", {}) and r["id"] not in old]
        # T-4743: the units of the shipped zone rows being regrouped; players may have built there, so each stays zoned
        was_zoned = {uid: k for k, r in old.items() if r.get("status") == "shipped" for uid in r["units"][iso]}
        have = {u.id for u in units}
        refuse(iso, [(uid, "no longer a unit of the country (another unit source, held by another country on the ground "
                      "or on land LEFT_OUT leaves out)") for uid in was_zoned if uid not in have])
        held = {uid for r in rows if r.get("units") and r["id"] not in old for uid in r["units"].get(iso, [])}
        pk = {k: v for k, v in pk.items() if k not in old}
        ptree = STRtree([q["geom"] for q in pk.values()])
        pl = list(pk.values())
        free, dead, away, in_pack, empty = [], [], [], {}, []
        only = rule.get("zoned_only", {})
        level, reach = rule.get("group_level"), rule.get("reach")
        if reach:  # T-1191: the people within reach of each unit's own centre
            near = dict(zip([u.id for u in units], reach_people(pop, [reach_centre(pop, u.geom, rule) for u in units],
                                                                reach[0])))
        for u in units:
            if u.parents and u.parents[0][0] in only and u.id not in only[u.parents[0][0]]:
                if u.id in was_zoned:
                    refuse(iso, [(u.id, f"{u.name}: outside the rule's zoned_only units")])
                if u.id not in held:
                    dead.append({"unit": u.id, "name": u.name, "people": round(u.pop), "outside_zoned": True})
                continue
            if iso in st["europe"] and not rule.get("beyond_europe"):
                lon, lat = INV.transform(*u.geom.representative_point().coords[0])
                if not (EUROPE_BOX[0] <= lon <= EUROPE_BOX[2] and EUROPE_BOX[1] <= lat <= EUROPE_BOX[3]):
                    away.append(u.name)
                    if u.id in was_zoned:
                        refuse(iso, [(u.id, f"{u.name}: outside EUROPE_BOX")])
                    continue
            x, y, p = pop.inside(u.geom)
            inpk = np.zeros(len(x), bool)
            most = (0.0, None)
            for i in ptree.query(u.geom, predicate="intersects"):
                here = contains_xy(pl[i]["geom"], x, y)
                inpk |= here
                most = max(most, (float(p[here].sum()), pl[i]["id"]), key=lambda m: m[0])
            u.px = (x[~inpk], y[~inpk], p[~inpk])
            u.free = float(p[~inpk].sum())
            tot = float(p.sum())
            # T-4743: a shipped zone's unit stays its zone's even with most people in another pack, whose outline may
            # cover only part of its land (Siksika 146 in Calgary's)
            if tot > 0 and u.free < UNIT_SHARE * tot and u.id not in was_zoned:
                in_pack[u.id] = most[1]
            if u.id in held or (tot > 0 and u.free < UNIT_SHARE * tot and u.id not in was_zoned):
                continue
            if u.free <= 0:
                empty.append(u.id)
                continue
            dens = u.free / (u.geom.area / 1e6)
            if u.id in was_zoned:
                free.append(u.id)
            elif reach and near[u.id] < reach[1] and u.free < DEAD_KEEP * floor and u.id not in corridor:
                dead.append({"unit": u.id, "name": u.name, "people": round(u.free), "within_reach": round(near[u.id])})
            elif dens < min_density and u.free < DEAD_KEEP * floor and level is None:  # a group's own, below
                dead.append({"unit": u.id, "name": u.name, "people": round(u.free), "per_km2": round(dens, 1)})
            else:
                free.append(u.id)
        by = {u.id: u for u in units}
        gap_ids, gap_why = {i for i in corridor if i in set(free)}, {i: ["on the corridor"] for i in corridor if i in set(free)}
        if iso in GAP_FILL:  # T-3287: dead units between built land let through
            gap_why.update(gap_picks(iso, units, by, dead, free, held, pk))
            gap_ids |= set(gap_why)
            dead = [d for d in dead if d["unit"] not in gap_why]
            free += [i for i in gap_why if i not in free]
        # T-5058: cities over 1M by census in free units are planned as metro rows (no 1.5M zone cap)
        new_metro_rows, new_metro_feats = {}, {}
        if pop.census and iso in census_set and free:
            import world_plan as wp
            fua, fgeom = load_fua()
            if ne is None:
                ne = countries()
            uc, cen, uc_iso = load_ucdb(ne)
            if iso in st["europe"] or iso in FUA_COUNTRIES:
                cand, big_ids = wp.fua_metros(pop, fua, fgeom, {iso}, census={iso}), None
            else:
                cand, big_ids = wp.ucdb_metros(pop, uc, cen, uc_iso, fua, fgeom, isos={iso}, census={iso})
            if cand:
                wp.satellites(cand, uc, cen, uc_iso, only=iso, big_ids=big_ids)
                wp.measure(pop, cand)
                picked = assign_free_metros(cand, [by[i] for i in free], [by[i].geom for i in held if i in by], pk, units)
                for m, us, n in picked:
                    g = polygonal(union_all([u.geom for u in us]))
                    cut = [q["geom"] for q in pk.values() if q["geom"].intersects(g)]
                    if cut:
                        g = polygonal(g.difference(union_all(cut)))
                    ll = to_ll(g)
                    best = densest_free(us)
                    lon, lat = INV.transform(best[1], best[2])
                    tz = COUNTRY_TZ.get(iso) or tf.timezone_at(lng=lon, lat=lat) or tf.closest_timezone_at(lng=lon, lat=lat)
                    name = m["name"]
                    if not latin(name):
                        name = next((s for s in m["alt_names"] + [us[0].name] if latin(s)), name)
                    name = centre_label(name, name)
                    cid = make_id(name, used)
                    order += 1
                    arch, module = (ARCHETYPE[iso][0], rule["module"]) if rule.get("module") else ARCHETYPE.get(iso, ("D", None))
                    row = {"order": order, "id": cid, "name": name, "status": "planned",
                           "region": "uk" if iso == "GBR" else ("europe" if iso in st["europe"] else "world"),
                           "countries": [iso], "iso2": a2.get(iso), "people": round(n),
                           "origin": [round(lon, 4), round(lat, 4)], "tz": tz, "utc_offset": std_offset(tz),
                           "extracts": extracts(ll, ex, kids), "archetype": arch, "module": module,
                           "units": {iso: [u.id for u in us]}, "bbox": [round(v, 3) for v in ll.bounds],
                           "source": {**m["source"], "census_metro": "T-5058"}}
                    sr = solve_region(iso, us[0])
                    if sr:
                        row["solve_region"] = sr
                    if relax := carried_relax(row["units"][iso], iso, list(old.values())):
                        row["gate_relax"] = relax
                    new_metro_rows[cid] = row
                    new_metro_feats[cid] = {"type": "Feature",
                                            "properties": {"order": order, "id": cid, "name": name, "people": row["people"]},
                                            "geometry": mapping(shapely.set_precision(ll, 1e-5))}
                    held |= set(row["units"][iso])
                    log(f"  census metro (T-5058): {order} {cid} {name}: {n / 1e6:.2f}M, {len(us)} units ({', '.join(u.name for u in us)})")
                if new_metro_rows:
                    free = [i for i in free if i not in held]
        plan_rows = rows + list(new_metro_rows.values())
        # T-1088: unbuilt metro rows take the free units commuting into them
        metros = {r["id"]: r for r in plan_rows if r.get("kind") != "zone" and iso in (r.get("units") or {})}
        grow = {k: r for k, r in metros.items() if r.get("status", "planned") == "planned"}
        flows = commute_flows(iso)
        grown, belts, remnants, joined = {}, {}, {}, {}

        def take(k, add, key, info):
            """Unbuilt metro row k grown by units `add`, recorded under source[key]."""
            r = json.loads(json.dumps(grown[k][0] if k in grown else grow[k]))
            us = [by[i] for i in r["units"][iso]] + [by[i] for i in add]
            g = polygonal(union_all([u.geom for u in us]))
            cut = [q["geom"] for q in pk.values() if q["geom"].intersects(g)]
            ll = to_ll(polygonal(g.difference(union_all(cut))) if cut else g)
            had = r.get("source", {}).get(key, {}).get("units", [])
            r["units"][iso] = r["units"][iso] + add
            r["people"] = round(r["people"] + sum(by[i].free for i in add))
            r["bbox"] = [round(v, 3) for v in ll.bounds]
            r["extracts"] = extracts(ll, ex, kids)
            r.setdefault("source", {})[key] = {**info, "units": had + add}
            grown[k] = (r, {"type": "Feature", "properties": {"order": r["order"], "id": k, "name": r["name"], "people": r["people"]},
                            "geometry": mapping(shapely.set_precision(ll, 1e-5))})
        fill, fill_islands = metro_fill_picks(iso, by, empty, dead, plan_rows, pk)
        if fill:
            dead = [d for d in dead if d["unit"] not in fill]
            for k in sorted(set(fill.values())):
                add = [i for i, kk in fill.items() if kk == k]
                if k in grow:
                    take(k, add, "metro_fill", {"task": "T-3375"})
                else:
                    joined.setdefault(k, []).extend(add)
                log(f"  {metros[k]['name']} ({k}) takes {len(add)} units under the floor it borders: "
                    + ", ".join(f"{by[i].name} {by[i].free:,.0f}" for i in add) + " (T-3375)")
        if flows and grow:
            zone_ids = {r["id"] for r in plan_rows if r.get("kind") == "zone"}
            areas = {i: k for i, k in in_pack.items() if k is not None and k not in zone_ids}
            areas.update({i: k for k, r in metros.items() for i in r["units"][iso]})
            belts = metro_belts(flows, by, free, grow, areas)
            for k, add in belts.items():
                take(k, add, "belt", {"task": "T-1088", "share": BELT_SHARE})
                r = grown[k][0]
                log(f"  {r['name']} takes {len(add)} units commuting into it, {sum(by[i].free for i in add) / 1e6:.2f}M: "
                    + ", ".join(f"{by[i].name} {belts_share(flows, i, grow[k]['units'][iso]):.0%}" for i in add))
            free = [i for i in free if not any(i in add for add in belts.values())]
        # the metro rows, the zone rows kept and the country's built packs, which no zone may wrap
        fixed, cc = [], {c["id"]: c.get("country") for c in json.loads(REGISTRY.read_text(encoding="utf-8"))["cities"]}
        # the fixed areas' shares of the travel (T-1140): their units, and a pack's own people
        fixed_units, points = collections.defaultdict(list), {}
        for i, k in in_pack.items():
            if k is not None:
                fixed_units[k].append(i)
        for r in plan_rows:
            mine = (grown[r["id"]][0] if r["id"] in grown else r).get("units", {}).get(iso)
            if r["id"] in old or not (mine or (not r.get("units") and r["id"] in pk and cc.get(r["id"]) == a2.get(iso))):
                continue
            if mine and r["id"] not in pk and not any(i in by for i in mine):
                continue  # a held row on land LEFT_OUT leaves out (Donetsk, T-2344)
            fixed_units[r["id"]] += [i for i in mine or () if i in by]
            if r["id"] in pk:
                g = pk[r["id"]]["geom"]
                x, y, p = pop.inside(g)
                points[("pack", r["id"])] = (x, y, p)
                fixed_units[r["id"]].append(("pack", r["id"]))
            else:
                g = union_all([by[i].geom for i in mine if i in by])
                px = [by[i].px for i in mine if i in by and by[i].px is not None] or [(np.zeros(0),) * 3]
                x, y, p = (np.concatenate([q[k] for q in px]) for k in range(3))
            s = float(p.sum())
            xy = (float((x * p).sum()) / s, float((y * p).sum()) / s) if s > 0 else g.representative_point().coords[0]
            fixed.append({"id": r["id"], "name": r["name"], "geom": polygonal(g.simplify(500)), "xy": xy})
        # T-1191: zoned by groups of units where the rule says (Korea's si, gun and gu), each its own unit
        # elsewhere; members: {group id: [unit ids]}
        zfree, members = free, {i: [i] for i in free}
        if level is not None:
            got = group_units(units, free, level, WATER_GAP_KM * 1000 if rule.get("contiguous") else 1000.0)
            zfree, members = [], {}
            for g, mem in got:
                dens = g.free / (g.geom.area / 1e6)
                if dens < min_density and g.free < DEAD_KEEP * floor and not any(i in was_zoned for i in mem):
                    dead += [{"unit": i, "name": by[i].name, "people": round(by[i].free), "group": g.name,
                              "per_km2": round(dens, 1)} for i in mem]
                    continue
                zfree.append(g.id)
                members[g.id] = mem
            gby = {g.id: g for g, _ in got}
            zunits = [gby[i] for i in zfree] + [u for u in units if u.id not in set(free)]
            log(f"  {iso}: {len(free)} free units in {len(got)} groups by their parent at level {level}")
        else:
            zunits = units
        zby = {u.id: u for u in zunits}
        nuts = src["kind"] in ("NUTS3", "ITL3")
        region = {u.id: (u.parents[-1] if nuts else u.parents[0]) if u.parents else iso for u in zunits}
        if flows:
            travel = both_ways(flows, list(by))
        else:
            points.update({u.id: u.px for u in zunits if u.px is not None})
            travel = gravity_flows(points)
            # T-1191: with no commuting table for belts, unbuilt metro rows take their remnants by gravity
            if grow:
                fuas = city_fuas(zby, [g for g in zfree if zby[g].free < ZONE_MIN_POP], rule.get("city_pop", CITY_POP))
                remnants, rl = metro_remnants(zby, zfree, members, by, grow, fixed, fixed_units, travel, level,
                                              WATER_GAP_KM * 1000 if rule.get("contiguous") else 1000.0, fuas)
                for ln in rl:
                    log(ln)
                for k, add in remnants.items():
                    take(k, [m for g in add for m in members[g]], "remnants", {"task": "T-1191"})
                    log(f"  {grown[k][0]['name']} takes {len(add)} remnants, {sum(zby[g].free for g in add) / 1e6:.2f}M")
                zfree = [g for g in zfree if not any(g in add for add in remnants.values())]
        big = rule.get("big_km2", BIG_ZONE_KM2)
        city_pop = rule.get("city_pop", CITY_POP)
        cities = city_units(zunits, zfree, city_pop)
        (whole, core), fua_zones = big_fuas(zby, zfree, iso, rule.get("fua_whole", FUA_WHOLE), pop.census and iso in census_set) if FUA_WHOLE else ({}, {}), {}
        alone_min = ALONE_MIN.get(iso, ZONE_ALONE_MIN)
        takers = {r["id"] for r in plan_rows if (r.get("units") or {}).get(iso) and not held_row(r) and r["id"] not in old}
        arms_to = {}
        groups, lines = zone_groups(zunits, zfree, region, floor, cap, rule.get("contiguous", False), fixed, travel,
                                    fixed_units, big, cities, rule.get("join_km", 0.0), whole, core, fua_zones,
                                    alone_min, takers, arms_to)
        for k, add in arms_to.items():  # T-1375: an arm a ring cut shed to the row it wrapped
            add = [m for g in add for m in members[g]]
            if k in grow:
                take(k, add, "ring_arm", {"task": "T-1375"})
            else:
                joined.setdefault(k, []).extend(add)
        if level is None:
            for lead, ids in groups.items():
                for i in far_towns(by, ids):
                    ids.remove(i)
                    dead.append({"unit": i, "name": by[i].name, "people": round(by[i].free), "scattered": True})
                    lines.append(f"  {by[i].name}: towns over {SCATTER_KM:g} km from the rest of its zone, dead space")
        if corridor:  # T-3287: a group holding corridor units, split by the route each unit lies nearest
            routes = [shapely.transform(shapely.LineString(r), lambda a: np.column_stack(FWD.transform(a[:, 0], a[:, 1])))
                      for r in CORRIDORS[iso]["routes"]]
            for lead in [k for k, ids in groups.items() if any(i in corridor for i in ids)]:
                parts = collections.defaultdict(list)
                for i in groups[lead]:
                    pt = zby[i].geom.representative_point()
                    parts[min(range(len(routes)), key=lambda j: routes[j].distance(pt))].append(i)
                if len(parts) > 1:
                    groups.pop(lead)
                    for p in parts.values():
                        groups[max(p, key=lambda i: zby[i].free)] = p
                    lines.append(f"  {zby[lead].name}: corridor units split by route into {len(parts)} zones (T-3287)")
        # after the route split, which leaves a route's towns apart where the other route holds the land between
        # (T-5059: Marathon in six pieces inside Thunder Bay's)
        lines += mend_zones(groups, zby, pk, cap)
        if alone_min:  # T-897: no pack for an islet of a few hundred people that can join nothing
            for lead in [k for k, ids in groups.items() if sum(zby[i].free for i in ids) < alone_min]:
                n = sum(zby[i].free for i in groups[lead])
                mem = [m for g in groups[lead] for m in members[g]]
                if corridor and any(m in corridor for m in mem) and n >= CUT_OFF_MIN:
                    lines.append(f"  {zby[lead].name}: {n:,.0f} people, a corridor zone, kept (T-3287)")
                    continue
                if gap_ids and any(m in gap_ids for m in mem):  # T-3287: a gap too small for a zone joins a built one
                    r = gap_join(iso, mem, by, kept)
                    if r is not None:
                        joined.setdefault(r["id"], []).extend(mem)
                        groups.pop(lead)
                        lines.append(f"  {zby[lead].name}: {n:,.0f} people, a gap under {alone_min:,}, joins the built zone "
                                     f"{r['name']} ({r['id']}), which is rebuilt (T-3287)")
                        continue
                if n >= CUT_OFF_MIN and cut_off(zunits, region, groups[lead], {d["unit"] for d in dead}):
                    lines.append(f"  {zby[lead].name}: {n:,.0f} people, under {alone_min:,} but with no land neighbour "
                                 "in its region but dead space, kept (T-1999)")
                    continue
                for i in (m for g in groups.pop(lead) for m in members[g]):
                    dead.append({"unit": i, "name": by[i].name, "people": round(by[i].free), "alone": True})
        lead_of = {lead: sorted((zby[g] for g in ids), key=lambda u: -u.free) for lead, ids in groups.items()}
        groups = {lead: [m for g in ids for m in members[g]] for lead, ids in groups.items()}
        kept_zoned = keep_zoned(iso, was_zoned, by, groups, lead_of, members, grown, joined, plan_rows, held, in_pack, take, lines)
        dead = [d for d in dead if d["unit"] not in kept_zoned]
        log(f"{iso}: {len(units)} units, {len(held)} in plan rows ({len(kept)} zone rows kept), {len(free)} free, {len(dead)} dead space "
            f"(under {min_density:g} a km2{f' or under {reach[1]:,} within {reach[0]:g} km' if reach else ''}: "
            f"{', '.join(d['name'] for d in dead)}); {len(groups)} zones; {len(cities)} units with a city of {city_pop:,}"
            + (f"; outside Europe, left out: {', '.join(away)}" if away else ""))
        for ln in lines:
            log(ln)
        was = {tuple(sorted(r["units"][iso])): r for r in old.values()}
        # the names rows keeping their units keep (T-5057), taken before any new row can take one
        names = {r["name"] for r in kept} | {r["name"] for r in new_metro_rows.values()} | {was[k]["name"] for k in {tuple(sorted(ids)) for ids in groups.values()} if k in was}
        out, feats = [], []
        for cid in sorted(new_metro_rows, key=lambda k: new_metro_rows[k]["order"]):
            r, f = grown.pop(cid, (new_metro_rows[cid], new_metro_feats[cid]))
            out.append(r)
            feats.append(f)
        carry = carried_names(iso, list(old.values()), by, groups)
        for lead, ids in sorted(groups.items(), key=lambda kv: -sum(by[i].free for i in kv[1])):
            us = sorted((by[i] for i in ids), key=lambda u: -u.free)
            g = polygonal(union_all([u.geom for u in us]))
            cut = [q["geom"] for q in pk.values() if q["geom"].intersects(g)]
            if cut:
                g = polygonal(g.difference(union_all(cut)))
            ll = to_ll(g)
            best = densest_free(us)
            # the most populous unit with a name in Latin script (Taiwan's file has some in Chinese only); a
            # group of units, the one holding the origin (T-1191: Korea's dong lines put Jeju city's people
            # in Seogwipo's Namwon-eup)
            byname = lead_of[lead]
            if level is not None:
                top = next(g for g in byname if best[3] in members[g.id])
                byname = [top] + [g for g in byname if g is not top]
            named = [u for u in byname if latin(zone_name(u.name, iso))] or byname
            if level is None:  # T-1762: the origin is in the unit the zone is named after, not on a far border village
                best = densest_free(named[:1]) or best
            fz = fua_zones.get(lead)
            if fz:  # T-1984: a big GHS-FUA's zone takes its name, and its origin from the FUA's own units
                best = densest_free([by[m] for u in byname if whole.get(u.id) == fz for m in members[u.id]]) or best
                us = [by[best[3]]] + [u for u in us if u.id != best[3]]  # the unit it leads with holds its origin
            lon, lat = INV.transform(best[1], best[2])
            tz = COUNTRY_TZ.get(iso) or tf.timezone_at(lng=lon, lat=lat) or tf.closest_timezone_at(lng=lon, lat=lat)
            own = zone_name(named[0].name, iso, named[0].parents)
            cn = None if fz and latin(fz[1]) else centre_name(g, own)
            if cn and zone_name(cn[0], iso) != own:
                log(f"  zone named {zone_name(cn[0], iso)} (urban centre of {cn[1]:,.0f}; FUA {'/'.join(cn[2]) or '-'}), not {own} (T-1995)")
            name = fz[1] if fz and latin(fz[1]) else zone_name(cn[0], iso) if cn else own
            centred = name != own
            if iso == "KOR" and level is not None and re.search(r"-gu( \[|$)", named[0].name) and named[0].parents and not fz and not cn:
                name = named[0].parents[0][1]  # a gu is a district of a metropolitan city: the city (Ulsan)
            if name in names and iso in ("USA", "PRI"):  # Jefferson County in many states: with its state
                name = named[0].name
            elif name in names and level is not None and named[0].parents:  # Korea's two Goseong-gun: with the province
                name = f"{name}, {named[0].parents[0][1]}"
            elif name in names:  # Leipzig the city and Leipzig the Landkreis: the smaller by its two largest units
                name = ", ".join(zone_name(u.name, iso, u.parents) for u in named[:2]) if len(named) > 1 else named[0].name
            prev = was.get(tuple(sorted(ids)))
            # zones: global sources and the zone curve, no country module (T-779), but where the rule names one
            arch, module = (ARCHETYPE[iso][0], rule["module"]) if rule.get("module") else ("D", None)
            if prev:  # T-5057: a row that keeps its units keeps its name too
                cid, n, name = prev["id"], prev["order"], prev["name"]
            else:  # the id from the plan's own name, so a carried name moves no id a queued spec names
                cid, n = make_id(name, used), None
                c = next((carry[m] for m in members.get(named[0].id, [named[0].id]) if m in carry), None)
                if c and c[0] != name and c[0] not in names and (not centred or same_place(c[0], name)):
                    log(f"  {cid} named {c[0]}, as {c[1]} was, not {name} (T-5057)")
                    name = c[0]
            names.add(name)
            row = {"order": n, "id": cid, "name": name, "kind": "zone", "status": "planned",
                   "region": "uk" if iso == "GBR" else ("europe" if iso in st["europe"] else "world"),
                   "countries": [iso], "iso2": a2.get(iso), "people": round(sum(u.free for u in us)),
                   "origin": [round(lon, 4), round(lat, 4)], "tz": tz, "utc_offset": std_offset(tz),
                   "extracts": extracts(ll, ex, kids), "archetype": arch, "module": module,
                   "units": {iso: [u.id for u in us]}, "bbox": [round(v, 3) for v in ll.bounds],
                   "source": {"zone": "T-723", "unit_names": [u.name for u in us]}}
            if level is not None:
                row["source"]["groups"] = [g.name for g in byname]
            sr = solve_region(iso, us[0])
            if sr:
                row["solve_region"] = sr
            if prev:
                for k in ("status", "run", "gate_relax"):
                    if k in prev:
                        row[k] = prev[k]
            elif relax := carried_relax(row["units"][iso], iso, list(old.values())):
                row["gate_relax"] = relax
            out.append(row)
            feats.append({"type": "Feature", "properties": {"id": cid, "name": name, "people": row["people"], "kind": "zone"},
                          "geometry": mapping(shapely.set_precision(ll, 1e-5))})
        for r in out:
            if r["order"] is None:
                order += 1
                r["order"] = order
            log(f"  {r['order']:>4} {r['id']} {r['name']}: {r['people'] / 1e6:.2f}M, {len(r['units'][iso])} units "
                f"{r['units'][iso]}, extracts {r['extracts']}, origin {r['origin']}{', status ' + r['status'] if r['status'] != 'planned' else ''}"
                + (f", gate relaxed {sorted(r['gate_relax'])}" if r.get("gate_relax") else ""))
        gone = [r["id"] for r in old.values() if r["id"] not in {o["id"] for o in out}]
        if gone:
            log(f"  earlier zone rows with no successor, removed: {gone}")
        # built rows grown by a gap (T-3287, zone rows) or by units under the floor (T-3375, metro rows), set planned to be rebuilt
        joined_rows, joined_was = {}, {}
        for k, add in joined.items():
            r = json.loads(json.dumps(next(x for x in rows if x["id"] == k)))
            joined_was[k] = list(r["units"][iso])
            us = [by[i] for i in r["units"][iso] if i in by] + [by[i] for i in add]
            g = polygonal(union_all([u.geom for u in us] + ([pk[k]["geom"]] if k in pk else [])))
            cut = [q["geom"] for pid, q in pk.items() if pid != k and q["geom"].intersects(g)]
            ll = to_ll(polygonal(g.difference(union_all(cut))) if cut else g)
            r["units"][iso] = r["units"][iso] + add
            r["people"] = round(r["people"] + sum(by[i].free for i in add))
            r["bbox"] = [round(v, 3) for v in ll.bounds]
            r["extracts"] = extracts(ll, ex, kids)
            r["status"] = "planned"
            zone = r.get("kind") == "zone"
            r.setdefault("source", {})["gap_join" if zone else "metro_fill"] = {
                "task": "T-3287" if zone else "T-3375", "units": add, "names": [by[i].name for i in add]}
            joined_rows[k] = (r, {"type": "Feature", "properties": {"id": k, "name": r["name"], "people": r["people"],
                                                                    **({"kind": "zone"} if zone else {"order": r["order"]})},
                                  "geometry": mapping(shapely.set_precision(ll, 1e-5))})
            log(f"  {k} {r['name']} takes {'the gap ' if zone else ''}{', '.join(by[i].name for i in add)} "
                f"({sum(by[i].free for i in add):,.0f} people), set planned to be rebuilt ({'T-3287' if zone else 'T-3375'})")
        rec = {"built": str(datetime.now().date()), "task": rule.get("task", "T-897" if iso in ZONE_RULES else "T-788"),
               "rule": f"free units at or over {min_density:g} people a km2 (or holding {DEAD_KEEP * floor:,.0f})"
                       + (f" with {reach[1]:,} people within {reach[0]:g} km of their centre (T-1191)" if reach else "")
                       + (f", taken by their parent at level {level} (T-1191)" if level is not None else "")
                       + f", grouped in their region until each zone holds {floor:,}"
                       + (f" (or {ZONE_MIN_POP:,} over {big:,.0f} km2)" if big else "")
                       + f": under {ZONE_MIN_POP:,} into the zone it travels with most, then a neighbour keeping both within {cap:,} "
                       f"that is a travel partner ({PARTNER_SHARE:.0%} of its biggest partner's travel), else one making a compact zone "
                       f"({COMPACT_HULL:.0%} of its convex hull, or within {COMPACT_SLACK:.2f} of the bigger part's; its people's ground "
                       f"detour within {MOUNTAIN_RISE:.2f} of the flatter part's, T-4687) unless both hold "
                       f"an urban centre of {city_pop:,} (T-1191)"
                       + (f", never between people centres over {rule['join_km']:g} km apart" if rule.get("join_km") else "")
                       + ", partners first, "
                       f"each by nearest people centre, whose union wraps no zone, metro or pack (T-1140, T-1087); under "
                       f"{0.8 * floor:,.0f} another region's passing neighbour when its own region has none; nothing passing, it stays; "
                       f"islands the most populous zone within {ISLAND_KM:g} km (10 km from {ZONE_MIN_POP:,}); then each zone still "
                       f"wrapping one sheds a small arm that has a home, else is cut across it and its halves regrouped (T-1375); travel "
                       + ("from the commuting table" if flows else f"by gravity on GHSL people ({GRAVITY_KM:g} km cells, within {GRAVITY_REACH_KM:g} km)")
                       + (f"; unbuilt metros first take neighbouring units sending {BELT_SHARE:.0%} of their workers into them (T-1088)" if flows and grow else "")
                       + (f"; unbuilt metros first take {'the rest of a city they mostly hold, then ' if level is not None else ''}"
                          f"touching units under {ZONE_MIN_POP:,} whose biggest partner they are, when the grown metro wraps nothing new (T-1191)"
                          if grow and not flows else ""),
               "kept": [r["id"] for r in kept], "dead": dead, "merges": [ln.strip() for ln in lines]}
        if belts:
            rec["belts"] = belts
        if remnants:
            rec["remnants"] = {k: [m for g in add for m in members[g]] for k, add in remnants.items()}
        if away:
            rec["outside_europe"] = away
        if left:
            rec["left_out"] = {"source": LEFT_OUT[iso][0].name, "share": LEFT_OUT[iso][1], "task": "T-2344",
                               "units": [{"unit": u.id, "name": u.name, "people": round(u.pop)} for u in left]}
        if took:
            rec["taken"] = {"from": DE_FACTO_TAKE[iso], "task": "T-2344", "units": [u.id for u in took]}
        if gap_why:
            rec["gaps"] = {"task": "T-3287", "picks": gap_why, "joined": {k: v for k, v in joined.items() if k not in metros}}
        if kept_zoned:
            rec["kept_zoned"] = {"task": "T-4743", "units": kept_zoned}
        if fill or fill_islands:
            rec["metro_fill"] = {"task": "T-3375", "picks": fill, "islands": fill_islands}
        if new_metro_rows:
            rec["census_metros"] = {"task": "T-5058", "ids": sorted(new_metro_rows)}
        changes.append({"iso": iso, "replan": replan, "old": {k: r["units"][iso] for k, r in old.items()},
                        "shipped": [k for k, r in old.items() if r.get("status") == "shipped"],
                        "metros": {k: grow[k]["units"][iso] for k in grown},
                        "grown": {**{k: v[0] for k, v in grown.items()}, **{k: v[0] for k, v in joined_rows.items()}},
                        "joined": joined_was, "out": out, "record": rec, "src": src,
                        "feats": feats + [v[1] for v in grown.values()] + [v[1] for v in joined_rows.values()],
                        "drop": set(old) | {f["properties"]["id"] for f in feats} | set(grown) | set(joined_rows)})
        grown_all = {**grown, **joined_rows}
        rows[:] = [grown_all[r["id"]][0] if r["id"] in grown_all else r for r in rows if r["id"] not in old] + out
    assert all(plan_config.is_plan_row(r) or r.get("status") == "held" for r in rows if r.get("kind") == "zone")
    if out_path:  # a dry run: the plan and its extents beside each other, the real ones untouched
        doc, ext = json.loads(OUT.read_text(encoding="utf-8")), json.loads((WORK / "extents.geojson").read_text(encoding="utf-8"))
        before = shipped_extents(ext, changes)
        splice(doc, ext, changes)
        bad = check_cover(ext, before, pk_all, changes, pop)
        Path(out_path).write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        Path(out_path).with_suffix(".extents.geojson").write_text(json.dumps(ext), encoding="utf-8")
        log(f"written {out_path} (a dry run)")
        if bad:
            raise SystemExit("shipped land left in no zone; the real run would refuse (T-4743):\n" + "\n".join(bad))
        return
    import shared_lock
    # the runners set row statuses meanwhile: the plan is read again under the lock and only this
    # country's planned rows replaced (T-1088)
    with shared_lock.held("plan", f"world_plan.py zones {','.join(isos3)}"):
        doc = shared_lock.read_json(OUT)
        ext_path = WORK / "extents.geojson"
        ext = shared_lock.read_json(ext_path)
        before = shipped_extents(ext, changes)
        splice(doc, ext, changes)
        bad = check_cover(ext, before, pk_all, changes, pop)
        if bad:
            raise SystemExit("shipped land left in no zone, nothing written (T-4743):\n" + "\n".join(bad))
        shared_lock.write_atomic(ext_path, json.dumps(ext))
        shared_lock.write_atomic(OUT, json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    log(f"written {OUT}")


def splice(doc, ext, changes):
    """plan_zones' changes into a plan read afresh: each country's planned zone rows (with `replan`,
    all its zone rows) replaced, its grown metro rows swapped in where they stand; refused when any of
    those rows moved on meanwhile."""
    rows = doc["metros"]
    for c in changes:
        iso = c["iso"]
        now = {r["id"]: r for r in rows}
        for k, us in {**c["old"], **c["metros"]}.items():
            r = now.get(k)
            moved = r is not None and r.get("status", "planned") != "planned" and not (c.get("replan") and k in c["old"])
            if r is None or moved or r["units"].get(iso) != us:
                raise SystemExit(f"{iso}: row {k} changed since the plan was read; run again")
        for k, us in c.get("joined", {}).items():  # T-3287: a built zone row a gap joins, whatever its status
            r = now.get(k)
            if r is None or r["units"].get(iso) != us:
                raise SystemExit(f"{iso}: row {k} changed since the plan was read; run again")
        taken = {r["order"] for r in rows if r["id"] not in c["old"] and r.get("order") is not None}
        clash = [r["id"] for r in c["out"] if r["id"] not in c["old"] and (r["id"] in now or r["order"] in taken)]
        if clash:
            raise SystemExit(f"{iso}: new rows clash with rows added since the plan was read: {clash}")
        rows[:] = [c["grown"].get(r["id"], r) for r in rows if r["id"] not in c["old"]] + c["out"]
        doc["unit_sources"][iso] = c["src"]
        doc.setdefault("zones", {})[iso] = c["record"]
        ext["features"] = [f for f in ext["features"] if f["properties"]["id"] not in c["drop"]] + c["feats"]
