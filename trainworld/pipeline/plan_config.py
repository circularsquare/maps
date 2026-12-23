"""T-537, pipeline stage 5: the build_city config of a planned city, generated from its world plan
row (pipeline/world_plan.json). Every field comes from the row or a rule (docs/world-run.md
"A planned city"), and the row's country module (its `module`) puts its `plan_hooks(row)` keys over
them (T-555); build_city.CITIES takes every planned row whose id it does not already have. A zone
row (`kind` "zone", T-723) gives a zone's config: its kind and name, and the zone curve.

    python pipeline/plan_config.py <id> [plan.json]     print the generated config
"""
import json
import os

import guests

HERE = os.path.dirname(os.path.abspath(__file__))
PLAN = os.path.join(HERE, "world_plan.json")
WB_SHARE = "https://api.worldbank.org/v2/country/{iso2}/indicator/{indicator}?format=json&date=2010:2025&per_page=100"
# The jobs proxy's population share follows the share of work that is informal, between tier0's
# JOB_BLEND (pop 0.2) and the blend set by hand for Mumbai and Lagos (pop 0.5, T-292, T-459).
INFORMAL_BLEND = {"nres": 0.2, "osm": 0.3, "pop": 0.5}
# A plan row's status: planned (not built yet), built (pack written, not yet gated), shipped
# (registered) or parked (left unregistered, its reason in `run`); world_run.py moves rows along.
# The plan's entries for existing hand-made packs are "built" too, but have no units.
ROW_STATES = ("planned", "built", "gated", "shipped", "parked")


def is_plan_row(r):
    return bool(r.get("units")) and r.get("status") in ROW_STATES


def load(path=PLAN):
    """(rows, unit sources) of a plan file."""
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    return doc["metros"], doc["unit_sources"]


# the country of the hand-built packs the plan has no row for (US packs are found by their blocks file, Japan's by the header)
HAND_COUNTRY = {"lon": "GB-ENG", "par": "FR", "ber": "DE", "seo": "KR", "sha": "CN", "mum": "IN", "sao": "BR",
                "lag": "NG", "tor": "CA"}
NATIONS = {"TLL": "GB-WLS", "TLM": "GB-SCT", "TLN": "GB-NIR"}  # ITL1 of a planned row's units


def plan_country(row):
    """A plan row's country: ISO2, or GB-ENG / GB-WLS / GB-SCT / GB-NIR for the UK's nations."""
    if row.get("module") == "england":
        return "GB-ENG"
    if row["iso2"] == "GB":
        return NATIONS.get(row["units"]["GBR"][0][:3], "GB")
    if len(row["iso2"]) != 2 or not row["iso2"].isalpha():  # Natural Earth's -99 (Somalia's two rows)
        import netget
        import tier0
        path = netget.cached_json(tier0.WB_COUNTRIES, tier0.raw("worldbank_countries.json"), timeout=60)
        with open(path, encoding="utf-8") as f:
            return {c["id"]: c["iso2Code"] for c in json.load(f)[1]}[row["countries"][0]]
    return row["iso2"]


def country_of(cid, header):
    """The country of any registered pack, as plan_country gives it."""
    if header.get("country") == "JP":
        return "JP"
    if cid in HAND_COUNTRY:
        return HAND_COUNTRY[cid]
    if os.path.exists(os.path.join(HERE, "..", "data", "work", f"{cid}.blocks.csv.gz")):
        return "US"
    row = next((r for r in load()[0] if r["id"] == cid and is_plan_row(r)), None)
    if row:  # a planned pack (T-555): England's module covers English rows only
        return plan_country(row)
    raise SystemExit(f"{cid}: no country")


def worldbank_share(indicator, iso2):
    """A World Bank per-cent indicator as a share, the latest year from 2010; cached per country; None without one."""
    import netget
    import tier0
    iso2 = tier0.WB_STANDIN.get(iso2, iso2)
    path = netget.cached_json(WB_SHARE.format(iso2=iso2, indicator=indicator),
                              tier0.raw(f"worldbank_{iso2}_{indicator}.json"), timeout=60)
    with open(path) as f:
        rows = [x for x in (json.load(f)[1] or []) if x["value"] is not None]
    return (max(rows, key=lambda x: x["date"])["value"] / 100.0) if rows else None


def vulnerable_share(iso2):
    """ILO's modelled vulnerable employment (own-account and family workers) as a share of all employment."""
    return worldbank_share("SL.EMP.VULN.ZS", iso2)


def farm_share(iso2):
    """ILO's modelled employment in agriculture (forestry and fishing with it) as a share of all employment."""
    return worldbank_share("SL.AGR.EMPL.ZS", iso2)


def rural_share(iso2):
    """The share of people living in rural areas, by each country's own definition (UN WUP via the World Bank)."""
    return worldbank_share("SP.RUR.TOTL.ZS", iso2)


def job_blend(iso2):
    """The proxy's blend: population share = vulnerable employment share, held to 0.2-0.5, the
    other two moving with it between JOB_BLEND and INFORMAL_BLEND; JOB_BLEND without a figure."""
    import tier0
    v = vulnerable_share(iso2)
    lo, hi = tier0.JOB_BLEND, INFORMAL_BLEND
    t = 0.0 if v is None else (min(max(v, lo["pop"]), hi["pop"]) - lo["pop"]) / (hi["pop"] - lo["pop"])
    return {k: round(lo[k] + t * (hi[k] - lo[k]), 4) for k in lo}


def water_cell(bbox):
    """25 m, or 50 m where the extent's mask would pass 150M pixels at 25 m (japan_zones' rule)."""
    import math
    w, s, e, n = bbox
    k = math.cos(math.radians((s + n) / 2))
    px = ((e - w) * 111.32 * k + 4) * ((n - s) * 111.32 + 4) / 0.025 ** 2
    return 50.0 if px > 1.5e8 else 25.0


def country_hooks(row):
    """The keys the row's country module supplies (its `plan_hooks`, T-555); none without a module."""
    if not row.get("module"):
        return {}
    import importlib
    mod = importlib.import_module(row["module"])
    if not hasattr(mod, "plan_hooks"):
        raise SystemExit(f"{row['id']}: pipeline/{row['module']}.py has no plan_hooks(row)")
    return mod.plan_hooks(row)


def with_country_keys(cfg):
    """cfg with its row's country keys put over the defaults, once: a planned config carries its row
    ("plan_row") until then, since the country modules import build_city and so cannot be imported
    while build_city makes CITIES (build_city.Cities merges on lookup)."""
    row = cfg.pop("plan_row", None)
    if row is not None:
        hooks = country_hooks(row)
        cfg.update(hooks)
        if "boundary_file" in hooks:
            cfg.pop("latin_names")  # it reads osm_units' unit names, which a country's own outline does not write
            if held := cfg.get("guests"):
                held.module_outline = hooks["boundary_file"]
                cfg["boundary_file"] = lambda: __import__("osm_units").guest_outline(row["id"], held)
    return cfg


def config(row, sources):
    """The CITIES entry for a planned row: tier 0's global defaults, then the country module's keys."""
    return with_country_keys(global_config(row, sources))


def global_config(row, sources):
    """The CITIES entry for a planned row from global sources only, carrying its row."""
    cid, ex = row["id"], list(row["extracts"])
    zone = {"kind": "zone", "name": row["name"]} if row.get("kind") == "zone" else {}
    held = guests.of(row, sources)
    return {
        **zone,
        **({"guests": held} if held else {}),
        "plan_row": row,
        "tier0": True,
        "origin": tuple(row["origin"]),
        "water": {"cell_m": water_cell(row["bbox"]), "min_width_px": 2},
        "boundary_notes": "pipeline/world_plan.json",
        "boundary_file": lambda: __import__("osm_units").boundary_file(cid, row, sources),
        "job_blend": lambda: job_blend(row["iso2"]),
        "water_source": lambda bbox: __import__("osm_water").source(ex)(bbox),
        "extract": ex[0] if len(ex) == 1 else ex,
        "iso2": row["iso2"],
        "curve": "borrowed_zone" if zone else "borrowed",  # T-723: countryside commutes are shorter than a metro's
        "region_name": row["name"],
        "utc_offset": row["utc_offset"],
        "latin_names": lambda: __import__("osm_units").latin_names(cid),
    }


def add_to(cities, path=PLAN):
    """Hand configs keep their own settings and inherit missing extract lists from the same plan."""
    if not os.path.exists(path):
        return
    rows, sources = load(path)
    for row in rows:
        cid = row["id"]
        if cid in cities:
            if "extract" not in cities[cid]:
                cities[cid]["extract"] = row["extracts"]
            cities[cid].setdefault("name", row["name"])  # the plan row owns the display name
        elif is_plan_row(row):
            cities[cid] = global_config(row, sources)


if __name__ == "__main__":
    import sys
    rows, sources = load(sys.argv[2] if len(sys.argv) > 2 else PLAN)
    row = next(r for r in rows if r["id"] == sys.argv[1])
    cfg = config(row, sources)
    cfg["job_blend"] = cfg["job_blend"]()
    hooks, mark = country_hooks(row), f"  [{row['module']}]"
    for k, v in cfg.items():
        print(f"  {k}: {'(callable)' if callable(v) else v}{mark if k in hooks else ''}")
