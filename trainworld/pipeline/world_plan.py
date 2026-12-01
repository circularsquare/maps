"""T-536, pipeline stage 4 (notes/T-535.md): the world plan. Which metros get a pack, in what order,
and which whole admin units each one holds.

    python pipeline/world_plan.py           plan, write pipeline/world_plan.json and the extents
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

The rules are docs/world-run.md "The world plan". Downloads land in
data/raw/worldplan/ when missing; extents as GeoJSON in data/work/worldplan/. Everything is computed
in Mollweide metres on GHS-POP's 1 km grid (2025 epoch), a pixel counted where its centre falls; distances that rules
name (gaps across water, reach, borders in the log) on the ground (T-2094).
"""
import collections
import difflib
import json
import math
import os
import re
import sys
import unicodedata
import zipfile
from datetime import datetime
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pyogrio  # noqa: E402
import requests  # noqa: E402
import shapely  # noqa: E402
from pyproj import Transformer  # noqa: E402
from shapely import STRtree, contains_xy, make_valid, union_all  # noqa: E402
from shapely.geometry import mapping, shape  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # its siblings under -I too, as the rebuild queue runs it
import ground_detour  # noqa: E402
from maps_root import MAPS  # noqa: E402  (the main checkout: an agent tree lacks citybrowser/)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/worldplan"
WORK = ROOT / "data/work/worldplan"
PACKS = ROOT / "data/packs"
OUT = ROOT / "pipeline/world_plan.json"
ARTIFACTS = MAPS / "artifacts/trainworld"
UCDB = MAPS / "citybrowser/data/GHS_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A.gpkg"
ITL3 = ROOT / "data/raw/tier0/itl3_jan2025_uk_bgc.geojson"
NE = ROOT / "data/raw/world_field/ne_10m_admin_0_countries.zip"
REGISTRY = ROOT / "app/src/game/registry.json"
ZONE_NAMES = ROOT / "app/src/game/zone-names.json"  # the names the game shows, set by hand over the plan's
UA = {"User-Agent": "trainworld-pipeline/0.1 (rail game data build; python-requests)"}

GHSL = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL"
POP = ("GHS_POP_E2025_GLOBE_R2023A_54009_1000_V1_0",
       f"{GHSL}/GHS_POP_GLOBE_R2023A/GHS_POP_E2025_GLOBE_R2023A_54009_1000/V1-0/GHS_POP_E2025_GLOBE_R2023A_54009_1000_V1_0.zip")
FUA = ("GHS_FUA_UCDB2015_GLOBE_R2019A_54009_1K_V1_0",
       f"{GHSL}/GHS_FUA_UCDB2015_GLOBE_R2019A/V1-0/GHS_FUA_UCDB2015_GLOBE_R2019A_54009_1K_V1_0.zip")
NUTS = ("NUTS_RG_03M_2024_4326_LEVL_3.geojson",
        "https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/NUTS_RG_03M_2024_4326_LEVL_3.geojson")
GEOFABRIK = ("geofabrik-index-v1.json", "https://download.geofabrik.de/index-v1.json")
GB_META = ("geoboundaries-gbOpen-ALL.json", "https://www.geoboundaries.org/api/current/gbOpen/ALL/ALL/")

MIN_POP = 1_000_000      # a metro's people (decision 1)
CENSUS_PRE_SHARE = 0.2   # pre-filter on GHSL before measuring census people inside an urban centre or FUA (T-5058)
CAP = 40_000_000         # people a pack (decision 4)
UNIT_SHARE = 0.5         # a unit is in when this share of its people live inside the area (decision 3)
FUA_SHARE = 0.5          # a FUA joins an urban centre holding this share of its people
SAT_GAP = 3000           # m: a smaller urban centre this close to a metro's centres joins it (T-556)
MEDIAN_UNIT = 20_000     # the finest level where the median person's unit has this many people
COUNTRY_SHARE = 0.02     # a country lends units to a metro holding this share of its area's people
TESTS = ["tor", "lon", "par", "ber", "seo", "mum", "lag", "sao"]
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
COMMUTE_FLOWS = {"USA": ROOT / "data/raw/acsflows/table1.xlsx"}  # ACS 2016-2020 county to county
# zone rows planned before the floor (T-723 to T-786) used ZONE_MIN_POP as theirs; a replan of those
# countries would regroup their unbuilt rows only
EUROPE_BOX = (-32.0, 27.0, 45.0, 72.0)  # lon/lat: a European country's units outside it (France's overseas départements) are not zoned (T-779)
# per-country zone rules over the defaults above (Anita, 2026-10-22, T-897): China's counties are already the
# size of a European zone, and open land is handled well since T-852, so no unit is dead space by density
# one official clock for a country whose rows' points fall in other tz zones (T-897: Xinjiang's
# Asia/Urumqi is unofficial local time; timetables keep Beijing time)
COUNTRY_TZ = {"CHN": "Asia/Shanghai"}
# de_facto's lines (T-897): for a country, the Natural Earth countries (de facto borders) whose land its
# units lose; only real lines of control and the territories Anita keeps apart (Hong Kong, Macau,
# Taiwan), since elsewhere geoBoundaries and Natural Earth differ only by drawing, and Natural Earth
# gives autonomous parts rows of their own (Åland). Crimea and the Golan go with the side holding
# them, as Natural Earth has them (Anita, 2026-10-22).
# A side with a lon/lat box is that side's land within the box only: India and Pakistan's line of
# control in Kashmir, not the Punjab and Sindh border, where the two sources differ only by drawing.
KASHMIR = (73.0, 32.95, 80.5, 37.5)
CRIMEA = (32.4, 44.3, 36.7, 46.3)
GOLAN = (35.6, 32.6, 36.0, 33.4)
DE_FACTO = {"CHN": {"IND": None, "BTN": None, "TWN": None, "HKG": None, "MAC": None}, "TWN": {"CHN": None},
            "IND": {"CHN": None, "PAK": KASHMIR, "KAS": None}, "PAK": {"IND": KASHMIR, "KAS": None},
            "UKR": {"RUS": CRIMEA}, "SYR": {"ISR": GOLAN}}
# T-2344: a country's units that de_facto gives another side become that side's units, ids kept (Russia zones
# Ukraine's councils in Crimea, which geoBoundaries RUS does not hold)
DE_FACTO_TAKE = {"RUS": ["UKR"]}
# T-2344: land held by another side where no de facto border is drawn (Anita 2026-11-04: "probably not draw the other
# contested areas"): a unit of the country with over the share of its area inside the file's polygons is left out
# whole, one with less stays whole. ISW and AEI's assessed Russian-controlled Ukraine of 2026-09-29: its terms are not
# an open licence, so it only picks whole units; none of its edges is drawn or shipped
LEFT_OUT = {"UKR": (RAW / "isw_ukr_control_2026-09-29.geojson", 0.5),
            # T-3764, on the same words: Abkhazia and South Ossetia, held by their own governments since 1992-93 and
            # 2008, left out of Georgia's zones; Natural Earth 4.1.0's breakaway polygons (public domain), cut from
            # religiondots/data/raw/az/ne_v410_disputed_areas.geojson; share 0.8, since at 0.5 Gori (0.51 inside: geoBoundaries
            # fills Tskhinvali's missing city unit into it) went too, Gori town with it
            "GEO": (RAW / "ne_breakaway_geo.geojson", 0.8)}
# T-2964: a line drawn from a file, which a country's built outlines keep to (osm_units.line_cut): "out" loses the file's
# land, "in" keeps only it, the row's own plan units added first. The Green Line as COD-AB PSE draws it, East Jerusalem in
# the West Bank (Anita, 2026-11-10); OSM's relations there are Israel's (its Jerusalem District holds East Jerusalem,
# Mateh Binyamin's council the land round Ramallah), and a plan extent does not bound a build
LINES = {"ISR": (RAW / "cod_ab_pse_admin0.geojson", "out"), "PSE": (RAW / "cod_ab_pse_admin0.geojson", "in")}
# The US, Puerto Rico and China (T-1004, T-1015; T-1185: China's census by township): `module` is the
# country module zone rows take (elsewhere zones take none); `zoned_only` limits a first-level unit to
# these units, the rest dead space (Alaska: the road and rail belt, Anchorage to Fairbanks)
ALASKA_BELT = ["02020", "02170", "02122", "02090", "02068", "02240", "02063", "02066"]
ZONE_RULES = {"CHN": {"floor": 1_000_000, "cap": 2_500_000, "min_density": 0.0, "contiguous": True, "module": "china",
                      # a fifth of the floor, as CITY_POP is of 0.5M: at 100,000, 821 Chinese counties hold a
                      # city and their shape joins stop (140 zones under the floor against 82; T-1189)
                      "city_pop": 200_000, "task": "T-1189"},
              "TWN": {"floor": 1_000_000, "cap": 2_500_000, "min_density": 0.0, "contiguous": True},
              "USA": {"floor": 500_000, "cap": 1_500_000, "min_density": 0.0, "contiguous": True, "module": "usa",
                      "zoned_only": {"02": ALASKA_BELT}, "task": "T-1015"},
              "PRI": {"floor": 500_000, "cap": 1_500_000, "min_density": 0.0, "contiguous": True, "module": "usa",
                      "task": "T-1015"},
              # T-1191: `group_level` groups the free units by their parent at that level (parents index:
              # Korea's eup, myeon and dong by si, gun and gu, the level players know) before zoning, each
              # group named after its parent; `reach` leaves the empty north dead space (Canada: cities
              # and the corridors between), and `join_km` keeps zones whose people centres lie farther
              # apart from joining (between dead space, the zones' facing edges make any two partners:
              # Regina and Saskatoon, Rimouski and Fredericton)
              "KOR": {"floor": 500_000, "cap": 1_500_000, "min_density": 0.0, "contiguous": True, "group_level": 1,
                      "task": "T-1191"},
              # Malaysia's mukim (1,859) by their district, as Korea's (T-1738: zones of up to 288 mukim)
              "MYS": {"floor": 500_000, "cap": 1_500_000, "contiguous": True, "group_level": 1, "task": "T-1738"},
              # Indonesia's kabupaten as they are, zones held to their island; at the default 20 a km2 the river
              # and coast towns of Kalimantan and Papua were dead space (Sintang, Berau, Bulungan, Sentani; T-1738)
              # people scaled to the 2020 census by kabupaten (`admin_totals`, T-2038)
              "IDN": {"floor": 500_000, "cap": 1_500_000, "min_density": 10.0, "contiguous": True,
                      "module": "admin_totals", "task": "T-1738"},
              # the Philippines' municipalities as they are, zones held to their island; people scaled to the 2020
              # census by municipality (T-2053)
              "PHL": {"floor": 500_000, "cap": 1_500_000, "contiguous": True, "module": "admin_totals", "task": "T-1738"},
              # the default rule; the north-west's people scaled to the 2019 census by district (T-2000)
              "KHM": {"module": "admin_totals", "task": "T-2000"},
              # the default rule; people scaled to the LSB's 2024 projections by district (GHS-POP about half of
              # Vientiane's; T-1738)
              "LAO": {"module": "admin_totals", "task": "T-1738"},
              # Iran's people spread by the 2016 census by county, in the plan (Pop.plan_people) and the builds: GHS-POP
              # gave counties split off a city the city's whole count (Sarvestan 1.74M against 38,114; T-3763); bakhsh by county (`group_level`); no `plan_units`: the plan state lost 199 of geoBoundaries'
              # 2,772 units (Bandar Abbas, 0.66M), and its metro rows' ids are the same file's shapeIDs
              "IRN": {"floor": 500_000, "cap": 1_500_000, "min_density": 0.0, "contiguous": True, "reach": (150.0, 100_000),
                      "reach_from_people": True, "join_km": 150.0, "fua_whole": 500_000, "group_level": 1,
                      "module": "admin_totals", "task": "T-3763"},
              "IRQ": {"floor": 500_000, "cap": 1_500_000, "min_density": 0.0, "contiguous": True, "reach": (150.0, 100_000),
                      "reach_from_people": True, "join_km": 150.0, "fua_whole": 500_000, "plan_units": True,
                      "module": "admin_totals", "task": "T-3763"},  # people by the 2024 census's qadhas (T-4656)
              # Pakistan on Iran's desert rule: at the default 20 a km2 Balochistan's and Gilgit-Baltistan's towns were
              # dead space (Kharan, Pasni, Ormara, Dalbandin, Aliabad); Balochistan's people scaled to the 2023 census by
              # district (GHS-POP holds about half of each, `admin_totals` PK) (T-3764)
              "PAK": {"floor": 500_000, "cap": 1_500_000, "min_density": 0.0, "contiguous": True, "reach": (150.0, 100_000),
                      "reach_from_people": True, "join_km": 150.0, "fua_whole": 500_000, "plan_units": True,
                      "module": "admin_totals", "task": "T-3764"},
              # Bangladesh's unions (geoBoundaries ADM4) by their upazila, as Korea's: union by union the zones were named
              # "Paurashava" (a town's municipality) and after villages; no `plan_units`, as Iran: the plan state lost 213 of
              # the file's 5,160 unions (2.27M people, Noakhali's and Cox's Bazar's coasts) (T-3764)
              "BGD": {"floor": 500_000, "cap": 1_500_000, "contiguous": True, "group_level": 2, "task": "T-3764"},
              # Afghanistan on Pakistan's desert rule: at the default 20 a km2 the south's and the Wakhan's districts were
              # dead space, Zaranj's Nimruz among them; `fua_whole` 0.3M: at 0.5M Jalalabad's city district and Behsud,
              # which wraps it, were two zones (T-3764)
              "AFG": {"floor": 500_000, "cap": 1_500_000, "min_density": 0.0, "contiguous": True, "reach": (150.0, 100_000),
                      "reach_from_people": True, "join_km": 150.0, "fua_whole": 300_000, "plan_units": True,
                      "task": "T-3764"},
              # the Caucasus's municipalities and rayons with no density floor, as Belarus: at the default 20 a km2 Georgia
              # left 22 of 68 dead (Borjomi, Sighnaghi, Akhmeta, Dusheti, Oni, Mestia) and Armenia 6 of 39 (Sisian, Meghri,
              # Vayk); Georgia has no metro row, so no `plan_units` (as Oman). Azerbaijan's people spread by the 2019
              # census's existing population by rayon in the plan and the builds: GHS-POP put the displaced people of the
              # districts round Karabakh, whom the census counts at home, on those districts' ruins (T-3764)
              "GEO": {"min_density": 0.0, "contiguous": True, "task": "T-3764"},
              "ARM": {"min_density": 0.0, "contiguous": True, "plan_units": True, "task": "T-3764"},
              "AZE": {"min_density": 0.0, "contiguous": True, "plan_units": True, "module": "admin_totals",
                      "task": "T-3764"},
              # Turkey's ilce with a density floor of 10 a km2: at the default 20, 232 of 973 were dead space and the
              # interior's provincial towns (Erzincan, Cankiri, Kirsehir, Sivas) were zones of 0.1-0.5M in a hole (T-2294);
              # people scaled to the 2022 register by ilce with the Syrians under temporary protection (T-2079);
              # `turkey` keeps that hook and adds the Eurostat work-from-home share;
              # `plan_units` keeps the state's geoBoundaries ilce, which the metro rows were planned on (read afresh, the
              # units are NUTS-3 provinces: Turkey is in NUTS 2024); `fua_whole` 0.5M keeps the cities of 0.5-1M whole
              # (at FUA_WHOLE's 1M the zones cut Diyarbakir in two, Kayseri in two and Sanliurfa in three)
              "TUR": {"min_density": 10.0, "plan_units": True, "fua_whole": 500_000, "module": "turkey",
                      "task": "T-2294"},
              # Russia's cities and the corridors between on Canada's rule (Anita 2026-11-04); the state's
              # geoBoundaries ADM2 units, which its metro rows were planned on; `beyond_europe` zones the units east of
              # EUROPE_BOX too (the Urals, Siberia, the Far East), which the box leaves out of a European country
              "RUS": {"floor": 500_000, "cap": 1_500_000, "min_density": 0.0, "contiguous": True,
                      "reach": (150.0, 100_000), "join_km": 150.0, "plan_units": True, "beyond_europe": True,
                      "module": "admin_totals", "task": "T-2295, T-2297"},
              # Belarus's raions are settled countryside at 10-20 a km2: at the default 20, 76 of 118 were dead space
              "BLR": {"min_density": 0.0, "contiguous": True, "plan_units": True, "task": "T-2295"},
              # Ukraine's village and town councils (geoBoundaries ADM3, 10,375) by their old raion, as Korea's; the
              # state's units, which kyi kha ode were planned on; land the government does not hold left out (LEFT_OUT);
              # a density floor of 10 a km2, as Turkey's: at the default 20, 2.05M people in settled raions of 12-20 a
              # km2 were dead space (Novoukrainka, Bashtanka, Snovsk, Olevsk)
              "UKR": {"floor": 500_000, "cap": 1_500_000, "min_density": 10.0, "contiguous": True, "group_level": 1,
                      "plan_units": True, "task": "T-2344"},
              # New Zealand's wards by territorial authority with no density floor (at 20 a km2 the wards left 1.19M
              # dead, Selwyn and Gisborne among them), zones not joining over 250 km (else Christchurch and Dunedin
              # were one zone of the whole South Island; T-1738)
              "NZL": {"floor": 500_000, "cap": 1_500_000, "min_density": 0.0, "contiguous": True, "group_level": 1,
                      "join_km": 250.0, "module": "admin_totals", "task": "T-1738"},  # people by 2023 SA2 (T-2077)
              # India's sub-districts by China's numbers: at the default 0.5M floor the plan had 1,318 zones (T-2111)
              "IND": {"floor": 1_000_000, "cap": 2_500_000, "contiguous": True, "module": "india", "city_pop": 200_000,
                      "task": "T-2111"},
              "CAN": {"floor": 500_000, "cap": 1_500_000, "min_density": 0.0, "contiguous": True,
                      "reach": (150.0, 100_000), "join_km": 150.0, "plan_units": True, "task": "T-1191"},
              # the default rule; people scaled to the statistics agency's 2025 estimates by district and city: GHS-POP put
              # Tashkent's people on Sergeli and Yangihayot (4.7-4.9x) and Nukus city's on Nukus district (T-4647)
              "UZB": {"module": "admin_totals", "task": "T-4647"},
              # the default rule; people as the 2010 census's shares by amphoe within each province: GHS-POP put 2.6x
              # Samut Sakhon's ratio on Ban Phaeo and 0.37x Ayutthaya's on Wang Noi (T-4823)
              "THA": {"module": "admin_totals", "task": "T-4823"},
              # the default rule; people scaled to the 2019 census by district: GHS-POP held Can Tho at 1.6x it, Phu Tho
              # at 0.70x (T-4823)
              "VNM": {"module": "admin_totals", "task": "T-4823"},
              # Kazakhstan's towns and the corridors between on Canada's rule: steppe and desert districts with next to
              # no one between the towns (country plan 2026-11-28)
              "KAZ": {"floor": 500_000, "cap": 1_500_000, "min_density": 0.0, "contiguous": True,
                      "reach": (150.0, 100_000), "join_km": 150.0, "plan_units": True, "task": "T-3764"},
              # Mongolia's soums on the same rule with a lower bar: at 100,000 within 150 km, 185 of 339 soums were dead
              # space, Choibalsan, Sainshand, Bayankhongor and Dalanzadgad among them; 43,000 just takes Altai (43,388)
              # and Baruun-Urt (46,501), with ALONE_MIN letting their zones of 18,000 and 30,000 through (T-4703)
              "MNG": {"floor": 500_000, "cap": 1_500_000, "min_density": 0.0, "contiguous": True,
                      "reach": (150.0, 43_000), "reach_from_people": True, "join_km": 150.0, "plan_units": True,
                      "task": "T-3764"},
              # Tajikistan's and Kyrgyzstan's districts with no density floor, as the Caucasus: at the default 20 a km2 the
              # mountain districts were dead space (Tajikistan 11 of them, the Pamirs with Khorog; Kyrgyzstan 16 of 33:
              # Naryn, Batken, Toktogul, Karakol's Ak-Suu) (T-3764). Kyrgyzstan's people scaled to the 2022 census by district
              # and city: GHS-POP held Ak-Suu at 0.37x it and Tup at 2.1x, Chuy Region at 0.70x (T-4823)
              "TJK": {"min_density": 0.0, "contiguous": True, "plan_units": True, "task": "T-3764"},
              "KGZ": {"min_density": 0.0, "contiguous": True, "plan_units": True, "module": "admin_totals", "task": "T-3764"},
              # Turkmenistan on Iraq's desert rule: at the default 20 a km2, 40 of 59 etraps were dead space (Bayramaly,
              # Tejen, Turkmenbasy, Kerki, Serakhs) (T-3764)
              "TKM": {"floor": 500_000, "cap": 1_500_000, "min_density": 0.0, "contiguous": True, "reach": (150.0, 100_000),
                      "reach_from_people": True, "join_km": 150.0, "fua_whole": 500_000, "plan_units": True,
                      "task": "T-3764"},
              # Canada's rule for the empty interior; the zones take the module's census people (T-1857)
              "AUS": {"floor": 500_000, "cap": 1_500_000, "min_density": 0.0, "contiguous": True,
                      "reach": (150.0, 100_000), "join_km": 150.0, "module": "australia", "task": "T-1857"},
              # Mexico's municipios (geoBoundaries ADM2), which its metro rows were planned on; people from the 2020
              # census by urban AGEB and rural locality, jobs from DENUE (`mexico`, T-2080, T-2081); no density floor:
              # the north's municipios are huge, each round one town, and at the default 20 a km2 556 of 2,453 were
              # dead space with 6.9M people (Ciudad Acuna, Caborca, Ramos Arizpe beside Saltillo, Puerto Penasco);
              # `fua_whole` 0.3M: at 0.5M Zacatecas and Guadalupe, one town, were two zones
              "MEX": {"min_density": 0.0, "plan_units": True, "fua_whole": 300_000, "module": "mexico", "task": "T-2436"},
              "BRA": {"floor": 500_000, "cap": 1_500_000, "min_density": 0.0, "contiguous": True,
                      "reach": (150.0, 100_000), "fua_whole": 500_000, "plan_units": True, "module": "brazil",
                      "task": "T-2437"},
              # T-2695-T-2697: Brazil's rule where towns sit in empty land (Patagonia, the Atacama, the Amazon and Llanos,
              # the Karoo, Arabia's deserts): at the default 20 a km2 Argentina left 10.5M dead (Rio Cuarto, Comodoro
              # Rivadavia), Chile 2.7M (Antofagasta, Copiapo, Calama), Peru 4.7M (Pucallpa), South Africa 4.4M, Saudi
              # Arabia 4.9M (Hail, Arar, Sakaka), Oman 0.8M (Ibri)
              **{iso: {"floor": 500_000, "cap": 1_500_000, "min_density": 0.0, "contiguous": True, "reach": (150.0, 100_000),
                       "fua_whole": 500_000, "plan_units": True, "task": t}
                 for iso, t in (("ARG", "T-2695"), ("CHL", "T-2695"), ("PER", "T-2695"), ("ECU", "T-2695"),
                                ("ZAF", "T-2696"), ("SAU", "T-2697"))},
              # the same for North Africa's coasts and valleys round the Sahara: at the default 20 a km2 Morocco left
              # 1.59M dead (Guelmim, Dakhla, Zagora), Algeria 3.34M (Tamanrasset, Tindouf, Hassi Messaoud), Tunisia
              # 0.36M (Ben Gardane), Egypt 1.77M (Marsa Matruh, Kharga); reach from each unit's people, since a desert
              # unit's centroid lies far from its one town (`reach_centre`); `join_km` 150, as Canada: without it Laayoune
              # joined Guelmim 430 km off, Sefrou Figuig, and Egypt's Kharga oasis a Sohag valley district; Egypt's people
              # scaled to CAPMAS's 2023 estimates by governorate (GHS-POP had Luxor at 4.2 times, T-2956), Casablanca's to the
              # 2024 census by arrondissement (T-4656)
              **{iso: {"floor": 500_000, "cap": 1_500_000, "min_density": 0.0, "contiguous": True, "reach": (150.0, 100_000),
                       "reach_from_people": True, "join_km": 150.0, "fua_whole": 500_000, "plan_units": True, "task": t,
                       **({"module": "admin_totals"} if iso in ("EGY", "MAR") else {})}
                 for iso, t in (("MAR", "T-2897"), ("DZA", "T-2954"), ("TUN", "T-2955"), ("EGY", "T-2956"))},
              # the same, on DANE's municipio totals: GHS-POP put 192,229 in one pixel of Tiquisio (T-2712)
              "COL": {"floor": 500_000, "cap": 1_500_000, "min_density": 0.0, "contiguous": True, "reach": (150.0, 100_000),
                      "fua_whole": 500_000, "plan_units": True, "module": "admin_totals", "task": "T-2712"},
              # Oman had no metro, so no units in the plan state: the same rule on geoBoundaries read afresh (with
              # `plan_units` its rows' builds found none of their units)
              "OMN": {"floor": 500_000, "cap": 1_500_000, "min_density": 0.0, "contiguous": True, "reach": (150.0, 100_000),
                      "fua_whole": 500_000, "task": "T-2697"},
              # settled everywhere at 5-20 a km2 (Uruguay's interior departments, Kuwait's and Qatar's outer units): no
              # floor, as Mexico (at 20 a km2 Uruguay left 1.14M dead: Salto, Paysandu, Rivera; Kuwait and Qatar kept
              # lone zones of 16,000-37,000 between dead units)
              # Kuwait's people by the 2021 census's areas, Qatar's by the 2020 census's zones (T-4656)
              **{iso: {"min_density": 0.0, "contiguous": True, "plan_units": True, "task": t,
                       **({"module": "admin_totals"} if iso in ("KWT", "QAT") else {})}
                 for iso, t in (("URY", "T-2695"), ("KWT", "T-2697"), ("QAT", "T-2697"))},
              # Lesotho's community councils by district (two zones, the south and the north; council by council the same
              # two, named Maseru twice; with Maseru's FUA kept whole the other 74 councils were one zone of 2.0M). Maseru's
              # northern councils lie in Berea district, so the north's origin is in Maseru's edge, 4.7 km from the south's
              "LSO": {"group_level": 0, "contiguous": True, "task": "T-2696"},
              # Israel's subdistricts and Palestine's governorates on the default rule, held to touching units (the Gaza
              # Strip and the West Bank never one zone); people from CBS's 2022 census by statistical area and PCBS's
              # governorates, with the settlements cut out of the latter (T-2964, notes/T-2964.md)
              **{iso: {"contiguous": True, "plan_units": True, "module": "admin_totals", "task": "T-2964"}
                 for iso in ("ISR", "PSE")},
              # North Korea's counties (geoBoundaries ADM2, the state's) as Korea's rule: no density floor (its mountain
              # counties are 10-20 a km2), held to touching units; `fua_whole` 0.3M keeps Sariwon whole (T-3287)
              "PRK": {"floor": 500_000, "cap": 1_500_000, "min_density": 0.0, "contiguous": True, "plan_units": True,
                      "fua_whole": 300_000, "task": "T-3287"},
              # Central America's municipios (Panama's corregimientos) with no density floor, as Mexico: at the default
              # 20 a km2 Honduras left 0.38M dead (Catacamas), Nicaragua 0.58M (Bluefields, Waspan, El Rama), Guatemala
              # Peten's towns (Flores, San Andres), Costa Rica 0.13M, Panama 0.34M (T-3399); `fua_whole` 0.3M as Mexico
              **{iso: {"min_density": 0.0, "contiguous": True, "plan_units": True, "fua_whole": 300_000, "task": "T-3399"}
                 for iso in ("GTM", "SLV", "HND", "NIC", "CRI", "PAN")},
              # Belize has no metro row, so no units in the plan state (no `plan_units`, as Oman)
              "BLZ": {"min_density": 0.0, "contiguous": True, "task": "T-3399"},
              # Venezuela on Colombia's rule: at the default 20 a km2 the Llanos and Guayana left 2.89M dead (Tucupita,
              # Calabozo, Valle de la Pascua, Machiques, Upata); the Amazon beyond reach stays dead (T-3399)
              "VEN": {"floor": 500_000, "cap": 1_500_000, "min_density": 0.0, "contiguous": True, "reach": (150.0, 100_000),
                      "reach_from_people": True, "join_km": 150.0, "fua_whole": 500_000, "plan_units": True, "task": "T-3399"},
              # the Greater Antilles' municipios and communes as Central America's (T-3620)
              **{iso: {"min_density": 0.0, "contiguous": True, "plan_units": True, "fua_whole": 300_000, "task": "T-3620"}
                 for iso in ("CUB", "DOM", "HTI")},
              # Bolivia on Venezuela's rule: the Andes' valley towns and the lowlands' river towns round empty land; without
              # `join_km` Trinidad's zone ran from Cobija over the Yungas to Lake Titicaca (T-3620)
              "BOL": {"floor": 500_000, "cap": 1_500_000, "min_density": 0.0, "contiguous": True, "reach": (150.0, 100_000),
                      "reach_from_people": True, "join_km": 150.0, "fua_whole": 500_000, "plan_units": True, "task": "T-3620"},
              # Paraguay as Uruguay (the Chaco's Mennonite towns a zone), with `join_km` 150: without it Encarnacion's zone
              # took Pedro Juan Caballero 330 km north (T-3620)
              "PRY": {"min_density": 0.0, "contiguous": True, "plan_units": True, "join_km": 150.0, "task": "T-3620"},
              # islands with no metro row, so no units in the plan state (no `plan_units`, as Oman); Jamaica's and Saint
              # Lucia's finest units are communities, grouped by parish and quarter (T-3620)
              **{iso: {"contiguous": True, "task": "T-3620", **({"group_level": 0} if iso in ("JAM", "LCA") else {})}
                 for iso in ("JAM", "TTO", "BHS", "BRB", "LCA", "CUW", "GRD", "VCT", "ABW", "ATG", "DMA", "CYM")},
              # the Guianas on Venezuela's rule, with no metro row (no `plan_units`): coast towns round an empty
              # interior; Suriname's reach from each unit's centre (from its people, Sipaliwini district, 130,000 km2
              # of forest villages, was in Paramaribo's zone) (T-3762)
              **{iso: {"floor": 500_000, "cap": 1_500_000, "min_density": 0.0, "contiguous": True, "reach": (150.0, 100_000),
                       "reach_from_people": iso != "SUR", "join_km": 150.0, "fua_whole": 500_000, "task": "T-3762"}
                 for iso in ("GUY", "SUR", "GUF")},
              # the rest of the Caribbean's islands, as T-3620's; Montserrat with no density floor (the volcano's
              # exclusion zone is half the island) (T-3762)
              **{iso: {"contiguous": True, "task": "T-3762", **({"min_density": 0.0} if iso == "MSR" else {})}
                 for iso in ("GLP", "MTQ", "VIR", "KNA", "SXM", "MAF", "BES", "MSR", "AIA", "VGB", "TCA", "BLM")}}
# T-3287 (Anita, 2026-11-12): blocs come out whole. In these countries a unit the density test leaves dead is a zone
# anyway when it sits between built land (`gap_fill.pick`: the line between two towns of 50,000 within 300 km runs
# 15 km over it, it holds such a town and touches built land, or built land holds 75% of its land border); a pick
# that ends up a zone under ZONE_ALONE_MIN joins the built zone it borders longest, which is rebuilt (`gap_join`)
GAP_FILL = {"ESP", "PRT", "FRA", "ROU", "BIH", "GRC", "HRV", "ALB", "AUT", "EST", "LVA", "LTU"}
# north Scandinavia whole (Anita, 2026-11-12: "just to finish north scandinavia"): no density floor
MIN_DENSITY = {"NOR": 0.0, "SWE": 0.0, "FIN": 0.0}
# T-3287: thin zones along a route across land the reach rule leaves dead (Anita, 2026-11-12: "the south rim of
# northwest ontario ... whatever paths people would most likely take between east and west coast"): the units listed
# are cut along the strip within `km` of the route (gap_fill.corridor_split; the strip's part `<id>~r`), and the strip's
# units are let through the reach test. The route is the Trans-Canada Highway 17 and the CP line by their towns:
# Kenora, Dryden, Ignace, Thunder Bay, Nipigon, the Lake Superior shore, Wawa, Sault Ste. Marie, Blind River, Sudbury
# Each route is one thin zone at most (its units grouped apart from the other route's, kept from CUT_OFF_MIN people):
# Kenora to Thunder Bay, and Thunder Bay along the shore to Sudbury
CORRIDORS = {"CAN": {"km": 40.0, "routes": [
    [(-95.15, 49.77), (-94.49, 49.77), (-93.38, 49.85), (-92.84, 49.78), (-91.66, 49.42), (-90.47, 49.05),
     (-89.90, 48.60), (-89.25, 48.38)],
    [(-89.25, 48.38), (-88.26, 49.01), (-87.26, 48.81), (-87.10, 48.78), (-86.38, 48.72), (-85.28, 48.59),
     (-84.77, 47.99), (-84.60, 46.95), (-84.33, 46.52), (-82.95, 46.18), (-81.77, 46.26), (-80.99, 46.49)]],
    # the dead census subdivisions the strip touches (2026-11-12): Kenora, Thunder Bay and Algoma's unorganized
    # territories and Rainy River's are cut along it; Dryden, Ignace, Nipigon, Red Rock, Schreiber, Terrace Bay, Marathon,
    # White River, Wawa, Dubreuilville, Machin and six reserves lie inside it whole
    "units": ["43193130B59318519941623", "43193130B10836844084573", "43193130B13118404500850", "43193130B61785075998460",
              "43193130B69984546002098", "43193130B82952521247252", "43193130B42924532024338", "43193130B45497703865209",
              "43193130B91029850103497", "43193130B80653515100926", "43193130B36713175673026", "43193130B98632825643607",
              "43193130B7983969562126", "43193130B80322852382874", "43193130B87266657072897", "43193130B87034785591333",
              "43193130B78372665169010", "43193130B78346030361483", "43193130B71107736820299", "43193130B45819320860410",
              "43193130B44224298060618"]}}
GAP_JOIN_KEYS = ("gap", "corridor")  # the picks gap_join may hand to a built zone
# countries whose metros are GHS-FUAs over 1M as in Europe, planned alone by `metros --countries`
# (T-1004: low-density US cities have urban centres under 1M); every other row stays as it is, and
# a replan of the rest keeps these countries' rows
FUA_COUNTRIES = {"USA"}
# metro rows set by hand in a FUA country: (name, unit ids). Riverside: GHSL's Los Angeles area
# holds San Bernardino but not Riverside, a county over the zone cap (T-1004)
METRO_EDITS = {"USA": [("Riverside", ["06065", "06025"])]}
# a FUA named after the city across the border, or after the smaller of two cores (T-1015)
METRO_NAMES = {"USA": {"Tijuana": "San Diego", "San Jose": "San Francisco"}}
# Census 2020 counties (Puerto Rico's municipios) as the US's units, GEOIDs, the state their parent;
# STATEFP to country, None for the small territories, which wait for their own regions (T-1004)
COUNTIES = ROOT / "data/raw/cb_2020_us_county_500k.zip"
COUNTY_ISO = {"72": "PRI", "60": None, "66": None, "69": None, "78": None}
# a zone's parts touch by land or across at most this much water (a bridge, a narrow strait): the
# `contiguous` rule of zone_groups (Anita, 2026-10-22: no exclaves)
WATER_GAP_KM = 10.0
ARCHIPELAGO_KM = 50.0  # with `contiguous`, island zones this near join as one archipelago (Anita, 2026-10-22)
# a zone holding fewer people once grouped is dead space, in every country (T-1984): such zones parked on their own
# figures (Vietnam's Muong Nhe, 40,000, and Con Dao, 6,800, T-1744; Whyalla, 24,000 between dead LGAs, T-1857)
ZONE_ALONE_MIN = 50_000
# a country's own figure, where it needs one: Montserrat (about 4,000 people) and Saba with Sint Eustatius (about 5,000),
# so a player can go island to island down the Lesser Antilles (T-3762); Mongolia's aimag centres in empty steppe, each
# a zone of its own at CUT_OFF_MIN (Altai, Baruun-Urt; T-4703)
ALONE_MIN = {"MSR": 1_000, "BES": 1_000, "MNG": 10_000}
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
# a country's joint commute solve split by first-level unit (T-897: one China group would pass
# intercity.MAX_GROUP_ZONES); first-level names as geoBoundaries gives them, to the solve region's
# name; a first-level unit not listed is its own region, named by its first word
SOLVE_REGIONS = {"CHN": {"Beijing Municipality": "jingjinji", "Tianjin Municipality": "jingjinji",
                         "Hebei Province": "jingjinji", "Shanghai Municipality": "jiangsu",
                         "Guangzhou Province": "guangdong", "Ningxia Ningxia Hui Autonomous Region": "ningxia",
                         "Inner Mongolia Autonomous Region": "innermongolia"},
                 # India by state, the small ones with a neighbour (T-2111)
                 "IND": {"Delhi": "ncr", "Haryāna": "ncr", "Chandīgarh": "punjab", "Ladākh": "jammu",
                         "Puducherry": "tamil", "Dādra and Nagar Haveli and Damān and Diu": "gujarat", "Goa": "maharashtra",
                         "Lakshadweep": "kerala", "Sikkim": "west", **{s: "assam" for s in (
                             "Nāgāland", "Manipur", "Mizoram", "Tripura", "Meghālaya", "Arunāchal Pradesh")}},
                 # Census divisions, Delaware, Maryland and DC with the Northeast so the 13 built packs
                 # solve together (T-1004)
                 "USA": {**{s: "northeast" for s in (
                             "Connecticut", "Maine", "Massachusetts", "New Hampshire", "Rhode Island", "Vermont",
                             "New Jersey", "New York", "Pennsylvania", "Delaware", "Maryland", "District of Columbia")},
                         **{s: "south-atlantic" for s in (
                             "Virginia", "West Virginia", "North Carolina", "South Carolina", "Georgia", "Florida")},
                         **{s: "east-south-central" for s in ("Alabama", "Kentucky", "Mississippi", "Tennessee")},
                         **{s: "west-south-central" for s in ("Arkansas", "Louisiana", "Oklahoma", "Texas")},
                         **{s: "east-north-central" for s in ("Illinois", "Indiana", "Michigan", "Ohio", "Wisconsin")},
                         **{s: "west-north-central" for s in (
                             "Iowa", "Kansas", "Minnesota", "Missouri", "Nebraska", "North Dakota", "South Dakota")},
                         **{s: "mountain" for s in (
                             "Arizona", "Colorado", "Idaho", "Montana", "Nevada", "New Mexico", "Utah", "Wyoming")},
                         **{s: "pacific" for s in ("Alaska", "California", "Hawaii", "Oregon", "Washington")}},
                 # Brazil by IBGE's macro-regions (T-2437: one group held 934,191 gravity zones; the largest region,
                 # the Nordeste, 277,000); geoBoundaries' spellings, "Jeneiro" and "Granda" included
                 "BRA": {**{s: "sudeste" for s in ("Sao Paulo", "Rio de Jeneiro", "Minas Gerais", "Espirito Santo")},
                         **{s: "sul" for s in ("Parana", "Santa Catarina", "Rio Grande do Sul")},
                         **{s: "nordeste" for s in ("Bahia", "Sergipe", "Alagoas", "Pernambuco", "Paraiba",
                                                    "Rio Granda do Norte", "Ceara", "Piaui", "Maranhao")},
                         **{s: "norte" for s in ("Para", "Amazonas", "Acre", "Rondonia", "Roraima", "Amapa", "Tocantins")},
                         **{s: "centro-oeste" for s in ("Goias", "Distrito Federal", "Mato Grosso",
                                                        "Mato Grosso do Sul")}}}

# What a city in each country can have (docs/data-register.md "Countries and their procedure");
# every other country is archetype D. England's module covers England's ITL3 units only.
ARCHETYPE = {"GBR": ("A", "england"), "FRA": ("A", "france"), "DEU": ("A", "germany"),
             "CAN": ("A", "canada"), "JPN": ("A", "japan"), "BRA": ("C", "brazil"),
             "CHN": ("C", "china"), "KOR": ("C", "korea"), "IND": ("C", "india"),
             "NGA": ("D", "nigeria"), "USA": ("A", "usa"), "PRI": ("C", "usa"), "AUS": ("C", "australia"),
             "IDN": ("C", "admin_totals"), "PHL": ("C", "admin_totals"), "KHM": ("C", "admin_totals"),
             "LAO": ("C", "admin_totals"), "NZL": ("C", "admin_totals"), "IRN": ("C", "admin_totals"),
             "TUR": ("C", "turkey"), "MEX": ("C", "mexico"), "COL": ("C", "admin_totals"),
             "EGY": ("C", "admin_totals"), "ISR": ("C", "admin_totals"), "PSE": ("C", "admin_totals"),
             "PAK": ("C", "admin_totals"), "AZE": ("C", "admin_totals"), "UZB": ("C", "admin_totals"),
             "IRQ": ("C", "admin_totals"), "KWT": ("C", "admin_totals"), "QAT": ("C", "admin_totals"),
             "MAR": ("C", "admin_totals"), "THA": ("C", "admin_totals"), "VNM": ("C", "admin_totals"),
             "KGZ": ("C", "admin_totals"),
             "RUS": ("C", "admin_totals")}
NE_FIX = {"KOS": "XKX", "SOL": "SOM", "CYN": "CYP", "SAH": "ESH"}
# T-3762: territories geoBoundaries lists apart that Natural Earth's countries file folds into another (France's
# Guadeloupe, Martinique and French Guiana, the Netherlands' Bonaire, Saba and Sint Eustatius): (that country, own alpha-2).
# They are zoned as their own countries; their land in Natural Earth is the other country's
NE_INSIDE = {"GLP": ("FRA", "GP"), "MTQ": ("FRA", "MQ"), "GUF": ("FRA", "GF"), "BES": ("NLD", "BQ")}
# T-3762: such a territory with no geoBoundaries units below ADM0 (geoBoundaries' BES ADM0 is Bonaire alone): that
# country's Natural Earth land inside the box, lon/lat
NE_PART = {"BES": (-69.0, 11.5, -62.5, 18.0)}
# T-4364: a country's Natural Earth land replaced by a newer outline (lon/lat), which is also cut out of every other
# country's. Natural Earth's Macau predates its reclamations, so NAPE, east Taipa and Cotai fell in Zhuhai's zone: OSM's
# Macau relation's land (notes/T-4364/scripts/macau_outline.py writes the file)
NE_REPLACE = {"MAC": RAW / "osm_macau.geojson"}

FWD = Transformer.from_crs("EPSG:4326", "ESRI:54009", always_xy=True)
INV = Transformer.from_crs("ESRI:54009", "EPSG:4326", always_xy=True)


def log(*a):
    print(*a, flush=True)


def fetch(name, url, sub=""):
    path = RAW / sub / name
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            r = requests.get(url, headers=UA, timeout=600)
            r.raise_for_status()
            break
        except requests.RequestException as e:
            if attempt == 3:
                raise
            log(f"  retry {url}: {e}")
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(r.content)
    os.replace(tmp, path)
    return path


def unzip(stem, url, ext):
    path = RAW / f"{stem}{ext}"
    if not path.exists():
        z = fetch(f"{stem}.zip", url)
        with zipfile.ZipFile(z) as f:
            f.extract(path.name, RAW)
    return path


def to_moll(g):
    return shapely.transform(g, lambda a: np.column_stack(FWD.transform(a[:, 0], a[:, 1])))


def to_ll(g):
    out = shapely.transform(g, lambda a: np.column_stack(INV.transform(a[:, 0], a[:, 1])))
    # a valid Mollweide outline can come out with rings crossing (Sudbury's zone in Canada's replan)
    if out.geom_type in ("Polygon", "MultiPolygon") and not out.is_valid:
        return polygonal(out)
    return out


def polygonal(g):
    g = make_valid(g)
    parts = [p for p in shapely.get_parts(g) if p.geom_type in ("Polygon", "MultiPolygon")]
    return union_all(parts) if parts else shapely.Polygon()


def ascii_name(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s) if ord(c) < 128)


# ---------------------------------------------------------------- the 1 km population grid

class Pop:
    """GHS-POP 2025 at 1 km, read by TIFF tile (the whole grid is 2.6 GB as floats)."""
    X0, Y0, PIX = -18041000.0, 9000000.0, 1000.0

    def __init__(self, census=True):
        """`census` False: GHSL's own people everywhere (the gate's `pop_vs_ghsl`), no plan_people."""
        import tifffile
        self.tf = tifffile.TiffFile(unzip(POP[0], POP[1], ".tif"))
        self.pg = self.tf.pages[0]
        self.th, self.tw = self.pg.tilelength, self.pg.tilewidth
        self.H, self.W = self.pg.imagelength, self.pg.imagewidth
        self.nx = math.ceil(self.W / self.tw)
        self.cache = collections.OrderedDict()
        self.fixes, self.raw, self.census = None, False, census

    def tile(self, ty, tx):
        key = (ty, tx)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        i = ty * self.nx + tx
        fh = self.tf.filehandle
        fh.seek(self.pg.dataoffsets[i])
        seg = np.asarray(self.pg.decode(fh.read(self.pg.databytecounts[i]), i)[0])
        a = seg.reshape(seg.shape[-3], seg.shape[-2]).astype(np.float32)
        a[a < 0] = 0  # nodata -200
        self.plan_people(ty, tx, a)
        self.cache[key] = a
        if len(self.cache) > 600:
            self.cache.popitem(last=False)
        return a

    def plan_people(self, ty, tx, a):
        """The pixels of a country with census totals (census_isos) scaled in place by their unit's factor
        (plan_factors), so the plan zones on the people its packs will hold (T-3763, T-2296)."""
        if self.raw or not self.census:
            return
        if self.fixes is None:  # iso2: [its land, prepared; its factors once a tile touches it]
            cs = countries()
            self.fixes = {a2: [territory_whole(a3, cs), None] for a3, a2 in census_isos().items()}
            for land, _ in self.fixes.values():
                shapely.prepare(land)
        x0, y1 = self.X0 + tx * self.tw * self.PIX, self.Y0 - ty * self.th * self.PIX
        box = shapely.box(x0, y1 - self.th * self.PIX, x0 + self.tw * self.PIX, y1)
        todo = []
        for k, fx in self.fixes.items():
            if not fx[0].intersects(box):
                continue
            if fx[1] is None:  # the factors read unscaled tiles, none of them kept
                self.raw = True
                self.cache.clear()
                try:
                    fx[1] = plan_factors(self, k, fx[0])
                finally:
                    self.raw = False
                    self.cache.clear()
            todo += fx[1]
        cx = cy = None
        for g, f in todo:
            if f == 1.0 or not g.intersects(box):
                continue
            if cx is None:
                cx, cy = np.meshgrid(x0 + (np.arange(a.shape[1]) + 0.5) * self.PIX, y1 - (np.arange(a.shape[0]) + 0.5) * self.PIX)
            a[contains_xy(g, cx, cy)] *= f

    def pixels(self, bounds):
        """Centres (x, y) and people of the populated pixels in a Mollweide box (`plan_people` applied)."""
        xmin, ymin, xmax, ymax = bounds
        c0 = max(int(math.floor((xmin - self.X0) / self.PIX)), 0)
        c1 = min(int(math.ceil((xmax - self.X0) / self.PIX)), self.W)
        r0 = max(int(math.floor((self.Y0 - ymax) / self.PIX)), 0)
        r1 = min(int(math.ceil((self.Y0 - ymin) / self.PIX)), self.H)
        xs, ys, ps = [], [], []
        for ty in range(r0 // self.th, (r1 - 1) // self.th + 1 if r1 > r0 else 0):
            for tx in range(c0 // self.tw, (c1 - 1) // self.tw + 1 if c1 > c0 else 0):
                a = self.tile(ty, tx)
                ra, rb = max(r0, ty * self.th), min(r1, (ty + 1) * self.th)
                ca, cb = max(c0, tx * self.tw), min(c1, (tx + 1) * self.tw)
                sub = a[ra - ty * self.th:rb - ty * self.th, ca - tx * self.tw:cb - tx * self.tw]
                rr, cc = np.nonzero(sub > 0)
                if len(rr):
                    xs.append(self.X0 + (cc + ca + 0.5) * self.PIX)
                    ys.append(self.Y0 - (rr + ra + 0.5) * self.PIX)
                    ps.append(sub[rr, cc])
        if not xs:
            return np.zeros(0), np.zeros(0), np.zeros(0, np.float32)
        return np.concatenate(xs), np.concatenate(ys), np.concatenate(ps)

    def inside(self, geom):
        x, y, p = self.pixels(geom.bounds)
        shapely.prepare(geom)
        m = contains_xy(geom, x, y)
        return x[m], y[m], p[m]


def census_isos():
    """{alpha-3: alpha-2} of the countries whose rows take an `admin_totals` config (ARCHETYPE or a zone rule's
    module, including country modules like `turkey` that wrap `admin_totals.hook`), whose plan people are those
    totals too (T-2296: Turkey's, planned on GHSL, held 0.84M in Adana's four urban ilce against the register's
    2.01M, so its zones came out over the cap and under the floor)."""
    import admin_totals
    import importlib
    mods = {k: m for k, (_, m) in ARCHETYPE.items() if m}
    mods.update({k: r["module"] for k, r in ZONE_RULES.items() if r.get("module")})
    a2 = iso2s()
    out = {}
    for k, m in sorted(mods.items()):
        c2 = a2.get(k)
        if c2 not in admin_totals.CONFIGS:
            continue
        if m == "admin_totals" or "admin_totals" in importlib.import_module(m).plan_hooks({"iso2": c2}):
            out[k] = c2
    return out


def plan_factors(pop, iso2, land=None):
    """[(Mollweide unit polygon, factor)] for an `admin_totals` config: each unit's total by the config's mode, as
    its rows' builds take it (admin_totals.unit_totals, the shares mode on this grid's people), over GHSL's people in
    the unit (the 1 km grid's, unscaled); a unit GHSL leaves empty or with no total keeps factor 1. The factors are
    worked out on the census polygons as they are, then the polygons are cut to the country's own Natural Earth land
    (`land`), so a county drawn over the border scales no neighbour's pixels (T-3764: Iran's moved 136 one-km pixels
    in Afghanistan and 141 in Azerbaijan)."""
    import admin_totals
    u = admin_totals.units(iso2)
    geoms = [polygonal(to_moll(g)) for g in u.geometry]
    for g in geoms:
        shapely.prepare(g)
    ghsl = np.array([float(pop.inside(g)[2].sum()) for g in geoms])
    want = np.asarray(admin_totals.unit_totals(iso2, lambda: ghsl), float)
    use = (ghsl > 0) & np.isfinite(want)
    f = np.where(use, np.where(use, want, 0.0) / np.where(use, ghsl, 1.0), 1.0)
    log(f"  {iso2} plan people (T-2296): {len(geoms)} units, GHSL {ghsl.sum():,.0f}, totals {want[use].sum():,.0f}; "
        f"factors {np.percentile(f, 10):.2f}-{np.percentile(f, 90):.2f} (10-90%), {int((f < 0.5).sum())} under 0.5, "
        f"{int((f > 2).sum())} over 2")
    if land is not None:
        geoms = [polygonal(g.intersection(land)) if not land.contains(g) else g for g in geoms]
        for g in geoms:
            shapely.prepare(g)
    return list(zip(geoms, f.tolist()))


# ---------------------------------------------------------------- sources

def europe_isos():
    meta = json.loads(fetch(*GB_META).read_text(encoding="utf-8"))
    return {r["boundaryISO"] for r in meta if r["Continent"] == "Europe"}, meta


def countries():
    df = pyogrio.read_dataframe(f"zip://{NE}", columns=["ISO_A3", "ADM0_A3"])
    out = []
    for iso, adm, g in zip(df.ISO_A3, df.ADM0_A3, df.geometry):
        code = iso if iso != "-99" else adm
        out.append((NE_FIX.get(adm, NE_FIX.get(code, code)), polygonal(to_moll(g))))
    return ne_replace(out, to_moll)


def ne_replace(rows, proj=None):
    """[(code, geometry)] of Natural Earth's countries with NE_REPLACE's outlines in place of their own (`proj` takes
    the file's lon/lat to the rows' projection) and cut out of every other country's."""
    new = {}
    for c, path in NE_REPLACE.items():
        if not path.exists():
            raise SystemExit(f"{path} missing (NE_REPLACE {c}): notes/T-4364/scripts/macau_outline.py --write makes it")
        gj = json.loads(path.read_text(encoding="utf-8"))
        g = polygonal(union_all([shapely.make_valid(shape(f["geometry"])) for f in gj["features"] if f["geometry"]]))
        new[c] = polygonal(proj(g)) if proj else g
    cut = union_all(list(new.values()))
    out, done = [], set()
    for c, g in rows:
        if c in new:
            if c not in done:
                out.append((c, new[c]))
                done.add(c)
        elif g.intersects(cut):
            out.append((c, polygonal(shapely.make_valid(g).difference(cut))))
        else:
            out.append((c, g))
    return out + [(c, g) for c, g in new.items() if c not in done]


def territory_whole(iso, cs=None):
    """A country's Natural Earth land (Mollweide); NE_PART's territory, its piece of the country holding it. `cs`:
    countries(), read once by a caller asking for several."""
    cs = countries() if cs is None else cs
    if iso in NE_PART:
        box = to_moll(shapely.box(*NE_PART[iso]).segmentize(0.1))
        return polygonal(union_all([g for i, g in cs if i == NE_INSIDE[iso][0]]).intersection(box))
    return union_all([g for i, g in cs if i == iso])


def territory_units(iso, whole=None):
    """[(unit id, name, Mollweide geometry)] of a territory taken whole (no geoBoundaries units): one unit, or in a
    GB_SPLIT_FAR country one for each cluster of its parts (T-3762: Bonaire, and Saba with Sint Eustatius)."""
    whole = territory_whole(iso) if whole is None else whole
    if whole.is_empty:
        return []
    parts = far_parts(whole) if iso in GB_SPLIT_FAR else [whole]
    return [(f"{iso}-ADM0" if k == 0 else f"{iso}-ADM0~{k}", iso, p) for k, p in enumerate(parts)]


_NE = []


def de_facto(iso, g):
    """A unit of country `iso` (Mollweide) less the land Natural Earth gives other countries, whose
    borders are the lines each side holds (T-897: geoBoundaries' Cona County runs over Arunachal
    Pradesh, India's Ladakh over Aksai Chin, China's file holds Taiwan, Hong Kong and Macau). None
    when more of it lies in other countries than in its own and under a tenth in its own: a unit of
    the other side."""
    if not _NE:
        ne = countries()
        _NE[:] = [ne, STRtree([h for _, h in ne])]
    ne, tree = _NE
    sides = DE_FACTO.get(iso, {})
    other = []
    for i in tree.query(g, predicate="intersects"):
        c, h = ne[i]
        if c in sides:
            box = sides[c]
            other.append(h if box is None else h.intersection(to_moll(shapely.box(*box).segmentize(0.1))))
    if not other:
        return g
    cut = union_all(other)
    lost = g.intersection(cut).area
    if lost <= 0:
        return g
    if lost > 0.5 * g.area:
        own = sum(g.intersection(ne[i][1]).area for i in tree.query(g, predicate="intersects") if ne[i][0] == iso)
        if own < lost and own < 0.1 * g.area:
            return None
    return polygonal(g.difference(cut))


_LEFT = {}


def left_out(iso, g):
    """True when a unit of `iso` (Mollweide) lies mostly on LEFT_OUT's land (T-2344)."""
    if iso not in LEFT_OUT:
        return False
    if iso not in _LEFT:
        path, share = LEFT_OUT[iso]
        gj = json.loads(path.read_text(encoding="utf-8"))
        held = union_all([shapely.make_valid(to_moll(shape(f["geometry"]))) for f in gj["features"] if f["geometry"]])
        shapely.prepare(held)
        _LEFT[iso] = (held, share)
    held, share = _LEFT[iso]
    return bool(g.intersects(held)) and g.intersection(held).area > share * g.area


def taken_units(st, iso):
    """Copies, as `iso`'s, of the plan state's units of the countries DE_FACTO_TAKE names for it that de_facto
    gives to another side (T-2344)."""
    out = []
    for other in DE_FACTO_TAKE.get(iso, ()):
        for u in st["units"]:
            if u.iso == other and de_facto(other, u.geom) is None:
                t = Unit(u.id, u.name, iso, u.geom, u.parents)
                t.pop = u.pop
                out.append(t)
    return out


def iso_at(ne, tree, pts):
    """The country of each point (nearest country where a point sits just offshore)."""
    pi, ci = tree.query(pts, predicate="within")
    out = [None] * len(pts)
    for a, b in zip(pi, ci):
        out[a] = ne[b][0]
    for a in range(len(pts)):
        if out[a] is None:
            out[a] = ne[tree.nearest(pts[a])][0]
    return out


def packs():
    """The existing packs (every boundary in data/packs), Mollweide, with their names."""
    names = {c["id"]: c["name"] for c in json.loads(REGISTRY.read_text(encoding="utf-8"))["cities"]}
    out = {}
    for f in sorted(PACKS.glob("*.boundary.geojson")):
        pid = f.name.split(".")[0]
        gj = json.loads(f.read_text(encoding="utf-8"))
        g = polygonal(union_all([polygonal(shape(ft["geometry"])) for ft in gj["features"]]))
        out[pid] = {"id": pid, "name": names.get(pid, pid), "geom": polygonal(to_moll(g)), "ll": g}
    return out


# ---------------------------------------------------------------- metros and their areas

def load_fua():
    fpath = unzip(FUA[0], FUA[1], ".gpkg")
    fua = pyogrio.read_dataframe(fpath, columns=["eFUA_ID", "eFUA_name", "Cntry_ISO", "FUA_p_2015"])
    return fua, [polygonal(g) for g in fua.geometry]


def load_ucdb(ne):
    """GHSL's urban centres, their centroids by id, and each one's country."""
    lay = "GHS_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A"
    uc = pyogrio.read_dataframe(UCDB, layer=lay, columns=["ID_UC_G0", "GC_UCN_MAI_2025", "GC_POP_TOT_2025"])
    cen = pyogrio.read_dataframe(UCDB, layer="UC_centroids")
    cen = dict(zip(cen.ID_UC_G0, cen.geometry))
    return uc, cen, iso_at(ne, STRtree([g for _, g in ne]), [cen[i] for i in uc.ID_UC_G0])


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
        area = polygonal(union_all([w["geom"] for w in ws] + [fgeom[i] for i in fu]))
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
    centres = [union_all(own[k]) if own[k] else shapely.Polygon() for k in range(len(out))]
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
        out[k]["area"] = polygonal(union_all([out[k]["area"]] + gs))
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


# ---------------------------------------------------------------- admin units

class Unit:
    __slots__ = ("id", "name", "iso", "geom", "parents", "pop", "px", "share", "pshare", "free")

    def __init__(self, uid, name, iso, geom, parents):
        self.id, self.name, self.iso, self.geom, self.parents = uid, name, iso, geom, parents
        self.pop, self.px, self.share, self.pshare = 0.0, None, {}, {}


def gb_level(meta, iso, adm):
    rows = [r for r in meta if r["boundaryISO"] == iso and r["boundaryType"] == adm]
    return max(rows, key=lambda r: int(r["admUnitCount"])) if rows else None


GAP_MIN_KM2 = 5.0  # land of the country no unit covers, from this size, joins a unit (T-897)
GB_CACHE = "t897e"  # bump when gb_units' rules change: the cache beside each file is then rebuilt
# geoBoundaries files that dissolve same-named units into one feature (Malaysia's ADM3: 40 mukim such as
# Pulai, in Johor and three other states, 135-589 km apart; T-1738): each cluster of parts over FAR_PART_KM
# from the biggest part is a unit of its own, "<shapeID>~<k>". Not every country: far islands are real elsewhere
# (Indonesia's 25 far kabupaten parts are islands, and OSM's kabupaten relation holds them anyway; T-1738).
# T-2001: Portugal's ADM3 (115 of 2,905 features, same-named freguesias: Feteira on two Azores islands and the
# mainland), Sierra Leone's ADM3 (Koya's 18,500 people 152 km away, Maforki) are dissolved too; Indonesia's ADM2
# is islands (29 of 30) and stays whole
# BES: a territory taken whole (`territory_units`), Bonaire 800 km from Saba and Sint Eustatius (T-3762)
GB_SPLIT_FAR = {"MYS", "PRT", "SLE", "BES"}
FAR_PART_KM = 50.0
# units a country's file draws round its others, split among them (T-2965): Egypt's 14 "Zemam Out" (outside the
# farmland register, each governorate's desert) hold 4.7M of GHSL's valley-edge villages, just past the kism and
# markaz polygons, and made desert zones of village strips and rings round the valley zones. Each piece within the
# km of another unit goes to the nearest one; the desert beyond is in no unit
ABSORB = {"EGY": ("Zemam Out", 40.0)}
ABSORB_STEP_M = 500.0  # spacing of the boundary points the nearest unit is found from


def absorb(iso, units):
    """[(unit id, name, Mollweide geometry)] with ABSORB's units of `iso` split among the others."""
    if iso not in ABSORB:
        return units
    from scipy.spatial import cKDTree
    name, km = ABSORB[iso]
    gone = {k for k, u in enumerate(units) if u[1] == name}
    if not gone:
        return units
    keep = [k for k in range(len(units)) if k not in gone]
    tree = STRtree([units[k][2] for k in keep])
    add, left = collections.defaultdict(list), 0.0
    for k in sorted(gone):
        z = units[k][2]
        near = [keep[int(i)] for i in tree.query(z, predicate="dwithin", distance=km * 1e3)]
        if not near:
            left += z.area
            continue
        pts = [shapely.get_coordinates(shapely.segmentize(units[j][2].boundary, ABSORB_STEP_M)) for j in near]
        lab = np.concatenate([np.full(len(c), j) for j, c in zip(near, pts)])
        pts, first = np.unique(np.round(np.concatenate(pts)), axis=0, return_index=True)  # shared borders repeat points
        lab = lab[first]
        cells = shapely.get_parts(shapely.voronoi_polygons(shapely.multipoints(pts), tolerance=1.0, extend_to=z.envelope))
        # a cell's every point is nearest its own point, so its centroid (cells are convex) finds it
        owner = lab[cKDTree(pts).query(shapely.get_coordinates(shapely.centroid(cells)))[1]]
        got = 0.0
        for j in near:
            mine = cells[owner == j]
            if not len(mine):
                continue
            piece = polygonal(shapely.coverage_union_all(mine).intersection(z).intersection(units[j][2].buffer(km * 1e3)))
            if not piece.is_empty:
                add[j].append(piece)
                got += piece.area
        left += max(z.area - got, 0.0)
    out = []
    for k in keep:
        uid, nm, g = units[k]
        out.append((uid, nm, polygonal(union_all([g] + [p.buffer(1) for p in add[k]])) if add[k] else g))
    log(f"  {iso}: {len(gone)} '{name}' units split among {len(add)} others; {left / 1e6:,.0f} km2 beyond {km:.0f} km in no unit (T-2965)")
    return out


def far_parts(g, pop=None):
    """Clusters of g's parts, each part within FAR_PART_KM of another in its cluster: the most populous
    first (with `pop`, a Pop; else the one with the biggest part), as the unit id stays with it (Johor
    Bahru's Pulai holds 0.5M people, a Kelantan Pulai more land)"""
    parts = sorted(shapely.get_parts(g), key=lambda p: -p.area)
    groups = [[parts[0]]]
    for p in parts[1:]:
        k = next((k for k, gr in enumerate(groups) if any(q.distance(p) <= FAR_PART_KM * 1e3 for q in gr)), None)
        if k is None:
            groups.append([p])
        else:
            groups[k].append(p)
    out = [polygonal(union_all(gr)) for gr in groups]
    if pop is not None and len(out) > 1:
        out.sort(key=lambda c: -float(pop.inside(c)[2].sum()))
    return out


def gb_units(meta, iso, adm):
    """[(shapeID, name, Mollweide geometry)] of a geoBoundaries level: each unit on its own side of
    the de facto lines (de_facto), and the country's land the file leaves out (Qingdao's and Nanshan's
    old centres in China's ADM3) added to the unit it shares the longest border with. Cached beside
    the file."""
    import pickle
    r = gb_level(meta, iso, adm)
    path = fetch(f"{iso}_{adm}.geojson", r["simplifiedGeometryGeoJSON"], "geoboundaries")
    cache = path.with_suffix(f".{GB_CACHE}{'s2' if iso in GB_SPLIT_FAR else ''}.pkl")
    # a newer NE_REPLACE outline on one of its de facto sides (or its own) redraws its units' lines too (T-4364)
    stamp = max([p.stat().st_mtime for c, p in NE_REPLACE.items() if p.exists() and (c == iso or c in DE_FACTO.get(iso, {}))],
                default=0.0)
    if cache.exists() and cache.stat().st_mtime >= max(path.stat().st_mtime, stamp):
        return absorb(iso, pickle.loads(cache.read_bytes()))
    gj = json.loads(path.read_text(encoding="utf-8"))
    out = []
    pop = Pop() if iso in GB_SPLIT_FAR else None
    for f in gj["features"]:
        p = f["properties"]
        if f["geometry"] is None:
            continue
        g = polygonal(to_moll(shape(f["geometry"])))
        b = g.bounds
        if g.is_empty or b[2] - b[0] > 2.0e7:  # wrapped across the antimeridian; far from any metro
            continue
        g = de_facto(iso, g)
        if g is None or g.is_empty:
            continue
        uid = p.get("shapeID") or f"{iso}-{adm}-{len(out)}"
        for k, piece in enumerate(far_parts(g, pop) if pop is not None else [g]):
            out.append((uid if k == 0 else f"{uid}~{k}", p.get("shapeName") or "", piece))
    out = fill_gaps(iso, out)
    tmp = cache.with_suffix(".part")
    tmp.write_bytes(pickle.dumps(out))
    os.replace(tmp, cache)
    return absorb(iso, out)


def gb_file_units(iso, adm, pop=None, skip=(), url=None):
    """[(shapeID, name, Mollweide geometry)] of a geoBoundaries file as fetched (from `url` when not on disk), on
    the de facto lines and with GB_SPLIT_FAR's far parts apart, without gb_units' gap fill (over an hour on
    Canada's ADM3, T-1239) or its cache; features whose shapeID is in `skip` left out unread (not in GB_SPLIT_FAR's
    files)."""
    path = fetch(f"{iso}_{adm}.geojson", url, "geoboundaries") if url else RAW / "geoboundaries" / f"{iso}_{adm}.geojson"
    gj = json.loads(path.read_text(encoding="utf-8"))
    if iso in GB_SPLIT_FAR and pop is None:
        pop = Pop()
    out = []
    for f in gj["features"]:
        if f["geometry"] is None or (iso not in GB_SPLIT_FAR and f["properties"].get("shapeID") in skip):
            continue
        g = polygonal(to_moll(shape(f["geometry"])))
        if g.is_empty or g.bounds[2] - g.bounds[0] > 2.0e7:
            continue
        g = de_facto(iso, g)
        if g is None or g.is_empty:
            continue
        uid = f["properties"].get("shapeID") or f"{iso}-{adm}-{len(out)}"
        for k, piece in enumerate(far_parts(g, pop) if iso in GB_SPLIT_FAR else [g]):
            out.append((uid if k == 0 else f"{uid}~{k}", f["properties"].get("shapeName") or "", piece))
    return out


def state_lost(st, iso, have, pop=None):
    """[(unit id, name, Mollweide geometry)] of `iso`'s units at the plan state's level that state.pkl lacks
    and country_units takes today: the state predates T-2695, which takes a unit of the chosen level that the
    units taken leave half of (its representative point outside every simplified first-level unit: Buenos
    Aires's comunas, Egypt's North Coast and Port Suez, T-3660). `have`: the state's units as (id, name,
    geometry), before ABSORB, by id and position, never by name (Egypt's file has two North Coasts). A unit
    mostly on another country's land and under a tenth on its own is left out, as de_facto's test (Venezuela's
    Zona en Reclamacion, which Guyana holds)."""
    src = st["sources"].get(iso)
    if not src or src.get("kind") != "geoBoundaries":
        return []
    ids = {u[0] for u in have}
    tree = STRtree([g for _, _, g in have]) if have else None
    if not _NE:
        de_facto(iso, shapely.Point(0, 0))
    ne, netree = _NE
    out = []
    for uid, name, g in gb_file_units(iso, src["level"], pop, skip=ids, url=src.get("urls", {}).get(src["level"])):
        if uid in ids:
            continue
        near = tree.query(g, predicate="intersects") if tree is not None else []
        if len(near) and g.difference(union_all([have[i][2] for i in near])).area < 0.5 * g.area:
            continue
        on = [(ne[i][0], g.intersection(ne[i][1]).area) for i in netree.query(g, predicate="intersects")]
        own = sum(a for c, a in on if c == iso)
        if sum(a for c, a in on if c != iso) > 0.5 * g.area and own < 0.1 * g.area:
            continue
        out.append((uid, name, g))
    if out:
        log(f"  {iso}: {len(out)} units the plan state lacks taken from the file (T-2695, T-3660): "
            f"{', '.join(n or u for u, n, _ in out[:8])}{' ...' if len(out) > 8 else ''}")
    return out


@__import__("functools").lru_cache(maxsize=4)
def state_units(iso):
    """[(unit id, name, Mollweide geometry)] of the plan state's units of a country (state.pkl, on the
    de facto lines): the units a `plan_units` rule zones on (T-1191), so its rows build on them too
    (T-1239: Canada's geoBoundaries read afresh puts the Great Lakes into shore units, and fill_gaps
    on it took over 90 minutes a row)."""
    import pickle

    class Here(pickle.Unpickler):  # the cache was written by this file run as __main__
        def find_class(self, mod, name):
            return Unit if name == "Unit" else super().find_class(mod, name)
    with open(WORK / "state.pkl", "rb") as f:
        st = Here(f).load()
    out = []
    for u in st["units"]:
        if u.iso == iso:
            g = de_facto(iso, u.geom)
            if g is not None and not g.is_empty:
                out.append((u.id, u.name, g))
    # the lost units after ABSORB: another unit in its list moves its Voronoi ties (STRtree order), and so the
    # shipped units' desert pieces (22 km2 between Kharga and Paris, T-3660)
    out = absorb(iso, out) + state_lost(st, iso, out) + [(u.id, u.name, u.geom) for u in taken_units(st, iso)]
    return corridor_units(iso, out)[0]


def corridor_units(iso, units):
    """([(id, name, geom)], corridor unit ids): the country's units with CORRIDORS' listed units cut along its strip
    (T-3287), the same in the plan and in the builds (osm_units reads state_units)."""
    c = CORRIDORS.get(iso)
    if not c or not c["units"]:
        return units, set()
    import gap_fill
    strip = gap_fill.corridor_strip(c["routes"], c["km"], FWD)
    return gap_fill.corridor_split(units, set(c["units"]), strip)


def fill_gaps(iso, units):
    """Units with the pieces of their country's land (Natural Earth) that no unit covers, from
    GAP_MIN_KM2, each added to the unit it shares the longest border with."""
    if not _NE:
        de_facto(iso, shapely.Point(0, 0))
    ne = _NE[0]
    own = [h for c, h in ne if c == iso]
    if not own or not units:
        return units
    gaps = polygonal(union_all(own).difference(union_all([g for _, _, g in units])))
    pieces = [p for p in shapely.get_parts(gaps) if p.area >= GAP_MIN_KM2 * 1e6]
    if not pieces:
        return units
    tree = STRtree([g for _, _, g in units])
    add = collections.defaultdict(list)
    for p in pieces:
        near = tree.query(p, predicate="dwithin", distance=100.0)
        if not len(near):
            continue
        k = max(near, key=lambda k: p.boundary.intersection(units[k][2].buffer(100)).length)
        add[int(k)].append(p)
        if p.area >= 500e6:
            log(f"  {iso}: {p.area / 1e6:,.0f} km2 no unit covers, added to {units[k][1]}")
    log(f"  {iso}: {sum(len(v) for v in add.values())} pieces of land no unit covers ({sum(p.area for v in add.values() for p in v) / 1e6:,.0f} km2) "
        f"added to {len(add)} units")
    out = list(units)
    for k, ps in add.items():
        uid, name, g = out[k]
        out[k] = (uid, name, polygonal(union_all([g] + [p.buffer(1) for p in ps])))
    return out


def assign_pixels(units, x, y, p):
    """Each pixel to the unit holding its centre (-1 for none); x sorted ascending."""
    lab = np.full(len(x), -1, np.int32)
    for k, (_, _, g) in enumerate(units):
        b = g.bounds
        a, z = np.searchsorted(x, b[0]), np.searchsorted(x, b[2], side="right")
        if a == z:
            continue
        sel = np.arange(a, z)
        sel = sel[(y[a:z] >= b[1]) & (y[a:z] <= b[3])]
        if len(sel):
            shapely.prepare(g)
            sel = sel[contains_xy(g, x[sel], y[sel])]
            lab[sel] = k
    return lab


def census_units(iso, pop):
    """The US's or Puerto Rico's Census 2020 counties (COUNTIES), each with its people and pixels,
    read part by part (Aleutians West crosses the 180th meridian)."""
    df = pyogrio.read_dataframe(f"zip://{COUNTIES}").sort_values("GEOID")  # by state: Pop's tile cache holds
    units = []
    for r in df.itertuples():
        if COUNTY_ISO.get(r.STATEFP, "USA") != iso:
            continue
        g = polygonal(to_moll(r.geometry))
        u = Unit(r.GEOID, f"{r.NAMELSAD}, {r.STUSPS}", iso, g, [(r.STATEFP, r.STATE_NAME)])
        px = [pop.inside(part) for part in shapely.get_parts(g)]
        u.px = tuple(np.concatenate([q[k] for q in px]) for k in range(3))
        u.pop = float(u.px[2].sum())
        units.append(u)
    src = {"kind": "Census counties", "file": "data/raw/cb_2020_us_county_500k.zip",
           "release": "US Census Bureau cartographic boundary file 2020, 1:500,000", "licence": "public domain",
           "level": "county", "count": len(units)}
    log(f"  {iso}: {len(units)} counties, {sum(u.pop for u in units) / 1e6:.1f}M people (GHSL)")
    return units, src


def country_units(iso, meta, nuts, pop, need, whole=None):
    """The units a country lends to metros, at its unit level, with people and (for those touching
    `need`) their pixels. Returns (units, source description)."""
    if iso in COUNTY_ISO.values() or iso == "USA":
        return census_units(iso, pop)
    if iso == "GBR":
        gj = json.loads(ITL3.read_text(encoding="utf-8"))
        raw = [(f["properties"]["ITL325CD"], f["properties"]["ITL325NM"],
                polygonal(to_moll(shape(f["geometry"])))) for f in gj["features"]]
        src = {"kind": "ITL3", "file": "data/raw/tier0/itl3_jan2025_uk_bgc.geojson", "release": "ONS ITL3 January 2025"}
        parents = [[(u[0][:3], ""), (u[0][:4], "")] for u in raw]
        levels = {"ITL3": raw}
        chosen = "ITL3"
    elif iso in nuts:
        raw = nuts[iso]
        src = {"kind": "NUTS3", "file": f"data/raw/worldplan/{NUTS[0]}", "release": "Eurostat GISCO NUTS 2024, 1:3M"}
        parents = [[(u[0][:3], ""), (u[0][:4], "")] for u in raw]
        levels = {"NUTS3": raw}
        chosen = "NUTS3"
    else:
        adms = [a for a in ("ADM1", "ADM2", "ADM3", "ADM4") if gb_level(meta, iso, a)
                and int(gb_level(meta, iso, a)["admUnitCount"]) <= 30000]
        if adms:
            levels = {a: gb_units(meta, iso, a) for a in adms}
            chosen = None
        elif whole is not None and not whole.is_empty:  # no geoBoundaries (Hong Kong, Macau): the territory whole
            raw = territory_units(iso, whole)
            parents = [[] for _ in raw]
            levels = {"ADM0": raw}
            chosen = "ADM0"
            src = {"kind": "Natural Earth admin 0", "file": "data/raw/world_field/ne_10m_admin_0_countries.zip"}
        else:
            return [], None
    allg = [g for lv in levels.values() for _, _, g in lv]
    bx = np.array([g.bounds for g in allg])
    x, y, p = pop.pixels((bx[:, 0].min(), bx[:, 1].min(), bx[:, 2].max(), bx[:, 3].max()))
    o = np.argsort(x, kind="stable")
    x, y, p = x[o], y[o], p[o]
    labs, sums = {}, {}
    for a, lv in levels.items():
        labs[a] = assign_pixels(lv, x, y, p)
        sums[a] = np.bincount(labs[a][labs[a] >= 0], weights=p[labs[a] >= 0], minlength=len(lv))
    if chosen is None:
        # the finest level whose median person lives in a unit of MEDIAN_UNIT or more, among levels
        # covering at least half the people the best-covering level does
        best = max(s.sum() for s in sums.values())
        chosen = adms[0]
        for a in adms[1:]:
            s = sums[a]
            if s.sum() < 0.5 * best or len(s) < 2:
                continue
            per = s[labs[a][labs[a] >= 0]]  # each pixel's unit people, weighted by the pixel's people
            w = p[labs[a] >= 0]
            o2 = np.argsort(per)
            med = per[o2][np.searchsorted(np.cumsum(w[o2]), 0.5 * w.sum())]
            if med >= MEDIAN_UNIT:
                chosen = a
        coarse = [a for a in adms if a < chosen]

        def reps_in(lv, g):
            r = np.array([u[2].representative_point().coords[0] for u in lv])
            shapely.prepare(g)
            return [lv[k] for k in np.nonzero(contains_xy(g, r[:, 0], r[:, 1]))[0]]
        # where the chosen level misses part of a first-level unit (Moscow has no ADM2 in
        # geoBoundaries), that unit takes the finest level covering 90% of its people
        raw, own, filled = [], [], 0
        if coarse and coarse[0] == "ADM1":
            l1 = labs["ADM1"]
            tot1 = np.bincount(l1[l1 >= 0], weights=p[l1 >= 0], minlength=len(levels["ADM1"]))
            finer = [a for a in adms if a >= chosen][:1] + [a for a in reversed(coarse)]
            for k, top in enumerate(levels["ADM1"]):
                for a in finer:
                    m = (l1 == k) & (labs[a] >= 0)
                    if a == "ADM1" or p[m].sum() >= 0.9 * tot1[k]:
                        got = [top] if a == "ADM1" else reps_in(levels[a], top[2])
                        raw += got
                        own += [a] * len(got)
                        filled += len(got) if a != chosen else 0
                        break
            # T-2695: a unit whose representative point lies in no first-level unit (a coastal unit against a
            # simplified first-level coast) was in no unit: Avellaneda, Ushuaia and 11 of Buenos Aires's comunas,
            # Brazil's Guaruja. Each unit of the chosen level that the units taken leave half of is taken too
            taken_ids, tree = {u[0] for u in raw}, STRtree([u[2] for u in raw])
            for u in levels[chosen]:
                if u[0] in taken_ids:
                    continue
                near = tree.query(u[2], predicate="intersects")
                if not len(near) or u[2].difference(union_all([raw[i][2] for i in near])).area >= 0.5 * u[2].area:
                    raw.append(u)
                    own.append(chosen)
        else:
            raw, own = list(levels[chosen]), [chosen] * len(levels[chosen])
        # parents: the coarser levels' units holding each unit's representative point
        parents = [[] for _ in raw]
        reps = np.array([g.representative_point().coords[0] for _, _, g in raw])
        for a in coarse:
            lv = levels[a]
            got = {}
            for c, (_, _, g) in enumerate(lv):
                shapely.prepare(g)
                for k in np.nonzero(contains_xy(g, reps[:, 0], reps[:, 1]))[0]:
                    got[int(k)] = c
            for k in range(len(raw)):
                c = got.get(k)
                if own[k] <= a:
                    parents[k].append((raw[k][0], raw[k][1]))
                else:
                    parents[k].append((lv[c][0], lv[c][1]) if c is not None else (f"none-{a}", ""))
        labs[chosen] = assign_pixels(raw, x, y, p)
        sums[chosen] = np.bincount(labs[chosen][labs[chosen] >= 0], weights=p[labs[chosen] >= 0], minlength=len(raw))
        r = gb_level(meta, iso, chosen)
        src = {"kind": "geoBoundaries", "level": chosen,
               "urls": {a: gb_level(meta, iso, a)["simplifiedGeometryGeoJSON"] for a in sorted(set(own))},
               "release": f"gbOpen, built {r['buildDate']}", "licence": r["boundaryLicense"]}
        if filled:
            src["coarser_where_missing"] = filled
    lab, s = labs[chosen], sums[chosen]
    units = []
    tree = STRtree([g for _, _, g in raw])
    near = set(int(i) for i in tree.query(need, predicate="intersects")) if not need.is_empty else set()
    for k, (uid, name, g) in enumerate(raw):
        u = Unit(uid, name, iso, g, parents[k])
        u.pop = float(s[k])
        if k in near:
            m = lab == k
            u.px = (x[m], y[m], p[m])
        units.append(u)
    src["level"] = chosen
    src["count"] = len(raw)
    return units, src


# T-4364: GISCO's NUTS 2024 1:3M file draws other fylker's islets into Buskerud (Hvaler's, 28-71 km off: Østfold's)
# and Telemark (Færder's, 29-44 km off: Vestfold's), so Oslo's metro and Telemark's zone held them: a listed unit's
# parts over NUTS_STRAY_KM from its biggest part go to the unit named. A distance rule alone would also move real islands
# (Frøya and Hitra, Trøndelag's, lie nearer Møre og Romsdal's land than their own)
NUTS_STRAY = {"NO085": "NO083", "NO094": "NO093"}
NUTS_STRAY_KM = 20.0


def load_nuts(europe):
    gj = json.loads(fetch(*NUTS).read_text(encoding="utf-8"))
    out = collections.defaultdict(list)
    for f in gj["features"]:
        pr = f["properties"]
        iso = {"XK": "XKX"}.get(pr["ISO3_CODE"], pr["ISO3_CODE"])  # GISCO gives Kosovo no ISO3
        if iso in europe and iso != "GBR":
            out[iso].append((pr["NUTS_ID"], pr["NAME_LATN"], polygonal(to_moll(shape(f["geometry"])))))
    for iso, us in out.items():
        geo = {uid: g for uid, _, g in us}
        for a, b in NUTS_STRAY.items():
            if a in geo and b in geo:
                parts = sorted(shapely.get_parts(geo[a]), key=lambda p: -p.area)
                far = [p for p in parts[1:] if p.distance(parts[0]) > NUTS_STRAY_KM * 1e3]
                if far:
                    geo[a] = polygonal(union_all([p for p in parts if not any(p is q for q in far)]))
                    geo[b] = polygonal(union_all([geo[b]] + far))
        out[iso] = [(uid, name, geo[uid]) for uid, name, _ in us]
    return dict(out)


# ---------------------------------------------------------------- shares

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


# ---------------------------------------------------------------- the plan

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


# T-3012: a zone or metro is one piece of land. Units (or a unit's whole land: its own exclaves stay with it) join
# into a piece when they lie within TOUCH_M, or within ARCHIPELAGO_KM with no other unit's land across the line
# between them (water, dead space); a line over other land by LAND_CROSS of its length off their own land is a break
TOUCH_M = 500.0
LAND_CROSS = 0.3
BRIDGE_SHARE = 0.25  # a free unit with this share of its people in a metro's area may join it to close a break


class Land:
    """All the land a piece's line may run over: [(key, geometry)] with a tree."""
    def __init__(self, pairs):
        self.keys = [k for k, _ in pairs]
        self.geoms = [g for _, g in pairs]
        self.tree = STRtree(self.geoms) if pairs else None


def land_pieces(nodes, others, reach_m=None):
    """[[node ids]] of `nodes` ({id: geometry}, metres), biggest piece first (most nodes, ties by area), the nodes joined as
    described above; `others`: a Land of all other land, a node's own key skipped."""
    ids = list(nodes)
    if len(ids) < 2:
        return [ids]
    reach_m = ARCHIPELAGO_KM * 1000 if reach_m is None else reach_m
    geoms = [nodes[i] for i in ids]
    root = list(range(len(ids)))

    def find(a):
        while root[a] != a:
            root[a] = root[root[a]]
            a = root[a]
        return a
    mine = set(ids)
    own_tree = STRtree(geoms)
    for a, b in zip(*own_tree.query(geoms, predicate="dwithin", distance=reach_m * stretch(geoms))):
        a, b = int(a), int(b)
        if a >= b or find(a) == find(b):
            continue
        d, gap = geoms[a].distance(geoms[b]), ground_gap(geoms[a], geoms[b])
        if gap > reach_m:
            continue
        if gap > TOUCH_M and others is not None and others.tree is not None:
            from shapely.ops import nearest_points
            line = shapely.LineString(nearest_points(geoms[a], geoms[b]))
            # lengths of the line's union with the land, so units that overlap (a city drawn inside its district) count once
            over = shapely.union_all([line.intersection(others.geoms[int(k)]) for k in others.tree.query(line, predicate="intersects")
                                      if others.keys[int(k)] not in mine] or [shapely.LineString()]).length
            # the share is of the line's stretch off the nodes' own land: a line to a far node of the same piece runs
            # mostly over that piece, which hid a unit ringed by another row's land (T-5059: Tigaon, Shamirpet)
            own = shapely.union_all([line.intersection(geoms[int(k)]) for k in own_tree.query(line, predicate="intersects")]).length
            if over > 0 and over >= LAND_CROSS * max(d - own, 0.0):
                continue
        root[find(a)] = find(b)
    by = collections.defaultdict(list)
    for k, i in enumerate(ids):
        by[find(k)].append(i)
    return sorted(by.values(), key=lambda m: (-len(m), -sum(nodes[i].area for i in m)))


def bridge_metro(key, mine, free, others):
    """T-3012: the units `mine` of a metro in more than one piece, closed by the free units touching two pieces that have
    BRIDGE_SHARE of their people in its area (biggest share first); the pieces still apart then are not the metro's:
    (units to add, units to give back)."""
    add = []
    while True:
        nodes = {u.id: u.geom for u in mine + add}
        pcs = land_pieces(nodes, others)
        if len(pcs) < 2:
            return add, []
        sets = [shapely.union_all([nodes[i] for i in pc]) for pc in pcs]
        cand = []
        for u in free:
            sh = u.share.get(key, 0.0)
            if sh >= BRIDGE_SHARE and u.id not in nodes and sum(u.geom.distance(g) <= TOUCH_M for g in sets) >= 2:
                cand.append((sh, u))
        if not cand:
            break
        add.append(max(cand, key=lambda t: t[0])[1])
    # no bridge: the piece with the most people stays
    pop = {u.id: u.pop for u in mine + add}
    pcs.sort(key=lambda pc: -sum(pop[i] for i in pc))
    drop = {i for pc in pcs[1:] for i in pc}
    return [u for u in add if u.id not in drop], [u for u in mine if u.id in drop]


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
    geo = [union_all([u.geom for u in l]).buffer(1500) for l in ls]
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
            g = g.union(geo[i])
        pieces.append(piece)
    # a piece under MIN_POP joins the touching piece with the fewest people that still fits
    while True:
        tot = [sum(pp[i] for i in pc) for pc in pieces]
        small = [k for k in range(len(pieces)) if tot[k] < MIN_POP]
        moved = False
        for k in small:
            g = union_all([geo[i] for i in pieces[k]])
            nb = [j for j in range(len(pieces)) if j != k and tot[j] + tot[k] <= CAP
                  and union_all([geo[i] for i in pieces[j]]).intersects(g)]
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
        (pid, name), _ = tot.most_common(1)[0]
        if name:
            return name
    return max(us, key=lambda u: u.pop).name


def retired_ids():
    """Ids saves may still name though no row, pack or registry entry has them now (T-3764: Afghanistan's zones took
    Mariveles' `mri` an hour after a redraw retired it, and eight ids zone-successors.json maps on): the committed
    registry's, and zone-successors.json's keys. A new row never takes one."""
    import subprocess
    out = set()
    try:
        head = subprocess.run(["git", "show", "HEAD:trainworld/app/src/game/registry.json"], cwd=ROOT.parent,
                              capture_output=True, text=True, encoding="utf-8", check=True,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        out |= {c["id"] for c in json.loads(head)["cities"]}
    except (subprocess.CalledProcessError, OSError, ValueError, KeyError) as x:
        log(f"  the committed registry could not be read ({type(x).__name__}); its ids are not kept from new rows")
    succ = REGISTRY.parent / "zone-successors.json"
    if succ.exists():
        out |= set(json.loads(succ.read_text(encoding="utf-8")))
    return out


def make_id(name, used):
    s = "".join(c for c in ascii_name(name).lower() if c.isalpha()) or "xxx"
    s = s + "xxx"
    cands = [s[:3]]
    cands += [s[0] + s[1] + c for c in s[3:]]
    cands += [s[0] + b + c for i, b in enumerate(s[1:]) for c in s[i + 2:]]
    cands += [s[0] + b + c for b in "abcdefghijklmnopqrstuvwxyz" for c in "abcdefghijklmnopqrstuvwxyz"]
    for c in cands:
        if c not in used and c not in ("con", "prn", "aux", "nul"):  # Windows device names (T-788: Cornwall)
            used.add(c)
            return c
    raise RuntimeError(name)


def std_offset(tz):
    from zoneinfo import ZoneInfo
    z = ZoneInfo(tz)
    offs = [datetime(2025, mth, 15, 12, tzinfo=z).utcoffset().total_seconds() / 3600 for mth in (1, 7)]
    return math.floor(min(offs))


# ---------------------------------------------------------------- Geofabrik

def geofabrik():
    import geofabrik as gf
    gj = json.loads(fetch(*GEOFABRIK).read_text(encoding="utf-8"))
    ex = {}
    for f in gj["features"]:
        pr = f["properties"]
        url = pr["urls"]["pbf"]
        path = gf.extract_id(url)
        g = polygonal(shape(f["geometry"]))
        ex[pr["id"]] = {"id": pr["id"], "parent": pr.get("parent"), "path": path, "geom": g,
                        "multi": len(pr.get("iso3166-1:alpha2", [])) > 1}
    kids = collections.defaultdict(list)
    for e in ex.values():
        kids[e["parent"]].append(e["id"])
    for e in ex.values():
        shapely.prepare(e["geom"])
    return ex, kids


_GROUPS = {}  # Geofabrik id: whether it holds another extract of its parent (extracts)


def extracts(outline, ex, kids, tol=0.005):
    """The smallest Geofabrik extracts covering the outline (lon/lat): descend from the continents
    while a node's children (single-country ones first) cover its part, a set of children that
    group no other child against a single one covering it (states against us-midwest), then drop
    any extract that lies inside another chosen one."""
    ref = outline.area

    def covers(ids, part):
        return part.difference(union_all([ex[c]["geom"] for c in ids])).area <= tol * ref

    def grouping(c):
        if c not in _GROUPS:
            g = ex[c]["geom"]
            _GROUPS[c] = any(d != c and g.contains(ex[d]["geom"].representative_point())
                             and ex[d]["geom"].difference(g).area <= 0.01 * ex[d]["geom"].area
                             for d in kids.get(ex[c]["parent"], []))
        return _GROUPS[c]

    def greedy(pool, part):  # largest share of the part first
        pool = sorted(pool, key=lambda c: -ex[c]["geom"].intersection(part).area)
        use = []
        for c in pool:
            use.append(c)
            if covers(use, part):
                break
        out = []
        for c in use:
            out += rec(c, part.intersection(ex[c]["geom"]))
        return out

    def rec(node, part):
        cs = [c for c in kids.get(node, []) if ex[c]["geom"].intersects(part)
              and ex[c]["geom"].intersection(part).area > 1e-3 * ref]
        whole = [rec(c, part) for c in cs if covers([c], part)]
        # siblings that group no other sibling (T-1015: US states, beside the us-midwest group)
        leaves = [c for c in cs if not ex[c]["multi"] and not grouping(c)]
        if whole and len(leaves) > 1 and covers(leaves, part):
            whole.append(greedy(leaves, part))
        if whole:
            return min(whole, key=lambda r: sum(ex[c]["geom"].area for c in r))
        for pool in ([c for c in cs if not ex[c]["multi"]], cs):
            if pool and covers(pool, part):
                return greedy(pool, part)
        return [node] if node is not None else cs
    got = sorted(set(rec(None, outline)) - {None})
    keep = [a for a in got if not any(b != a and ex[a]["geom"].difference(ex[b]["geom"]).area <= 0.01 * ex[a]["geom"].area
                                      for b in got)]
    # one smaller extract elsewhere in the tree covering it all (T-1015: Puerto Rico lies in
    # central-america's polygon, not north-america's, but has an extract of its own there)
    area = sum(ex[a]["geom"].area for a in keep)
    b = outline.bounds
    one = [c for c, e in ex.items() if e["geom"].area < area and not e["multi"]
           and e["geom"].bounds[0] <= b[0] and e["geom"].bounds[1] <= b[1] and e["geom"].bounds[2] >= b[2]
           and e["geom"].bounds[3] >= b[3] and covers([c], outline)]
    if one:
        keep = [min(one, key=lambda c: ex[c]["geom"].area)]
    return [ex[a]["path"] for a in keep]


# ---------------------------------------------------------------- main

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
        whole = union_all([g for i, g in ne if i == iso])
        us, src = country_units(iso, meta, nuts, pop, union_all(need[iso]), whole)
        if not us:
            log(f"  {iso}: no units")
            continue
        sources[iso] = src
        units += us
        pop.cache.clear()
        log(f"  {iso}: {src['kind']} {src['level']}, {len(us)} units, {sum(u.px is not None for u in us)} near")
    shares(units, ms, list(pk.values()))
    near = collections.defaultdict(list)
    for u in units:
        for key in u.share:
            near[key].append(u)
    for m in ms:
        m["units_near"] = near[m["key"]]
    return {"ms": ms, "units": units, "sources": sources, "packs": pk, "europe": europe, "pop": pop}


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


def latin(s):
    return bool(s) and all(not c.isalpha() or "LATIN" in unicodedata.name(c, "") for c in s)


def outline_of(us, taken, before):
    g = union_all([u.geom for u in us])
    cut = [q["geom"] for q in taken.values() if q["geom"].intersects(g)] + [b for b in before if b.intersects(g)]
    if cut:
        g = g.difference(union_all(cut))
    return polygonal(g)


def iso2s():
    """ISO 3166 alpha-3 (as countries() codes them) to alpha-2, from Natural Earth."""
    df = pyogrio.read_dataframe(f"zip://{NE}", columns=["ISO_A3", "ADM0_A3", "ISO_A2_EH"], read_geometry=False)
    out = {}
    for iso, adm, a2 in zip(df.ISO_A3, df.ADM0_A3, df.ISO_A2_EH):
        code = iso if iso != "-99" else adm
        key = NE_FIX.get(adm, NE_FIX.get(code, code))
        if a2 != "-99" or key not in out:  # Northern Cyprus (-99) is folded into CYP
            out[key] = a2
    out.update({k: v[1] for k, v in NE_INSIDE.items()})
    return out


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
        if r["split"]:
            row["split_of"] = m["name"]
        out.append(row)
        feats.append({"type": "Feature", "properties": {"order": n, "id": cid, "name": r["name"], "people": row["people"]},
                      "geometry": mapping(shapely.set_precision(ll, 1e-5))})
    return out, feats


def held_row(r):
    """A row Anita holds (Russia, Belarus, Ukraine): it keeps its id, order and status through any replan (T-774)."""
    return bool(r.get("units")) and r.get("status") == "held"


def alone_row(r):
    """A metro row of a FUA country, planned alone (plan_metros)."""
    return r.get("kind") != "zone" and bool(r.get("units")) and set(r.get("countries", ())) <= FUA_COUNTRIES


def write(st, out, feats, dropped):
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
    OUT.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    WORK.mkdir(parents=True, exist_ok=True)
    ext = WORK / "extents.geojson"
    if zone_rows and ext.exists():
        zids = {r["id"] for r in zone_rows}
        feats = feats + [f for f in json.loads(ext.read_text(encoding="utf-8"))["features"] if f["properties"]["id"] in zids]
    ext.write_text(json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")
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
                worst = max(worst, gs[i].intersection(gs[j]).area / 1e6)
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
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    path = ARTIFACTS / "t536-next50.png"
    fig.savefig(path, dpi=110)
    log(f"picture: {path}")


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
    import re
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


def solve_region(iso, u):
    """The joint commute solve region of a unit's row (SOLVE_REGIONS), or None for a country solved whole."""
    if iso not in SOLVE_REGIONS or not u.parents:
        return None
    first = u.parents[0][1]
    return SOLVE_REGIONS[iso].get(first) or ascii_name(first.split()[0]).lower()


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


def ground_km(a, b):
    """Great-circle km between two Mollweide points (Mollweide's own distances run short off the
    equator: Moncton to Halifax measures under 150 km)."""
    (lon1, lat1), (lon2, lat2) = INV.transform(*a), INV.transform(*b)
    if not all(map(math.isfinite, (lon1, lat1, lon2, lat2))):  # off the map: a box corner past its edge
        return math.inf
    p1, p2 = math.radians(lat1), math.radians(lat2)
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


# T-2094: gaps and lengths measured on the ground. Mollweide's own metres run 0.65-1.9x the ground's away from
# longitude 0, by direction (New Zealand: Cook Strait's 34 km measured 22, Oamaru to Dunedin's 93 measured 176)
_AEQD = {}
GEOD = None


def stretch(g):
    """The most Mollweide metres one ground metre spans, any direction, near Mollweide geometry (or geometries) g: at
    its extreme points, 10% over for the ground between."""
    c = shapely.get_coordinates(g)
    if not len(c):
        return 1.0
    p = c[[0, c[:, 0].argmin(), c[:, 0].argmax(), c[:, 1].argmin(), c[:, 1].argmax()]]
    lon, lat = INV.transform(p[:, 0], p[:, 1])
    cols = []
    sx, sy = np.where(p[:, 0] > 0, -10.0, 10.0), np.where(p[:, 1] > 0, -10.0, 10.0)  # steps inward, off no edge
    for dx, dy, step in ((sx, 0.0, sx), (0.0, sy, sy)):  # ground metres per Mollweide metre along x, then y
        ln, la = INV.transform(p[:, 0] + dx, p[:, 1] + dy)
        cols.append(np.column_stack([np.radians((ln - lon + 180) % 360 - 180) * np.cos(np.radians(lat)),
                                     np.radians(la - lat)]) * 6371e3 / step[:, None])
    s = np.linalg.svd(np.stack(cols, axis=2), compute_uv=False)
    return 1.1 / float(s[:, 1].min())


def ground_gap(a, b):
    """Ground metres between Mollweide geometries a and b, measured azimuthal equidistant on a's point nearest b."""
    if a.distance(b) == 0:
        return 0.0
    from shapely.ops import nearest_points
    p, q = nearest_points(a, b)
    lon, lat = INV.transform(p.x, p.y)
    k = (round(lon, 1), round(lat, 1))
    if k not in _AEQD:
        _AEQD[k] = Transformer.from_crs("ESRI:54009", f"+proj=aeqd +lon_0={k[0]} +lat_0={k[1]} +ellps=WGS84",
                                        always_xy=True)
    t = _AEQD[k]
    a, b = (shapely.transform(g, lambda c: np.column_stack(t.transform(c[:, 0], c[:, 1]))) for g in (a, b))
    return float(a.distance(b))


def ground_within(a, b, m):
    """Whether Mollweide geometries a and b lie within m metres of each other on the ground."""
    return a.distance(b) <= m * stretch(a) and ground_gap(a, b) <= m


def ground_near(g, geoms, m, tree=None):
    """{index: ground metres} of the Mollweide geometries `geoms` within m metres of Mollweide geometry g on the ground;
    `tree`: an STRtree of them."""
    tree = STRtree(geoms) if tree is None else tree
    out = {}
    for k in tree.query(g, predicate="dwithin", distance=m * stretch(g)):
        d = ground_gap(g, geoms[int(k)])
        if d <= m:
            out[int(k)] = d
    return out


def ground_length(g):
    """Ground metres along Mollweide line g."""
    global GEOD
    if GEOD is None:
        from pyproj import Geod
        GEOD = Geod(ellps="WGS84")
    return float(GEOD.geometry_length(to_ll(g))) if not g.is_empty else 0.0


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
    fua, fgeom = load_fua()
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


# gate checks whose relaxation describes the ground or the country's data, so a regrouped zone on the
# same units inherits it (T-1307); the rest are about the row's own figures (pop_vs_plan, a town's jobs
# share, the browser's test line, a named station) and stay with it
CARRY_RELAX = ("drive_factor_median", "water_points_in_water", "university_rate", "mean_commute_km")
# a big zone's long commutes: carried only to a zone of at least as many units as the old row
CARRY_IF_NO_SMALLER = ("mean_commute_km",)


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


NE_PLACES = ROOT / "data/raw/world_field/ne_10m_populated_places_simple.zip"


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
    if not _NE:
        ne = countries()
        _NE[:] = [ne, STRtree([h for _, h in ne])]
    land = [h for c, h in _NE[0] if c != iso and h.intersects(box)]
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


# T-3375: a unit no row holds, empty or under the density floor (a port, an airport, an industrial estate with no
# residents: Singapore's Tuas and Pioneer), joins the metro holding this share of its land border, coast not counted
METRO_FILL_SHARE = 0.5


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
    if not _NE:
        ne = countries()
        _NE[:] = [ne, STRtree([h for _, h in ne])]
    land += [h for c, h in _NE[0] if c != iso and h.intersects(box)]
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


# T-4743 (her rule 11-29): a replan never leaves land a shipped zone holds in no zone, since players will have built
# there. A shipped zone row's units skip the density and reach tests, keep_zoned hands any still left over to a zone,
# and lost_cover measures what of each regrouped shipped row's old extent no row or pack covers after the splice. A unit left
# out on purpose (LEFT_OUT, de facto lines, zoned_only, outside Europe) is refused, not rezoned: it needs a look.
_REFUSED = []
LOST_KM2, LOST_PEOPLE = 1.0, 50  # slivers under both are boundary noise between unit sources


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
    import pickle
    import plan_config
    from timezonefinder import TimezoneFinder
    class Here(pickle.Unpickler):  # the cache was written by this file run as __main__
        def find_class(self, mod, name):
            return Unit if name == "Unit" else super().find_class(mod, name)
    with open(WORK / "state.pkl", "rb") as f:
        st = Here(f).load()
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
            fua, fgeom = load_fua()
            if ne is None:
                ne = countries()
            uc, cen, uc_iso = load_ucdb(ne)
            if iso in st["europe"] or iso in FUA_COUNTRIES:
                cand, big_ids = fua_metros(pop, fua, fgeom, {iso}, census={iso}), None
            else:
                cand, big_ids = ucdb_metros(pop, uc, cen, uc_iso, fua, fgeom, isos={iso}, census={iso})
            if cand:
                satellites(cand, uc, cen, uc_iso, only=iso, big_ids=big_ids)
                measure(pop, cand)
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
    ext_path = WORK / "extents.geojson"
    ext = json.loads(ext_path.read_text(encoding="utf-8"))
    for iso in isos3:
        if iso not in FUA_COUNTRIES:
            raise SystemExit(f"{iso} is not a FUA country (FUA_COUNTRIES)")
        ms = country_metros(pop, ne, iso)
        units, src = country_units(iso, None, None, pop, shapely.Polygon())
        shares(units, ms, list(pk.values()))
        near = collections.defaultdict(list)
        for u in units:
            for key in u.share:
                near[key].append(u)
        for m in ms:
            m["units_near"] = near[m["key"]]
        st = {"ms": ms, "units": units, "packs": pk}
        planned, dropped = plan(st, pk)
        planned += metro_edits(iso, units, pk, planned)
        for r in planned:
            r["name"] = METRO_NAMES.get(iso, {}).get(r["name"], r["name"])
        mine = [r for r in rows if alone_row(r) and r["countries"] == [iso]]
        others = [r for r in rows if r not in mine]
        out, feats = finish(st, planned, pk, prev=[r for r in mine if plan_config.is_plan_row(r) or held_row(r)],
                            others=others)
        was = {r["id"]: r for r in mine}
        by = {u.id: u for u in units}
        for r in out:
            lead = max((by[i] for i in r["units"][iso]), key=lambda u: u.pop)
            sr = solve_region(iso, lead)
            if sr:
                r["solve_region"] = sr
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
        drop = {r["id"] for r in mine} | {f["properties"]["id"] for f in feats}
        ext["features"] = [f for f in ext["features"] if f["properties"]["id"] not in drop] + feats
        log(f"{iso}: {len(out)} metro rows, {sum(r['people'] for r in out) / 1e6:.1f}M people; {len(dropped)} dropped")
    tmp = ext_path.with_suffix(".geojson.part")
    tmp.write_text(json.dumps(ext), encoding="utf-8")
    os.replace(tmp, ext_path)
    tmp = OUT.with_suffix(".json.part")
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, OUT)
    log(f"written {OUT}")


def main(argv):
    import pickle
    if argv and argv[0] == "metros":
        a3 = {v: k for k, v in iso2s().items() if k in FUA_COUNTRIES}
        return plan_metros([a3.get(c, c) for c in argv[argv.index("--countries") + 1].split(",")])
    if argv and argv[0] == "zones":
        have = json.loads(OUT.read_text(encoding="utf-8"))["unit_sources"]
        # several territories share an alpha-2 in Natural Earth (FR: France and Clipperton, T-779)
        a3 = {v: k for k, v in sorted(iso2s().items(), key=lambda kv: kv[0] in have)}
        cs = argv[argv.index("--countries") + 1].split(",")
        return plan_zones([a3[c] for c in cs], argv[argv.index("--out") + 1] if "--out" in argv else None,
                          "--replan" in argv, "--redo-hand" in argv)
    cache = WORK / "state.pkl"  # the units and their shares; --fresh rebuilds it
    if cache.exists() and "--fresh" not in argv:
        st = pickle.loads(cache.read_bytes())
        st["pop"] = Pop()
    else:
        st = build()
        WORK.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(pickle.dumps({k: v for k, v in st.items() if k != "pop"}))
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
    write(st, out, feats, dropped)
    if "check" in argv:
        log(f"largest overlap between planned extents or with a pack: {overlaps(feats, st['packs']):.3f} km2")
        picture(feats, st["packs"])
        res = test(st)
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        (ARTIFACTS / "t536-coverage.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)  # logs go to cp1252 files under -I; unit names are not
    import shared_lock
    if sys.argv[1:2] == ["zones"]:  # takes the lock only to write (T-1088): its minutes would stall the runners
        main(sys.argv[1:])
    else:  # a replan rewrites the plan whole while runners set row statuses (T-786)
        with shared_lock.held("plan", "world_plan.py " + " ".join(sys.argv[1:])[:200]):
            main(sys.argv[1:])
