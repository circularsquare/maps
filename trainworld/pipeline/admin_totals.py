"""T-2084: census totals by admin unit for tier 0's `admin_totals` hook, read from one config entry
per country (CONFIGS); no code per country.

    python pipeline/admin_totals.py check <ISO2>          the join: codes unique, every unit a total, parents' sums
    python pipeline/admin_totals.py ghsl <ISO2>           GHSL's people per unit, cached (the shares mode needs it)
    python pipeline/admin_totals.py dry <ISO2> [ids..]    per built pack: GHSL's people, and the census's after scaling
    python pipeline/admin_totals.py jobs <ISO2> [ids..]   per built pack: its jobs from the config's jobs table (nothing written)
    python pipeline/admin_totals.py shipped <ISO2> [code prefixes..] [--packs <dir>]   the registered packs' people per unit
                                                         against the totals, after a rebuild; a prefix's units listed

A config names a polygon file (layer, code field, name field) and a totals file (an .xlsx sheet, a
.csv or a layer of the same geodatabase; code and population fields), so it covers COD-AB beside
COD-PS, USCB's geodatabases, and a statistics office's own geography service saved to a file.
`parent` is a regex whose one group is a unit code's parent code: the check sums units by it against
the parent rows of the totals file (`parent` None for a file with none: its units are checked against
`national_total`, the published figure and the share they may fall short by). `only`, a code regex, limits
a config to part of the country; the cells of other units keep GHSL's people. Modes (research/next-countries-data.md "The general fix"):
- "factor": each unit gets its census total (tier0.scale_to_units then gives the pack the part of it
  inside the outline, by GHSL's share).
- "shares", for an old count: each unit gets GHSL's people over its `hold` parent (default `parent`)
  times the unit's census share of that parent, so the years of growth since the count are GHSL's.

A config may carry `jobs`, a table of workplace counts by the same units (T-2108: the units' employees): the
pack's jobs are each unit's count spread over its cells by tier 0's proxy (the part of a unit the outline cuts by
GHSL's people), plus the jobs a resident the table leaves out (the World Bank's figure less the table's national
count over the census's people) spread over the pack by the proxy.

A country module's plan_hooks puts `admin_totals: admin_totals.hook("XX")` in its rows' config; for a
country with no module, this file's own plan_hooks does (a zone rule's "module": "admin_totals").
Files: downloads in data/raw/admin_totals/<ISO2>/ (or a `mirror` path under the maps folder read in
place), GHSL per unit in data/work/admin_totals/.
"""
import os
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
import shapely
from shapely import make_valid

import build_city as b

RAW = os.path.join(b.RAW, "admin_totals")
WORK = os.path.join(b.WORK, "admin_totals")
MAPS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(b.RAW))))  # data may be a junction (agent trees)

USCB_ID = "https://data.humdata.org/dataset/6daa36c4-9ea3-4844-958b-042d2cc3d8b7/resource/"
USCB_PH = "https://data.humdata.org/dataset/809dfb22-77f4-482c-8560-79b07d20fc15/resource/"

CONFIGS = {
    "ID": {
        "source": "U.S. Census Bureau, Indonesia Subnational Population and Housing Data Tables (2020 census Long Form, "
                  "mid-2022, by kabupaten/kota), HDX, CC BY 4.0",
        "polygons": {"file": "ID/indonesia.gdb.zip", "url": USCB_ID + "b1763b8a-1c6b-4a2b-8f79-ddf92bfc0f82/download/indonesia.gdb.zip",
                     "layer": "ID_GEOG_ADM2_2020_uscb_202405", "code": "NSO_CODE", "name": "ADM2_NAME"},
        "totals": {"file": "ID/indonesia_uscb_202405.xlsx",
                   "url": USCB_ID + "2c8fce76-8ad7-4bce-ab02-374318302383/download/indonesia_uscb_202405.xlsx",
                   "sheet": "Age-Sex", "skiprows": [1], "code": "NSO_CODE", "pop": "BTOTL"},  # row 1 repeats the header in words
        "parent": r"^(\d\d)\d\d$",
        "national": "0",
        "no_total": ["1288"],  # Danau Toba: the lake
        "mode": "factor",
    },
    "PH": {
        "source": "U.S. Census Bureau, Philippines Subnational Population and Housing Data Tables (2020 census, by "
                  "municipality and city), HDX, CC BY 4.0",
        "polygons": {"file": "PH/philippines.gdb.zip", "url": USCB_PH + "f7835bf0-8168-4f4e-9961-108167c381a1/download/philippines.gdb.zip",
                     "mirror": "religiondots/data/raw/ph/philippines_uscb.gdb.zip",
                     "layer": "PH_GEOG_ADM3_2020_uscb_202402", "code": "GEO_MATCH", "name": "ADM3_NAME"},
        "totals": {"file": "PH/philippines.gdb.zip", "mirror": "religiondots/data/raw/ph/philippines_uscb.gdb.zip",
                   "layer": "PH_AGE_SEX_2020census_uscb_202402", "code": "GEO_MATCH", "pop": "BTOTL"},
        "parent": r"^(PHL_\d+_\d+)_\d+$",
        "national": "PHL_00",
        "mode": "factor",
    },
    # T-2000: no open district table exists; citypopulation.de's figures, each district equal to the sum of its communes
    # there; household population (no institutions or boats, about 2% under the de facto count). GHSL has 3-10x the
    # census in the north-west's Thai border districts. The districts made since COD-AB's 2018 file are folded into
    # its districts by their communes (T-2107)
    "KH": {
        "source": "2019 census (NIS) by district, household population, from citypopulation.de; COD-AB KHM districts "
                  "(HDX, CC BY-IGO)",
        "polygons": {"file": "KH/khm_admin_boundaries.shp.zip", "url": "https://data.humdata.org/dataset/cod-ab-khm",
                     "mirror": "religiondots/data/raw/kh/khm_admin_boundaries.shp.zip",
                     "layer": "khm_admin2", "code": "adm2_pcode", "name": "adm2_name"},
        "totals": {"file": "KH/kh_districts_2019.csv", "made_by": "tools/country/cambodia_census.py", "code": "code", "pop": "pop"},
        "parent": r"^(KH\d\d)\d\d$",
        "national": "KH",
        "mode": "factor",
    },
    # T-2077: SA2s (about 2,000 people) carry their totals in the same layer, with no parent or national row; the clipped
    # layer leaves out the all-water SA2s (309 people of the 2,395 SA2s' 4,993,920; religiondots/sources/nz_geo.md 4)
    "NZ": {
        "source": "Stats NZ, 2023 census usually resident population by SA2 (ArcGIS Online, CC BY 4.0)",
        "polygons": {"file": "NZ/sa2_2023_clipped.geojson", "mirror": "religiondots/data/geo/nz/sa2_2023_clipped.geojson",
                     "url": "https://services2.arcgis.com/vKb0s8tBIA3bdocZ/arcgis/rest/services/"
                            "2023_Census_totals_by_topic_for_individuals_by_SA2/FeatureServer/0",
                     "layer": "sa2_2023_clipped", "code": "SA22023_V1_00", "name": "SA22023_V1_00_NAME"},
        "totals": {"file": "NZ/sa2_2023_clipped.geojson", "mirror": "religiondots/data/geo/nz/sa2_2023_clipped.geojson",
                   "layer": "sa2_2023_clipped", "code": "SA22023_V1_00", "pop": "VAR_1_3"},
        "parent": None,
        "national_total": (4_993_920, 0.0001),
        "mode": "factor",
        # T-2108: employees on a payroll at their workplace's SA2 (rounded to 10 or 50; no working owners, so the World
        # Bank's rate adds the rest)
        "jobs": {"source": "Stats NZ Business Demography February 2025, employee count by SA2 (ArcGIS Online, CC BY 4.0)",
                 "url": "https://services2.arcgis.com/vKb0s8tBIA3bdocZ/arcgis/rest/services/"
                        "2025_employees_by_statistical_area_2_2/FeatureServer",
                 "file": "NZ/nz_employees_2025.csv", "made_by": "tools/country/nz_employees.py", "code": "code", "count": "ec"},
    },
    # T-2079: the 2022 register plus the Syrians under temporary protection it leaves out; the four earthquake provinces
    # scaled to their 2023 register totals (tools/country/turkey_census.py)
    "TR": {
        "source": "TurkStat ADNKS address register 31 Dec 2022 by ilce with the Syrians under temporary protection "
                  "(COD-PS TUR, HDX, CC BY-IGO), on COD-AB TUR ilce",
        "polygons": {"file": "TR/tur_admin_boundaries.gdb.zip",
                     "url": "https://data.humdata.org/dataset/d74086a0-f398-4474-9e12-1b9a70907bd0/resource/"
                            "943e3673-d99b-4ba6-ae53-32cbd2422047/download/tur_admin_boundaries.gdb.zip",
                     "layer": "tur_admin2", "code": "adm2_pcode", "name": "adm2_name"},
        "totals": {"file": "TR/tr_ilce_2022.csv", "made_by": "tools/country/turkey_census.py", "code": "code", "pop": "pop"},
        "parent": r"^(TUR\d{3})\d{3}$",
        "national": "TUR",
        "mode": "factor",
    },
    # T-2712: GHS-POP put 3-10x the census in single 1 km pixels of Bolivar's and Cundinamarca's villages (Tiquisio
    # 192,229 in one pixel, its municipio 20,268)
    "CO": {
        "source": "DANE 2025 population projections by municipio (2018 census base), COD-PS COL on HDX, on COD-AB COL "
                  "municipios (HDX, CC BY-IGO)",
        "polygons": {"file": "CO/col-administrative-divisions-shapefiles.zip",
                     "url": "https://data.humdata.org/dataset/cod-ab-col",
                     "mirror": "religiondots/data/raw/co/col-administrative-divisions-shapefiles.zip",
                     "layer": "col_admbnda_adm2_mgn_20200416", "code": "ADM2_PCODE", "name": "ADM2_ES"},
        "totals": {"file": "CO/co_mpio_2025.csv", "made_by": "tools/country/colombia_census.py", "code": "code", "pop": "pop"},
        "parent": r"^(CO\d\d)\d{3}$",
        "national": "CO",
        "mode": "factor",
    },
    # T-2956: GHS-POP put 5.9M in Luxor governorate against CAPMAS's 1.4M, 1.7 times Luxor and Qena together
    # (notes/T-2897.md); CAPMAS's 2023-07-01 estimates by governorate, as citypopulation.de lists them under CAPMAS codes
    # (by kism and markaz, COD-AB's units lag CAPMAS's: tools/country/egypt_census.py)
    "EG": {
        "source": "CAPMAS population estimates 2023-07-01 by governorate (2017 census base), from citypopulation.de, "
                  "on COD-AB EGY (HDX, CC BY-IGO)",
        "polygons": {"file": "EG/egy_admin_boundaries.gdb.zip",
                     "url": "https://data.humdata.org/dataset/b90d81ba-7c7a-4283-9899-827480d80a79/resource/"
                            "7b57e5ac-3fc9-4139-a8c3-1315bd04cbe9/download/egy_admin_boundaries.gdb.zip",
                     "layer": "egy_admin1", "code": "adm1_pcode", "name": "adm1_name"},
        "totals": {"file": "EG/eg_governorates_2023.csv", "made_by": "tools/country/egypt_census.py", "code": "code",
                   "pop": "pop"},
        "parent": None,
        "national_total": (105_177_948, 0.0001),  # the governorates' kism and markaz summed
        "mode": "factor",
    },
    # T-2111: 2011 is still the latest count (the 2027 census has no results yet), so shares within each state
    "IN": {
        "source": "Census of India 2011, Primary Census Abstract by district (NADA catalog 6191), on Datameet's 2011 "
                  "district polygons (CC BY 4.0)",
        "polygons": {"file": "IN/in_districts_2011.gpkg", "made_by": "tools/country/india_census.py",
                     "layer": "districts", "code": "code", "name": "name"},
        "totals": {"file": "IN/in_pca_2011.csv", "made_by": "tools/country/india_census.py", "code": "code", "pop": "pop"},
        "parent": r"^(\d\d)\d\d\d$",
        "national": "0",
        "mode": "shares",
    },
    # T-2964: GHS-POP against the 2022 census in the dry plan's rows: Jerusalem's west 1.69, HaSharon and Ramla 1.30.
    # Inside the Green Line with the Golan; the 85,690 people of CBS rows with no polygon (the Negev's Bedouin
    # localities without one, among others) keep GHSL's cells
    "IL": {
        "source": "CBS 2022 census by statistical area on CBS's statistical-area polygons, inside the Green Line "
                  "(COD-AB PSE's line)",
        "polygons": {"file": "IL/il_statareas_2022.gpkg", "made_by": "tools/country/israel_census.py",
                     "layer": "units", "code": "code", "name": "name"},
        "totals": {"file": "IL/il_statareas_2022.gpkg", "made_by": "tools/country/israel_census.py",
                   "layer": "units", "code": "code", "pop": "pop"},
        "parent": None,
        "national_total": (8_418_600, 0.0001),  # the census's 9,601,720 less the units beyond the line and with no polygon
        "mode": "factor",
    },
    # T-2964: PCBS by governorate (GHS-POP 0.47-0.75 of it in the north of the West Bank, 1.3-1.5 in Ramallah and
    # Jericho with the settlements out); the settlements' own units hold 0 people until Anita decides (notes/T-2964.md)
    "PS": {
        "source": "PCBS mid-2025 estimates by governorate (2017 census base; the Gaza Strip at PCBS's end-2025 figure) on "
                  "COD-AB PSE governorates (HDX, CC BY-IGO), CBS 2022 census units of the settlements cut out",
        "polygons": {"file": "PS/ps_units_2025.gpkg", "made_by": "tools/country/palestine_census.py",
                     "layer": "units", "code": "code", "name": "name"},
        "totals": {"file": "PS/ps_units_2025.gpkg", "made_by": "tools/country/palestine_census.py",
                   "layer": "units", "code": "code", "pop": "pop"},
        "parent": None,
        "national_total": (5_522_294, 0.0001),  # West Bank 3,395,260 (mid-2025) and the Gaza Strip 2,127,034 (end-2025)
        "mode": "factor",
    },
    # T-1738: GHS-POP holds 0.46-0.60 of Vientiane Capital's districts (Xaythany 120,912 against 202,171 in 2015)
    "LA": {
        "source": "Lao Statistics Bureau 2024 projections by district (2015 census base), COD-PS LAO on HDX, on COD-AB LAO "
                  "districts (HDX, CC BY-IGO)",
        "polygons": {"file": "LA/lao_admin_boundaries.shp.zip",
                     "url": "https://data.humdata.org/dataset/9eb6aff1-9e3f-43d3-99a6-f415fe4b4dff/resource/"
                            "ba8747ac-d97a-43fc-874a-2c07a88316c2/download/lao_admin_boundaries.shp.zip",
                     "layer": "lao_admin2", "code": "adm2_pcode", "name": "adm2_name"},
        "totals": {"file": "LA/lao_admpop_adm2_2024.csv",
                   "url": "https://data.humdata.org/dataset/f9ec8c86-e300-443b-bd04-a6c9923c29ef/resource/"
                          "87e60232-7af8-43c3-bc47-685f2a770ab1/download/lao_admpop_adm2_2024.csv",
                   "code": "ADM2_PCODE", "pop": "T_TL"},
        "parent": None,
        "national_total": (7_631_798, 0.0001),  # the file's adm0 row (lao_admpop_adm0_2024.csv)
        "mode": "factor",
    },
    # T-3763: GHS-POP gives counties split off a city the city's whole count (Sarvestan 1.74M against 38,114, beside
    # Shiraz), wrong by province too (Fars 1.87), so shares of GHSL's national total (2016 to 2020's growth GHSL's), as
    # the plan's people (world_plan.plan_factors)
    "IR": {
        "source": "Statistical Centre of Iran, 2016 census by county, COD-PS IRN on HDX, on COD-AB IRN counties (HDX, "
                  "CC BY-IGO)",
        "polygons": {"file": "IR/irn_admin_boundaries.shp.zip",
                     "url": "https://data.humdata.org/dataset/247b4026-79ff-4b16-95b9-0f366792d2cc/resource/"
                            "3652644d-b572-4736-8d66-834c1cbc6bc7/download/irn_admin_boundaries.shp.zip",
                     "mirror": "religiondots/data/raw/ir/irn_admin_boundaries.shp.zip",
                     "layer": "irn_admin2", "code": "adm2_pcode", "name": "adm2_name"},
        "totals": {"file": "IR/irn_admpop_adm2_2016_v2.csv",
                   "url": "https://data.humdata.org/dataset/07f4ec78-42c7-4606-ae62-4f1bff918c45/resource/"
                          "81700d7b-fbea-49ab-9972-c867231cb3c0/download/irn_admpop_adm2_2016_v2.csv",
                   "mirror": "religiondots/data/raw/ir/irn_admpop_adm2_2016_v2.csv",
                   "code": "ADM2_PCODE", "pop": "T_TL"},
        "parent": None,
        "national_total": (79_926_270, 0.0001),  # the 2016 census
        "mode": "shares",
        "hold": r"^(IR)\d+$",
    },
    # T-3764: GHS-POP puts the people displaced from the districts round Karabakh, whom the census counts at home (de
    # jure), on those districts' ruins (Kalbajar 104,510, Lachin 103,344, Jabrayil 69,154; 0, 0 and 420 found there in
    # 2019), so the 2019 census's existing (de facto) people by rayon and city, as religiondots joined them to COD-AB
    # AZE (religiondots/sources/az_geo.py); shares of GHSL's national total, as IR
    "AZ": {
        "source": "State Statistical Committee of Azerbaijan, 2019 census Volume A Table 3, existing population by rayon "
                  "and city, on COD-AB AZE (HDX, CC BY-IGO)",
        "polygons": {"file": "AZ/az_units.gpkg", "mirror": "religiondots/data/geo/az/az_units.gpkg",
                     "layer": "units", "code": "unit", "name": "name"},
        "totals": {"file": "AZ/az_units.gpkg", "mirror": "religiondots/data/geo/az/az_units.gpkg",
                   "layer": "units", "code": "unit", "pop": "pop"},
        "parent": None,
        "national_total": (9_943_958, 0.0001),  # Table 3's existing population
        "mode": "shares",
        "hold": r"^(AZ)\d+$",
    },
    # T-4647: GHS-POP puts whole cities' people on the districts round them (Tashkent's Sergeli 4.8x the agency's
    # figure and the old centre 0.2-0.35x; Nukus district 7.8x and Nukus city 0.04x; Samarkand city 0.31x), so the
    # statistics agency's 2025-01-01 estimates by district and city, as citypopulation.de lists them, on OSM's district
    # and city relations (tools/country/uzbekistan_census.py; Fergana district and Shirin city have no polygon, 0.65%)
    "UZ": {
        "source": "Statistics Agency of Uzbekistan, population estimates 2025-01-01 by district and city, from "
                  "citypopulation.de, on OpenStreetMap's district and city boundaries (ODbL)",
        "polygons": {"file": "UZ/uz_units.gpkg", "made_by": "tools/country/uzbekistan_census.py",
                     "layer": "units", "code": "code", "name": "name"},
        "totals": {"file": "UZ/uz_units.gpkg", "made_by": "tools/country/uzbekistan_census.py",
                   "layer": "units", "code": "code", "pop": "pop"},
        "parent": None,
        "national_total": (37_543_167, 0.01),  # the page's 14 regions; the units without a polygon short of it
        "mode": "factor",
    },
    # T-4656: GHS-POP holds Baghdad's Sadr City I and II at 0.42-0.49 of the 2024 census (909,000 people, 407,000 in the
    # packs) and the governorates at 0.75-1.19 of it, so the census by qadha as citypopulation.de lists it, on OSM's
    # qadha relations where their area is the census's; each governorate's other qadhas (split or redrawn since OSM's
    # lines) share its remainder (tools/country/citypop_units.py). Dohuk's Akra, Shaikhan and Bardarash (415,140) lie in
    # OSM's Ninawa and stay out
    "IQ": {
        "source": "Central Statistical Organization of Iraq, 2024 census (2024-11-25) by qadha, from citypopulation.de, on "
                  "OpenStreetMap's qadha boundaries (ODbL)",
        "polygons": {"file": "IQ/iq_units.gpkg", "made_by": "tools/country/citypop_units.py IQ",
                     "layer": "units", "code": "code", "name": "name"},
        "totals": {"file": "IQ/iq_units.gpkg", "made_by": "tools/country/citypop_units.py IQ",
                   "layer": "units", "code": "code", "pop": "pop"},
        "parent": None,
        "national_total": (46_118_793, 0.01),  # the page's 19 governorates (the census's 46,118,793); Dohuk's three short
        "mode": "factor",
    },
    # T-4656: GHS-POP holds Kuwait's dense migrant areas at 0.16-0.35 of the 2021 census (Jleeb al-Shuyukh 271,168,
    # Mahboula 142,145, Taima, Sulaibiya). The census's areas as religiondots joined them to OSM's area relations
    # (religiondots/sources/kw_geo.py: 157 areas in 143 drawn units, Table 52's totals in the same layer)
    "KW": {
        "source": "Central Statistical Bureau of Kuwait, 2021 census Table 52 by area, on OpenStreetMap's area boundaries (ODbL)",
        "polygons": {"file": "KW/kw_units.gpkg", "mirror": "religiondots/data/geo/kw/kw_units.gpkg",
                     "layer": "units", "code": "unit", "name": "osm"},
        "totals": {"file": "KW/kw_units.gpkg", "mirror": "religiondots/data/geo/kw/kw_units.gpkg",
                   "layer": "units", "code": "unit", "pop": "pop"},
        "parent": None,
        "national_total": (4_385_717, 0.005),  # Table 1's national row; the areas OSM draws no polygon for short of it
        "mode": "factor",
    },
    # T-4656: GHS-POP holds Doha's labour-camp zones at 0.33-0.53 of the 2020 census (Al Thumama zone 91 134,481, Leabaib
    # zone 70 91,247, zone 56 255,135), so the census by zone on COD-AB's zones (tools/country/citypop_units.py QA).
    # Doha's zones 19, 60 and 62 have no figure of their own and keep GHSL's people
    "QA": {
        "source": "Planning and Statistics Authority of Qatar, 2020 census (2020-12-31) by zone, from citypopulation.de, on "
                  "COD-AB QAT zones (HDX, CC BY-IGO)",
        "polygons": {"file": "QA/qa_units.gpkg", "made_by": "tools/country/citypop_units.py QA",
                     "layer": "units", "code": "code", "name": "name"},
        "totals": {"file": "QA/qa_units.gpkg", "made_by": "tools/country/citypop_units.py QA",
                   "layer": "units", "code": "code", "pop": "pop"},
        "parent": None,
        "national_total": (2_846_118, 0.0001),  # the page's eight municipalities
        "mode": "factor",
    },
    # T-4656: GHS-POP holds Casablanca's Al Fida at 0.35 of the 2024 census, Mers-Sultan 0.47 and Hay Hassani 0.54 (537,509),
    # the commune as a whole at 1.00, so Casablanca's arrondissements on OSM's where their area is the census's (four
    # share the rest of the commune: tools/country/citypop_units.py MA). The rest of Morocco keeps GHSL's people
    "MA": {
        "source": "High Commission for Planning (HCP), 2024 census (2024-09-01) by arrondissement of Casablanca, from "
                  "citypopulation.de, on OpenStreetMap's arrondissement boundaries (ODbL)",
        "polygons": {"file": "MA/ma_units.gpkg", "made_by": "tools/country/citypop_units.py MA",
                     "layer": "units", "code": "code", "name": "name"},
        "totals": {"file": "MA/ma_units.gpkg", "made_by": "tools/country/citypop_units.py MA",
                   "layer": "units", "code": "code", "pop": "pop"},
        "parent": None,
        "only": r"141.*",
        "national_total": (3_218_036, 0.0001),  # the commune of Casablanca's, the page's arrondissements and Mechouar
        "mode": "factor",
    },
    # T-4823: GHS-POP holds Samut Sakhon's Ban Phaeo at 2.6x its province's ratio to the 2010 census (300,582 people
    # in the packs against 86,663) and Ayutthaya's Wang Noi at 0.37x, Pathum Thani's Khlong Luang at 0.51x, so the 2010
    # census by amphoe and khet as citypopulation.de lists it, on OSM's amphoe relations where their area is the page's;
    # each province's other amphoe share its remainder (tools/country/citypop_units.py TH). An old count: shares within
    # each province of GHSL's people, as IN
    "TH": {
        "source": "National Statistical Office of Thailand, 2010 census (2010-09-01) by amphoe and khet, from "
                  "citypopulation.de, on OpenStreetMap's amphoe boundaries (ODbL)",
        "polygons": {"file": "TH/th_units.gpkg", "made_by": "tools/country/citypop_units.py TH",
                     "layer": "units", "code": "code", "name": "name"},
        "totals": {"file": "TH/th_units.gpkg", "made_by": "tools/country/citypop_units.py TH",
                   "layer": "units", "code": "code", "pop": "pop"},
        "parent": None,
        "national_total": (65_981_666, 0.0001),  # the page's 77 provinces
        "mode": "shares",
        "hold": r"^(\d\d)",
    },
    # T-4823: GHS-POP holds Issyk-Kul's Ak-Suu at 0.37 of the 2022 census and Tup at 2.06 (round Karakol), Chuy Region at
    # 0.70 and Bishkek at 1.14, so the census by district and city as citypopulation.de lists it, on OSM's district and
    # city relations where their area is the page's (tools/country/citypop_units.py KG; OSM has no Talas Region, whose
    # units are its districts' union)
    "KG": {
        "source": "National Statistical Committee of the Kyrgyz Republic, 2022 census (2022-03-25) by district and city, "
                  "from citypopulation.de, on OpenStreetMap's district and city boundaries (ODbL)",
        "polygons": {"file": "KG/kg_units.gpkg", "made_by": "tools/country/citypop_units.py KG",
                     "layer": "units", "code": "code", "name": "name"},
        "totals": {"file": "KG/kg_units.gpkg", "made_by": "tools/country/citypop_units.py KG",
                   "layer": "units", "code": "code", "pop": "pop"},
        "parent": None,
        "national_total": (6_936_156, 0.0001),  # the page's seven regions with Bishkek and Osh
        "mode": "factor",
    },
    # T-4823: GHS-POP holds Can Tho at 1.6 of the 2019 census (Thoi Lai 2.2, O Mon 2.0), Phu Tho at 0.70 and Bac Ninh's
    # Yen Phong and Que Vo at 0.56-0.58, so the census by district as citypopulation.de lists it, on geoBoundaries'
    # pre-2025 districts where their area is the page's (OSM's extract has the 2025 communes only;
    # tools/country/citypop_units.py VN). Hai Duong's Binh Giang (119,229) has no polygon and keeps GHSL's people
    "VN": {
        "source": "General Statistics Office of Vietnam, 2019 census (2019-04-01) by district, from citypopulation.de, on "
                  "geoBoundaries' VNM ADM2 districts (CC BY 4.0)",
        "polygons": {"file": "VN/vn_units.gpkg", "made_by": "tools/country/citypop_units.py VN",
                     "layer": "units", "code": "code", "name": "name"},
        "totals": {"file": "VN/vn_units.gpkg", "made_by": "tools/country/citypop_units.py VN",
                   "layer": "units", "code": "code", "pop": "pop"},
        "parent": None,
        "national_total": (96_208_984, 0.01),  # the page's 63 provinces; Binh Giang and two islands short of it
        "mode": "factor",
    },
    # T-3764: GHS-POP holds 0.41-0.59 of every Balochistan district's 2023 count (Quetta 1.11M against 2.27M; the
    # province 8.24M against 14.56M), the rest of Pakistan 0.82-1.06 of it by province, so Balochistan only. The census
    # districts as religiondots drew them (COD-AB PAK districts, Lehri's tehsils returned to Sibi and Kachhi;
    # religiondots/sources/pk_2023_geo.py) carry PBS's Table 9 totals in the same layer
    "PK": {
        "source": "Pakistan Bureau of Statistics, 2023 census Table 9 by district, on COD-AB PAK districts (HDX, CC BY-IGO) "
                  "redrawn to the census's districts",
        "polygons": {"file": "PK/pk_districts.gpkg", "mirror": "religiondots/data/geo/pk2023/pk_districts.gpkg",
                     "layer": "districts", "code": "unit", "name": "geo_name"},
        "totals": {"file": "PK/pk_districts.gpkg", "mirror": "religiondots/data/geo/pk2023/pk_districts.gpkg",
                   "layer": "districts", "code": "unit", "pop": "census_pop"},
        "parent": None,
        "only": r"PK23-balochistan/.+",
        "national_total": (14_562_011, 0.0001),  # Table 9's Balochistan row (the headline 14,894,402 is another tabulation)
        "mode": "factor",
    },
    # T-2297: GHS-POP holds Moscow oblast's urban okrugs down to 0.58 of the 2021 census (Kotelniki) and St Petersburg's
    # Pushkinsky district 0.61 (notes/T-4656.md). The census by settlement summed into OSM's municipal units by the
    # settlements' points (tools/country/russia_census.py), Crimea and Sevastopol as Rosstat counted them
    "RU": {
        "source": "Rosstat, 2021 census (VPN-2020) by settlement as Tochno.st compiled it (CC BY 4.0), summed into "
                  "OpenStreetMap's municipal districts and okrugs (ODbL)",
        "polygons": {"file": "RU/ru_units.gpkg", "made_by": "tools/country/russia_census.py",
                     "layer": "units", "code": "code", "name": "name"},
        "totals": {"file": "RU/ru_units.gpkg", "made_by": "tools/country/russia_census.py",
                   "layer": "units", "code": "code", "pop": "pop"},
        "parent": None,
        "national_total": (147_182_123, 0.001),  # the census's; 53,438 people of settlements in no OSM unit short of it
        "mode": "factor",
    },
}


def source_path(spec):
    """The spec's file: in data/raw/admin_totals, else its mirror read in place, else fetched with plain
    curl (HDX answers a browser-like agent with an empty challenge, research/next-countries-data.md)."""
    path = os.path.join(RAW, spec["file"])
    if os.path.exists(path):
        return path
    if spec.get("mirror") and os.path.exists(os.path.join(MAPS, spec["mirror"])):
        return os.path.join(MAPS, spec["mirror"])
    if spec.get("made_by"):
        raise SystemExit(f"{path}: missing; make it with trainworld/{spec['made_by']}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.part"
    print(f"  downloading {spec['url']}", flush=True)
    subprocess.run(["curl", "-sS", "-L", "--fail", "-o", tmp, spec["url"]], check=True)
    if os.path.getsize(tmp) == 0 or (path.endswith(".zip") and not zipfile.is_zipfile(tmp)):
        os.remove(tmp)
        raise SystemExit(f"{spec['url']}: an empty or broken file (a bot check?); fetch it in a browser into {path}")
    os.replace(tmp, path)
    return path


def _codes(s):
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def _only(cfg, df):
    """The rows a partial config covers (its `only` regex on the code, units and parents alike); the
    rest of the country's units are no unit of the config, so their cells keep GHSL's people."""
    return df[df.code.str.fullmatch(cfg["only"])].reset_index(drop=True) if cfg.get("only") else df


def read_totals(cfg):
    """DataFrame code, pop: every row of the totals file, every level."""
    t = cfg["totals"]
    path = source_path(t)
    if path.endswith((".xlsx", ".xls")):
        df = pd.read_excel(path, sheet_name=t["sheet"], skiprows=t.get("skiprows"), dtype={t["code"]: str})
    elif path.endswith(".csv"):
        df = pd.read_csv(path, dtype={t["code"]: str}, skiprows=t.get("skiprows"))
    else:
        import pyogrio
        df = pyogrio.read_dataframe(path, layer=t["layer"], columns=[t["code"], t["pop"]], read_geometry=False)
    if not len(df):
        raise SystemExit(f"{path} {t.get('layer') or t.get('sheet')}: no rows")
    return _only(cfg, pd.DataFrame({"code": _codes(df[t["code"]]), "pop": pd.to_numeric(df[t["pop"]], errors="coerce")}))


def read_polygons(cfg):
    """DataFrame code, name, geometry (lon/lat shapely)."""
    import pyogrio
    p = cfg["polygons"]
    path = source_path(p)
    gdf = pyogrio.read_dataframe(path, layer=p["layer"], columns=[p["code"], p["name"]])
    if not len(gdf):  # a geodatabase can open cleanly and return no features (research, Indonesia)
        raise SystemExit(f"{path} {p['layer']}: no features")
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(4326)
    return _only(cfg, pd.DataFrame({"code": _codes(gdf[p["code"]]), "name": gdf[p["name"]].astype(str).str.strip(),
                                    "geometry": make_valid(gdf.geometry.to_numpy())}))


_UNITS = {}


def units(iso):
    """DataFrame code, name, geometry, census, parent for the config's polygons with a total."""
    if iso not in _UNITS:
        cfg = CONFIGS[iso]
        pol, tot = read_polygons(cfg), read_totals(cfg)
        df = pol.merge(tot.drop_duplicates("code"), on="code", how="left").rename(columns={"pop": "census"})
        df = df[~df.code.isin(cfg.get("no_total", []))].reset_index(drop=True)
        df["parent"] = df.code.str.extract(cfg["parent"], expand=False) if cfg.get("parent") else None
        _UNITS[iso] = df
    return _UNITS[iso]


def join_check(iso):
    """(ok, lines): codes unique on both sides, every polygon a total and every unit row a polygon,
    units summed by parent equal to the parent rows, and to the national row."""
    cfg = CONFIGS[iso]
    pol, tot = read_polygons(cfg), read_totals(cfg)
    lines, ok = [], True

    def say(good, text):
        nonlocal ok
        ok &= bool(good)
        lines.append(f"{'ok  ' if good else 'BAD '} {text}")

    dp, dt = pol.code[pol.code.duplicated()], tot.code[tot.code.duplicated()]
    say(dp.empty, f"{len(pol):,} polygons, codes unique{'' if dp.empty else ': repeated ' + ', '.join(dp[:5])}")
    say(dt.empty, f"{len(tot):,} total rows, codes unique{'' if dt.empty else ': repeated ' + ', '.join(dt[:5])}")
    have = dict(zip(tot.code, tot["pop"]))
    missing = [c for c in pol.code if not np.isfinite(have.get(c, np.nan)) and c not in cfg.get("no_total", [])]
    say(not missing, f"polygons without a total: {len(missing)} {missing[:5]} (config no_total: {cfg.get('no_total', [])})")
    unit_rows = tot[tot.code.str.fullmatch(cfg["parent"])] if cfg.get("parent") else tot
    orphan = sorted(set(unit_rows.code) - set(pol.code))
    say(not orphan, f"{len(unit_rows):,} unit rows in the totals, without a polygon: {len(orphan)} {orphan[:5]}")
    u = units(iso)
    if cfg.get("parent"):
        by = u.groupby("parent")["census"].sum()
        off = [(p, s, have.get(p)) for p, s in by.items() if have.get(p) is None or abs(s - have[p]) > 0.5]
        say(not off, f"units summed into {len(by)} parents equal the parent rows; off: {len(off)} "
                     + ", ".join(f"{p} {s:,.0f} vs {t if t is None else f'{t:,.0f}'}" for p, s, t in off[:5]))
    if cfg.get("jobs"):
        have_j, polygons = read_jobs(cfg), set(pol.code)
        lost = {c: v for c, v in have_j.items() if c not in polygons}
        say(True, f"jobs table: {len(have_j):,} rows, {sum(have_j.values()):,.0f} workers; {len(lost)} rows without a polygon "
                  f"({sum(lost.values()):,.0f} workers); {len(polygons - set(have_j))} polygons without a row")
    if cfg.get("national_total"):  # a file with no parent or national rows: its units against the published total
        nat, within = cfg["national_total"]
        say(abs(u.census.sum() - nat) <= within * nat, f"units sum to {u.census.sum():,.0f}; the published total "
                                                       f"{nat:,.0f}, within {within:.2%}")
    elif cfg.get("only"):
        say(True, f"units sum to {u.census.sum():,.0f}; a partial config ({cfg['only']}), no national row")
    else:
        nat = have.get(cfg.get("national"))
        say(nat is not None and abs(u.census.sum() - nat) < 0.5, f"units sum to {u.census.sum():,.0f}; national row {nat if nat is None else f'{nat:,.0f}'}")
    return ok, lines


def read_jobs(cfg):
    """{code: workplace count} of the config's jobs table, every row (a blank count is 0)."""
    j = cfg["jobs"]
    df = pd.read_csv(source_path(j), dtype={j["code"]: str})
    return dict(zip(_codes(df[j["code"]]), pd.to_numeric(df[j["count"]], errors="coerce").fillna(0.0)))


def ghsl_table(iso, epoch=2020):
    """GHSL's people per unit over its whole polygon, {code: people}; cached, made again when the
    config's units change."""
    path = os.path.join(WORK, f"{iso}.ghsl_e{epoch}.csv")
    u = units(iso)
    if os.path.exists(path):
        t = pd.read_csv(path, dtype={"code": str})
        if set(t.code) == set(u.code):
            return dict(zip(t.code, t.ghsl))
    import tier0
    g = tier0.ghsl_people(u.geometry.to_numpy(), epoch)
    os.makedirs(WORK, exist_ok=True)
    pd.DataFrame({"code": u.code, "ghsl": np.round(g, 1)}).to_csv(path + ".part", index=False)
    os.replace(path + ".part", path)
    return dict(zip(u.code, g))


def held_shares(census, ghsl, parent):
    """Each unit's census share of its parent times GHSL's people over the parent: the totals of an old
    count with the parents' growth since left to GHSL (arrays, one per unit)."""
    census, ghsl = np.asarray(census, float), np.asarray(ghsl, float)
    df = pd.DataFrame({"c": census, "g": ghsl, "p": np.asarray(parent)})
    cs, gs = df.groupby("p")["c"].transform("sum"), df.groupby("p")["g"].transform("sum")
    return np.where(cs > 0, census * gs / cs.where(cs > 0, 1.0), 0.0)


def unit_totals(iso, ghsl):
    """Each unit's total by the config's mode, in units(iso)'s order; `ghsl()` gives GHSL's people per unit in that
    order, read only by the shares mode (the world plan passes its own grid's, T-2296)."""
    cfg, u = CONFIGS[iso], units(iso)
    if cfg["mode"] == "factor":
        return u.census.to_numpy(float)
    if cfg["mode"] != "shares":
        raise ValueError(f"{iso}: mode {cfg['mode']!r}")
    hold = u.code.str.extract(cfg.get("hold", cfg["parent"]), expand=False)
    return held_shares(u.census, ghsl(), hold)


def totals(iso, epoch=2020):
    """{code: the total the hook hands tier0} by the config's mode."""
    u = units(iso)
    return dict(zip(u.code, unit_totals(iso, lambda: [ghsl_table(iso, epoch).get(c, 0.0) for c in u.code])))


def hook(iso, epoch=2020):
    """tier0's admin_totals for a country's config: boundary -> [(name, geometry, total)], the units
    touching the boundary."""
    def admin_totals(boundary):
        u = units(iso)
        tot = totals(iso, epoch)
        geoms = u.geometry.to_numpy()
        hit = shapely.STRtree(geoms).query(boundary, predicate="intersects")
        names, codes = u["name"].to_numpy(), u["code"].to_numpy()
        out = [(f"{names[i]} {codes[i]}", geoms[i], tot[codes[i]]) for i in sorted(hit) if np.isfinite(tot[codes[i]])]
        print(f"  {CONFIGS[iso]['source']}: {len(out)} units touch the outline, {sum(r[2] for r in out):,.0f} people", flush=True)
        return out
    cfg = CONFIGS[iso]
    admin_totals.source = cfg["source"] + (", as shares within each parent of GHSL's people" if cfg["mode"] == "shares" else "")
    return admin_totals


def jobs_hook(iso, epoch=2020):
    """tier0's `jobs` for a country whose config has a jobs table: (city, boundary, sig, proxy weight) -> (jobs per
    signal cell, source text). Each unit's count, times the share of its GHSL people the pack's cells hold where the
    outline cuts it, is spread over the unit's cells by the weight; the jobs a resident the table leaves out (see the
    module text) go over the whole pack by the weight."""
    cfg = CONFIGS[iso]

    def jobs(city, boundary, sig, weight):
        import england
        import tier0
        u, count = units(iso), read_jobs(cfg)
        geoms = u.geometry.to_numpy()
        hit = np.array(sorted(shapely.STRtree(geoms).query(boundary, predicate="intersects")), int)
        shapely.prepare(boundary)
        inside = shapely.contains(boundary, geoms[hit])
        lat, lon = np.asarray(sig["lat"], float), np.asarray(sig["lon"], float)
        pairs = [(u.code.iat[i], geoms[i]) for i in hit]
        idx, _ = england.cell_units(lat, lon, pairs)
        ghs = np.asarray(sig.get("pop_ghs", sig["pop"]), float)
        held = np.bincount(idx[idx >= 0], weights=ghs[idx >= 0], minlength=len(hit))
        whole = ghsl_table(iso, epoch)
        share = np.ones(len(hit))
        for k, i in enumerate(hit):
            if not inside[k]:  # as tier0.scale_to_units: a unit GHSL puts no one in is wholly in or out by its point
                w = whole.get(pairs[k][0], 0.0)
                share[k] = min(held[k] / w, 1.0) if w > 0 else float(shapely.contains(boundary, geoms[i].representative_point()))
        mine = {c: count.get(c, 0.0) * s for (c, _), s in zip(pairs, share)}
        out = england.spread_totals(lat, lon, pairs, mine, weight)
        table = float(out.sum())
        jpr = tier0.worldbank(iso)
        nat_people = float(u.census.sum())
        gap = max(jpr[0] - sum(count.values()) / nat_people, 0.0)
        P, wt = float(np.sum(sig["pop"])), np.asarray(weight, float)
        out += gap * P * wt / max(wt.sum(), 1e-30)
        j = cfg["jobs"]
        print(f"  {j['source']}: {len(hit):,} units touch the outline ({int((share < 0.999).sum())} cut), {table:,.0f} workers, "
              f"plus {gap:.3f} a resident x {P:,.0f} people (World Bank {jpr[2]} {jpr[0]:.3f} a resident less the table's "
              f"{sum(count.values()) / nat_people:.3f}): {out.sum():,.0f} jobs, {out.sum() / max(P, 1):.3f} a resident", flush=True)
        return out, (f"{j['source']}, spread over each SA2's cells, plus {gap:.3f} jobs a resident it leaves out (working "
                     f"owners and others off the payroll: World Bank {jpr[2]} jobs a resident less the table's national count)")
    return jobs


def plan_hooks(row):
    """The keys for a planned row of a country with a config, so a zone rule's `module` can be this
    file with no country module."""
    iso, cfg = row["iso2"], CONFIGS[row["iso2"]]
    hooks = {"admin_totals": hook(iso)}
    if cfg.get("jobs"):
        hooks.update(jobs=jobs_hook(iso), jobs_url=cfg["jobs"]["url"])
    return hooks


# ---------------------------------------------------------------- the dry report

def outline(cid):
    import json
    from shapely.geometry import shape
    with open(os.path.join(b.WORK, f"{cid}.outline.geojson"), encoding="utf-8") as f:
        fc = json.load(f)
    return shapely.union_all([make_valid(shape(ft["geometry"])) for ft in (fc["features"] if "features" in fc else [fc])])


def dry_pack(iso, cid, epoch=2020, quiet=True):
    """What the hook would do to a built pack, from its signal cache and outline (nothing written):
    {id, ghsl (its people today), census (after scaling), old (the old rule: each touching unit's
    whole total into its cells), units, cut, flagged, province (the parent holding most of its people)}."""
    import contextlib
    import io
    import tier0
    z = np.load(os.path.join(b.WORK, f"{cid}.tier0_signals.npz"))
    # a cache made before pop_ghs was kept (T-1150) holds GHSL's people as pop
    out = {"lat": z["lat"], "lon": z["lon"], "pop": z["pop"].astype(float).copy(),
           "pop_ghs": z["pop_ghs"] if "pop_ghs" in z.files else z["pop"]}
    before = float(out["pop"].sum())
    boundary = outline(cid)
    with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
        us = hook(iso, epoch)(boundary)
        rows = tier0.scale_to_units(out, boundary, us, epoch)
    old = before + sum(r["census"] - r["before"] for r in rows if r["before"] > 0)
    par = units(iso).set_index("code").parent
    prov = {}
    for (name, _, _), r in zip(us, rows):
        p = par.get(name.rsplit(" ", 1)[1])
        prov[p] = prov.get(p, 0.0) + r["after"]
    main = [r for r in rows if r["share"] >= 0.5]
    return {"id": cid, "ghsl": before, "census": float(out["pop"].sum()), "old": old, "units": len(us),
            "main_census": sum(r["census"] for r in main), "main_ghsl": sum(r["ghsl"] for r in main),
            "cut": sum(0.02 < r["share"] < 0.98 for r in rows), "flagged": sum(r["flag"] for r in rows),
            "province": max(prov, key=prov.get) if prov else None}


def dry_jobs(iso, cid, epoch=2020):
    """What the jobs hook would give a built pack, from its signal cache and outline (nothing written): {id, people, jobs
    (table plus the jobs it leaves out), proxy (tier 0's proxy alone, the rate x the people), moved (the share of jobs in
    other cells than the proxy puts them), top (the densest cell's share of jobs), top_proxy}."""
    import contextlib
    import io
    import plan_config
    import tier0
    z = np.load(os.path.join(b.WORK, f"{cid}.tier0_signals.npz"))
    sig = {k: z[k] for k in z.files}
    boundary = outline(cid)
    blend = plan_config.job_blend(iso)
    w = tier0.jobs_from(sig, 1.0, blend)
    with contextlib.redirect_stdout(io.StringIO()):
        jobs, _ = jobs_hook(iso, epoch)(cid, boundary, sig, w)
    P = float(sig["pop"].sum())
    proxy = tier0.jobs_from(sig, P * tier0.worldbank(iso)[0], blend, capped=True)
    return {"id": cid, "people": P, "jobs": float(jobs.sum()), "proxy": float(proxy.sum()),
            "moved": float(0.5 * np.abs(jobs / jobs.sum() - proxy / proxy.sum()).sum()),
            "top": float(jobs.max() / jobs.sum()), "top_proxy": float(proxy.max() / proxy.sum())}


def shipped(iso, prefixes=(), packs=b.PACKS):
    """Lines: the country's registered packs' people in each unit against the total the hook hands tier0 (T-4647),
    to read a rebuild back. A unit the packs' outlines cut holds only its inside part's share of its total, so the
    summary takes the units of 50,000+ at least 95% inside; units whose code starts with a prefix are listed."""
    import json
    import geopandas as gpd
    import read_pack
    from register import REG
    from shapely.geometry import shape
    from water import to_lonlat
    u = units(iso)
    want = u.code.map(totals(iso)).to_numpy(float)
    tree = shapely.STRtree(u.geometry.to_numpy())
    got, outlines, total = np.zeros(len(u)), [], 0.0
    ids = [c["id"] for c in json.loads(REG.read_text(encoding="utf-8"))["cities"] if c.get("country") == iso]
    for cid in ids:
        h, a = read_pack.load_pack(cid, packs)
        lon, lat = to_lonlat(a["x_m"].astype(float), a["y_m"].astype(float), h["origin"]["lon"], h["origin"]["lat"])
        pop, pts = a["pop"].astype(float), shapely.points(lon, lat)
        cells = shapely.STRtree(pts)
        for i in tree.query(shapely.box(lon.min(), lat.min(), lon.max(), lat.max())):
            got[i] += pop[cells.query(u.geometry[i], predicate="contains")].sum()  # the polygon as the input, which shapely prepares
        total += pop.sum()
        with open(os.path.join(packs, f"{cid}.boundary.geojson"), encoding="utf-8") as f:
            outlines += [shape(ft["geometry"]) for ft in json.load(f)["features"]]
    ea = lambda g: gpd.GeoSeries(g, crs=4326).to_crs(6933).area.to_numpy() / 1e6
    km2 = ea(u.geometry.to_numpy())
    inside = ea(shapely.intersection(u.geometry.to_numpy(), shapely.union_all(make_valid(outlines)))) / km2
    ratio = got / np.maximum(want, 1.0)
    out = [f"{iso}: {len(ids)} packs in {packs}, {total / 1e6:.2f}M people; {len(u)} units, totals {want.sum() / 1e6:.2f}M, "
           f"in the packs {got.sum() / 1e6:.2f}M"]
    for p in prefixes:
        out.append(f"units {p}*, people per km2: total -> packs")
        for i in sorted(np.flatnonzero(u.code.str.startswith(p)), key=lambda i: u.name[i]):
            out.append(f"  {u.name[i][:28]:<28} {km2[i]:7.1f} km2 {want[i]:>10,.0f} {want[i] / km2[i]:>7,.0f} -> {got[i]:>10,.0f} "
                       f"{got[i] / km2[i]:>7,.0f}  {ratio[i]:5.2f}x")
    whole = np.flatnonzero((want >= 50_000) & (inside >= 0.95))
    if len(whole):
        r = ratio[whole]
        near = int(((r >= 0.8) & (r <= 1.25)).sum())
        out.append(f"units of 50,000+ at least 95% inside the packs: {near} of {len(whole)} within 0.80-1.25x, median "
                   f"{np.median(r):.2f}x ({int((inside < 0.95).sum())} units partly or wholly outside)")
        s = whole[np.argsort(r)]
        for label, part in (("lowest", s[:6]), ("highest", s[::-1][:6])):
            out.append(f"  {label}: " + ", ".join(f"{u.name[i]} {ratio[i]:.2f}x" for i in part))
    return out


def plan_ids(iso):
    import plan_config
    rows, _ = plan_config.load()
    return [r["id"] for r in rows if r.get("iso2") == iso and os.path.exists(os.path.join(b.WORK, f"{r['id']}.tier0_signals.npz"))]


def main(argv):
    if len(argv) < 2 or argv[0] not in ("check", "ghsl", "dry", "jobs", "shipped"):
        raise SystemExit(__doc__)
    cmd, iso = argv[0], argv[1]
    if cmd == "check":
        ok, lines = join_check(iso)
        print("\n".join(lines))
        raise SystemExit(0 if ok else 1)
    if cmd == "shipped":
        rest = argv[2:]
        packs = rest[rest.index("--packs") + 1] if "--packs" in rest else b.PACKS
        print("\n".join(shipped(iso, [p for p in rest if p != "--packs" and p != packs], packs)))
        return
    if cmd == "ghsl":
        g = ghsl_table(iso)
        u = units(iso)
        print(f"{len(g):,} units: GHSL {sum(g.values()):,.0f}, census {u.census.sum():,.0f}")
        return
    ids = argv[2:] or plan_ids(iso)
    if cmd == "jobs":
        print("id\tpeople\tjobs\tjobs a resident\tproxy alone\tmoved\ttop cell\tproxy's top cell", flush=True)
        for cid in ids:
            r = dry_jobs(iso, cid)
            print(f"{r['id']}\t{r['people']:,.0f}\t{r['jobs']:,.0f}\t{r['jobs'] / r['people']:.3f}\t{r['proxy']:,.0f}\t{r['moved']:.1%}"
                  f"\t{r['top']:.2%}\t{r['top_proxy']:.2%}", flush=True)
        return
    print("id\tGHSL\tcensus\told rule\tunits\tcut\tFLAG\tparent\tmain units census\tmain units GHSL", flush=True)
    for cid in ids:
        r = dry_pack(iso, cid)
        print(f"{r['id']}\t{r['ghsl']:,.0f}\t{r['census']:,.0f}\t{r['old']:,.0f}\t{r['units']}\t{r['cut']}\t{r['flagged']}\t{r['province']}"
              f"\t{r['main_census']:,.0f}\t{r['main_ghsl']:,.0f}", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main(sys.argv[1:])
