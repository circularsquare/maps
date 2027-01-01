"""Per-country rules and data tables for the pipeline (T-4651).

Data only — no heavy imports, no pipeline logic. Imported by world_plan, plan_sources, plan_zones,
tier0, admin_totals and build_city so country batches edit this one file.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/worldplan"

# ---------------------------------------------------------------- world plan: commuting, time zones, de facto borders

COMMUTE_FLOWS = {"USA": ROOT / "data/raw/acsflows/table1.xlsx"}  # ACS 2016-2020 county to county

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
# T-7722: Nepal and Bhutan as OSM draws them (tools/country/himalaya_units.py line), since geoBoundaries' Indian units,
# which builds fill from, run up to 5 km over; Bhutan's "in" keeps the land Natural Earth gives India
LINES = {"ISR": (RAW / "cod_ab_pse_admin0.geojson", "out"), "PSE": (RAW / "cod_ab_pse_admin0.geojson", "in"),
         "IND": (RAW / "osm_npl_btn.geojson", "out"), "BTN": (RAW / "osm_npl_btn.geojson", "in")}

# ---------------------------------------------------------------- world plan: zone rules

# per-country zone rules over the defaults (Anita, 2026-10-22, T-897): China's counties are already the
# size of a European zone, and open land is handled well since T-852, so no unit is dead space by density.
# The US, Puerto Rico and China (T-1004, T-1015; T-1185: China's census by township): `module` is the
# country module zone rows take (elsewhere zones take none); `zoned_only` limits a first-level unit to
# these units, the rest dead space (Alaska: the road and rail belt, Anchorage to Fairbanks)
ALASKA_BELT = ["02020", "02170", "02122", "02090", "02068", "02240", "02063", "02066"]
ZONE_RULES = {"CHN": {"floor": 1_000_000, "cap": 2_500_000, "min_density": 0.0, "contiguous": True, "module": "china",
                      # a fifth of the floor, as CITY_POP is of 0.5M: at 100,000, 821 Chinese counties hold a
                      # city and their shape joins stop (140 zones under the floor against 82; T-1189)
                      "city_pop": 200_000, "task": "T-1189"},
              "TWN": {"floor": 1_000_000, "cap": 2_500_000, "min_density": 0.0, "contiguous": True},
              "USA": {"min_density": 0.0, "contiguous": True, "module": "usa",
                      "zoned_only": {"02": ALASKA_BELT}, "task": "T-1015"},
              "PRI": {"min_density": 0.0, "contiguous": True, "module": "usa",
                      "task": "T-1015"},
              # T-1191: `group_level` groups the free units by their parent at that level (parents index:
              # Korea's eup, myeon and dong by si, gun and gu, the level players know) before zoning, each
              # group named after its parent; `reach` leaves the empty north dead space (Canada: cities
              # and the corridors between), and `join_km` keeps zones whose people centres lie farther
              # apart from joining (between dead space, the zones' facing edges make any two partners:
              # Regina and Saskatoon, Rimouski and Fredericton)
              "KOR": {"min_density": 0.0, "contiguous": True, "group_level": 1,
                      "module": "korea", "task": "T-1191"},
              # Malaysia's mukim (1,859) by their district, as Korea's (T-1738: zones of up to 288 mukim);
              # no density floor for empty interior gaps; plan_units keeps plan and build on the same stored units (T-8162)
              "MYS": {"min_density": 0.0, "contiguous": True, "group_level": 1, "plan_units": True, "task": "T-1738"},
              # Indonesia's kabupaten as they are, zones held to their island; at the default 20 a km2 the river
              # and coast towns of Kalimantan and Papua were dead space (Sintang, Berau, Bulungan, Sentani; T-1738)
              # people scaled to the 2020 census by kabupaten (`admin_totals`, T-2038)
              "IDN": {"min_density": 10.0, "contiguous": True,
                      "module": "admin_totals", "task": "T-1738"},
              # the Philippines' municipalities as they are, zones held to their island; people scaled to the 2020
              # census by municipality (T-2053)
              "PHL": {"contiguous": True, "module": "admin_totals", "task": "T-1738"},
              # the default rule; the north-west's people scaled to the 2019 census by district (T-2000)
              "KHM": {"module": "admin_totals", "task": "T-2000"},
              # the default rule; people scaled to the LRP's 2026 district figures. No `plan_units`: its rows were built
              # on the file read afresh; beu's ids are the same file's
              "LBN": {"module": "admin_totals", "task": "T-6853"},
              # The default density floor left 0.45M people outside zones in Syria (including Tadmor)
              # and 0.29M in Jordan (including Ma'an and Al-Jizah with Queen Alia airport).
              "SYR": {"min_density": 0.0, "plan_units": True, "task": "T-6853"},
              "JOR": {"min_density": 0.0, "plan_units": True, "task": "T-6853"},
              # the default rule; people scaled to the LSB's 2024 projections by district (GHS-POP about half of
              # Vientiane's; T-1738)
              "LAO": {"module": "admin_totals", "task": "T-1738"},
              # Iran's people spread by the 2016 census by county, in the plan (Pop.plan_people) and the builds: GHS-POP
              # gave counties split off a city the city's whole count (Sarvestan 1.74M against 38,114; T-3763); bakhsh by county (`group_level`); no `plan_units`: the plan state lost 199 of geoBoundaries'
              # 2,772 units (Bandar Abbas, 0.66M), and its metro rows' ids are the same file's shapeIDs
              "IRN": {"min_density": 0.0, "contiguous": True, "reach": (150.0, 100_000),
                      "reach_from_people": True, "join_km": 150.0, "fua_whole": 500_000, "group_level": 1,
                      "module": "admin_totals", "task": "T-3763"},
              "IRQ": {"min_density": 0.0, "contiguous": True, "reach": (150.0, 100_000),
                      "reach_from_people": True, "join_km": 150.0, "fua_whole": 500_000, "plan_units": True,
                      "module": "admin_totals", "task": "T-3763"},  # people by the 2024 census's qadhas (T-4656)
              # Pakistan on Iran's desert rule: at the default 20 a km2 Balochistan's and Gilgit-Baltistan's towns were
              # dead space (Kharan, Pasni, Ormara, Dalbandin, Aliabad); Balochistan's people scaled to the 2023 census by
              # district (GHS-POP holds about half of each, `admin_totals` PK) (T-3764)
              "PAK": {"min_density": 0.0, "contiguous": True, "reach": (150.0, 100_000),
                      "reach_from_people": True, "join_km": 150.0, "fua_whole": 500_000, "plan_units": True,
                      "module": "admin_totals", "task": "T-3764"},
              # Bangladesh's unions (geoBoundaries ADM4) by their upazila, as Korea's: union by union the zones were named
              # "Paurashava" (a town's municipality) and after villages; no `plan_units`, as Iran: the plan state lost 213 of
              # the file's 5,160 unions (2.27M people, Noakhali's and Cox's Bazar's coasts) (T-3764)
              "BGD": {"contiguous": True, "group_level": 2, "task": "T-3764"},
              # Afghanistan on Pakistan's desert rule: at the default 20 a km2 the south's and the Wakhan's districts were
              # dead space, Zaranj's Nimruz among them; `fua_whole` 0.3M: at 0.5M Jalalabad's city district and Behsud,
              # which wraps it, were two zones (T-3764)
              "AFG": {"min_density": 0.0, "contiguous": True, "reach": (150.0, 100_000),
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
              # Nepal's palikas, Bhutan's dzongkhags and Sri Lanka's DS divisions with no density floor: at the default 20
              # a km2, 11 of Bhutan's 20 dzongkhags were dead space (Punakha, Bumthang, Trashigang) and the rest four zones,
              # three of them under 70,000 people. Bhutan has no metro row, so no `plan_units` (as Oman). People scaled to
              # each country's census (notes/T-3764-himalaya.md)
              "NPL": {"min_density": 0.0, "contiguous": True, "plan_units": True, "module": "admin_totals", "task": "T-7721"},
              "BTN": {"min_density": 0.0, "contiguous": True, "module": "admin_totals", "task": "T-7721"},
              "LKA": {"min_density": 0.0, "contiguous": True, "plan_units": True, "module": "admin_totals", "task": "T-3764"},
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
              "RUS": {"min_density": 0.0, "contiguous": True,
                      "reach": (150.0, 100_000), "join_km": 150.0, "plan_units": True, "beyond_europe": True,
                      "module": "admin_totals", "task": "T-2295, T-2297"},
              # Belarus's raions are settled countryside at 10-20 a km2: at the default 20, 76 of 118 were dead space
              "BLR": {"min_density": 0.0, "contiguous": True, "plan_units": True, "task": "T-2295"},
              # Ukraine's village and town councils (geoBoundaries ADM3, 10,375) by their old raion, as Korea's; the
              # state's units, which kyi kha ode were planned on; land the government does not hold left out (LEFT_OUT);
              # a density floor of 10 a km2, as Turkey's: at the default 20, 2.05M people in settled raions of 12-20 a
              # km2 were dead space (Novoukrainka, Bashtanka, Snovsk, Olevsk)
              "UKR": {"min_density": 10.0, "contiguous": True, "group_level": 1,
                      "plan_units": True, "task": "T-2344"},
              # New Zealand's wards by territorial authority with no density floor (at 20 a km2 the wards left 1.19M
              # dead, Selwyn and Gisborne among them), zones not joining over 250 km (else Christchurch and Dunedin
              # were one zone of the whole South Island; T-1738)
              "NZL": {"min_density": 0.0, "contiguous": True, "group_level": 1,
                      "join_km": 250.0, "module": "admin_totals", "task": "T-1738"},  # people by 2023 SA2 (T-2077)
              # India's sub-districts by China's numbers: at the default 0.5M floor the plan had 1,318 zones (T-2111)
              "IND": {"floor": 1_000_000, "cap": 2_500_000, "contiguous": True, "module": "india", "city_pop": 200_000,
                      "task": "T-2111"},
              "CAN": {"min_density": 0.0, "contiguous": True,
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
              "KAZ": {"min_density": 0.0, "contiguous": True,
                      "reach": (150.0, 100_000), "join_km": 150.0, "plan_units": True, "task": "T-3764"},
              # Mongolia's soums on the same rule with a lower bar: at 100,000 within 150 km, 185 of 339 soums were dead
              # space, Choibalsan, Sainshand, Bayankhongor and Dalanzadgad among them; 43,000 just takes Altai (43,388)
              # and Baruun-Urt (46,501), with ALONE_MIN letting their zones of 18,000 and 30,000 through (T-4703)
              "MNG": {"min_density": 0.0, "contiguous": True,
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
              "TKM": {"min_density": 0.0, "contiguous": True, "reach": (150.0, 100_000),
                      "reach_from_people": True, "join_km": 150.0, "fua_whole": 500_000, "plan_units": True,
                      "task": "T-3764"},
              # Canada's rule for the empty interior; the zones take the module's census people (T-1857)
              "AUS": {"min_density": 0.0, "contiguous": True,
                      "reach": (150.0, 100_000), "join_km": 150.0, "module": "australia", "task": "T-1857"},
              # Mexico's municipios (geoBoundaries ADM2), which its metro rows were planned on; people from the 2020
              # census by urban AGEB and rural locality, jobs from DENUE (`mexico`, T-2080, T-2081); no density floor:
              # the north's municipios are huge, each round one town, and at the default 20 a km2 556 of 2,453 were
              # dead space with 6.9M people (Ciudad Acuna, Caborca, Ramos Arizpe beside Saltillo, Puerto Penasco);
              # `fua_whole` 0.3M: at 0.5M Zacatecas and Guadalupe, one town, were two zones
              "MEX": {"min_density": 0.0, "plan_units": True, "fua_whole": 300_000, "module": "mexico", "task": "T-2436"},
              "BRA": {"min_density": 0.0, "contiguous": True,
                      "reach": (150.0, 100_000), "fua_whole": 500_000, "plan_units": True, "module": "brazil",
                      "task": "T-2437"},
              # T-2695-T-2697: Brazil's rule where towns sit in empty land (Patagonia, the Atacama, the Amazon and Llanos,
              # the Karoo, Arabia's deserts): at the default 20 a km2 Argentina left 10.5M dead (Rio Cuarto, Comodoro
              # Rivadavia), Chile 2.7M (Antofagasta, Copiapo, Calama), Peru 4.7M (Pucallpa), South Africa 4.4M, Saudi
              # Arabia 4.9M (Hail, Arar, Sakaka), Oman 0.8M (Ibri)
              **{iso: {"min_density": 0.0, "contiguous": True, "reach": (150.0, 100_000),
                       "fua_whole": 500_000, "plan_units": True, "task": t,
                       **({"module": "admin_totals"} if iso in ("CHL", "PER", "SAU") else {})}
                 for iso, t in (("ARG", "T-2695"), ("CHL", "T-2695"), ("PER", "T-2695"), ("ECU", "T-2695"),
                                ("ZAF", "T-2696"), ("SAU", "T-2697"))},
              # the same for North Africa's coasts and valleys round the Sahara: at the default 20 a km2 Morocco left
              # 1.59M dead (Guelmim, Dakhla, Zagora), Algeria 3.34M (Tamanrasset, Tindouf, Hassi Messaoud), Tunisia
              # 0.36M (Ben Gardane), Egypt 1.77M (Marsa Matruh, Kharga); reach from each unit's people, since a desert
              # unit's centroid lies far from its one town (`reach_centre`); `join_km` 150, as Canada: without it Laayoune
              # joined Guelmim 430 km off, Sefrou Figuig, and Egypt's Kharga oasis a Sohag valley district; Egypt's people
              # scaled to CAPMAS's 2023 estimates by governorate (GHS-POP had Luxor at 4.2 times, T-2956), Casablanca's to the
              # 2024 census by arrondissement (T-4656)
              **{iso: {"min_density": 0.0, "contiguous": True, "reach": (150.0, 100_000),
                       "reach_from_people": True, "join_km": 150.0, "fua_whole": 500_000, "plan_units": True, "task": t,
                       **({"module": "admin_totals"} if iso in ("EGY", "MAR") else {})}
                 for iso, t in (("MAR", "T-2897"), ("DZA", "T-2954"), ("TUN", "T-2955"), ("EGY", "T-2956"))},
              # the same, on DANE's municipio totals: GHS-POP put 192,229 in one pixel of Tiquisio (T-2712)
              "COL": {"min_density": 0.0, "contiguous": True, "reach": (150.0, 100_000),
                      "fua_whole": 500_000, "plan_units": True, "module": "admin_totals", "task": "T-2712"},
              # Oman had no metro, so no units in the plan state: the same rule on geoBoundaries read afresh (with
              # `plan_units` its rows' builds found none of their units)
              "OMN": {"min_density": 0.0, "contiguous": True, "reach": (150.0, 100_000),
                      "fua_whole": 500_000, "module": "admin_totals", "task": "T-2697"},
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
              "PRK": {"min_density": 0.0, "contiguous": True, "plan_units": True,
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
              "VEN": {"min_density": 0.0, "contiguous": True, "reach": (150.0, 100_000),
                      "reach_from_people": True, "join_km": 150.0, "fua_whole": 500_000, "plan_units": True, "task": "T-3399"},
              # the Greater Antilles' municipios and communes as Central America's (T-3620)
              **{iso: {"min_density": 0.0, "contiguous": True, "plan_units": True, "fua_whole": 300_000, "task": "T-3620"}
                 for iso in ("CUB", "DOM", "HTI")},
              # Bolivia on Venezuela's rule: the Andes' valley towns and the lowlands' river towns round empty land; without
              # `join_km` Trinidad's zone ran from Cobija over the Yungas to Lake Titicaca (T-3620)
              "BOL": {"min_density": 0.0, "contiguous": True, "reach": (150.0, 100_000),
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
              **{iso: {"min_density": 0.0, "contiguous": True, "reach": (150.0, 100_000),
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
COUNTY_ISO = {"72": "PRI", "60": None, "66": None, "69": None, "78": None}

# a country's own figure, where it needs one: Montserrat (about 4,000 people) and Saba with Sint Eustatius (about 5,000),
# so a player can go island to island down the Lesser Antilles (T-3762); Mongolia's aimag centres in empty steppe, each
# a zone of its own at CUT_OFF_MIN (Altai, Baruun-Urt; T-4703)
ALONE_MIN = {"MSR": 1_000, "BES": 1_000, "MNG": 10_000}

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
                 "IDN": {**{s: "java" for s in (
                             "Banten", "Jakarta Special Capital Region", "West Java", "Central Java",
                             "Special Region of Yogyakarta", "East Java", "Bali")},
                         **{s: "sumatra" for s in (
                             "Aceh", "North Sumatra", "West Sumatra", "Riau", "Riau Islands", "Jambi",
                             "Bengkulu", "South Sumatra", "Bangka-Belitung Islands", "Lampung")},
                         **{s: "borneo" for s in (
                             "West Kalimantan", "Central Kalimantan", "South Kalimantan",
                             "East Kalimantan", "North Kalimantan")},
                         **{s: "east" for s in (
                             "West Nusa Tenggara", "East Nusa Tenggara", "North Sulawesi", "Gorontalo",
                             "Central Sulawesi", "West Sulawesi", "South Sulawesi", "Southeast Sulawesi",
                             "Maluku", "North Maluku", "West Papua", "Papua")}},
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
                                                        "Mato Grosso do Sul")}},
                 # Russia by federal district as Geofabrik cuts its extracts (Buryatia and Zabaykalsky with Siberia),
                 # so no solve covers the whole country (T-5933: one unit of 174 packs)
                 "RUS": {**{s: "central" for s in (
                             "Belgorod Oblast", "Bryansk Oblast", "Ivanovo Oblast", "Kaluga Oblast", "Kostroma Oblast",
                             "Kursk Oblast", "Lipetsk Oblast", "Moscow", "Moscow Oblast", "Oryol Oblast", "Ryazan Oblast",
                             "Smolensk Oblast", "Tambov Oblast", "Tula Oblast", "Tver Oblast", "Vladimir Oblast",
                             "Voronezh Oblast", "Yaroslavl Oblast")},
                         **{s: "northwestern" for s in (
                             "Arkhangelsk Oblast", "Komi Republic", "Leningrad oblast", "Murmansk Oblast",
                             "Nenets Autonomous Okrug", "Novgorod Oblast", "Pskov Oblast", "Republic of Karelia",
                             "Saint Petersburg", "Vologda Oblast")},
                         **{s: "siberian" for s in (
                             "Altai Krai", "Altai Republic", "Buryatia", "Irkutsk Oblast", "Kemerovo Oblast", "Khakassia",
                             "Krasnoyarsk Krai", "Novosibirsk Oblast", "Omsk Oblast", "Tomsk Oblast", "Tuva", "Zabaykalsky Krai")},
                         **{s: "ural" for s in (
                             "Chelyabinsk Oblast", "Khanty-Mansiysk Autonomous Okrug – Ugra", "Kurgan Oblast",
                             "Sverdlovsk Oblast", "Tyumen Oblast", "Yamalo-Nenets Autonomous Okrug")},
                         **{s: "south" for s in (
                             "Adygea", "Astrakhan Oblast", "Kalmykia", "Krasnodar Krai", "Rostov Oblast", "Volgograd Oblast")},
                         **{s: "volga" for s in (
                             "Bashkortostan", "Chuvashia", "Kirov Oblast", "Mari El", "Nizhny Novgorod Oblast",
                             "Orenburg Oblast", "Penza Oblast", "Perm Krai", "Republic of Mordovia", "Samara Oblast",
                             "Saratov Oblast", "Tatarstan", "Udmurtia", "Ulyanovsk Oblast")},
                         **{s: "north-caucasus" for s in (
                             "Chechnya", "Dagestan", "Ingushetia", "Kabardino-Balkaria", "Karachay-Cherkessia",
                             "North Ossetia–Alania", "Stavropol Krai")},
                         **{s: "far-eastern" for s in (
                             "Amur Oblast", "Chukotka Autonomous Okrug", "Jewish Autonomous Oblast", "Kamchatka Krai",
                             "Khabarovsk Krai", "Magadan Oblast", "Primorsky Krai", "Sakha Republic", "Sakhalin Oblast")},
                         "Kaliningrad": "kaliningrad"}}

# What a city in each country can have (docs/data-register.md "Countries and their procedure");
# every other country is archetype D. England's module covers England's ITL3 units only.
ARCHETYPE = {"GBR": ("A", "england"), "FRA": ("A", "france"), "DEU": ("A", "germany"),
             "CAN": ("A", "canada"), "JPN": ("A", "japan"), "BRA": ("C", "brazil"),
             "CHN": ("C", "china"), "KOR": ("C", "korea"), "IND": ("C", "india"),
             "HKG": ("C", "district_jobs"), "SGP": ("C", "district_jobs"),
             "NGA": ("D", "nigeria"), "USA": ("A", "usa"), "PRI": ("C", "usa"), "AUS": ("C", "australia"),
             "IDN": ("C", "admin_totals"), "PHL": ("C", "admin_totals"), "KHM": ("C", "admin_totals"),
             "LAO": ("C", "admin_totals"), "NZL": ("C", "admin_totals"), "IRN": ("C", "admin_totals"),
             "TUR": ("C", "turkey"), "MEX": ("C", "mexico"), "COL": ("C", "admin_totals"),
             "EGY": ("C", "admin_totals"), "ISR": ("C", "admin_totals"), "PSE": ("C", "admin_totals"),
             "PAK": ("C", "admin_totals"), "AZE": ("C", "admin_totals"), "UZB": ("C", "admin_totals"),
             "IRQ": ("C", "admin_totals"), "KWT": ("C", "admin_totals"), "QAT": ("C", "admin_totals"),
             "MAR": ("C", "admin_totals"), "THA": ("C", "admin_totals"), "VNM": ("C", "admin_totals"),
             "KGZ": ("C", "admin_totals"), "CHL": ("C", "admin_totals"), "PER": ("C", "admin_totals"),
             "SAU": ("C", "admin_totals"), "OMN": ("C", "admin_totals"),
             "RUS": ("C", "admin_totals"), "LBN": ("C", "admin_totals"), "NPL": ("C", "admin_totals"),
             "BTN": ("C", "admin_totals"), "LKA": ("C", "admin_totals")}

# ---------------------------------------------------------------- Natural Earth, geoBoundaries, NUTS overrides

NE_FIX = {"KOS": "XKX", "SOL": "SOM", "CYN": "CYP", "SAH": "ESH"}

# T-3762: territories geoBoundaries lists apart that Natural Earth's countries file folds into another (France's
# Guadeloupe, Martinique and French Guiana, the Netherlands' Bonaire, Saba and Sint Eustatius): (that country, own alpha-2).
# They are zoned as their own countries; their land in Natural Earth is the other country's
NE_INSIDE = {"GLP": ("FRA", "GP"), "MTQ": ("FRA", "MQ"), "GUF": ("FRA", "GF"), "BES": ("NLD", "BQ")}

# T-3762: a pack's country where its plan row's alpha-2 is a territory Natural Earth folds into another (NE_INSIDE):
# the world field, the market step and the registry give it that country, so the joint solve's border pairs must too
_NE_PARENT_A2 = {"FRA": "FR", "NLD": "NL"}
PACK_COUNTRY = {a2: _NE_PARENT_A2[p3] for p3, a2 in NE_INSIDE.values()}

# T-3762: such a territory with no geoBoundaries units below ADM0 (geoBoundaries' BES ADM0 is Bonaire alone): that
# country's Natural Earth land inside the box, lon/lat
NE_PART = {"BES": (-69.0, 11.5, -62.5, 18.0)}

# T-4364: a country's Natural Earth land replaced by a newer outline (lon/lat), which is also cut out of every other
# country's. Natural Earth's Macau predates its reclamations, so NAPE, east Taipa and Cotai fell in Zhuhai's zone: OSM's
# Macau relation's land (notes/T-4364/scripts/macau_outline.py writes the file)
NE_REPLACE = {"MAC": RAW / "osm_macau.geojson"}

# geoBoundaries files that dissolve same-named units into one feature (Malaysia's ADM3: 40 mukim such as
# Pulai, in Johor and three other states, 135-589 km apart; T-1738): each cluster of parts over FAR_PART_KM
# from the biggest part is a unit of its own, "<shapeID>~<k>". Not every country: far islands are real elsewhere
# (Indonesia's 25 far kabupaten parts are islands, and OSM's kabupaten relation holds them anyway; T-1738).
# T-2001: Portugal's ADM3 (115 of 2,905 features, same-named freguesias: Feteira on two Azores islands and the
# mainland), Sierra Leone's ADM3 (Koya's 18,500 people 152 km away, Maforki) are dissolved too; Indonesia's ADM2
# is islands (29 of 30) and stays whole
# BES: a territory taken whole (`territory_units`), Bonaire 800 km from Saba and Sint Eustatius (T-3762)
GB_SPLIT_FAR = {"MYS", "PRT", "SLE", "BES"}

# units a country's file draws round its others, split among them (T-2965): Egypt's 14 "Zemam Out" (outside the
# farmland register, each governorate's desert) hold 4.7M of GHSL's valley-edge villages, just past the kism and
# markaz polygons, and made desert zones of village strips and rings round the valley zones. Each piece within the
# km of another unit goes to the nearest one; the desert beyond is in no unit
ABSORB = {"EGY": ("Zemam Out", 40.0)}

# T-4364: GISCO's NUTS 2024 1:3M file draws other fylker's islets into Buskerud (Hvaler's, 28-71 km off: Østfold's)
# and Telemark (Færder's, 29-44 km off: Vestfold's), so Oslo's metro and Telemark's zone held them: a listed unit's
# parts over NUTS_STRAY_KM from its biggest part go to the unit named. A distance rule alone would also move real islands
# (Frøya and Hitra, Trøndelag's, lie nearer Møre og Romsdal's land than their own)
NUTS_STRAY = {"NO085": "NO083", "NO094": "NO093"}

# ---------------------------------------------------------------- tier 0: national figures (World Bank stand-ins & overrides)

# places the World Bank leaves out: (employment-to-population ratio 15+, share aged 0-14, year, source)
NATIONAL = {
    "TW": (0.5616, 0.1172, 2024, "DGBAS manpower survey 2024, 11.61M employed over 20.66M aged 15+; Ministry of the "
                                 "Interior household registration end 2024, 2,742,386 aged 0-14 of 23,400,220 (T-897)"),
}

# T-3762: places the World Bank does not list take a stand-in's employment and age shares and vulnerable employment:
# Guadeloupe, Martinique and Saint-Barthelemy France's; French Guiana its neighbour Suriname's (closer in
# age and employment than France's: a third of its people are under 15); the Caribbean Netherlands Curacao's; Anguilla
# and Montserrat Antigua's. No tertiary figure is borrowed (tertiary_share: None)
WB_STANDIN = {"GP": "FR", "MQ": "FR", "BL": "FR", "GF": "SR", "BQ": "CW", "AI": "AG", "MS": "AG"}

# places UNESCO leaves out: (tertiary students a resident, year, source, url)
NATIONAL_TERTIARY = {
    "TW": (1_094_829 / 23_400_220, 2023, "Ministry of Education, students in universities and colleges in school year 112 "
           "(2023-24), 1,094,829 (doctoral, master's, bachelor's and junior college), over the registered population "
           "at end 2024, 23,400,220 (T-3274)", "https://stats.moe.gov.tw/files/analysis/113_st_report.pdf"),
    # the World Bank has no tertiary enrolment for either since 2010 (T-3518)
    "NI": (193_116 / 6_823_613, 2023, "CNU (Consejo Nacional de Universidades) statistical yearbook, 2023 enrolment "
           "193,116 as reported by Confidencial and La Prensa, over the World Bank's 2023 population, 6,823,613 "
           "(the regime's 2024 claim is 180,220, 2026 claim over 200,000; T-3518)",
           "https://www.laprensani.com/2024/11/18/nacionales/3401896-eduacion-universitaria-crisis-nicaragua"),
    # no published count since 2018 (government 1,666,157): an independent estimate instead, 17% of ages 18-24
    "VE": (0.17 * (0.6 * 2_706_262 + 2_220_181) / 28_300_854, 2023, "Observatorio de Universidades: about 17% of "
           "ages 18-24 in university; 18-24 is 3.84M in 2023 (UN WPP via World Bank, 3/5 of ages 15-19 plus 20-24), "
           "so about 653,000 students, over the 2023 population 28,300,854. Government's last count, 2018, is "
           "1,666,157, not used (T-3518)",
           "https://cotejo.info/2024/10/ct-nicolas-maduro-el-alcance-de-la-educacion-universitaria-en-venezuela-supera-a-cualquier-pais-en-la-region-mentira/"),
    # the World Bank has no tertiary enrolment for Bolivia since 2010 (T-3620)
    "BO": (476_270 / 0.784 / 11_816_299, 2020, "INE: 476,270 students in public universities in 2020 (as cited by Los "
           "Tiempos, 2022-06-10), over the public share of tertiary enrolment, 78.4% in 2021 (Red IndicES as cited by "
           "Chequeado): about 607,000 students, over the World Bank's 2020 population, 11,816,299 (T-3620)",
           "https://www.lostiempos.com/node/570312"),
    # the World Bank has no tertiary enrolment for these since 2010; Haiti has no usable count at all (T-3755)
    "TT": (20_889 / 1_367_764, 2025, "UNESCO UIS enrolment in tertiary education, all programmes, 2025, 20,889, over the "
           "World Bank's 2025 population, 1,367,764 (the Ministry of Education's 2019/20 digest counts 28,280 in public "
           "institutions plus an estimated 16,193 in private ones, not used; T-3755)",
           "https://api.uis.unesco.org/api/public/data/indicators?indicator=25053&geoUnit=TTO"),
    "KY": (1_423 / 73_038, 2023, "UNESCO UIS enrolment in tertiary education, all programmes, 2023, 1,423, over the "
           "World Bank's 2023 population, 73,038 (T-3755)",
           "https://api.uis.unesco.org/api/public/data/indicators?indicator=25053&geoUnit=CYM"),
    "BS": ((5_000 + 2_666) / 397_538, 2022, "University of The Bahamas, about 5,000 students across its campuses and "
           "online (Board of Trustees statement, 2022-02), plus BTVI fall 2022 enrolment, 2,666 (Tribune, 2023-10-19), "
           "over the World Bank's 2022 population, 397,538 (T-3755)",
           "https://tribune242.com/news/2023/oct/19/btvi-saw-small-rise-enrolment-spring-2023-over-pre"),
    "DM": (1_500 / 66_510, 2023, "Dominica State College, about 1,500 students (the college's own page, 2023), over the "
           "World Bank's 2023 population, 66,510; excludes the UWI Open Campus and offshore medical schools (T-3755)",
           "https://dsc.edu.dm/about/"),
    # the World Bank has no tertiary enrolment for Iraq (T-3763)
    "IQ": (1_333_610 / (46_118_793 - 2_517_534 - 2_401_724 - 1_599_871), 2024, "COSIT Annual Statistical Abstract 2024, "
           "table 29/9: 1,333,610 students in universities, the Technical Education Commission and private colleges in "
           "2023/24, the federal ministry's (the Kurdistan Region's universities are not in the table), over the 2024 "
           "census outside Erbil, Sulaymaniyah and Duhok, 39,599,664; the Kurdistan Region taken at the same rate (T-3763)",
           "https://cosit.gov.iq/documents/AAS2024/09.pdf"),
    # UNESCO's newer counts, about 40% above the World Bank's last shares (Nepal 0.0154, Sri Lanka 0.0149, both 2019)
    "NP": (633_053 / 29_651_054, 2024, "UNESCO UIS, indicator 25053, students in tertiary education 2024, 633,053, over the "
           "World Bank's 2024 population, 29,651,054 (T-7721)", "https://databrowser.uis.unesco.org/"),
    "LK": (456_156 / 22_037_000, 2023, "UNESCO UIS, indicator 25053, students in tertiary education 2023, 456,156, over the "
           "World Bank's 2023 population, 22,037,000 (T-3764)", "https://databrowser.uis.unesco.org/"),
}

# ---------------------------------------------------------------- admin_totals: census totals by admin unit

USCB_ID = "https://data.humdata.org/dataset/6daa36c4-9ea3-4844-958b-042d2cc3d8b7/resource/"
USCB_PH = "https://data.humdata.org/dataset/809dfb22-77f4-482c-8560-79b07d20fc15/resource/"

ADMIN_TOTALS_CONFIGS = {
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
    "LB": {
        "source": "OCHA Lebanon Response Plan 2026 population estimates by district on COD-AB LBN (HDX)",
        "polygons": {"file": "LB/lbn_admin2.geojson", "made_by": "tools/country/lebanon_lrp.py",
                     "layer": "lbn_admin2", "code": "adm2_pcode", "name": "adm2_name"},
        "totals": {"file": "LB/lb_districts_2026.csv", "made_by": "tools/country/lebanon_lrp.py",
                   "code": "code", "pop": "pop"},
        "parent": None,
        "national_total": (5_373_184, 0.001),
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
    # (notes/T-2897.md); T-2714: below the governorate GHS-POP holds Giza's Sheikh Zayed at 0.30 of CAPMAS's count, Cairo's
    # Shorouk at 0.44 and Dokki at 2.7. CAPMAS's 2023-07-01 estimates by kism and markaz as citypopulation.de lists them,
    # matched by Arabic name to COD-AB's units inside each governorate (COD-AB's pcodes are not CAPMAS's codes); each
    # governorate's other units share its remainder (tools/country/citypop_units.py EG)
    "EG": {
        "source": "CAPMAS population estimates 2023-07-01 (2017 census base) by kism and markaz, from citypopulation.de, on "
                  "COD-AB EGY (HDX, CC BY-IGO)",
        "polygons": {"file": "EG/eg_units.gpkg", "made_by": "tools/country/citypop_units.py EG",
                     "layer": "units", "code": "code", "name": "name"},
        "totals": {"file": "EG/eg_units.gpkg", "made_by": "tools/country/citypop_units.py EG",
                   "layer": "units", "code": "code", "pop": "pop"},
        "parent": None,
        "national_total": (105_174_090, 0.0001),  # the page's 27 governorates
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
    # the plan's people (plan_sources.plan_factors)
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
    # T-2714: GHS-POP against the 2025 census by district in the plan's rows: Callao district 0.50, Iquitos's Belen 0.20,
    # Huanchaco 0.46 and El Porvenir 2.0 (units of 50,000+: 71 of 108 within 0.80-1.25). The districts as citypopulation.de
    # lists them on its region pages, on religiondots' COD-AB districts by ubigeo; the districts of a province that
    # ubigeo has no polygon for (Mazamari, Pangoa, Alto Trujillo: 0.4% of the people) keep GHSL's (tools/country/citypop_units.py PE)
    "PE": {
        "source": "INEI, 2025 census (2025-08-04) by district, from citypopulation.de, on COD-AB PER districts (HDX, CC BY-IGO)",
        "polygons": {"file": "PE/pe_units.gpkg", "made_by": "tools/country/citypop_units.py PE",
                     "layer": "units", "code": "code", "name": "name"},
        "totals": {"file": "PE/pe_units.gpkg", "made_by": "tools/country/citypop_units.py PE",
                   "layer": "units", "code": "code", "pop": "pop"},
        "parent": None,
        "national_total": (34_157_732, 0.005),  # the pages' districts; those with no polygon short of it
        "mode": "factor",
    },
    # T-2714: GHS-POP against the 2024 census by comuna: Santiago comuna 0.34 (438,856), Independencia 0.41, San Miguel
    # 0.45, Maule 0.43 (68 of 95 units of 50,000+ within 0.80-1.25). INE's table 2 on religiondots' COD-AB comunas by CUT;
    # the Antarctic comuna (12202) has no polygon
    "CL": {
        "source": "INE Chile, 2024 census by comuna (Poblacion por sexo y edad, sheet 2), on COD-AB CHL comunas (HDX, CC BY-IGO)",
        "polygons": {"file": "CL/cl_comunas.gpkg", "mirror": "religiondots/data/geo/cl/cl_comunas.gpkg",
                     "layer": "comunas", "code": "comuna", "name": "name"},
        "totals": {"file": "CL/D1_Poblacion-por-sexo-y-edad.xlsx",
                   "mirror": "religiondots/data/raw/cl/D1_Poblacion-por-sexo-y-edad.xlsx",
                   "sheet": "2", "skiprows": [0, 1, 2, 4],  # the title rows and the country row
                   "code": "C\u00f3digo comuna", "zfill": 5, "pop": "Poblaci\u00f3n censada"},
        "parent": None,
        "no_polygon": ["12202"],
        "national_total": (18_480_432, 0.001),
        "mode": "factor",
    },
    # T-2714: GHS-POP against the 2022 census by governorate: Tubarjal 0.41 (109,796), Baqaa 0.45; OSM's Ad-Dir'iyah and
    # Rimah hold Riyadh's Hittin, Al-Malqa and Al-Qadisiyah, which the census counts in Riyadh, so the three share one
    # rest (tools/country/citypop_units.py SA)
    "SA": {
        "source": "GASTAT, 2022 census (2022-05-10) by governorate, from citypopulation.de, on OpenStreetMap's governorate "
                  "boundaries (ODbL)",
        "polygons": {"file": "SA/sa_units.gpkg", "made_by": "tools/country/citypop_units.py SA",
                     "layer": "units", "code": "code", "name": "name"},
        "totals": {"file": "SA/sa_units.gpkg", "made_by": "tools/country/citypop_units.py SA",
                   "layer": "units", "code": "code", "pop": "pop"},
        "parent": None,
        "national_total": (32_175_224, 0.0001),  # the page's 13 regions
        "mode": "factor",
    },
    # T-2714: GHS-POP against the 2020 census by wilayat: Shinas 0.45 (82,741), Ash Sharqiyah North and South 0.58-0.59,
    # Muscat 1.26. The NCSI register at the end of 2024 by wilayat, as religiondots joined it to OSM's wilayat
    # (religiondots/data/geo/om/om_units.gpkg)
    "OM": {
        "source": "NCSI Oman, population register end-2024 by wilayat, on OpenStreetMap's wilayat boundaries (ODbL)",
        "polygons": {"file": "OM/om_units.gpkg", "mirror": "religiondots/data/geo/om/om_units.gpkg",
                     "layer": "units", "code": "unit", "name": "unit"},
        "totals": {"file": "OM/om_units.gpkg", "mirror": "religiondots/data/geo/om/om_units.gpkg",
                   "layer": "units", "code": "unit", "pop": "pop"},
        "parent": None,
        "national_total": (5_268_072, 0.0001),
        "mode": "factor",
    },
    # T-2714: GHS-POP against the 2025 census by si, gun and gu: Sejong 0.24 (392,471), Jeju-si 0.49 (491,186), Busan's
    # Gangseo-gu 0.49. OSM's relations on land; Incheon's Jung-gu, Dong-gu and Seo-gu (redrawn in 2026) and Buan, Gimje
    # and Gunsan share rests (tools/country/citypop_units.py KR). Seoul, Incheon and Gyeonggi are in the file for the
    # hand-built seo pack (build_city CITIES); no plan row holds them
    "KR": {
        "source": "KOSTAT, 2025 census (2025-11-01) by si, gun and gu, from citypopulation.de, on OpenStreetMap's relations "
                  "(ODbL)",
        "polygons": {"file": "KR/kr_units.gpkg", "made_by": "tools/country/citypop_units.py KR",
                     "layer": "units", "code": "code", "name": "name"},
        "totals": {"file": "KR/kr_units.gpkg", "made_by": "tools/country/citypop_units.py KR",
                   "layer": "units", "code": "code", "pop": "pop"},
        "parent": None,
        "national_total": (51_817_499, 0.0001),  # the page's provinces
        "mode": "factor",
    },
    # T-7721: GHS-POP puts 9.1 times the census in Kalikamai and 5.0 in Duhabi, villages by the Indian border, and holds
    # Siddharthanagar, Butwal, Janakpur and Dharan at 0.20-0.32 of it, Kathmandu at 1.62. The parks are units of 0 people
    "NP": {
        "source": "National Statistics Office of Nepal, 2021 census (NPHC) household population by local level, on COD-AB NPL "
                  "(HDX, CC BY-IGO)",
        "polygons": {"file": "NP/np_units.gpkg", "made_by": "tools/country/himalaya_units.py NP",
                     "layer": "units", "code": "code", "name": "name"},
        "totals": {"file": "NP/np_units.gpkg", "made_by": "tools/country/himalaya_units.py NP",
                   "layer": "units", "code": "code", "pop": "pop"},
        "parent": None,
        "national_total": (28_925_480, 0.0001),  # households; 239,098 people in institutions are published by district only
        "mode": "factor",
    },
    # T-7721: GHS-POP against the 2017 census: Thimphu 0.68, Chhukha 1.93 (it holds people of Jaigaon, over the border)
    "BT": {
        "source": "National Statistics Bureau of Bhutan, 2024 projections by dzongkhag (2017 census base), COD-PS BTN on HDX, "
                  "on COD-AB BTN (HDX, CC BY-IGO)",
        "polygons": {"file": "BT/bt_dzongkhags.gpkg", "mirror": "religiondots/data/geo/bt/bt_dzongkhags.gpkg",
                     "layer": "dzongkhags", "code": "unit", "name": "name"},
        "totals": {"file": "BT/btn_admpop_adm1_2024.csv",
                   "url": "https://data.humdata.org/dataset/8ad894a9-631e-4247-918f-63b9dbc25002/resource/"
                          "bb4f0db2-bfe9-4814-8a4e-fedddac1561c/download/btn_admpop_adm1_2024.csv",
                   "code": "ADM1_PCODE", "pop": "T_TL"},
        "parent": None,
        "national_total": (777_224, 0.0001),
        "mode": "factor",
    },
    # T-3764: GHS-POP holds the former war zone and dense small towns far under the 2024 census: Mullaitivu 0.29,
    # Kilinochchi 0.45, Eravur Town 0.13
    "LK": {
        "source": "Department of Census and Statistics of Sri Lanka, 2024 census (CPH) by DS division, on COD-AB LKA (HDX, "
                  "CC BY-IGO)",
        "polygons": {"file": "LK/lk_units.gpkg", "made_by": "tools/country/himalaya_units.py LK",
                     "layer": "units", "code": "code", "name": "name"},
        "totals": {"file": "LK/lk_units.gpkg", "made_by": "tools/country/himalaya_units.py LK",
                   "layer": "units", "code": "code", "pop": "pop"},
        "parent": None,
        "national_total": (21_781_800, 0.0001),
        "mode": "factor",
    },
}


def admin_totals_source(iso):
    """The credit text a pack built on this country's admin totals carries."""
    cfg = ADMIN_TOTALS_CONFIGS[iso]
    return cfg["source"] + (", as shares within each parent of GHSL's people" if cfg["mode"] == "shares" else "")
