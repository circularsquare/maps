# Afghanistan

Three levels on COD-AB v03 boundaries: 34 provinces, 401 districts, and the
districts again with Kabul district split into its nahias (level 3). Figures
are NSIA's settled-population estimates for the solar years 1403, 1404 and
1405 (starting March 2024, 2025, 2026; stored as 2024, 2025, 2026), so the
viewer's 2026 estimate is NSIA's own 1405 figure and its line runs through
1404 and 1405, two editions of the same projection on the same units.

## Run order

```
python download.py          # GSIA files + COD-PS 2021 into data/afghanistan/raw/
python prep_boundaries.py   # COD-AB v03 -> data/afghanistan/boundaries/adm{1,2}.gpkg
python kontur.py            # Kontur hexes summed per district -> data/afghanistan/kontur_adm2.csv
python make_mapping.py      # only to regenerate nsia_to_cod.csv (it is checked in)
python fetch.py             # -> data/afghanistan/population.csv  (--source codps for COD-PS)
                            #    runs level3.py too (alone it rewrites level 3 only)
python ../split_check.py afghanistan 3 2026
python ../build_country.py afghanistan
python check.py
python language.py          # optional: composition pies -> countries/afghanistan/composition.json
```

All with `C:\Python39\python.exe`. Everything runs in under a minute.

## Level 3: Kabul split into its nahias (`level3.py`, 2026-11-29)

Kabul district (AF0101, 5,532,865 in 2026) is the only district over 700,000 that
Anita asked to split; Herat's provincial centre (AF2701, 810,659) is left whole.
Every other district is carried as itself, code + `-00`; Kabul's parts are
`AF0101-NN`, NN the nahia number (the merged part takes 16).

- **Counts: NSIA's own.** Each year's publication has Table 7, "Settled population
  of Kabul City by District and Sex" (1403 PDF p. 37, 1404 workbook sheet
  `نواحی کابل`, 1405 PDF p. 38), copied into `kabul_nahias.csv` (2025 column
  checked against the workbook by `level3.py`). It lists nahias 1-17, and they sum
  exactly to NSIA's Kabul provincial centre, which is all of AF0101, in all three
  years. Nahia 14 is printed as 0 (the municipality counts it with Paghman's
  centre, NSIA's note says); nahias 18-22 are not in NSIA's city at all, they sit
  in Deh Sabz, Bagrami and Chahar Asyab. So the parts are the first rung of
  SPLITTING.md's order: real units with real counts and outlines. Same method and
  footing as the district figures (fixed-rate projection from 2003-05).
- **Outlines: OpenStreetMap.** All 22 nahias are relations (boundary=administrative,
  admin_level=7, `name:en` "1st District" ... "22nd District", ids 13218137-151 and
  13218851-857), fetched once through Nominatim's lookup into
  `data/afghanistan/raw/kabul_nahias_osm.json` (Overpass timed out on every
  endpoint). Numbering checked against iMMAP's police-district map in AAN's
  "Kabul Unpacked" (2019): 14 the big western one towards Paghman, 18-22 the outer
  ring. Each part is its nahia clipped to COD's AF0101. Land of AF0101 outside
  nahias 1-17 (25 km2 holding about 52,000 by GHSL: an 8 km2 piece of nahia 19
  going to nahia 9, a piece of nahia 20 to 7, and edge slivers to 13 and 17) goes
  to the part it shares the longest edge with.
- **Nahia 12 has no land in AF0101**: COD draws it in Bagrami (89%) and Deh Sabz.
  Its people (71,563 in 2026) go with nahia 16, its longest border inside Kabul
  (6.9 km), as "Kabul Nahias 12 and 16". Nahias 8 and 16 also lie half in COD's
  Bagrami by area (GHSL puts 98% and 96% of their people inside AF0101), 6 is 85%
  inside.
- **Years**: each year's parts are that year's NSIA figures (apportioned to AF0101's
  figure, which they already equal; for `--source codps` years, the nearest NSIA
  year's shares).

Result (2026): 15 parts, 144,717 (Nahia 17) to 563,646 (Nahia 7), median 405,525.
`split_check.py afghanistan 3 2026`: no part in pieces, compactness median 0.45, none
under 0.2, no part off GHSL by 100,000+ and 60%+; 8% of Kabul's people on another
part's land by GHSL. By exact cell overlap (split_check reads GHSL through a
fractional window, which shifts small parts) the worst against GHSL 2025, scaled to
NSIA's total, are Nahia 7 +194,000 (1.53x), Nahia 13 (Dasht-e-Barchi) -147,000
(0.69x), Nahia 9 -105,000 (0.79x), Nahia 2 -102,000 (0.64x) and Nahias 12 and 16
+98,000 (1.48x, nahia 12's people drawn on 16's land). Left as they are: the
outlines are the real nahias and the counts NSIA's, so the gaps are NSIA's
projection against GHSL (west Kabul's growth since 2005 is what a fixed-rate
projection misses). Review image: `artifacts/helper1m/af_kabul_split_v1.png`.

## Language pies (`language.py`): every level, a survey spread by a village layer

Built 2026-11-30. Pies at all three levels, on NSIA's 1405 (2026) settled population, 35,690,868
people; every unit's pie total equals its 2026 figure. "Doesn't have to be perfect, these are
just references" (Anita), so read them as a picture of what is where, not as counts.

**Province shares: MICS 2022-23.** `maps/languagedots`' Afghanistan figure (`data/normalized/af.csv`,
mapped by its `taxonomy/af2022.py`; record `languagedots/sources/af.md` section 0): UNICEF MICS6,
HC1B "language of the household head", read as every member's, weighted; urban and rural
apart where both strata are big enough, summed here. All 34 provinces were surveyed (28-34
clusters each). Plus cited speaker estimates for languages MICS does not list: Shughni,
Wakhi, Munji, Sanglechi, Ishkashimi, Kyrgyz, Parachi, Gawar-Bati, Brahui. The shares are
languagedots' (on NSIA 1404); here they go on each province's 1405 total.

**District pattern: the MapX village layer.** UNEP/GRID's MapX layer "Dominant language spoken in
settlements" (view `MX-1FE2M-Q9X2N-B697U`, UNEP Afghanistan project): 45,017 village points,
each with its majority language (Dari, Pashto, Uzbek, Turkmen, Hazaragi, Pashai, Nuristani,
Balochi, Other) and a population, compiled from the village lists behind USAID's MISTI surveys
(Yale POP_MASTER 35,226 villages, USAID AIDVillageView 6,124, CSO/AIMS via ACSOR 3,329 and a few
field teams), c. 2012-15. **No licence is stated** and the source is marked publishers-only on
MapX, though the view is public; it is used as a reference with credit. `language.py --fetch`
reads it through MapX's public vector tiles (zoom 7, so a point is placed to about 80 m) into
`data/afghanistan/raw/mapx_settlement_language.csv` (gitignored), checking all 45,017 arrive.
Points go into COD-AB v03 districts by position; 16 just outside COD's lines go to the nearest
district within 10 km. All 401 districts get village points.

**Method** (`fit_province`):
- Speaker-estimate languages are pinned to their documented districts, each list filled in
  order up to 90% of a district: Kyrgyz then Wakhi in Wakhan (Wakhi's overflow to Eshkashem),
  Shughni in Shighnan, Ishkashimi in Eshkashem, Sanglechi in Zebak, Munji in Koran Wa Monjan,
  Parachi in Nijrab, Gawar-Bati in Nari, Brahui in Char Burjak, Reg-i-Khan Nishin and Reg.
- The rest is spread over the province's districts by iterative proportional fitting. Seed
  for district d and language l: 0.85 x the population share of l's majority villages in d +
  0.15 x the province's MICS share of l (`MIX`). The 15% gives every language some presence
  everywhere, because the village layer counts a whole village under its majority language.
  The fit holds every district at NSIA's 1405 total and every province at its MICS shares
  (largest gap after rounding 0.001 points).
- Hazaragi villages count as Dari, as MICS does. MapX's "Other" goes with MICS's "other".
- Level 3: the 400 code-00 units copy their district's pie; Kabul district's 15 nahia parts
  each take Kabul district's pie on their own population. Nothing finer splits Kabul city.

**Spot checks.** Kabul district 70.1 Dari / 27.9 Pashto (MICS urban Kabul 66.5 / 31.6);
Taloqan Uzbek 48 / Dari 41; Qala-e-Zal Turkmen 60; Imam Sahib Pashto 41 / Uzbek 27 / Turkmen 21;
Bamyan's districts 100% Dari; Shighnan 58% Shughni; Wakhan 82% Wakhi.

**Groups** (2026): Dari 45.3%, Pashto 44.1%, Uzbek 6.8%, Turkmen 1.5%, Pashai 1.1%, Nuristani
languages 0.5%, Other languages 0.3%, Balochi, Brahui, Shughni, Wakhi (the last two have their
own colour because each is over 30% of a district of 10,000+). The 1.5 million Kuchi nomads are
not in it (NSIA gives them no province).

**Calls someone might reverse.** `MIX = 0.15` (0 would draw the villages' majorities as they
stand; higher flattens districts toward the province mix); the pinned districts and the 90%
cap; HC1B rather than the respondent's own language (languagedots' call); Kabul's nahias all
alike.

The pies before 2026-11-30 were languagedots' older MRRD village-majority proxy, province only,
with Takhar and Kunduz undrawn; languagedots has moved to MICS, so that build is gone.

## Sources

- **NSIA / GSIA, Estimated Population of Afghanistan.** NSIA is now called
  GSIA (General Statistics and Information Authority) and its site moved to
  `https://gsia.gov.af:8443/`. Files used (all under `wp-content/uploads/`):
  - 1405 (2026-27): `2026/08/براورد-نفوس-1405-1.pdf`, 169 pages, uploaded
    2026-08-25. Three earlier uploads of the same month carry the same
    numbers; they differ only in spellings and in which of two Baghlan rows is
    labelled the provincial capital (see Gotchas).
  - 1404 (2025-26): `2023/01/براورد-نفوس-کشور-1404.xlsx`, sheet `نفوس ولایات`
    (Tables 6-73, one per province). The PDF of the same year
    (`2025/09/براورد-نفوس-کشور-سال-1404.pdf`) is also downloaded.
  - 1403 (2024-25): `2023/01/براورد-نفوس-کشور-بابت-سال-1403.xlsx`.
  - 1390-1402: `2024/01/برآورد-نفوس-کشور-بابت-سال-<year>.xlsx`, used only to
    trace where new districts came from (below), not shipped.
  The district tables print English and Dari names. Units are 394 districts,
  29 temporary districts and 34 provincial centres (457). Settled population
  only; NSIA adds a fixed 1.5 million Kuchi nomads at national level with no
  province, and those are left out. Method (preface): Pt = P0 e^rt from the
  2003-05 household listing, base year 1383; no census since 1979.
- **COD-AB v03** (`cod-ab-afg`, AGCHO and NSIA via OCHA, valid 2025-06-01), read
  from `religiondots/data/raw/af/afg_admin_boundaries.geojson.zip`. v03 rather
  than asia1m's v02 because v03's codes are COD-PS's (v02 still files Khulm
  under Balkh as AF2110; v03 has it as AF2008 in Samangan, as NSIA does).
- **COD-PS** (`cod-ps-afg`, UNFPA/Flowminder lineage, "2021 estimates based on
  2017 study"): `afg_admpop_adm2_2026.csv` (religiondots' copy, 401 districts)
  and `afg_admpop_2021_v2.xlsx` (HDX; provinces only, no district table).
- **Kontur Population** AF 2023-11-01 (religiondots' copy), for checks and for
  one split.
- **UN WPP 2024**, medium variant, mid-year: 43,844,111 (2025), 45,047,069
  (2026), via one web search (worldometers / populationpyramid quoting WPP).

## NSIA's 457 units onto COD's 401 districts

`nsia_to_cod.csv` gives a target for every unit in the 1404 tables;
`make_mapping.py` wrote it. 351 units matched automatically: the COD Dari name
found inside NSIA's Dari name (NSIA often prints Pashto and Dari spellings run
together), taken only when exactly one COD district in the province matches,
else the English names letter for letter; provincial centres go to the COD
"Provincial Centre". The other 106 are hand-set in `make_mapping.py`, with a
reason in the CSV's `note` column (19 of them in pools). Kinds:

- **Spelling** (Momand Darah = Muhmand Dara, Sawkai = Chawkay, Chahar Chino =
  Shahid-e-Hassas, Jolga = Khwaja Hejran, ...). Two automatic hits were wrong
  and are overridden: Batikot (also hit Kot) and Farahrod (hit Farah city).
- **Temporary districts with a known parent**: the five parts of Shindand
  (Herat), Sheltan (COD's district is "Shigal wa Sheltan"), Yakawlang No. 2,
  Marja (Nad-e-Ali), Spinghar (Achin), Badpash (Mehtarlam), Kalbad (Imam
  Sahib), Gul Tepa (Kunduz), Aqtash (Khan Abad), Mirzaka (Ahmadaba), Gerda
  Serai (Zadran) from Wikipedia's province pages; Rohani Baba (Zurmat) from an
  AAN election report; Nawamish (Baghran) from Etilaat-e Roz; Laja Mangal,
  Dand, Takhtapul, Delaram from GeoNames points falling in a COD polygon.
- **Districts NSIA created in 1402-1404.** The yearly workbooks show it
  directly: in the year a unit appears, its parent's figure drops by the same
  amount (projections are smooth, so the drop stands out). Single parents:
  Murghab (Feroz Koh), Kantowa (Parun), Want (Waygal), Chahi (Dawlat Abad),
  Kohi-e-Alborz (Chimtal), Seorai (Shinkai), Kshata Shahwalikot and Kshata
  Maiwand, Bughni (Baghran), Sang-e-Atash (Ab Kamari), Bandar (Kohistan,
  Faryab), Dand-e-Ghori (Pul-e-Khumri), Frashgan (Dawlat Shah), Pamir
  (Wakhan), Ferdows (Pashtun Kot). Where a batch of new units came out of
  several old districts at once, the batch is a **pool**: its people are
  split among the old districts in proportion to what each lost that year.
  Pools: five Paktika units from Gomal, Jani Khel, Zarghun Shahr (losses
  54.3k against the five's 54.4k); four Sar-e-Pul units from Kohistanat and
  Sar-e-Pul centre (105.7k against 106.0k); Babaji, Bahramcha (Helmand);
  Chehel Gazi, Khawaja Musa, Khaibar (Faryab); Darah-e-Bom, Tagab Alam
  (Badghis); Alfarooq, Allah Yar (Ghor); Farahrod (Farah).
- **Abshar** (Panjshir, temporary, 13.6k): no source found for its parent.
  Put in Dara, which alone reads 0.39 of COD-PS against 0.74 for the province
  (0.70 with Abshar), and is in the south-east where Wikipedia puts Abshar.
- **Kaldar / Sharak-e-Hayratan**: COD has Hayratan as its own district, NSIA
  counts it in Kaldar. Kaldar is split between the two by their Kontur
  populations; this is the one place Kontur sets a figure.

Other years are paired to the 1404 units by name within the province (for a
provincial centre, the name in brackets), then by the closest name. 1403 lacks
the three units new in 1404, whose parents are in the same COD districts, so
the district figures are on the same footing in all three years.

Every COD district receives at least one unit; every unit lands on a district.

## Checks (`check.py`)

- National settled population against NSIA's own three-year province table
  (1405 PDF, Table 4): 2024 -7, 2025 0, 2026 +1 people (rounding of the
  workbook's unrounded values). All 34 provinces x 3 years within 4 people.
- 1404 -> 1405 growth by district runs 1.017-1.037 except four districts
  where NSIA itself moved people: Burka 1.003, Andar 1.010, Ghazni city 1.025,
  Aliabad (Kunduz) 1.033. Kabul city grows 3.7% a year, Herat and Mazar 3.2%.

**Which source to ship.** National level against WPP 2024 for 2026: NSIA
37.19 million including Kuchi, **0.83** of WPP's 45.05 million; COD-PS 48.60
million, **1.08**; Kontur's 2023 grid holds 42.30 million, 0.96 of WPP 2025. Distribution against
Kontur (scaled to each source's total; for districts, within the province):

| | provinces within 10% | districts within 10% | within 25% | districts over 100k within 10% |
|---|---:|---:|---:|---:|
| NSIA 2026 | 13/34 | 245/401 | 342/401 | 67/88 |
| COD-PS 2026 | 11/34 | 137/401 | 267/401 | 55/153 |

NSIA and COD-PS agree on only 141/401 district shapes (COD-PS scaled to NSIA's
province totals). NSIA is the default: it is the office's own figure, its two
latest years are consistent editions of one projection, and its districts
follow Kontur's grid much more closely. Its weakness is the level: about 17%
under the UN. COD-PS is closer on the level but spreads people within
provinces very differently (Bagrami 657k, Nahr-e-Shahi 401k against Kontur's
~100k and ~66k) and has only one district year.

Worst NSIA districts against Kontur, with the likely reason:
- Shakar Dara 7.1x, Deh Sabz 0.48, Bagrami 0.64 (Kabul): the Kabul city edge.
  Kontur puts few people in Shakar Dara (14.5k) and many in Deh Sabz.
- Injil 3.9x (Herat), Daman 0.32 (Kandahar): Herat and Kandahar city edges.
- Dara-e-Suf-e-Payin 4.8x (Samangan), Marmul 6.2x (Balkh): COD-PS is off
  from Kontur the same way (5.0x, 5.4x), so probably Kontur.
- Hazrat-e-Sultan 0.40 (Samangan), Patoo 3.8x (Daykundi), Turwo 3.3x
  (Paktika), Nili 0.60 (Daykundi): not explained.
- Sar-e-Pul province reads 9.25 against Kontur, and COD-PS 8.54: Kontur has
  almost nobody there (religiondots' `sources/af.md` found the same).

## Known weaknesses

- The whole country reads about 17% under the UN, more where returnees from
  Iran and Pakistan have settled since 2023 (NSIA's projection cannot see them).
- Everything rests on a fixed-rate projection from a 2003-05 listing: a
  district's recent growth is NSIA's assumption, not a measurement.
- Pools and Abshar are an allocation, not a count; Kaldar/Hayratan is split by
  Kontur.

## Gotchas

- **TLS:** gsia.gov.af:8443 omits its intermediate certificate. `download.py`
  fetches it (Certum DV TLS G2 R39) from the URL in the server's certificate
  and verifies against certifi plus that; nothing is fetched unverified.
  Wayback has none of these files.
- **Finding files:** the site is an Angular front end on WordPress; the media
  API (`/wp-json/wp/v2/media?search=نفوس&per_page=100`) lists every upload
  including the Excel workbooks no page links to.
- 1401's workbook is in thousands of people. The 1390-1400 workbooks print a
  Nangarhar and a Badakhshan "Total" that do not equal their units; not
  investigated, those years are not shipped.
- The workbooks hold unrounded figures; rural + urban can differ from total by
  one, and units from their province total by a few. Tolerances in `nsia.py`.
- 1405 PDF: the first uploads labelled the row of 234,991 as "Provincial
  Capital (Baghlan-e-Markazi)"; the 2026-08-25 upload labels it Pul-e-Khumri.
  The 1404 -> 1405 growth confirms the later label (230,112 -> 234,991 for
  Pul-e-Khumri), and pairing by name uses it.
- The PDF's running head ("17 / Population of Afghanistan") followed by the
  column heads parses as a row; `nsia.read_pdf` uses it as the province total
  check. Long tables (Nangarhar, Badakhshan) run onto a page with no caption.

## Tried and not used

- OSM district relations (Overpass, kumi endpoint): 450 relations, none for
  the new or temporary districts. overpass-api.de returned 406.
- GeoNames (religiondots' AF dump): placed 8 of about 40 new or temporary
  districts; the rest have no entry.
- COD-PS for a second district year: its 2021 file has provinces only.
- Kabul nahia outlines from ISAF/AIMS's 2005 shapefile of the 22 municipal districts
  (Stanford, purl.stanford.edu/sg278rb7531): Stanford affiliates only. OSM's are used.
