# helper1m

Tool for building 1-million-people-per-region maps. Click admin divisions to see populations, with linear extrapolation from the last two censuses and a shift-click running sum.

Splitting units that are too big into parts (India, Pakistan and Iran level 4): the method, the
mistakes made, and the checks to run are in [SPLITTING.md](SPLITTING.md).

## Running

The viewer is a static page that `fetch()`es its GeoJSON, so `file://` won't
work — serve the folder and open it over HTTP:

```
./serve.sh          # or ./serve.sh 8001; then open http://localhost:8000/
```

It just runs `python -m http.server 8000` from `helper1m/`, wherever you call
it from.

Pick a country from the list, click an admin division for its population
(linear extrapolation from the last two data points), shift-click to add to a
running sum.

The country, admin level, ticked regions and map position are remembered per
country in `localStorage`, so a refresh drops you back where you were. So are
the basemap, the density-fill opacity and the sidebar width, which are global.
Untick everything and tick one region to work through a province at a time.

Keys 1-4 switch admin level. Drag the sidebar's right edge to resize it, down
to 100 px, and double-click the edge to reset it. The map does not rotate or
tilt — north stays up, by drag, pinch or keyboard alike.

Hovering a region shows its name, every division it sits inside up to the top
level (town, district, city, province), and its estimated population. The basemap is
Streets (OpenStreetMap), Topo (OpenTopoMap), or Elevation: AWS terrain tiles
coloured blue, green, yellow, orange, red, white, stretched over whatever
elevations are currently on screen, with that range shown under the switch.
Red to white gets a larger share of the range than the lower colours, because
the mountains in any view are a long tail of high elevations. The viewer
needs MapLibre GL JS 5 for the Elevation layer.

## Layout

- `index.html`, `viewer.js`, `style.css` — MapLibre viewer (country-agnostic).
- `countries.json` — index of available countries.
- `countries/<country_id>/` — per-country output: `meta.json` + one `adm{N}.geojson` per admin level, with population timeseries baked into feature properties. A level with too many features to fetch at once is written as `adm{N}/<adm1 code>.geojson` instead and declared `"split"` in `meta.json`; the viewer then loads only the adm1 regions on screen. A country may also have a `composition.json` (below).
- `scripts/build_country.py` — generic: reads shapefile(s) + long-format `population.csv`, writes `adm{N}.geojson` under `countries/<id>/`.
- `scripts/<country_id>/` — country-specific fetchers that produce `data/<id>/population.csv` in the long format `code,level,year,pop`. Every country gets its own fetcher — data sources differ too much to generalize.
- `data/` — gitignored. Raw shapefiles, response caches, canonical `population.csv`.

## Composition pies

A country can ship `countries/<id>/composition.json`, named in its `meta.json` as
`"composition": "composition.json"`. It holds, for each admin unit at whichever
levels the source actually reaches, how its people divide between a fixed set of
groups, plus the mean position of those people. The viewer draws one pie per unit
over its shape, sized by the unit's own population, and adds the top few groups to
the hover tooltip. A level the file has nothing for draws nothing, and a country
without the file never shows the panel.

The panel sits under the basemap controls: a checkbox to draw them, a size slider,
and the list of groups. Clicking a group hides it and the pies renormalise over the
rest, which is how you read a minority pattern under a large majority;
shift-clicking one isolates it. The setting is remembered per country.

```json
{ "label": "Nationality", "year": 2020,
  "groups": [{ "key": "han", "en": "Han", "cn": "汉族", "color": "#8ba0b6" }],
  "levels": { "3": { "<unit code>": { "t": 1000, "x": 104.1, "y": 35.2,
                                      "g": [0, 5], "k": [900, 100] } } } }
```

`g` indexes `groups` and `k` is the count, biggest first. A group may carry a
`title`, shown on hover in the group list. China's is built by
`scripts/china/ethnicity.py` from `maps/chinaethnicity/`, India's by
`scripts/india/language.py`. Pakistan's, Afghanistan's and Iran's language pies
come from maps/languagedots through one shared builder, `scripts/language_common.py`,
and share one palette, `scripts/language_colors.csv`.

## Countries

- [afghanistan](scripts/afghanistan/README.md) — three levels (province,
  district, and district with Kabul split) on COD-AB v03 boundaries. Level 3
  splits Kabul district (5.53 million in 2026) into 15 parts of 0.14-0.56
  million: NSIA's own Kabul-city-by-nahia table on OpenStreetMap's nahia outlines
  (`scripts/afghanistan/level3.py`); nahia 12, which COD draws in Bagrami, goes
  with nahia 16. Herat (0.81 million) is left whole. Figures are NSIA's (now GSIA's) own
  settled-population estimates for the solar years 1403, 1404 and 1405
  (2024–2026), a fixed-rate projection from a 2003-05 household listing, since
  there has been no census since 1979. They leave out the 1.5 million Kuchi
  nomads and read about 17% under the UN's total. NSIA's 457 administrative
  units, including temporary districts and ones created since 2023, are mapped
  onto COD's 401 districts by name. New districts carved from several old ones
  are split back to those districts by what each lost in NSIA's own yearly
  tables. Provinces match NSIA's province table to within 4 people.
  UNFPA/OCHA's COD-PS (48.6 million) is available with
  `fetch.py --source codps`. Fetcher: `scripts/afghanistan/`. Composition:
  language of the household head at every level, on NSIA's 2026 population.
  Province shares are UNICEF MICS 2022-23 (via maps/languagedots, with speaker
  estimates for the Pamiri languages, Kyrgyz, Parachi, Gawar-Bati and Brahui
  pinned to their districts); inside a province they are spread over districts
  by fitting to the majority languages of 45,017 villages in UNEP/GRID's MapX
  layer (MISTI and CSO/AIMS village lists, c. 2012-15; no licence stated, used
  as a reference). Hazaragi counts as Dari; Kabul's nahias all take Kabul
  district's pie (`scripts/afghanistan/language.py`).
- [bangladesh](scripts/bangladesh/README.md) — four levels (division, zila,
  upazila, union) on the OCHA COD-AB v03 boundaries, whose 507 level-3 units
  are the 495 upazilas and 12 city corporations exactly as the 2022 census
  reports them. 2022 is parsed from the census National Report Volume I and
  matches BBS's zila table exactly; 2011 is rebuilt from the 5,161 unions and
  wards of the 2011 census (USCB transcription), so every 2011 zila and
  division total still comes out exact. Level 4 (4,936 units) takes 2022
  unions from BBS's Union Statistics volume and paurashavas and city wards from
  the National Report, drawn on the 2011 union outlines because no newer ones
  are open; unions split or created since 2011 are grouped with what they came
  from. Five city corporations split by ward, Dhaka North and South by thana
  (Pallabi + Mirpur + Rupnagar, 1.32 million, is the largest unit), Gazipur
  into 7. Both years are enumerated counts. Fetcher: `scripts/bangladesh/`.
- [china](scripts/china/README.md) — four levels (province, prefecture, county,
  township) on 2016–18 boundaries, all dissolved out of one township shapefile
  so they nest exactly, and the same file asia1m's base map was drawn from.
  2020 township counts are recovered by zonal-summing the ASPECT 100 m grid,
  which is the printed census township table spread over cells; 2010 is
  back-cast from a county census panel and 2024 forward-cast from provincial
  year-end population, so the current-year estimate follows the decline since
  2021 rather than the 2010s growth. Every province matches its published total
  for all three years. Note that a district can read well above the figure
  published against its name, because the census reports development zones as
  their own rows while the land stays legally the district's — Hefei's Shushan
  is 1,047,150 by that reckoning and 1,874,930 by its own boundary. Fetcher:
  `scripts/china/`. Composition: nationality at province, prefecture and county,
  from `maps/chinaethnicity/`, carried onto these boundaries through the same
  ASPECT grid rather than joined by county name, because the two boundary
  vintages disagree about where the urban districts end
  (`scripts/china/ethnicity.py`).
- **india** — four levels (state/UT, district, subdistrict, level 4 below) on 2011-census
  boundaries (SHRUG 2.1 open polygons). No post-2011 census exists, so
  populations come from the IIPS district projections (Dhar 2022, Table 8) at
  five-year steps 2011–2031: states summed from districts, subdistricts scaled
  by their 2011 census share. The census's 99999 rows (17.4M people in towns
  outside any block, West Bengal, Tripura and Karnataka) go to the
  sub-districts their towns stand in, not pro rata over the district.
  Level 4 is level 3 with 252 of the 265 sub-districts over 750,000 (2026) split
  into 776 parts from the Census 2011 town, village and ward abstract (PCA TV,
  downloaded by `scripts/india/fetch_pca_tv.py`):
  Mumbai by BMC admin ward, Bangalore by assembly constituency, Chennai by zone,
  Kolkata, Lucknow, Jaipur and Delhi's Saraswati Vihar by groups of census wards
  placed on DataMeet ward maps checked against the 2011 wards, and the other
  tehsils into their big towns and groups of villages. Part outlines are Voronoi
  cells around those places, a rough gist. Ahmadabad, Surat, Pune and Nagpur stay
  whole, and many towns over 1 million are one part, for want of a 2011 ward map
  (`scripts/india/level4.py` has the record).
  Fetcher: `scripts/india/fetch.py`. Composition:
  mother tongue at all three levels, from Census 2011 table C-16, which goes
  down to the sub-district (`scripts/india/fetch_c16.py` downloads it,
  `scripts/india/language.py` builds it). Hindi's varieties (Bhojpuri,
  Rajasthani, Magahi and so on) get their own colours; how people split
  "Hindi" from a variety differs by state, so Bihar shows far more Bhojpuri
  than eastern Uttar Pradesh. The palette is `scripts/india/language_colors.csv`,
  hand-editable; the script only appends rows for new groups.
- [iran](scripts/iran/README.md) — four levels (31 provinces, 429 counties,
  1,049 districts, and districts with the 15 over 700,000 split into 66 parts)
  on the units of the 1395 (2016) census, with counties from
  OCHA COD-AB, whose 429 counties are the census's. 2016 is SCI's census count
  by settlement. 2011 is the 1390 census carried onto the 2016 units village by
  village through the village code both censuses share, so counties split since
  2011 get a 2011 figure. 2024 is SCI's 1403 provincial estimate; inside a
  province each county grows at its province's rate plus half its own 2011-16
  lead, raked back to SCI's total, so provinces are SCI's and the county split
  is a model. Districts are OpenStreetMap's 2026 polygons cut on the county
  lines and regrouped onto the 1395 districts through SCI's 1400 settlement
  file; eight pairs are merged. Tehran's Central District is one unit of 8.7
  million. Level 4 splits it and the 14 other districts over 700,000 (each one
  big city) into parts of 0.21-0.68 million in 2024, from the 1395 census's
  count by city zone on OpenStreetMap's region outlines (Tehran, Mashhad,
  Isfahan, Karaj, Shiraz, Qom, Kermanshah; Tehran's three biggest regions cut
  along their nahiye by GHSL), and by GHSL inside the city outline for the eight
  cities OSM has no regions for (Tabriz, Ahvaz and six more); each part takes
  its district's figure in every year by its 2016 share
  (`scripts/iran/level4.py`). Fetcher: `scripts/iran/`. Composition: language at home at
  every level, on the 2016 census population. In the 12 provinces the Atlas of
  the Languages of Iran has surveyed (Carleton University; settlement-level
  researchers' estimates, 2014-2024; under copyright, used as a reference with
  credit) each district takes the atlas's mix for the people it covers, 27.6%
  of Iran; everyone else gets their province's World Values Survey 2005 and
  2020 shares (maps/languagedots, about 4,200 adults). Persian-type local
  varieties count as Persian; Laki and Hawrami get groups of their own
  (`scripts/iran/language.py`).
- [indonesia](scripts/indonesia/README.md) — BPS (main site + 514 regency
  subdomains). Abandoned mid-build — the source site proved too unfriendly, so
  that map was finished by hand instead.
- [kazakhstan](scripts/kazakhstan/README.md) — two levels (20 oblasts and
  republican cities, 224 rayons and cities) on the 1 January 2026 map, with
  OpenStreetMap outlines matched to the official KATO classifier. 2025 and 2026
  are the statistics office's own January estimates by rayon, and 2021 is the
  census, carried onto today's rayons village by village where a rayon has been
  split since. So the seven rayons created in 2022–24 have a 2021 figure, and
  Taraz's 2025 takeover of 14 villages is backed out of the 2025 figures. Every
  region matches its published total in all three years. Shymkent is one unit
  because no outline exists for its current five districts. Astana's newest
  district, Saraishyk, is drawn as the part of the city that none of its other
  five districts covers. Fetcher: `scripts/kazakhstan/`.
- [kyrgyzstan](scripts/kyrgyzstan/README.md) — three levels (oblast, rayon/city,
  aiyl aimak/town) on the units of the 2024-25 reform, which halved the aiyl
  aimaks and enlarged Bishkek, Osh and Jalal-Abad (now Manas). Populations are
  the NSC's village-level workbook for the start of 2026, with 2025 and 2024
  from Wayback copies of the same file. Aiyl aimak register figures are scaled
  to the NSC rayon totals, so every level sums exactly. COD's 2018 polygons are
  regrouped onto the new units by matching 2024 villages to 2026 villages by
  name, with GeoNames points and border-plus-growth for the rest; that rule
  reproduced Bishkek's published annexation list. The estimate runs off 2025 to
  2026 on identical units; 2024 is history only. Bare mountain land outside any
  aiyl aimak shows as zero. Licence CC BY-NC-SA 4.0. Fetcher:
  `scripts/kyrgyzstan/`.
- [nepal](scripts/nepal/README.md) — three levels (province, district, palika)
  on OCHA COD-AB boundaries, with the 22 national-park polygons dropped from the
  palika level because the census counts nobody in them. 2021 is the census
  count by palika, matched to the boundaries by name within each district. 2026
  and 2031 are NSO's own projection from that census, which NSO publishes for
  every palika through the API behind its results site, so the current-year
  estimate is NSO's figure. Both sources keep the institutional population
  (barracks, prisons, monasteries; 0.8%) at district level only, and it is
  spread over each district's palikas pro rata, so every district and province
  matches NSO exactly in every year. The projection carries 2016-2021 migration
  forward, so fast-emptying hill palikas keep emptying. Fetcher:
  `scripts/nepal/fetch.py`.
- [pakistan](scripts/pakistan/README.md) — four levels (province/territory,
  district, tehsil, and tehsil with the 155 over 500,000 split into 550 parts) on the
  2023 census's own units. Level 4 is built like India's from the 2023 census's own
  village and town counts (PBS Tables 31 and 2), villages placed by name on GeoNames and
  OSM, towns grown on GHSL; `scripts/pakistan/level4.py` has the record. PBS's 2023 Table 1 prints
  every tehsil, taluka, sub-division and sub-tehsil with its 2023 count and its
  2017 count re-tabulated on the same unit, so both years are census counts on
  one boundary set and every province matches PBS's headline total (241.5
  million in 2023). Tehsil polygons are OpenStreetMap's 2023 tehsils, holes
  filled from OCHA's COD-AB. Where OSM and the census split a district
  differently, units are merged to the common piece rather than split:
  Balochistan sub-tehsils are folded into their tehsil, and Karachi's seven
  districts are one unit each at tehsil level, because its sub-divisions match
  no published lines. Azad Kashmir (32 tehsils) and Gilgit-Baltistan (10
  districts) come from their governments' reprints of the same two censuses, on
  COD's lines. Fetcher: `scripts/pakistan/`. Composition: mother tongue from
  2023 census Table 11 at tehsil level for the four provinces and Islamabad,
  joined by census unit through the same crosswalk as the population
  (`scripts/pakistan/language.py`). Table 11 leaves out the 1.04 million
  counted by head only, most of them in Quetta, Islamabad and Rawalpindi.
  Gilgit-Baltistan and Azad Kashmir are not in Table 11 and draw no pie
  (languagedots' models of them are behind `MODELLED_NORTH`, off).
- [russia](scripts/russia/README.md) — two levels (federal subject, municipal
  district / okrug) on OpenStreetMap's municipal boundaries of October 2026,
  with Moscow's 12 administrative okrugs and St Petersburg's 18 districts
  standing in for their small intra-city municipalities. Populations are
  Rosstat's municipal tables for 1 January 2024 and 2025, fetched through the
  Wayback Machine because rosstat.gov.ru fails TLS; 2024 is carried onto the
  2025 units by name, since about 190 districts became okrugs or merged that
  year. OSM is a year newer than the table, so 24 polygons hold two or three
  Rosstat units, mostly Krasnoyarsk towns folded into their districts in 2025,
  and Nizhny Novgorod includes Kstovsky. Subjects are the sum of their units and
  match Rosstat's subject rows; 2021 is the census, by subject. Internationally
  recognised borders: Crimea and Sevastopol are a switch in `fetch.py`, off by
  default. Fetcher: `scripts/russia/`. Composition: nationality (ethnic group)
  at both levels from the 2021 census by settlement (tochno.st, CC BY), carried
  onto today's municipalities by settlement coordinates; 11.6% "not stated",
  most of it in the big cities (`scripts/russia/ethnicity.py`).
- [srilanka](scripts/srilanka/README.md) — three levels (province, district,
  Divisional Secretariat division) on the 340 DS divisions of the 2024 census,
  drawn from the census department's own DS polygons on ArcGIS Online, with
  districts and provinces dissolved from them. 2024 is the census count by GN
  division summed to DS; 2012 is the 2012 census by DS division (Table A1 of the
  district reports), carried onto today's units by name. Nine DS divisions
  created since 2012 (five in Nuwara Eliya, three in Galle, Kaltota in
  Ratnapura) get their parent's 2012 count split by 2024 shares, so they show
  the parent's growth. Every district matches the census in both years. GN
  divisions (14,000) are not drawn: 2012 has no GN table, only printed maps.
  Fetcher: `scripts/srilanka/`.
- [tajikistan](scripts/tajikistan/README.md) — two levels (5 regions, 65 cities
  and districts), the units the Agency on Statistics publishes every year.
  Boundaries are OSM (Geofabrik, October 2026) with the current district names.
  Bokhtar, Khorugh and Istiqlol have no OSM boundary and are cut out of their
  districts from their built-up outlines, which for Bokhtar is too tight. Most
  cities include the rural district they absorbed, drawn with the old district
  outline. Populations are the 1 January bulletin for 2021-2025, read from the
  PDFs' text layer, with two typos fixed. 2010 and 2020 are census counts, left
  out for Dushanbe and Rudaki because part of Rudaki went to Dushanbe after the
  2020 census. Dushanbe is one unit. Every region and the national total match
  the bulletin within rounding. Fetcher: `scripts/tajikistan/`.
- [turkmenistan](scripts/turkmenistan/README.md) — two levels (5 velayats,
  Ashgabat and Arkadag; 53 etraps and cities) on OpenStreetMap's October 2026
  map, which already has the five etraps created since the census. 2022 is the
  census (17 December 2022, 7,057,841), read settlement by settlement from
  section 1's tables and carried onto today's etraps by placing each of its
  1,810 towns and villages on the OSM village of the same name; 3.7% of people,
  in settlements OSM lacks, are spread by Kontur. Every velayat matches the
  census. No figure by velayat or etrap has been published since, so 2026 is
  the census times the UN's national growth (WPP 2024, +6.1%), the same for
  every unit: the estimate keeps the census's proportions. Arkadag had 567
  people at the census and its figure is far too low. Fetcher:
  `scripts/turkmenistan/`.
- [uzbekistan](scripts/uzbekistan/README.md) — two levels (14 regions, 199
  districts and cities) on OCHA COD-AB 2018b boundaries, joined to the
  Statistics Committee's SIAT district series (permanent population, 1 January,
  2011–2026) by SOATO code. Seven newer districts and the 2020–23 transfers
  between units are handed back to the 2018 polygons, so Tashkent city is its
  2018 extent and reads about 132,000 below its census figure. Each region's
  districts are scaled in every year by the 2026 census/SIAT ratio
  (`CENSUS_LEVEL` in `fetch.py`), so the level is the census's and the trend
  SIAT's; Tashkent region alone is 1.19x, and its suburbs probably carry more
  of that than the flat factor gives them. COD's city polygons are small and
  often a few km off the town, so click a city together with its district.
  Fetcher: `scripts/uzbekistan/`.

## Splitting a big unit without small-area counts

For a city or district too big to leave whole when the census has no counts
below it that can be drawn. India's level 4 does all three; `scripts/india/level4.py`
has the code (`town_pieces`, `cap_density`) and the record. Best first:

1. **Census small areas on a map of the same date.** Census wards or villages
   with counts, placed on a ward map whose numbering is checked against the
   census (totals per group, names in the right place, neighbours alike).
   A later map with the same number of wards is not enough on its own.
2. **A later delimitation drawn on that census.** Election wards drawn soon
   after a census are usually built to equal population from its counts, so
   each ward gets an equal share of the total. Only if the map's outer limit
   is the city's limit at census time (compare areas). India: Pune's 2012
   prabhags, Ahmedabad's 2015 wards (`EQUAL_WARDS`).
3. **GHSL inside the unit's outline.** Keep the census total and use GHSL
   (1 km, 2025) only to spread it. GHSL piles people into its densest cells
   (Surat 300k/km²), so cap each cell at the densest real small area you know
   (India: 100k/km², `GHSL_CAP`) and spread the rest in proportion.

Group the pieces into parts by recursive bisection at the population median
and draw part outlines as Voronoi cells of sample points; name parts by ward
numbers or by direction from the centre. Before trusting any of this, check
the unit's outline is the right size: SHRUG drew Bengaluru, Pune and
Vijayawada far too small. `scripts/audit_ghsl.py` lists suspects per country.

## Adding a country

1. Write a fetcher at `scripts/<id>/fetch.py` that produces `data/<id>/population.csv` with columns `code,level,year,pop` (code = the boundary file's unit code as a string, level = 1/2/3...). Each unit needs at least two years, since the estimate is a line through the last two.
2. Add boundaries under `data/<id>/boundaries/` or reuse an existing path.
3. Describe them in `scripts/<id>/boundaries.json`, keyed by level, with the
   same fields as the built-in `SHAPEFILES` entries in `build_country.py`
   (`candidates` relative to the repo root, `code_col`, `name_col`,
   `parent_col`, `group_col`, and optionally `extra_cols`, `simplify`,
   `split_by`). China, India and Indonesia predate this and still live in
   `SHAPEFILES`. `code_col` may be a list of columns joined to form the code.
4. Create `countries/<id>/meta.json` with view config.
5. Run `python scripts/build_country.py <id>`.
6. Add the country to `countries.json`.

> Geo scripts (`build_country.py`, the fetchers) need a working
> geopandas/shapely stack. On this machine, run them with `C:\Python39\python.exe`
> — the project venv is broken for geo work.

## Accuracy target (Anita)

The county-level figure is the one that has to be right: "almost always within 10%". That is the
~1 M scale she assembles regions from. The 2010 column is context, not arithmetic: keep it (growing or
shrinking is useful to see) but spend no work improving it. The viewer's estimate is a straight line
through 2020 and 2024 only (`estimate()` in `viewer.js`); 2010 fills the history table and raises
two warning flags, nothing else. So rank helper1m work by its effect on the 2020 county figure; fix
matching, back-casting and ratio bugs that serve 2010 when they are cheap or corrupt something else.
The ASPECT grid error that does move the 2020 county figure: memory reference_aspect_china_grid.

## Notes moved from agent memory (2026-11-30)

Kept as written; some of it overlaps the sections above, and where they differ the sections above are newer.

**Nine countries added 2026-10-02** by parallel agents, one per country: afghanistan, bangladesh, kazakhstan, kyrgyzstan, nepal, pakistan, russia, tajikistan, uzbekistan. Each keeps its own `scripts/<id>/boundaries.json` (build_country.py loads it for countries not in its SHAPEFILES dict) and a `scripts/<id>/README.md` that is the full record. The shared agent brief was a scratchpad file; its rules are summarised in helper1m/README.md "Adding a country". Many raw inputs came from religiondots/data (read only). OSM boundaries replaced stale COD files for Kazakhstan, Tajikistan, Pakistan tehsils and Russia. Open questions she was asked that day: Crimea switch (Russia, off), AJK/GB kept (Pakistan), NSIA vs COD-PS (Afghanistan, NSIA default), Uzbekistan census scaling (on) and an OSM boundary swap, splitting Bangladesh city corporations, Shymkent one unit, Bokhtar separate. See feedback_no_identity_in_requests. Russia got nationality pies on 2026-10-03 (`scripts/russia/ethnicity.py`, 82 groups, both levels); see reference_russia_ethnicity_settlements.

**Pakistan level 4 (2026-11-29, her ask: split tehsils over 500k "like India")**: 155 units into 549 parts from the 2023 census's own village and town counts (reference_pbs_2023_village_counts); record in `scripts/pakistan/level4.py` docstring and its README. Same session: `asia1m/redraw_adm.py` (targets `india`, `pakistan`; `--units` for another helper1m level) made `asia1m/pk_adm.png`, the adm layer with Pakistan's lines (which were COD pak_admin2 districts, not tehsils) swapped for helper1m level 3, for her to paste.

**Splitting units: read `helper1m/SPLITTING.md` first** (method, mistakes, checks; `scripts/split_check.py`). Done that way 2026-11-29/30: Afghanistan level 3 (Kabul by NSIA's nahia counts on OSM nahias, `scripts/afghanistan/level3.py`), Iran level 4 (15 districts over 700k by census zones = municipal regions on OSM, `scripts/iran/level4.py`). She was annoyed (2026-11-29) that she found Pakistan's next problem herself twice: run the whole-country check before reporting a fix.

**Indonesia** — user decided it wasn't worth the effort and built that map manually instead (the BPS site was too unfriendly). Don't invest more there.

**India** (active, started 2026-05) — no post-2011 census exists (next census reference date 1 Mar 2027). Source: IIPS report "Projection of District-Level Annual Population 2012–2031" (Dhar 2022), downloaded to `maps/data/asia1m/FULL_REPORT_WITH_FINAL_TABLES.pdf`. **Table 8** (pp. 31–43) = district total population by sex for 2011/2016/2021/2026/2031, 640 districts; the `S.N.` column = Census 2011 all-India district code (join key). Plan: adm2 from Table 8, adm1 = sum by state, adm3 = proportional downscale of 2011 census PCA subdistrict counts by each district's growth ratio.

2011 boundary vintage confirmed (user chose it over current 2023 boundaries — citypopulation.de uses current shapes, so it does not match). All boundaries (state/district/subdistrict) from SHRUG 2.1 open polygons (devdatalab.org/shrug_download) — one source so the levels nest cleanly; files `state.shp`/`district.shp`/`subdistrict.shp`, keyed by `pc11_state_id`/`pc11_district_id`/`pc11_subdistrict_id`. Join to IIPS Table 8 on (state code, within-state district code). `asia1m/generateIndia.py` renders these onto the asia1m canvas (projection copied verbatim from `generateAsia.py`) as per-layer PNGs for tracing in Aseprite.

Env: the map/geo scripts (`generateAsia.py`, `generateIndia.py`, the India fetcher) run on `C:\Python39\python.exe` — it has working geopandas/cartopy/rasterio. The maps venv was repaired on 2026-10-08 and now imports geopandas, pyproj, shapely and rasterio as well. PyMuPDF (`fitz`) was pip-installed `--user` into Python39.

India is fully built in helper1m — all three levels live in the viewer. `helper1m/scripts/india/fetch.py` extracts Table 8 → `helper1m/data/india/population.csv` (35 states, 640 districts, ~5970 subdistricts; years 2011/2016/2021/2026/2031; codes = SHRUG `pc11_s_id`/`pc11_d_id`, subdistrict code = `pc11_d_id`+`pc11_sd_id` composite). Table 8 quirks handled: its S.N. is a re-sequenced counter (not the census code); it uses a 37-state layout splitting Telangana from AP and Ladakh from J&K — so fetch.py joins Table 8→Table 4 on (census state, district name). adm3 = subdistricts proportionally downscaled from their 2011 census share of the district (source: SHRUG PC11 subdistrict weights CSV, `subdist_pc11_pop_area_key.csv`). `build_country.py` gained geometry simplification (`SIMPLIFY_TOL`) and composite `code_col` (list) support.

**India mother-tongue pies, 2026-10-02.** `countries/india/composition.json` from Census 2011 C-16 at all three levels (sub-district is native, see reference_india_census_geo). 152 groups: a mother tongue gets a colour at 1M speakers nationally or 30% of a sub-district with 10k there; leftovers fold into "Other <language>" or the language's biggest group. Palette `scripts/india/language_colors.csv` is hand-editable, the script only appends. The 99999 town units are placed on the sub-districts their towns stand in (religiondots' in_towns.csv + SHRUG village polygons), and since 2026-10-17 helper1m's level-3 *population* does the same (fetch.py `place_towns`; she spotted Haldia at 119k, now 331k; 212 blocks moved >10%, change list `helper1m/india_town_fix_changes.csv`). Still unmeasured: every block grows at its district's rate since 2011, so fast city-edge blocks read low. Kontur r6 share check done the same day: too noisy at block level to measure that (it would move 94M people, and contradicts the census where growth can't explain it, e.g. Dindori/Shahpura reversed); SHRUG village shapes do nest in their own sub-districts; some city shapes are far too small (Vijayawada (Urban) 7 km² for 1.0M), so counts are right but the drawn shape isn't. **India level 4 (2026-10-17)**, `scripts/india/level4.py` (docstring = record): level 3 with 26 of the 30 sub-districts over 2M split into 142 parts from Census 2011 PCA TV ward/village rows, outlines rough Voronoi cells (she said rough shapes or even dots are fine; populations must be census). Ahmedabad, Surat, Pune City, Nagpur left whole (no 2011 ward map); ~19 cities split off their tehsil but not by ward. See reference-india-census-wards. **2026-10-25: her call, SPLIT_OVER 2M -> 750k, PART_MAX 0.8M -> 0.5M** (she wanted UP's ~1M tehsils split): 252 of 265 units split into 776 parts; PCA TV workbooks for all 175 needed districts now on disk, fetched by `scripts/india/fetch_pca_tv.py` (idno PC11_PCA-TV-<ss><dd>, dd = district's rank within its state, skipping SHRUG's placeholder district 000). Big cities without a 2011 ward map (Kanpur, Agra, Varanasi...) are still one part each. **2026-10-31/11-02, she spotted Bengaluru then Pune:** SHRUG's city polygons can be far smaller than the 2011 corporation (BBMP 488 of 708 km², PMC 88 of 243, PCMC 84 of 171), which put city area in rural taluks and squeezed city people into slivers. level4.py `TOWN_OUTLINES` now draws those towns (plus Vadodara) from DataMeet ward maps, carving the area from sibling sub-districts; level 3 reads the fixed outlines from `data/india/level3.gpkg`. Other ward-mapped cities were checked and left. 2026-11-02 audit (`scripts/audit_ghsl.py`, GHSL 2025 as a suspect list only, since GHSL has its own boundary errors): Delhi's 27 tehsils redrawn from the 2007 ward map by census membership (level4.py REDRAW; level 2 via data/india/level2.gpkg). Vijayawada left (her call). Pakistan city tehsils (Peshawar, Karachi West/Malir, Qasimabad, Mirpur Khas, Chaman City) left unfixed for want of a source line, recorded in its README; Peshawar could be rebuilt from the HDX 2017 UC map plus ECP council lists, which ecp.gov.pk blocks to scripts (she'd fetch them). **Later 2026-11-02, her ask "any city over a million should at least be attempted":** every town over 0.75M without census-ward maps is now split too (level4.py `town_pieces`): Pune and Ahmedabad by equal shares over 2012/2015 delimitation wards drawn on the 2011 census (`EQUAL_WARDS`), the rest (~50 towns) by GHSL 1 km cells capped at 100k/km² (`GHSL_CAP`; GHSL put 300k/km² in Surat). All 265 units split, only Mumbai's P/N ward >1M. Vijayawada still ~150k/km² from its too-small SHRUG polygon. Fixed the same day: Russia's translit table mapped х→k, ц→h, ы→t ("Rtbinsk"). Audit of the other 13 countries in late October: no India-style drop-and-renormalise anywhere; China's 2024 year grows every township at its province's rate, so capitals read 5-9% low (Wuhan 12.6M vs 13.8M); fix would be per-prefecture bulletin ratios raked to province, not done.

**China** (built 2026-09-11, live in the viewer) — four levels down to township: 31 provinces / 365 prefectures / 2,861 counties / 43,655 townships. All four dissolve out of one file, `data/asia1m/china/xiangzhen.shp` (already in the repo, dated April 2018, EPSG:4326), which carries only Chinese names for the four levels — no codes, no population. So the levels nest exactly. Codes are synthetic positional strings (2/4/6/9 digits, each a prefix of the next); `name_cn` keeps the real key. Latin names via pypinyin + an English division word (`scripts/china/names.py`). Vintage ~2016-18: Sichuan still has 4,754 townships, pre the 2019-20 merger.

Two things worth remembering about the shape of the errors. Below province level the raw recovery is off in **matched pairs** — an urban core district short, its neighbouring rural county long by about the same — because those districts annexed populated fringe after 2018 and the grid puts people where they physically live. That is boundary vintage, not a bug, and it does not affect province totals. Separately, Anhui and Sichuan were 4.5% and 3.4% over, and that excess is in ASPECT itself: summing the same grid over the independent OCHA 2020 province outlines puts Anhui 4.8% over too. Checking against a second, independent boundary set is what settled it.

Years are 2010 / 2020 / 2024. The 2024 column exists because the viewer extrapolates from the last two years: on 2010 and 2020 alone it projected a decade of growth forward to 1,456 M for 2026, while China peaked around 2021 and was 1,405 M at end-2025, so every assembled region read ~3.6% high. It comes from provincial year-end population in the China Statistical Yearbook — see reference_nbs_yearbook_tables. No township data exists after 2020, so the recent rate is uniform within each province; the 2010-2020 step is the one carrying real local detail. The boundaries are `xiangzhen.shp`, which is also what asia1m's own China base map was drawn from (commit 6117dd2 → `asiadiv2xchina.png`), so the two match.

**Composition pies, 2026-09-16 (her call to move them here from chinaethnicity).** A country may ship `countries/<id>/composition.json`, declared in meta.json; the viewer draws one pie per unit of the selected level over its shape, sized by the unit's own population, and appends the top groups to the existing hover tooltip. A level the file has nothing for draws nothing (China: province/prefecture/county, not township). Sidebar panel = checkbox + size slider + clickable group list (hiding a group renormalises the pies), saved per country. Pies are on a canvas over the map, `#comp-canvas`, since MapLibre has no wedge. China's file is built by `scripts/china/ethnicity.py` from project_chinaethnicity: it labels every ASPECT cell with the helper1m county it falls in and splits each census county's counts by the grid population of each piece, **not by county name** — the 2018 and 2025 boundary vintages disagree about where urban districts end. Level 2 and 1 sum up through `parent_code`. Only Sansha comes out with no data. Note the two population accountings differ where the census counts a development zone apart from its district (helper1m Kashgar 738k, census county 479k), which is why the pie is sized from helper1m's number and the tooltip shows percentages.

`build_country.py` gained `split_by`, which writes a level as one geojson per adm1 region (China's townships are 92 MB across 31 files, Sichuan the largest at 7 MB), plus per-level `simplify` and coordinate rounding. `viewer.js` loads a split level for the ticked adm1 regions on screen, on map idle. The old cap of 4 regions was removed 2026-10-03 at her request: show everything, and she unticks regions if it lags. It also persists country / level / ticked regions / camera per country in `localStorage` under `helper1m:view` (basemap and fill opacity are global) — she works one province at a time and wants a refresh to land back there. Coarser borders are drawn in a thickness hierarchy, 2.2 / 1.3 / 0.8 over the working level's 0.4, and the density fill sits over the topographic basemap at a slider-controlled opacity rather than being hidden. The sidebar is drag-resizable (100-640 px, saved, a `.narrow` class below 200 px) because she wants it about a third of the old 320 px, and keys 1-4 switch level. Since 2026-09-13 it is on MapLibre 5, with a hover tooltip (name, name_cn, the parent chain walked through parent_code up to adm1, estimate) and a three-way basemap: Streets, Topo, and Elevation, a `color-relief` layer on AWS terrarium tiles whose blue-green-yellow-orange-red-white ramp (positioned anchors: red to white deliberately spans 45% of the range, because a scene's mountains are a long tail) is re-fitted to the elevations on screen — see reference_maplibre_color_relief.
