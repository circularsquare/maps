# T-3853: draft credits and licences for a downloaded copy

Trial E of [T-3853-plan.md](T-3853-plan.md), 2026-12-31. A reading of licence texts, not legal advice. Nothing was looked up online for it.
It joins the 12-30 licence audit ([lic-assets](licences-before-money/lic-assets.md), [lic-west](licences-before-money/lic-west.md),
[lic-asia](licences-before-money/lic-asia.md), [lic-transit](licences-before-money/lic-transit.md)), the
[data register](../docs/data-register.md), the about page, `NOTICE.md`, and the licence texts on this PC. Zone counts are from freeze
20261230-214916 (`source_counts.py` in the standalone scratch folder) unless marked "audit".

**Where a licence was read**: PC = its text is on this computer. Page = the audit opened the owner's page on 12-30. Weak = seen second
hand, or only in our own notes. Unknown = nobody has read it; the row says where to look.
**Credit lines** in "quotes" are the owner's own wording as the audit copied it. The rest are suggestions, because the licence only says what to
name. Copy the quoted ones from the owner's page once more before shipping.

## 1. What blocks a paid download, worst first
| # | What | Reaches | Why | Way out |
|---|---|---|---|---|
| 1 | China's population grid (ASPECT) | 716 zones, all of China | No licence stated for the data (Page). `NOTICE.md` and the about page say CC BY 4.0: that is the article's | Ask the authors, or county census counts |
| 2 | Satellite pictures, EOX 2024 | the satellite view | CC BY-NC-SA 4.0, non-commercial (Page). Streaming it in a paid app is the same problem | EOX 2016 layer (CC BY 4.0), or leave it out |
| 3 | EU regions (NUTS, EuroGeographics) | grouping of Europe's zones, 487 plan rows (audit); no shape ships | "the data will not be used for commercial purposes" (Page) | Regroup on open shapes, or ask EuroGeographics |
| 4 | Kyrgyzstan's census | 6 zones | CC BY-NC-SA 4.0 (Page) | GHSL alone, or UN figures |
| 5 | Real New York start | 1 start | NJ Transit: "not to be relied on for any commercial purposes" (Page). PATH: unknown. Our line bullets look like the MTA's, which need a licence | Rebuild from OpenStreetMap, own colours |
| 6 | Real London start | 1 start | National Rail times via aubin.app, "All Rights Reserved"; railwaydata.co.uk's terms unknown | Rebuild from OpenStreetMap |
| 7 | Unused car ownership layer (`nocar`) | 2,527 zones | About 15 sources, some with no licence; DHS terms unknown (403) | Drop it: the game doesn't read it |
| 8 | `snap.wav` | every copy | Pixabay account that re-posts others' sounds; first owner unknown | Swap it |
| 9 | Sao Paulo jobs (Metro survey 2017) | 1 zone | "License Not Specified" (Page) | The national jobs register, as in Brazil's other 177 zones |
| 10 | Monaco's people and jobs (IMSEE) | 1 zone (Nice) | "private use" only (Page). Two figures, low risk | An estimate |

**Block any download, free or paid** (the licence clashes with the ODbL we offer the data under):
- Nepal's district shapes, CC BY-SA 4.0: 15 zones (audit). Kyrgyzstan's, CC BY-SA 3.0: 5 zones (audit). Turkmenistan's, CC BY-SA 3.0: up to 9
  zones, pieces not counted. Oman, 1 piece: "Direct Permission" in a tweet, no terms. Way out: rebuild on OpenStreetMap or OCHA shapes.
- Real Paris start: its timetable is under the Licence Mobilites, not ODbL as we say. Sale is allowed, but the data must be kept fresh, which a fixed
  copy can't do. Way out: rebuild from OpenStreetMap.

**Stream only, never in the files**: Japan's GSI pictures (copying may need an application), EOX tiles in bulk (ask first).
**Real railway overlay** (online only at first, by the plan): before it ships, read the terms for Israel, Malaysia, Iran, Turkiye, the
ex-USSR tariff guide and the EU's RINF register, all unknown. The snapping files (`realgraph`) are OpenStreetMap only and are fine.

## 2. What any download must carry
1. The credits in section 3 inside the program, readable offline. Settings only links to the web page today.
2. The Open Database License text or link beside the data, and where to get the data: data.anita.garden and the public pipeline.
3. No copy protection on the data (ODbL 4.7), so no Steam DRM wrapper, or an equally easy unlocked copy elsewhere.
4. The AGPL text and a link to the source of that exact version, the desktop shell included. AGPL allows a sale. It doesn't sit with
   Valve's own code library unless every contributor agrees.
5. All licence texts of section 4 in one file, made at build time. None exists today.
6. A line saying the ODbL covers the database, and figures from the sources below stay under their own licences.

## 3. Credits, ready to edit (Paid = may ship in a paid download)

### Map and world data
| Source | Used for | Licence (read) | Paid | Credit line |
|---|---|---|---|---|
| OpenStreetMap | map, zones, rail, places, water, time zones | ODbL 1.0 (Page) | yes | © OpenStreetMap contributors, under the Open Database License. openstreetmap.org/copyright |
| OpenMapTiles, OpenFreeMap | street map files | BSD-3 code, CC BY 4.0 design (Page) | yes, from the weekly world file only | "© OpenMapTiles © OpenStreetMap contributors", both linked; OpenFreeMap optional |
| Positron map style | how the map looks | BSD-3 code, CC BY 4.0 and 3.0 design (Page) | yes, with the BSD text | **Missing today.** Map style adapted from Positron by CARTO, Stamen and Paul Norman (CC BY), via OpenMapTiles and OpenFreeMap |
| GHSL (EU Joint Research Centre) | people, buildings, city areas | CC BY 4.0 (Weak: AWS's page; the owner's was down) | yes | GHSL, © European Union 1995-2025, CC BY 4.0 |
| Kontur Population | long trips' world field | CC BY 4.0 (Weak). Look: Kontur's dataset page on data.humdata.org | likely | Kontur Population, CC BY 4.0 |
| GEDTM30 | ground for building costs | CC BY 4.0 (Page) | yes | GEDTM30, Ho and Hengl 2025, OpenGeoHub, CC BY 4.0, doi from zenodo.org/records/15689805 |
| Terrain Tiles on AWS | hill shading | mixed, none non-commercial (Page) | yes | About 12 source lines, not on this PC. Look: github.com/tilezen/joerd docs/attribution.md. A link will do online |
| geoBoundaries | gaps in outlines, zone plan | per country: public domain, CC0, ODbL, CC BY (Page); see section 1 | yes, but the four above | geoBoundaries, www.geoboundaries.org; Spain: Instituto Geografico Nacional, CC BY 4.0 |
| OCHA boundaries and population tables (HDX) | 535 zones in 14 countries | CC BY-IGO (Page) | yes | **Missing.** OCHA and [national source], CC BY 3.0 IGO, adapted |
| EuroGeographics | Europe's zone grouping | non-commercial (Page) | no | "© EuroGeographics for the administrative boundaries" |
| Wikidata, OurAirports, Natural Earth | attractions, students, names; airports; countries, lakes | CC0; public domain; public domain (Page) | yes | none asked |
| World Bank WDI, SPID; ILO estimates | incomes, jobs, students, beds | CC BY 4.0 (Page) | yes | World Bank, World Development Indicators and Subnational Poverty and Inequality Database, CC BY 4.0; **missing:** ILO modelled estimates |
| Maddison Project 2023 | incomes | CC BY 4.0 (Page) | yes | Maddison Project Database 2023, Bolt and van Zanden (2024), CC BY 4.0 |
| UNESCO UIS | students in Nepal, Trinidad and the Caymans | none stated (Page) | unclear, 3 figures | UNESCO Institute for Statistics |
| Eurostat | incomes, work at home | reuse with source (Page) | yes | "Source: Eurostat, [dataset link], [access date]", modified |
| `holidays` for Python | public holidays | MIT (PC) | yes | holidays, © Vacanza Team, dr-prodigy, ryanssdev, MIT |

### National statistics
| Country | Licence (read) | Paid | Credit line |
|---|---|---|---|
| United States: Census, LODES, ACS, NCES, IPEDS, FAA, BTS, BEA | US government work (NCES, BEA Page; rest by status) | yes | U.S. Census Bureau; U.S. Department of Education, Institute of Education Sciences; FAA; BTS; Source: U.S. Bureau of Economic Analysis |
| Canada | Statistics Canada Open Licence (Page); Ontario's unknown (ontario.ca, 403) | yes; Ontario likely | "Adapted from Statistics Canada, [product], [date]. This does not constitute an endorsement by Statistics Canada of this product." Contains information licensed under the Open Government Licence - Ontario |
| United Kingdom | OGL v3 (Page for ONS and Nomis) | yes | Source: Office for National Statistics licensed under the Open Government Licence v.3.0. Contains OS data © Crown copyright and database right 2025. GIAS, National Records of Scotland, NISRA |
| France | Licence Ouverte 2.0 (Page) | yes | Source: Insee, [update date]; geo.api.gouv.fr |
| Germany | dl-de/by-2-0 (Page for BKG; Zensus Weak); commuters unknown (pendleratlas.statistikportal.de) | yes; commuters likely | "© BKG (year) dl-de/by-2-0, Datenquellen: [link]", changed; © Statistisches Bundesamt, Zensus 2022; Statistische Aemter der Laender |
| Japan | Government Standard Terms 2.0, CC BY 4.0, Public Data License 1.0 (Page) | yes | "Created by editing the [survey] ([ministry])", e-Stat; National Land Numerical Information (MLIT), processed |
| Brazil | open by Decree 8.777 (Page) | yes, but Sao Paulo | Fonte: IBGE; Fonte: MTE, RAIS 2025 (PDET) |
| Mexico | INEGI free use (Page) | yes | **Missing.** "Fuente: INEGI, [product]", transformed |
| Colombia | reuse with source, sale not mentioned (Page) | likely | **Missing.** "Fuente: Departamento Administrativo Nacional de Estadistica: www.dane.gov.co" |
| Australia, New Zealand | CC BY 4.0 (Weak). Look: abs.gov.au copyright page, census.govt.nz/copyright | yes | Based on Australian Bureau of Statistics data; **missing:** Stats NZ. Both have a fixed form nobody has copied yet |
| Israel, Palestine | CBS licence, CC BY 4.0 (Page) | yes | **Missing.** "The Central Bureau of Statistics (CBS), [file], [date of access], available online: [link] ... according to the CBS license at the website [link]"; PCBS, CC BY 4.0 |
| Hong Kong, Singapore, Taiwan | open data licences (Page) | yes | **Missing.** Planning Department and DATA.GOV.HK; "Contains information from {dataset} accessed on {date}", Singapore Open Data Licence; Taiwan: agency, year, licence link |
| Russia, Uzbekistan | CC BY 4.0 (Page; Uzbekistan's badge says BY-SA) | yes | **Missing.** Rosstat, processed by Esli byt tochnym, 2025, doi 10.48612/tochno/allsettlements; www.stat.uz |
| Indonesia, Philippines | US Census Bureau on HDX, CC BY (Page) | yes | **Missing.** U.S. Census Bureau, via HDX |
| City Population: 11 countries, 377 zones (Vietnam 93, Egypt 73, Thailand 67, Iraq 38, Uzbekistan 36, Peru 26, Korea 24, others) | CC BY 3.0 (Page), but the first owners' rights remain | likely, but Kyrgyzstan | **Missing.** "Thomas Brinkhoff: City Population, http://www.citypopulation.de", linked, and each national office |
| China: county panel, bureau bulletins, Shanghai | MIT for the panel (Page); bureaus: facts with source | yes for the panel; others likely | National Bureau of Statistics; Shanghai Municipal Statistics Bureau; leiii/census (MIT) |
| Turkiye, Korea, India, Pakistan, Nepal, Iran, Kuwait, Azerbaijan, Lebanon | reuse with source, or unknown. Look: each office's terms page, listed in lic-west and lic-asia | likely, as published counts | name each office and year; Kuwait: keep CSB's copyright notice |

### Real network starts (the other 57 are OpenStreetMap only and fine)
| Start | Licence (read) | Paid | Credit line |
|---|---|---|---|
| Toronto | OGL Toronto; OGL Ontario - Metrolinx (Page). GO's own site has a second, stricter text | yes, under the first | Contains information licensed under the Open Government Licence - Toronto. "Contains information licensed under the Open Government Licence - Ontario - Metrolinx." |
| Seoul | no limits on use (Page) | yes | none asked; Seoul Metro, KRIC |
| Tokyo | e-Stat terms, CC BY 4.0 (Page) | yes | "Created by editing the 2015 Metropolitan Transportation Census (MLIT)"; National Land Numerical Information N02, edited |
| New York, London, Paris | see section 1 | no, no, not as it is | only if they stay: MTA, NJ Transit, PATH with "not affiliated"; "Powered by TfL Open Data", Network Rail (OGL v3); Ile-de-France Mobilites, Licence Mobilites |

### Fonts, pictures, sounds
| What | Licence (read) | Paid | Credit line |
|---|---|---|---|
| Zen Maru Gothic, Huninn, Noto Sans, Nunito, Parastoo, Hanzi Round | SIL OFL 1.1 (PC, `app/public/fonts/OFL-*.txt`) | yes, not sold alone | ship the six texts. **Parastoo is missing** from the about page and `NOTICE.md` |
| Flags | flag-icons, circle-flags MIT (PC); 54 Wikimedia files public domain or CC0 (Page); some drawn here | yes | © 2013 Panayiotis Lipiridis; © 2026 HatScripts; ship both texts |
| `marimba.wav`, `rising.wav` | CC0; ours, made from it (Page) | yes | none asked; Jaymanbeats, Freesound |
| `pop.wav`, `knock.wav`, `construct.wav` (`snap.wav`: section 1) | Pixabay Content Licence (Page), item pages not recorded | yes, inside the game | optional: Universfield, rohhsadotcom, freesounds-4u, Pixabay |
| Satellite view | EOX no (section 1); GSI stream only; USGS public domain (Page) | USGS only | "Map services and data available from U.S. Geological Survey, National Geospatial Program." |

## 4. Libraries (all may be sold; each asks for its text to travel along)
- **36 npm packages** in the shipped build, texts in `app/node_modules/*/LICENSE*` (PC). BSD-3: maplibre-gl (its file also covers Mapbox), pmtiles,
  pbf, @mapbox/vector-tile, intl-messageformat. BSD-2: @mapbox/tiny-sdf, @mapbox/unitbezier. ISC: earcut, kdbush, potpack, quickselect,
  tinyqueue, @mapbox/point-geometry, @maplibre/geojson-vt, @maplibre/maplibre-gl-style-spec. MIT and Zlib: pako. MIT or Apache-2.0:
  @maplibre/mlt. MIT: preact, @preact/signals and the other 17.
  pmtiles ships no licence file (its package.json says BSD-3; copy the text from its repository). murmurhash-js has its text in its README.
- **26 Rust crates** in `sim/Cargo.lock`, texts in the cargo registry (PC): 23 MIT or Apache-2.0, memchr (MIT or Unlicense), zmij (MIT),
  unicode-ident (adds Unicode-3.0). Rust's own library: `share/doc/rust/COPYRIGHT-library.html` in the toolchain (PC).
- **Mapbox RTL text plugin**: BSD, © 2017 Mapbox, text in `app/public/rtl` (PC).
- **Electron and the Chrome inside it**: unknown, not on this PC. Look: the licence files inside the Electron zip, once downloaded.

## 5. Wrong in today's credits
`NOTICE.md` and the about page: ASPECT "CC BY 4.0" (article only); Paris "ODbL" (Licence Mobilites); EOX's address and wording (now
cloudless.eox.at); the "Missing" rows above. `NOTICE.md` also says four sounds (six) and that EU region shapes are in the data (none are).
