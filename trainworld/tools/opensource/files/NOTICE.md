# Notices

What the code, the data and the bundled files are licensed under, and what they came from.

## The code

The game's code (TypeScript, Rust and Python in this repository) is licensed under the GNU Affero General Public
License version 3, see `LICENSE`. Copyright (c) 2026 Anita Chen.

The licence covers the code. It does not cover:

- the name "trainsworld" and the logo and preview picture (`trainworld/app/public/favicon.svg`, `preview.png`)
- the six sounds. Three are Pixabay Content Licence files: cork pop by Universfield, wood knock by rohhsadotcom and
  magazine insert by freesounds-4u. Two are CC0: "Finger snap (recording)" by banan_ on Freesound
  (https://freesound.org/people/banan_/sounds/387082/) and one by Jaymanbeats on Freesound. The sixth was made from
  the one by Jaymanbeats. They are not in this repository. The game plays without them.
- the privacy page, the terms page, the Ko-fi and Discord links and the credits links. They name the site and its
  owner. If you host a fork, replace them with your own.

## The game's data

The game reads about 6 GB of data (city packs, terrain, outlines, real rail networks) that is not in this repository.
The dev server fetches what it needs from https://data.anita.garden/trainworld/. It is built by the scripts in
`trainworld/pipeline/` from the sources below, and it is offered under the Open Database License (ODbL), the licence
of the OpenStreetMap data inside it: https://opendatacommons.org/licenses/odbl/1-0/. It is not under the code licence.
Keep the credits below with any copy of it.

The JSON and CSV files inside this repository that hold data (for example `trainworld/app/src/game/*.json` and
`trainworld/pipeline/*.json`, `*.csv`) are made from the same sources and are under the ODbL as well, each with the
credit of its source below. `trainworld/docs/data-register.md` lists, country by country, what each one is made from.
Note references in the docs, such as `notes/T-1234.md`, point to working notes that are not published.

All data was adapted for this game. Credits as shown on the game's about page:

- Map data (c) OpenStreetMap contributors, under the Open Database License. https://www.openstreetmap.org/copyright
- Basemap (c) OpenMapTiles, served by OpenFreeMap. Rail lines from OpenStreetMap and national rail registers.
- Map style adapted from Positron by CARTO, Stamen and Paul Norman (CC BY), via OpenMapTiles and OpenFreeMap.
  https://raw.githubusercontent.com/openmaptiles/positron-gl-style/master/LICENSE.md
- (c) EuroGeographics for the administrative boundaries.
- Population and built-up areas from GHSL, (c) European Union 1995-2025, and Kontur Population (CC BY 4.0).
- Boundaries from geoBoundaries (Spain's from the Instituto Geografico Nacional, CC BY 4.0), Natural Earth and the
  Office for National Statistics. Contains OS data (c) Crown copyright and database right 2025.
- Boundaries in Azerbaijan, Bhutan, Cambodia, Colombia, Egypt, Iran, Laos, Nepal, Pakistan, Peru, Qatar and Turkiye
  from OCHA, via the Humanitarian Data Exchange (CC BY 3.0 IGO, https://creativecommons.org/licenses/by/3.0/igo/).
  Population tables from the same place for Bhutan (National Statistics Bureau), Colombia (DANE), Iran
  (Statistical Centre of Iran), Laos (Lao Statistics Bureau) and Turkiye (TurkStat). Boundaries in Lebanon and
  Palestine and population estimates for Lebanon, also from OCHA.
- Contains public sector information licensed under the Open Government Licence v3.0 (ONS, Nomis, Department for
  Education, National Records of Scotland, NISRA) and the Open Government Licence (Ontario).
- Contains information licensed under the Open Government Licence - Toronto. Toronto timetables from the Toronto
  Transit Commission, GO Transit and UP Express (Metrolinx).
- Powered by TfL Open Data. Contains Network Rail Infrastructure Limited data, used under the Open Government Licence
  v3.0. Great Britain National Rail timetables via aubin.app.
- Adapted from Statistics Canada, 2021 Census. This does not constitute an endorsement by Statistics Canada of this
  product.
- Australian Bureau of Statistics, 2021 Census and statistical areas (CC BY 4.0).
- Stats NZ, 2023 Census, statistical areas and 2025 employee counts (CC BY 4.0).
- US Census Bureau, NCES, FAA and the Bureau of Transportation Statistics.
- Population of Indonesia and the Philippines from US Census Bureau tables, via the Humanitarian Data Exchange
  (CC BY).
- New York subway, LIRR and Metro-North timetables from MTA open data, NJ Transit rail timetables, and PATH
  timetables from the Port Authority of New York and New Jersey. The game is not affiliated with or endorsed by the
  MTA, NJ Transit or the Port Authority.
- Paris timetables (c) Ile-de-France Mobilites. Contient des informations d'Ile-de-France Mobilites,
  presentement mises a disposition aux conditions de la Licence Mobilites.
  https://transport.data.gouv.fr/datasets/horaires-prevus-sur-les-lignes-de-transport-en-commun-dile-de-france-gtfs-datahub
  https://cloud.fabmob.io/s/eYWWJBdM3fQiFNm
- China township populations from the ASPECT population grid (Ju et al. 2025, Scientific Data).
- INSEE and geo.api.gouv.fr (Licence Ouverte 2.0). (c) Statistisches Bundesamt (Destatis), Zensus 2022. (c) BKG 2025,
  dl-de/by-2-0. Pendleratlas of the statistical offices of the Federation and the Laender.
- Processed from Japan's 2020 census and 2021 economic census (Statistics Bureau of Japan, e-Stat) and National Land
  Numerical Information (MLIT).
- IBGE. Metro de Sao Paulo origin and destination survey 2017. Ministry of the Interior and Safety (Korea). Census of
  India 2011. Shanghai Municipal Statistics Bureau.
- Fuente: INEGI, Censo de Poblacion y Vivienda 2020, Marco Geoestadistico 2020 and DENUE 2026.
- Fuente: Departamento Administrativo Nacional de Estadistica: www.dane.gov.co
- The Central Bureau of Statistics (CBS), Selected Data by Localities and Statistical Areas, 2022 Census
  (7 September 2026), available online: https://data.gov.il/dataset/3bd97fde-6cc3-456d-ab63-1caad16b2b6a,
  according to the CBS license at the website https://www.cbs.gov.il/en/Pages/Enduser-license.aspx
- Palestinian Central Bureau of Statistics, 2025 population estimates (CC BY 4.0).
- Hong Kong jobs from the 2021-based Territorial Population and Employment Data Matrix, by the Planning Department
  of the Government of the Hong Kong SAR, via DATA.GOV.HK.
- Contains information from Employed Residents Aged 15 Years and Over by Planning Area of Workplace, Usual Mode of
  Transport to Work and Planning Region of Residence (Census of Population 2020) accessed on 24 December 2026, from
  the Singapore Department of Statistics, under the Singapore Open Data Licence.
  https://data.gov.sg/datasets/d_5b38192e9c6f8d2c5f38c70939c76e71/view
  https://data.gov.sg/open-data-licence
- Taiwan figures from the Directorate-General of Budget, Accounting and Statistics, the Ministry of the Interior
  and the Ministry of Education, 2023 and 2024.
- Russia's 2021 census from Rosstat, processed by Esli byt tochnym, 2025, doi 10.48612/tochno/allsettlements
  (CC BY 4.0).
- District populations from Thomas Brinkhoff: City Population, http://www.citypopulation.de (CC BY 3.0). First
  published by the National Institute of Statistics (Cambodia), CAPMAS (Egypt), the Central Statistical
  Organization (Iraq), Statistics Korea, the National Statistical Committee (Kyrgyzstan), the High Commission for
  Planning (Morocco), INEI (Peru), the Planning and Statistics Authority (Qatar), the National Statistical Office
  (Thailand), the Statistics Agency of Uzbekistan (www.stat.uz) and the General Statistics Office (Vietnam).
- World Bank (CC BY 4.0), ILO modelled estimates (CC BY 4.0), Maddison Project Database 2023 (CC BY 4.0), Eurostat,
  Wikidata (CC0) and OurAirports.
- Trips between countries from the Global Transnational Mobility Dataset 2.0 by Grohmann, Recchi and Bernasconi
  (European University Institute, 2026), https://doi.org/10.5281/zenodo.18496028 (CC BY 4.0), Eurostat
  (tour_dem_ttw, 2019), Statistics Canada (table 24-10-0053-01, 2019), INEGI (Encuestas de Viajeros
  Internacionales, 2019) and national tourism counts for 35 pairs of countries.
- Regional incomes in `trainworld/pipeline/place_income.csv` were processed into place averages and trip factors
  from the World Bank Subnational Poverty and Inequality Database (CC BY 4.0), Eurostat (nama_10r_2hhinc, 2022),
  UK Office for National Statistics (2024, Open Government Licence v3.0), US Bureau of Economic Analysis (CAINC1, 2025),
  Japan Ministry of Internal Affairs and Communications municipal tax survey (J51-25-b, 2025, Public Data License 1.0),
  Chinese provincial and city bulletins (2022 to 2024) and Statistics Korea (2024).
- Large lakes from Natural Earth. Terrain classes from GEDTM30 (OpenGeoHub, CC BY 4.0). Hill shading from Terrain
  Tiles on AWS Open Data.
- Satellite imagery layer: EOxCloudless https://cloudless.eox.at by EOX IT Services GmbH (Contains modified
  Copernicus Sentinel data 2024), under CC BY-NC-SA 4.0 (https://cloudless.eox.at/license-non-commercial),
  GSI Japan (Geospatial Information Authority of Japan) and the USGS National Map. These are fetched by the page
  from their own servers and are not part of the data files.

Two items carry conditions beyond attribution. The regions from EuroGeographics (NUTS) that Europe's zones
are grouped by are non-commercial and non-transferable, so do not republish the data files commercially. Their
shapes are not in the data files. The data files also hold a layer from about 15 national sources of car ownership
figures, some with no licence stated. Both are on the maintainer's list to remove at the next pack rebuild.

## Files in this repository

| What | Where | Licence |
|---|---|---|
| Zen Maru Gothic, Huninn, Hanzi Round (cut from Chill Round M by ChillType), Noto Sans, Nunito, Parastoo | `trainworld/app/public/fonts/` | SIL Open Font License 1.1, texts `OFL-*.txt` beside them |
| Country, region and symbol flags | `trainworld/app/public/flags/` | flag-icons (MIT), circle-flags by HatScripts (MIT), some drawn here, Japanese prefecture and a few other flags from Wikimedia Commons (public domain or CC0). Texts `LICENSE-*` in the folder, details in `trainworld/tools/flags.mjs` |
| RTL text plugin | `trainworld/app/public/rtl/` | BSD-3-Clause (Mapbox), text in `LICENSE-mapbox-gl-rtl-text.txt` |

## Libraries

Installed with npm (`trainworld/app/package-lock.json` pins versions):

| Package | Licence |
|---|---|
| maplibre-gl 6.13 | BSD-3-Clause |
| pmtiles 3.2 | BSD-3-Clause |
| preact 11 and @preact/signals 2 | MIT |
| acorn 8 | MIT |
| earcut 3 | ISC |
| intl-messageformat 12 | BSD-3-Clause |
| pako 3 | MIT and Zlib |
| vite 8 (build) | MIT |
| typescript 7 (build) | Apache-2.0 |

Installed with cargo (`trainworld/sim/Cargo.lock` pins versions): wasm-bindgen, serde, serde_json and dlmalloc, each
under MIT or Apache-2.0, with their own dependencies. Run `cargo about` or `cargo license` in `trainworld/sim` for the
full list.

Fonts, the basemap and the satellite and terrain tiles are fetched by the page at run time from their own servers
under their own terms.
