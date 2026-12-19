# Malaysia register sources (surveyed 2026-10-03)

What `my_register.py` reads, where each piece came from, the calls made, and what is still off.
Downloads are in `data/raw/my/` (gitignored); this file is the tracked record of them. Nothing
needed a login, key or account.

## Run

```powershell
# Geofabrik's malaysia-singapore-brunei extract (the same file Singapore is cut from); the
# dated file, from https://download.geofabrik.de/asia/malaysia-singapore-brunei/ (255 MB)
python tools/slot.py 2 -- python extract.py --region my --pbf data/raw/malaysia-singapore-brunei-261216.osm.pbf --station-areas   # 45 s
python my_register.py --clip           # drops Singapore (built as sg) and the Thai stubs; 2 s
python tools/slot.py -- python build_model.py --region my --register my_register:data/raw/my   # 35 s
python tools/slot.py -- python build_tiles.py --region my                                     # 4 s
python check_model.py --region my
```

`--station-areas` matters: Malaysia maps many stations only as areas, and without it most KTM
stations had no named OSM record (Ipoh, Taiping, Kampar, Seremban...); it adds 211.

The `.pbf` is deleted after extracting (the 2026-12-16 one on 2026-12-17; Singapore was not
re-extracted from it, so sg's refresh needs the download again); `data/proc/my/` holds what a
rebuild needs (clipped, with the station areas).

## The short answer

- **Geometry: OSM's track, by shortest path.** Korea's named-track recipe does not work for KTM:
  1,642 of its 2,850 km of main track is named just "KTM" (`python probe_kr_ways.py --region
  my`), and OSM's KTM `route=railway` relations cover only 210 km of the West Coast Line. The
  metro track is named per line ("Laluan Kajang", "Laluan Kelana Jaya", "LRT 3", "ERL").
- **KTM's lines are the infrastructure lines** (West Coast, East Coast, and the Butterworth,
  Batu Caves, Port Klang, Skypark and Pasir Gudang branches), each the shortest path over KTM
  running track through a list of waypoint stations (`LINES` in my_register.py). **Their
  stations are KTM's own timetable stops** (GTFS, below) that lie on that path.
- **Klang Valley rapid transit: Prasarana's GTFS** gives each line's stations in order; each
  section is the shortest path over that line's named track.
- **KLIA Transit and the Penang Hill Railway**: stations from OSM's own route relation (no
  open feed has them), put in the order the track passes them.
- **Sabah**: OSM's named stations on the Tanjung Aru - Tenom track.
- **The East Coast Rail Link** (open Gombak - Kota Bharu since 2026-12-12): its 16 stations
  from a hand list in the operator's order, each the OSM stop of that name nearest the ECRL's
  own named track; sections the shortest path between them. Below, "The East Coast Rail Link".
- **Line lengths**: en.wikipedia, mostly; KTM's chainage from en.wikipedia's route diagram.

## Sources

### KTM's GTFS (data.gov.my)

`https://api.data.gov.my/gtfs-static/ktmb` -> `data/raw/my/gtfs/my_ktmb.gtfs.zip` (46 kB,
2026-10-03; calendar 2026-08-18 to 2026-10-18, refreshed daily). Terms: data.gov.my's terms of
use (linked from developer.data.gov.my; the licence text itself was not read: the portal's
catalogue datasets are CC BY 4.0, not confirmed for the API). 9 routes: Komuter's Seremban
and Port Klang Lines, the northern Padang Besar and Ipoh Lines, Shuttle Selatan (Paloh - JB
Sentral and Kempas Baru - Pasir Gudang), ETS, Intercity Shuttle Timur (SH), Ekspres Rakyat
Timuran (ERT) and Shuttle Tebrau (ST). 156 stops, 154 of them in Malaysia that trains call at.
What is wrong with it:

- **Komuter routes are route_type 0 (tram)**, ETS and Intercity 2.
- **Some coordinates are kilometres off** on the East Coast Line: Kuala Gris 11.5 km, Sri
  Mahligai 26 km, Kemubu over 30 km, Chegar Perah sits on Sungai Temau. A stop is therefore
  matched to OSM by name within 2.5 km, else to the one place of that name within 80 km
  (`FAR_NAME_M`).
- Upper case and abbreviated names ("PEL KLANG SEL", "BDR TASEK SELATAN", "KG BERKAM"):
  `WORD` and `NAME_ALIAS` in my_register.py. Spellings that differ from OSM's: Krambit
  (OSM Kerambit), Padang Tungku (Padang Tengku), Kg. Sirian / Sungai Sirian (Kampung Sungai
  Serian / Sungai Serian), Krai (Kuala Krai), Sg Mengkuang Baru (Kampung Baru Sungai
  Mengkuang).
- It has Hat Yai (ETS KL Sentral - Hat Yai, once a day each way) and Woodlands CIQ: left out
  as abroad. One ERT pattern "Merapoh - Woodlands CIQ" (7 stops) looks like a data slip.

### Prasarana's GTFS (data.gov.my)

`https://api.data.gov.my/gtfs-static/prasarana?category=rapid-rail-kl` ->
`my_prasarana_rail.gtfs.zip` (81 kB). Routes AG, KJ, PH (Sri Petaling), KGL, PYL, MR, SA and
BRT (Sunway BRT, a bus: not used). Frequency-based, three trips a route. Stop ids are the
station codes (KJ15, PY01, KG18A), which OSM writes into its station names ("KJ15 KL
Sentral"), so stations match by code first. Route colours are the line colours in
`colours/my.csv`. route_type 1 for every rail route.

### OSM (Geofabrik, via extract.py), ODbL

Track, stations, route relations. Clipped by `my_register.py --clip`: a way stays if any of its
nodes is outside Singapore and Thailand, so the causeway's border-crossing way stays whole. The
border near the crossings is OSM's own admin_level=2 boundary,
`data/raw/my/borders_osm.geojson` (Overpass, 2026-10-03, boxes round the causeway, Padang Besar
and Rantau Panjang); elsewhere Singapore is `sg_register.SG_POLY`. The clip took 1,762 ways
(Singapore's metro, 3 KTM ways in Woodlands, 1 Thai way at Rantau Panjang) and 60 of 113
relations. Extract of 2026-12-16 (`malaysia-singapore-brunei-261216.osm.pbf`, data to
2026-12-16; the first build used the 2026-10-03 file): the clip took 1,653 of 6,711 ways and
61 of 128 relations.

`data/raw/my/skypark_disused.json`: the Skypark branch's 20 ways, which OSM tags
railway=disused (extract.py keeps no disused track), from Overpass, 2026-10-03.

### Line lengths (check_model.REGISTER["my"], KNOWN["my"])

- en.wikipedia's route diagram `Template:KTM West Coast Line` (action=raw, 2026-10-03): chainage
  from Butterworth (Bukit Mertajam 10.2, Ipoh 181.0, Tanjung Malim 300.5, KL Sentral 388.0,
  Gemas 562.2, JB Sentral 756.8, Woodlands 759.0) and northwards from Bukit Mertajam (Padang
  Besar 157.8). It predates the 2014 Ipoh - Padang Besar and 2025 Gemas - JB double-track
  realignments, which straightened the line.
- en.wikipedia infoboxes (2026-10-03): Kelana Jaya 46.4, Ampang and Sri Petaling network 45.1
  (Ampang - Sultan Ismail 12.4; Sri Petaling - Putra Heights extension 17.7), Kajang 47,
  Putrajaya 57.7, Shah Alam 37.8, KL Monorail 8.6, KLIA Transit 57 (to KLIA T1), Skypark Line
  26 (KL Sentral - Terminal Skypark), Penang Hill Railway 1,996 m, Sabah State Railway 134,
  Batu Caves - Pulau Sebang 135, Tanjung Malim - Port Klang 126, Butterworth - Padang Besar
  169.8, Butterworth - Ipoh 162 (the chainage says 181.0).
- East Coast Line 526 km (Gemas - Tumpat), en.wikipedia and Wikivoyage ("Jungle Railway");
  527.75 is also quoted.
- East Coast Rail Link, phase 1 (Gombak - Kota Bharu) 523 km, Bernama 2026-12-12
  ("523-kilometre alignment comprises 16 stations").

## The build (2026-10-03)

17 register lines, 1,960 km as shipped (1,961.7 with the two border sections, see below), 328
stations; 31 lines in all with OSM's.

| line | built km | published | ratio | stations |
|---|---|---|---|---|
| Laluan Pantai Barat (West Coast) | 891.8 (893.6 with the border sections) | 904.4 + 1.7 | 0.98 (0.99) | 75 |
| Laluan Pantai Timur (East Coast) | 528.4 | 526 | 1.00 | 55 |
| Laluan Cawangan Butterworth | 10.0 | 10.2 | 0.98 | 3 |
| Laluan Cawangan Batu Caves | 9.5 | (in the Seremban Line's 135) | | 6 |
| Laluan Cawangan Pelabuhan Klang | 42.2 | (in the Port Klang Line's 126) | | 20 |
| Laluan Cawangan Skypark (suspended, greyed) | 9.0 | 26 - 15.1 = 10.9 | 0.83 | 2 |
| Laluan Cawangan Pasir Gudang | 28.7 | none found | | 2 |
| Laluan Keretapi Barat Sabah | 133.9 | 134 | 1.00 | 15 |
| Laluan Kelana Jaya | 45.6 | 46.4 | 0.98 | 37 |
| Laluan Ampang | 14.7 | Ampang - Sultan Ismail 12.4 (built 11.8) | 0.95 | 18 |
| Laluan Sri Petaling | 36.8 | 45.1 - 7.0 = 38.1 | 0.97 | 29 |
| Laluan Kajang | 46.6 | 47 | 0.99 | 29 |
| Laluan Putrajaya | 56.2 | 57.7 | 0.97 | 36 |
| Laluan Shah Alam | 37.5 | 37.8 | 0.99 | 20 |
| Laluan Monorel KL | 8.6 | 8.6 | 1.00 | 11 |
| KLIA Transit | 58.6 | 57 to KLIA T1 (built 56.1) | 0.98 | 6 |
| Keretapi Bukit Bendera (Penang Hill) | 1.87 | 1.996 along a 700 m climb, ~1.87 flat | 0.94 | 7 |

Komuter's lines as OSM builds them: Seremban Line 134.5 of 135 (27/27 stations), Port Klang
Line 127.1 of 126 (34/35), Butterworth - Padang Besar 169.4 of 169.8, Butterworth - Ipoh 174.0
of the chainage's 181.0. Sections of the West Coast Line against the chainage: Padang Besar -
Bukit Mertajam 159.3 of 157.8, Bukit Mertajam - Gemas 540.0 of 552.0, Gemas - JB Sentral 192.6
of 194.6 (the new double track).

Every KTM timetable stop in Malaysia is on a line (154); the Ampang and Sri Petaling network
(AG + SP less their shared Sentul Timur - Chan Sow Lin) is 43.9 km against 45.1.

## Decisions (made here, not put to Anita)

- **What counts as a line.** KTM's infrastructure lines are the register; KTM's services run
  over them. Komuter's lines (Seremban, Port Klang, Butterworth - Padang Besar, Butterworth -
  Ipoh) stay OSM lines on top, as Korea's operating patterns do. **ETS is a named train**
  (`rules/my.py`): a train brand over the West Coast Line, as KTX is in Korea; its track counts
  through the West Coast Line. The KLIA Ekspres (non-stop every 15-20 minutes) stays a line;
  KLIA Transit, which stops everywhere on the same track, is the register line that owns it.
  KTM's Intercity trains (Ekspres Rakyat Timuran, Shuttle Timur, Shuttle Tebrau) and Shuttle
  Selatan are in OSM only as route=railway relations, which build_model does not read: their
  track counts through the register lines.
- **Branches start at the station trains come from**: Port Klang at KL Sentral, Batu Caves at
  Putra, Butterworth at Bukit Mertajam, Skypark at Subang Jaya, Pasir Gudang at Kempas Baru,
  so the first section runs a short way over the main line to the junction. ownership.py gives
  that stretch to one of them (0.82 km at Bangsar went to the Port Klang branch).
- **Interchanges are one station** where two lines' stations share a name within 500 m
  (KL Sentral for KTM, the LRT, KLIA Transit and the monorail; Masjid Jamek; Bandar Tasik
  Selatan; Titiwangsa...). KLIA Transit's "Putrajaya & Cyberjaya" is Putrajaya Sentral.
- **The Skypark Link** (KL Sentral - Terminal Skypark) has been suspended since 2023-02-15
  (KTMB; The Star, 2023-01-20; still suspended in 2026). Its branch is a register line marked
  `suspended`, so it is drawn greyed and left out of completion. OSM's own Skypark Link route
  relations remain and build as KL Sentral - Subang Jaya over the Port Klang branch, which
  would read as running: `rules/my.py` flags that OSM line as a named train, the one hook
  there is for keeping a line out of the totals.
- **The Shah Alam Line** (LRT3) opened 2026-06-29 with 20 of its 25 stations; built.
- **Sabah**: Tanjung Aru - Beaufort and Beaufort - Tenom run daily (the department's site,
  railway.sabah.gov.my, lists daily timetables; its timetable pages did not load here, and the
  "twice a day Beaufort - Tenom" figure is from a journey planner). The North Borneo heritage
  train runs over the same track. Stations are OSM's named stations along the track; its unnamed halts are left out.
- **Left out**: the East Coast Rail Link's phase 2, Gombak - Jalan Kastam (Port Klang),
  planned for January 2028 (en.wikipedia; Malay Mail 2026-10-01): not built, add its stations to
  the line's list when it opens (phase 1 is built, below); the Johor Bahru - Singapore RTS Link
  (Bukit Chagar - Woodlands North), whose passenger service was put back from December 2026
  to February 2027 (LTA and Malaysia's Ministry of Transport, 2026-10-02; Malay Mail
  2026-12-05); the Melaka Monorail (closed since 2020), the Sunway BRT (a
  bus), the KLIA Aerotrain (an airport people mover; OSM keeps it as an OSM line, like
  Changi's Skytrain), the Pasir Mas - Rantau Panjang branch to Sungai Kolok (railway=disused
  at the bridge, no trains), Kerteh - Kuantan Port (Petronas freight), the Tanjung Pelepas and
  West Port freight lines, the Kek Lok Si and Skyglide inclined lifts, the Bukit Malawati tram
  (1.2 km of tourist track at Kuala Selangor) and the Jejak Warisan heritage track at Kluang.

## The East Coast Rail Link (2026-12-17)

**What is open.** Phase 1, Gombak (the Gombak Integrated Terminal, Terminal Bersepadu Gombak)
to Kota Bharu, opened to passengers on 2026-12-12: the Prime Minister launched it at Gombak
that day and the first train left for Kota Bharu at 7.45 pm (Bernama, 2026-12-12,
bernama.com/en/news.php?id=2647373 and id=2647168). Tickets went on sale on 2026-12-05. All 16
stations are open: the Transit service stops at every one, the Express only at Gombak, KotaSAS,
Kuala Terengganu and Kota Bharu; 12 trains a day Monday - Thursday, up to 16 Friday - Sunday
(The Star, 2026-12-03, "ECRL tickets between Gombak and Kota Baru go on sale Dec 5"). In order:
Gombak, Bentong, Temerloh, Maran, Paya Besar, KotaSAS (for Kuantan), Kuantan Port City,
Cherating, Chukai, Kemasik, Dungun, Kuala Terengganu, Bandar Permaisuri, Jerteh, Pasir Puteh,
Kota Bharu (The Star, same article; en.wikipedia "MRL East Coast Rail Link" gives the same
order). Bernama gives 523 km for phase 1. Not open: Pengkalan Berangan (between Kuala
Terengganu and Dungun, proposed), and phase 2 (see "Left out").

**Operator.** ECRL Operation Sdn Bhd, licensed by APAD (The Star, 2026-12-03); OSM's route has
the same. Not KTMB. The line is owned by Malaysia Rail Link (MRL) and run by its joint venture
with China Communications Construction Company (en.wikipedia).

**Name and colour.** "Laluan Rel Pantai Timur" (the Malay name, en.wikipedia and MRL's own
"Projek Laluan Rel Pantai Timur"), English "East Coast Rail Link". Kept apart from KTM's
"Laluan Pantai Timur" (East Coast Line), a different railway. Colour #1864B7, OSM's route
colour (colours/my.csv): no colour from MRL or the operator was found.

**OSM** (2026-12-16 extract). 456 ways named "East Coast Rail Link" (railway=rail, gauge 1435,
usage=main), the Kuantan tunnel ("Terowong Kuantan") and the Kuantan Port spur. One route
relation, 12852777 (Kota Bharu - Terminal Bersepadu Gombak, operator ECRL Operation Sdn Bhd,
colour #1864B7, Q24896324), with 15 stops: it leaves out Paya Besar, whose stop (14469193730)
is mapped. No route_master and no other direction.

**How it is built.** A register line in my_register.py (`ecrl`), its track the ways named
"East Coast Rail Link" or "Terowong Kuantan" plus the relation's unnamed ways, its stations
the 16 above as a list (`("names", [...])`), each the OSM stop of that name nearest the track
(within 400 m). Gombak is the LRT's KJ1 Gombak station record, about 180 m from the ECRL
platforms, so the integrated terminal is one interchange with the Kelana Jaya Line, as KL
Sentral is. Temerloh is OSM's station area "Temerloh" (the stop is "Stesen ECRL Temerloh").
OSM's own route is left out (rules/my.py SKIP_ROUTES): it is the register line again (518.9
km, 15 of the 16 stations), but the twin test matches the register's Malay name only, so it
would have been listed twice. KTM's track (`track="ktm"`) now leaves out standard-gauge track,
so the ECRL is never in KTM's graph (no KTM way in the extract is 1435 mm; KTM's lines did not
move).

Built (2026-12-17): 518.6 km against 523 (0.99), 15 sections, 16 stations; line type
intercity (tools/line_types.py's "Pantai Timur" rule):

| section | km |
|---|---|
| Gombak - Bentong | 39.5 |
| Bentong - Temerloh | 46.0 |
| Temerloh - Maran | 42.0 |
| Maran - Paya Besar | 58.6 |
| Paya Besar - KotaSAS | 23.3 |
| KotaSAS - Kuantan Port City | 13.3 |
| Kuantan Port City - Cherating | 22.9 |
| Cherating - Chukai | 10.8 |
| Chukai - Kemasik | 28.8 |
| Kemasik - Dungun | 26.7 |
| Dungun - Kuala Terengganu | 61.4 |
| Kuala Terengganu - Bandar Permaisuri | 57.8 |
| Bandar Permaisuri - Jerteh | 36.8 |
| Jerteh - Pasir Puteh | 17.7 |
| Pasir Puteh - Kota Bharu | 33.1 |

## The 2026-12-16 extract: what else moved

The ECRL needed a new extract (the 2026-10-03 one had its track as construction). Against the
shipped build (2026-12-03), trialled with tools/ab.py, then rebuilt (tools/rebuild.py my,
build_regions, line_types); ride_check against the live data: 0 of 8,835 pairs lost, no line
id gone:

- **Shah Alam Line**: OSM renamed its six long ways "LRT 3" -> "Laluan Shah Alam", and the
  register line built as 0 km until the new name was added to its track names. Now 37.49 km
  (was 37.48), same 20 stations.
- **KTM Komuter's OSM lines took KTM's route names**: "Port Klang Line" -> "Laluan Tanjung
  Malim–Pelabuhan Klang" (English "Tanjung Malim–Port Klang Line"), "Seremban Line" ->
  "Laluan Batu Caves–Pulau Sebang" ("Batu Caves–Pulau Sebang Line"), as KTM's GTFS and
  timetables name them. The Port Klang one gained Segambut Utara (KA05A, opened 2026-05-11:
  KTMB; Bernama 2026-05-15) between Segambut and Kepong. The register's West Coast Line does
  not have Segambut Utara: KTM's GTFS (data.gov.my, fetched 2026-10-03 and again 2026-12-17)
  still lacks it.
- **ETS** (a named train, counted through the West Coast Line): OSM's route_master is now
  "KTM ETS" with 22 routes (ETS Gold, Platinum and Express), 728.9 -> 921.6 km as it reaches JB
  Sentral (Gemas - JB electrified 2025). Batang Kali is now one of its stops.
- **Padang Rengas, a past ETS stop kept for riders.** ETS stopped there until 2024-08-01, when
  KTM brought back ETS Express (en.wikipedia "Padang Rengas railway station": "Prior to 1
  August 2024, the station was also served by KTM ETS trains"; train36.com's Padang Rengas
  page: "ETS ... no longer stops here"). KTM's GTFS (2026-08-18 to 2026-12-25) has only Komuter
  Utara's Butterworth - Ipoh trains there. OSM's ETS Gold routes still listed it (stop members
  in 2893526, 14979747, 15094258, 15094259) up to the 2026-10-03 extract and dropped it by
  2026-12-16, which left 33 station pairs riders may have saved on the ETS line unplaceable.
  Anita's call (2026-12-17): a real past stop stays, so those rides still place.
  `rules/my.py` PAST_STOPS gives it back to those four routes through `extra_route_stops`.
- Station ids that moved (aliases.json carries them): Chicha Tinggi and To' Uban (East Coast
  Line), Kampung Baru (Kelana Jaya Line), Teluk Gadong (Port Klang branch). Ampang Line
  14.74 -> 14.72 km.
- OSM deleted the two Skypark Link routes (SKIP_ROUTES keeps the ids).

Singapore (sg) is cut from the same Geofabrik file but was not re-extracted: in the new file
its Jurong Region Line has 18 subway ways and four routes (two new), and the North East Line's
route_master a third route, so sg's build would change. Left for sg's own refresh.

## Borders

| point | where | lines |
|---|---|---|
| `xPadangBesar` (100.322477, 6.665252) | KTM's track (way 1237531937) meets SRT's Hat Yai - Padang Besar (way 1419678317) on OSM's boundary (way 206957351), 0.48 km north of Padang Besar (Malaysia) station | West Coast Line: Padang Besar - border 0.475 km. SRT's trains from Hat Yai terminate at Padang Besar (Malaysia); KTM's ETS runs to Hat Yai |
| `xWoodlands` (103.769336, 1.452652) | KTM's track (way 925109455) crosses the boundary (way 1455785333) on the Johor Causeway | West Coast Line: JB Sentral - border 1.266 km (Shuttle Tebrau, 31 trips a day) |

Both are proposed for `borders.EXTRA`; until then `MY_BORDER` in my_register.py gives the same
ids and points. Both sections end at a junction and no OSM route relation runs over either, so
build_model drops them unless the `served_junction` hook lands (below). Singapore's side
(Woodlands Train Checkpoint - the border, 1.1 km) is not built in sg (sg_sources.md, "Left
out"); with this point in the table sg could add it as a section ending there.

## The timetable check (gtfs_served): not enabled

Tried with both feeds in `data/raw/gtfs/my/` (route types put right in a copy: KTM's Komuter
0 -> 2, Prasarana's 1 -> 401) and taken out again. It marked the whole Sabah line (133.9 km)
and KLIA Transit's Bandar Tasik Selatan - Putrajaya (22.5 km) not running: neither is in an
open feed, and their end stations are interchanges other feeds' trains call at, so the
"unknown operator" test does not catch them. It also matched none of the East Coast halts the
feed misplaces or misspells (the reader's own aliases are not gtfs_served's). Malaysia's
register sections are all station to station except the two border sections, so the feed adds
nothing the reader does not already know. If a feed is wanted later, the FEEDS entry would be
(data.gov.my, daily):

```python
    "my": [("my_ktmb.gtfs.zip", "https://api.data.gov.my/gtfs-static/ktmb", False),
           ("my_prasarana_rail.gtfs.zip",
            "https://api.data.gov.my/gtfs-static/prasarana?category=rapid-rail-kl", False)],
```

and it would need route types 0 and 1 read as rail for these feeds, plus NAME_ALIAS entries.

## Shared changes it needs (in the report to the managing session)

1. `build_model.norm_line_name`: "Laluan X" reads as "X Line", "Laluan Monorel X" as "X
   Monorail". Without it OSM's route masters "Kelana Jaya Line", "Ampang Line", "Sri Petaling
   Line", "Shah Alam Line" and "KL Monorail" stay listed beside their register lines (31 lines
   instead of 26). Only names starting "Laluan" change: no other country's lines.json has one.
2. `build_model.drop_unridden_sections`: keep a junction-ended section the register lists in
   the line's `served_junction`, and drop the key. Only my_register sets it.
3. `borders.EXTRA`: the two points above.
4. `tools/rebuild.py`: `"my": "my_register:data/raw/my"`, MINUTES `"my": 1`.

Trialled together (scratch runner monkeypatching 1 and 2 into build_model): 26 lines; the two
border sections kept (West Coast Line 893.6 km); the five OSM duplicates gone; nothing else
moves.

## What is still off

- **Penang Hill**: OSM's "Penang Hill Funicular Service" (route=train, 0.93 km of a partial
  relation) stays listed beside the register line; the names do not match.
- **KLIA Transit's station names** are OSM's: "ERL Salak Tinggi", "KLIA T1".
- **Station names are Malay**, as OSM and the signs have them; few carry an English name, which
  is right for Malaysia.
- **The Pasir Gudang branch** has no published length; its one section (Kempas Baru - Pasir
  Gudang, 28.7 km) matches OSM's Shuttle Selatan relation (29.6 km, with the station throats).
- **Skypark**: 9.0 km against a derived 10.9 (WP's 26 km is rounded).
