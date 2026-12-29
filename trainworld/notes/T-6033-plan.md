# T-6033 plan: small exclaves, coast and reclaimed land, in every build from now on

**Settled (Anita, 12-29):** "for exclaves that are like... fixing them would break an international border, we dont necessarily have to do those. just exclaves that are within one country should be automatic cleanups". So a piece moves only between two zones of the same country, and never when the piece itself is another country's land, also where a zone holds guest countries. A test covers both. Section 2 already says the first.
**Settled (world data, 12-29):** no 171 downloads. The big run does the zones whose OpenStreetMap file is on disk (Malaysia) and perhaps a short list Anita says yes to; the rest go with their next rebuild.

Read-only diagnosis, 2026-12-29. Scripts and results: artifacts/trainworld/scratch/t6033/. Anita, 12-10: "tiny exclaves to always be moved into the
zone that surrounds them everywhere"; 12-29: peninsulas and reclaimed land too, "generally change our rule for going forward as well".
The code lands before T-791's run over 4,352 zones; the borders of those zones are done in that run, not in a run of their own.
**(later)** marks a number the full coast scan still has to give: `coast.py` has done or is finishing the west half; the east half (Asia) has not run.

## 1. Causes

- **Exclaves.** Seven pieces in Malaysia: Kluang in Melaka 46.3 km2 (10,684 people, whole mukim Kesang), Melaka in Seremban 13.0 (2,715) and
  Tanjung Tuan 0.85 (10), Seremban in Kuala Lumpur 0.97 (1,559), Kuala Lumpur in Seremban 3.57 (317) and 0.44 (1,741), Kuala Terengganu in Kuantan 0.23
  (316). Four are mostly whole units the source draws apart, three are parts of one. No build fault: T-3033's rule runs only for
  `ENCLOSED_ROWS` = boy, krb, mak, urb.
- **Missing coast.** `osm_units.reclaimed` (T-3428) came on 2026-11-16; 24 of Malaysia's zones were built 11-02 to 11-07, before it. Kuala Selangor: 3.1 km2 at
  3.3367, 101.2289; Sungai Besar: 1.77 km2 at 3.6817, 100.9442. The sea nearest such land counts as outside too, so a dark wedge shows beside it.
- **What today's rule still misses.** It sees one row's units, so another zone's land counts as an open edge: strips between two zones stay out
  forever. The new rule takes 218 pieces in Peninsular Malaysia (219 km2, 14,024 people): 82 on the coast, 136 strips and holes.
- One gap is bigger: 83.8 km2 of mangrove at 4.7291, 100.6263 (Larut's coast, nobody in it). Probably dropped as a detached part with
  no residents; not confirmed, the builder prints which step loses it.

## 2. The rule (one function, no list of places)

**A zone's border is settled together with its neighbours' after it is drawn: land goes to the same-country zone that holds most of its edge.**

1. **Small pieces.** A part of a zone that isn't its biggest, up to 50 km2, moves to the zone holding most of its edge when at least 90% of the edge is
   other zones of the same country or the sea, at least 5% is land, and no other part of its own zone is within 100 m (500 m where it has a coast).
   Stays: islands (no land edge), another country's enclaves and Llivia (12.9 km2, neighbour is French), bigger pieces, land across a harbour
   from its own city (Port Fuad, Runcorn). No limit by people: the largest share of its zone any piece holds is 6.7%.
2. **Land no zone holds.** Today's `reclaimed` limits, asked against all zones instead of one row's units: 0.1 to 50 km2, wholly within 2.5 km of a zone (an
   island: within 500 m), 90% of its edge on zones or sea. It joins the zone with the longest edge. So coast, peninsulas, reclaimed land, strips and holes go
   by one rule. A detached part with nobody in it is kept when within 500 m of its zone (today dropped).
3. **Land or water** is OSM's coastline, already on disk (data/raw/osmdata, 2026-10-23). Tidal flats, piers and harbour water lie seaward
   of it and stay out. Lakes are land to it: a lake up to 50 km2 between zones joins one as water cells, a bigger one stays out. Newer reclamation comes when that file is renewed.
4. **Stays out:** land Natural Earth gives another country; units of planned rows not in the game (83 rows, `row_extents`); units left out in the plan over 50 km2.

**Why 50 km2:** it is the limit loose land already has, so one number serves both, and Kluang needs 46.3. Over 25 km2 it catches 24 pieces, 288,865 people.

World: up to 5 km2, 256 pieces, 348 zones, 180,814 people; up to 25, 332, 412, 527,819; **up to 50, 356 pieces, 445 zones, 816,684 people** (48 pieces
have no cells, so 419 zones change).
**20 biggest by people:** Kishoreganj to Gaffargaon BD 110,880 (it is Gaffargaon town itself); Dhaka to Dumra IN 70,868; Kara-Suu to Leilek KG 67,586; Dhaka to
Brahmanbaria BD 54,320; Gaffargaon to Dhaka BD 42,904; Suixi to Xiao CN 42,092; Thuy Nguyen to Ha Long VN 26,139; Kamalnagar to Comilla BD 23,092;
Chattogram to Rangamati BD 20,158; Basti to Domariyaganj IN 16,325; Puyang to Shen CN 13,620; Kluang to Melaka MY 10,684; Xuzhou to Pei CN 10,023; Handan to
Wu'an CN 9,828; Rajapalaiyam to Sivakasi IN 9,511; Faridpur to Marori IN 8,368; Dalaguete to Cebu PH 8,024; Valsad to Navsari IN 7,829; Lianjiang to
Huazhou CN 7,394; Parbatta to Kahalgaon IN 7,345.
**Pieces by country (zones, people):** IN 142 (177; 236,457), CN 76 (84; 143,746), BD 18 (26; 253,771), RU 18 (19; 2,704), JP 8, PK 8, MY 7 (6; 17,342),
PH 7, UA 6, then 5 or fewer in 26 countries. 199 are parts of a unit, 140 come only from OSM's line, 17 are whole units.

## 3. No land in neither or both

- One function, `zone_borders.settle(drawn, shipped, batch, sea, foreign, planned)`, decides for owner and host together. `drawn` = outlines of the rows building now,
  `shipped` = `data/packs/<id>.boundary.geojson` of every neighbour, `batch` = all ids of the run.
- A piece moves only when owner and host are both in the batch. A zone rebuilt alone keeps its pieces and takes loose land only; the run prints what waits.
- Owner and host in different regions: whichever is settled second reads the other's new border, and rule 2 or `cut_packs` closes any thin rest.
- The run ends with the listing below over its own ids. A piece in both or neither (one of the two failed) stops the freeze until that row is built.

## 4. Known reclaimed land in Asia (tested on the shipped borders)

- **In a zone:** Kansai's first island, Kobe airport, Haneda, Incheon airport and Songdo, Penang airport and its new islands, Tuas port, Forest City, Chek Lap Kok, Macau airport.
- **In none:** Kansai's second island (0.42 km from Osaka), Manila Bay (0.81), Jakarta's Golf Island (0.57), Busan New Port (0.08), Melaka Gateway (0.78), Hong Kong's
  bridge island (0.15), Saemangeum (2.9 km, far over 50 km2, stays out). Manila Bay, Golf Island and Melaka Gateway, over 0.5 km, pass only if joined to land on OSM's coastline **(later)**; true islands there stay out.
- Added land counts like any other: `tier0.gather_cells` gives it GHSL people, jobs by the proxy, OSM job places, and OurAirports airports inside the outline.

## 5. What T-791's run needs beyond its own steps
- A changed border needs everything that run would skip: cells, people per cell, water, stations, places, drive times, coarse outlines. Moving cells between two
  packs instead saves little (the solve is needed anyway) and would be a second way to build a zone, so no.
- **The two kinds, by rule:** at the start the run calls `settle` on the shipped borders (no OSM extract needed). A zone goes through the full build when
  it gives or takes a piece with cells, or gains 1 km2 or more of loose land. All others start at jobs; smaller gains wait for their next rebuild. The answer is kept in the
  run's report, since shipped borders change while it runs.

Full builds | zones | on the proxy | OSM files | core hours extra | at 4 cores | at 6 cores
---|---|---|---|---|---|---
pieces only | 419 | 398 | 74, about 18 GB | 13 | 3.2 h | 2.2 h
+ coast found by T-3455 | 606 | 557 | 133, about 37 GB | 19 | 4.8 h | 3.2 h
**+ strips and holes (the rule)** | **1,125** | **1,067** | **171, about 43 GB** | **33** | **8.4 h** | **5.6 h**

- Per zone 134 s for a full build against about 45 s from jobs on (the 45 is an estimate), 148 s to read an OSM file. Downloads, 3.7 h, mostly run beside the builds. The gate
  and solve are T-791's own. By country: IN 405, CN 139, ID 36, BD 35, PH 32, IR 31, MY 29. Sizes are known for 100 of the 171 files, the rest estimated.
- T-3455's coast list is from 11-17 and knows no strips between zones; the finished scan gives the exact zones **(later)**, likely some more on coasts.
- **The OSM files need Anita's yes** (171 downloads from Geofabrik). Without it: only zones whose file is on disk change; Malaysia's (256 MB) is there now, but the sweep may delete it.
- **Malaysia:** 29 zones, 11 minutes extra at 4 cores inside that run. Alone it would be about 1.5 to 2 h at 4 cores (builds 16 min, gate 19, solve 45, reading).
- **Not on the proxy, waiting for their own rebuild: 598 zones** (US 237, BR 178, MX 105, JP 41, DE 11, GB 9, NZ 6, FR 6, five others); 58 of them have something to fix.

## 6. Noticing a missed rebuild, and saves
- `checks/split_zones.py --waiting` runs the same `settle` over the shipped borders and lists every piece and gap left, with the zone's build date. Built before this landed: waiting.
  Built after: a fault, exit 1. No list is stored. About 1 to 1.5 h on one core for the world; `tools/recurring.py` JOBS files it monthly.
- **Saves:** nothing breaks. Zone ids stay, `openedZones` only grows, and a station in a moved piece is within 4.5 km of both zones, so both are open. Its zone name, the two
  zones' figures and city achievements follow the new line. Country, fares, holidays and money are unchanged. Read from code, not run.

## 7. Code
- **New `pipeline/zone_borders.py`:** `settle`, `draw(ids, batch)` (each row's `boundary_file`, then `settle`, then `.outline.geojson`), `PIECE_MAX_KM2 = 50` (used for both rules). Set operations through `geom.py` only.
- **`pipeline/osm_units.py`:** delete `ENCLOSED_KM2`, `ENCLOSED_SLACK_M`, `ENCLOSED_ROWS`, `stray_parts`, `row_shell`, `host_of`, `Shells`, `enclosed_strays`, `leave_enclosed` and the stray half of
  `enclaves`. `reclaimed` and its constants move to `zone_borders`; `build` no longer calls it, and keeps unpeopled parts within 500 m.
- **`pipeline/japan.py`:** its own `reclaimed` call and `_has_reclaimed` go; England, France, Germany and US outlines pass through `settle` as well.
- **`pipeline/world_run.py`:** `region_held` runs `draw` once per region after the reads (one load of the plan state instead of one per row); `clear_row_caches` moves before it and
  `reused_caches` compares with the region's start. The run's end calls the listing. T-791's "start at jobs" is that plan's; this one gives it `zone_borders.changed()`.
- **`checks/split_zones.py`** `--waiting`; **`tools/recurring.py`** one JOBS row.
- **Docs:** docs/world-run.md "A planned city", Outline bullet; docs/zones.md 2; one DECISIONS entry with her words of 12-10 and 12-29.
- **Tests, new `pipeline/test_zone_borders.py`** (takes the 9 of test_osm_units_reclaim.py, replaces the stray tests in test_osm_units_held.py): enclosed piece moves; cape cut off by one zone and sea moves;
  island, foreign enclave, 51 km2 piece and piece across a harbour stay; owner alone keeps it; owner and host in two regions, either order, end with no gap or overlap; strip between two zones joins one;
  lake over 50 km2, foreign land and a planned row's unit stay out; settling twice changes nothing.

**Done command** (each form is allowed for workers): `venv/Scripts/python.exe trainworld/pipeline/test_zone_borders.py`, then
`venv/Scripts/python.exe trainworld/checks/split_zones.py --waiting --ids sen,kua,mlk,klu,ulu` (lists the pieces of section 1), then `node trainworld/checks/gates.mjs --change feature`.
**Queue.** Malaysia rides in T-791's entry. Only if that run slips, add (held until then):
`{"id":"t6033-malaysia","task":"T-6033","what":"Malaysia's borders and coast","cmd":["{py}","-I","trainworld/pipeline/world_run.py","rebuild","T-6033","MY,BN","--jobs","{cores}"],"writes":["packs","registry"],"locks":"own","backup":true,"kind":"rebuild","est_min":120}`
**After the run:** `--waiting` over its ids is empty or each line has a cause; people and jobs of each owner and host pair sum to the old total within 1% plus the loose land's; pictures of Kuala Selangor, Sungai Besar, Rembau and Kesang.
**Before the run, after 12:05:** finish `coast.py 1 2` (delete `coast_1.started` first), then `gaps.py` (written, never run), for the exact zones, files and hours.

VERDICT: simplest
