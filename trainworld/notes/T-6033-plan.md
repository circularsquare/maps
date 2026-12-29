# T-6033 plan: small exclaves, coast and reclaimed land, in every build from now on

**Call made mid-build, 12-29 11:49 (orchestrator, answering t6033's question 1):** Yes, scratch/t6033/build for the copies and pictures. Leave the diagnosis files beside it as they are. Question: "Brief specifies scratch/t6033build but writable scratch is t6033 only and already contains diagnosis. May I use scratch/t6033/build for copies instead? I recommend this to keep prior work intact."

**Call made mid-build, 12-29 11:50 (orchestrator, to t6033):** One more thing: your plan is notes/T-6033-plan.md, with its Settled paragraphs. The task pointed to notes/T-3033-absorb-plan.md until now, an older plan for Dagestan: don't build from that one. No answer needed.

**Call made mid-build, 12-29 12:06 (orchestrator, answering t6033's question 2):** Yes to both. 29 was an estimate: keep the rule, take the 31, and say in the report what lwa, nba and pnt gain and why kta drops out. The whole-zone proof is as you list it, no solve and no freeze; one zone is enough, best Seremban or Kluang, since a piece moves there. Question: "On shipped MY borders settlement with the stated thresholds selects 31 builds vs estimated 29 (plus lwa nba pnt, minus kta). I will check the areas and keep the rule rather than force the count. Also is completed build_city plus stations places routes merge and everyday in scratch the desired whole-zone proof? I plan that without any solve or freeze."

**Call made mid-build, 12-29 12:21 (orchestrator, answering t6033's question 3):** No date: a mark in what was built. zone_borders writes it where a zone's border source is already recorded (the boundary's or pack's source text), and --waiting reads it: marked on both sides of a piece = a fault, else waiting. A date breaks for builds from an older tree. If no such source text exists for some kind of zone, say which kind and count those as waiting. Question: "The waiting audit needs a landing cutoff absent a landing timestamp. I recommend date 2026-12-29 with a same-day check of the boundary source or a run flag on new builds, so builds today count. Which do you prefer?"

**Call made mid-build, 12-29 12:54 (orchestrator, to t6033):** Neon's review: artifacts/trainworld/review/t6033-T-6033-final-20261229124846019682-neon.md. Good work, the pictures are right. Fix all seven, the cause each time and not the place, each with a test: 1 first, it breaks Anita's rule: foreign_land drops Pakistan, India, Russia and Israel outside the disputed boxes, so land could cross those borders. Every other country's land is foreign everywhere; the boxes only decide who holds the disputed part. Tests go through own_side and foreign_land themselves, not a mock: India and Pakistan in Punjab, Ukraine and Russia near Kharkiv, Syria and Israel, and also Monaco, Andorra and the West Bank. 2 parked rows on a restart. 3 test_of builds. 4 made.json and the stop check between downloads. 5 boundary_drawn out at its source. 6 the piece's own country before the 90% count. 7 the 500 m test, both sides. 8, from me: where a piece moved, slivers under 0.1 km2 stay behind (Rembau, and east of Melaka, in your picture). A hole closed in by zones has no lower limit: it joins the zone with the longest edge. The 0.1 km2 floor is only for loose land open to the sea. Show that the 37 drawings have no closed hole left, and make the Seremban picture again. Report in 15 lines.

**Settled after the second check (world data, 12-29; T-6033-check-2.md). Where the text below differs, this holds.**
1. **Restart.** `settle` counts every row of the run, also those built or parked in an earlier attempt, as fixed neighbours by the border on disk. When a move of the run has only one side built, the restart builds both sides again; so a piece never has to pass as loose land.
2. **Between zones of one run, `settle` alone cuts borders against each other**; `cut_packs` keeps doing it against zones outside the run.
3. **`prepare`** runs after `country_inputs` and holds each extract's lock while it downloads and reads, as `region` does today.
4. **`split_zones.py --waiting`** calls a piece a fault only when both its zones were built after this landed. An entry in `run.moves` goes away once both sides have shipped and the freeze passed.
5. **Planned US rows** get the settled outline as their boundary (`usa.py` sets `boundary_drawn`, `tier0.py` writes it). `zone_borders.outline` returns a path and `cfg["boundary_file"]` holds it.
6. **Country of a piece** for rows without units (Japan, hand-built cities): the config's or registry's country. A piece touching an area left out on purpose is refused whole; that border is never drawn along (its data has no open licence).
7. **`to_build`**: a zone needs its map file and its admin cache on disk, and a piece needs both its zones in `ids`.


**Settled (Anita, 12-29):** "for exclaves that are like... fixing them would break an international border, we dont necessarily have to do those. just exclaves that are within one country should be automatic cleanups". So a piece moves only between two zones of the same country, and never when the piece itself is another country's land, also where a zone holds guest countries. A test covers both. Section 2 already says the first.
**Settled (world data, 12-29):** no 171 downloads. The big run does the zones whose OpenStreetMap file is on disk (Malaysia) and perhaps a short list Anita says yes to; the rest go with their next rebuild.

Read-only diagnosis, 2026-12-29. Scripts and results: artifacts/trainworld/scratch/t6033/. The code lands before T-791's run; Malaysia's borders are done in that run.
Revised after `T-6033-check.md`: all nine points are in, section by section.

## 1. Causes
- **Exclaves.** Seven pieces in Malaysia: Kluang in Melaka 46.3 km2 (10,684 people, mukim Kesang), Melaka in Seremban 13.0 (2,715) and Tanjung Tuan 0.85 (10), Seremban
  in Kuala Lumpur 0.97 (1,559), Kuala Lumpur in Seremban 3.57 (317) and 0.44 (1,741), Kuala Terengganu in Kuantan 0.23 (316). Four are mostly whole units the source draws
  apart, three are parts of one. Not a build fault: T-3033's rule runs only for `ENCLOSED_ROWS` = boy, krb, mak, urb.
- **Missing coast.** `osm_units.reclaimed` (T-3428) came on 2026-11-16; 24 of Malaysia's zones were built 11-02 to 11-07. Kuala Selangor: 3.1 km2 at 3.3367, 101.2289; Sungai
  Besar: 1.77 km2 at 3.6817, 100.9442. The sea nearest such land counts as outside too, so a dark wedge shows beside it.
- **What today's rule misses.** It sees one row's units, so another zone's land counts as an open edge and strips between two zones stay out for good. The new rule takes
  218 pieces in Peninsular Malaysia (219 km2, 14,024 people): 82 on the coast, 136 strips and holes.
- **Larut's 83.8 km2 of mangrove** (4.7291, 100.6263; nobody, nothing built). Two steps in the code can lose it. (a) Creeks are sea in OSM's coastline, so the mangrove is a detached part, and
  `osm_units.build` (lines 521-534) drops a detached part of any size with nobody in it and under 0.2 km2 built. (b) If no plan unit holds it, it is loose land, and `RECLAIM_MAX_KM2` refuses over 50 km2.
  (a) looks likelier; not run. **Builder:** draw `lru` and read its "dropped, km2" line. (a) is fixed by rule 2's last sentence; with (b) it stays out, and the report says so.

## 2. The rule (one function, no list of places)
**All borders of a run are drawn, then settled together with their neighbours': land goes to the zone of its own country that holds most of its edge.**
1. **Small pieces.** A part of a zone that isn't its biggest, up to 50 km2, moves to the zone holding most of its edge when at least 90% of the edge is zones of the piece's country or the
   sea, at least 5% is land, and no other part of its own zone is within 100 m (500 m where it has a coast). Stays: islands, bigger pieces, land across a harbour from its own city (Port Fuad, Runcorn),
   and any piece whose move would cross a national border (Llivia, Baarle). No limit by people: no piece holds over 6.7% of its zone.
2. **Land no zone holds**, 0.1 to 50 km2, 90% of its edge on zones or sea, joins the zone with the longest edge. **A hole closed in by land has no distance limit.** Only land open to the sea keeps
   today's 2.5 km reach, and an island its 500 m. So coast, peninsulas, reclaimed land, strips and holes go by one rule. A detached part with nobody in it stays when within 500 m of its zone.
3. **Land or water** is OSM's coastline on disk (2026-10-23). Tidal flats, piers and harbour water are seaward of it and stay out. A lake up to 50 km2 between zones joins one as water cells, a bigger one stays out.
4. **Country** is that of the piece's own land, from the row's `units`, never the zone's registry country. Seven rows hold two countries (Nice with Monaco, Lleida with Andorra, Cadiz with Gibraltar,
   Ravenna with San Marino, St. Gallen with Liechtenstein, Lome, N'Djamena); there each country's units are looked at apart, and a host must hold units of the piece's country.
5. **National borders are the builds' own lines**, one function `own_side(iso3, piece)`: `country_rules.LINES` first (Israel and Palestine; Natural Earth isn't asked between those two), then Natural Earth with
   `NE_REPLACE`, `NE_FIX`, `NE_INSIDE` and `DE_FACTO` as `plan_sources.de_facto` reads them, then `LEFT_OUT` (occupied Ukraine, Abkhazia, South Ossetia), which no zone takes.
6. **Also stays out:** units of the 83 planned rows not in the game (`row_extents`).

**Why 50 km2:** loose land already has that limit, and Kluang needs 46.3. World, pieces only: up to 5 km2 256 pieces, 180,814 people; up to 25, 332 and 527,819; **up to 50, 356 pieces, 445 zones,
816,684 people** (IN 142 pieces, CN 76, BD 18, RU 18, JP 8, PK 8, MY 7, PH 7, UA 6, 5 or fewer in 26 others). Those outside Malaysia wait for their own rebuild.
**20 biggest by people (Dhaka IN is the town in Bihar):** Kishoreganj to Gaffargaon BD 110,880 (Gaffargaon town itself); Dhaka to Dumra IN 70,868; Kara-Suu to Leilek KG 67,586; Dhaka to Brahmanbaria BD 54,320; Gaffargaon to Dhaka BD 42,904; Suixi to
Xiao CN 42,092; Thuy Nguyen to Ha Long VN 26,139; Kamalnagar to Comilla BD 23,092; Chattogram to Rangamati BD 20,158; Basti to Domariyaganj IN 16,325; Puyang to Shen CN 13,620; Kluang to Melaka MY 10,684; Xuzhou to
Pei CN 10,023; Handan to Wu'an CN 9,828; Rajapalaiyam to Sivakasi IN 9,511; Faridpur to Marori IN 8,368; Dalaguete to Cebu PH 8,024; Valsad to Navsari IN 7,829; Lianjiang to Huazhou CN 7,394; Parbatta to Kahalgaon IN 7,345.

## 3. When it runs: once, before the first region builds
- **New first stage of a run, `world_run.prepare(rows)`:** clear the caches of the rows that need a build, download and read all their extracts, draw every row's outline, settle them all at once, write one
  `data/work/<id>.settled.geojson` per row. Then the regions build from those files. No region reads another's half-shipped border.
- Regions no longer download or read, so `may_read`/`next_read` go. Cost: reading no longer overlaps the builds of the region before. Nothing changes for a run with one OSM file (Malaysia); a run with ten waits about 35
  minutes longer (78 s download, 148 s read each). The disk cap already counts a whole run's files together (`osm_sweep.over_cap`, 15 GB).
- **Order in `settle`:** drawn outlines are first cut along each other in plan order (today the pack that ships first wins), then rule 1, then rule 2. Neighbours outside the run count with their shipped border and don't change.
- **Neither or both can't ship.** A piece moves only when both zones are in the run; a zone rebuilt alone keeps its pieces and the run prints what waits. Each move is noted on both rows
  (`run.moves`: from, to, a point inside). `freeze` refuses while such a point lies in both shipped borders or in neither, naming the row to build again. A second run then closes it: the host takes it as a hole, or the owner is cut along the host's pack.

## 4. One reader for every kind of outline
- `tier0.build_boundary` is the only place a build opens its outline. It asks `zone_borders.outline(id, cfg)`: the settled file when it is there, else the drawn outline settled as a run of one. This covers England, France, Germany, the US,
  Japan, guests and hand-built cities (`build_city.py` outside a run) alike; their modules go on drawing their own files.
- **Japan:** `japan.boundary_file` keeps its file of prefecture features, without the added coast. Its two readers (`fetch`, the outline picture) only use the whole shape. `reclaim_coastal` and `_has_reclaimed` go.
- `row_caches` gets `SETTLED`, so a new run clears old ones. `clear_row_caches` moves from `build_row` to `prepare`, and `reused_caches` compares with the start of `prepare`.

## 5. Hand-over to T-791's run
**One call: `zone_borders.to_build(ids) -> {"build": [...], "jobs": [...], "waiting": {...}}`**, asked once at a batch's start with the batch's proxy zones. It reads shipped borders and what is on disk; no download.
- `build`: zones that need the full build. `settle` on the shipped borders gives them or takes from them a piece with people cells, or adds 1 km2 or more of loose land, **and** every OSM file of the zone is on disk (its `.osm.pbf`, or
  all of `osm_sweep.CACHES`). For a piece this holds for both zones, or neither is listed for it.
- `jobs`: all other ids; they start at the solve's jobs step. `build` and `jobs` together are exactly `ids`, no zone in both.
- `waiting`: {id: [OSM files missing]}, a part of `jobs`: zones with something to fix and no file. Only printed in the run's report.
- The caller runs `world_run.py build T-6033 <build>` (it builds and gates, no solve), then `world_run.py solve T-791 <ids>` once over all of them. Rebuilt zones get T-791's rule from the build itself. The answer is kept in the run's report, since borders change as it runs.
- **Expected:** 29 Malaysian zones (baf bit buk hik jea keg kix klu kob koe kog kta kua kul kur kut lna lru mii mnj mlk sen sep sib skz sna tbb tua ulu), nothing elsewhere unless its file is there. About 11 minutes extra at 4 cores, 7 at 6 (134 s a full
  build against an estimated 45 s from jobs on), plus reading one file. The file (256 MB) is on disk since 12-29 02:50, but the sweep deletes it when no queued job needs it: queue the run before the next sweep.

## 6. Missed rebuilds, land in the game, saves
- `checks/split_zones.py --waiting [--ids]` runs `settle` over shipped borders and prints what is left with each zone's build date: built before this landed, it waits; after, it is a fault (exit 1). **It writes no file unless `--out` is given.** Every run ends with it over
  its own ids; `tools/recurring.py` files the world's pieces monthly (9 minutes, one core).
- **Asia, tested on shipped borders.** In a zone: Kansai's first island, Haneda, Incheon airport and Songdo, Penang's airport and new islands, Tuas, Forest City, Chek Lap Kok, Macau airport. In none: Kansai's second island (0.42 km off), Busan New Port (0.08), Hong Kong's bridge island (0.15),
  which the rule takes at their next rebuild if closed in by sea; Manila Bay (0.81), Jakarta's Golf Island (0.57), Melaka Gateway (0.78), which stay out if they are islands on OSM's coastline; Saemangeum, far over 50 km2.
- Added land counts like any other: people, proxy jobs, OSM job places and airports inside the outline (`tier0.gather_cells`).
- **Saves** (from code, not run): nothing breaks. Zone ids stay and opened zones never close, so the old zone stays open though the station may be over 4.5 km from it; the new one opens on load. The station's zone name and both zones' figures follow the new line; country, fares and money don't change.

## 7. Code
- **New `pipeline/zone_borders.py`:** `settle`, `own_side`, `outline`, `to_build`, `PIECE_MAX_KM2 = 50` for both rules. `reclaimed` and its constants move here. Set operations through `geom.py` only.
- **`pipeline/osm_units.py`:** delete `ENCLOSED_KM2`, `ENCLOSED_SLACK_M`, `ENCLOSED_ROWS`, `stray_parts`, `row_shell`, `host_of`, `Shells`, `enclosed_strays`, `leave_enclosed`, the stray half of `enclaves` and the call to `reclaimed`. Unpeopled parts within 500 m stay.
- **`pipeline/world_run.py`:** `prepare`, `region_held`, `run_regions`, `build_row`, `freeze`. **`tier0.py`** `build_boundary`; **`row_caches.py`**; **`japan.py`**; **`checks/split_zones.py`**; **`tools/recurring.py`** one JOBS row.
- **Docs:** docs/world-run.md "A planned city" (Outline bullet; the new test file's top comment names it), docs/zones.md 2, one DECISIONS entry with her words of 12-10 and 12-29.
- **New `pipeline/test_zone_borders.py`:** takes the 9 tests of test_osm_units_reclaim.py and the first two of test_japan_reclaim.py, and replaces `StrayParts` and `Enclosed` in test_osm_units_held.py. New cases: enclosed piece and cape move; island, 51 km2 piece, piece across a harbour stay;
  46 km2 hole over 2.5 km deep is taken; owner alone keeps its piece; two drawn outlines never overlap; settling twice changes nothing; a planned row's unit stays out; **Monaco in Nice, Andorra in Lleida, and an Israeli piece ringed by the West Bank all stay**; `to_build` splits `ids` with no overlap and skips a pair with one file missing.
- **Other tests:** in test_japan_reclaim.py the mesh test stays, the empty-sea and cache-marker tests go with their code. test_parked_keeps_pack.py calls `prepare` before `run_regions`; its expected results stay. test_gate_chunks.py, test_row_caches.py and
  `checks/runner_fixes.py` call `run_regions` or `clear_row_caches` directly: the builder keeps their results and drops only what checked the reading of one region during the last one's builds.

**Done command:** `venv/Scripts/python.exe -m unittest discover -s trainworld/pipeline`, then `venv/Scripts/python.exe trainworld/checks/split_zones.py --waiting --ids sen,kua,mlk,klu,ulu` (lists section 1's pieces), then `node trainworld/checks/gates.mjs --change feature`.
**Queue:** Malaysia rides in T-791's job. Only if that slips: `{"id":"t6033-malaysia","task":"T-6033","what":"Malaysia's borders and coast","cmd":["{py}","-I","trainworld/pipeline/world_run.py","rebuild","T-6033","MY,BN","--jobs","{cores}"],"writes":["packs","registry"],"locks":"own","backup":true,"kind":"rebuild","est_min":120}`
**After the run:** `--waiting` over its ids is empty or each line has a cause; people and jobs of each owner and host pair sum to the old total within 1% plus the loose land's; pictures of Kuala Selangor, Sungai Besar, Rembau and Kesang.

VERDICT: simplest
