# T-7201 plan: dunes, sandbars and Thai temples join the attractions list; closed and private places leave

Planner, 2027-01-01, read only, against master 96ec3f14f and the 12-18 answers in data/built/attractions. Scripts and
tables: artifacts/trainworld/scratch/t7201/ (`dry.txt` the dry run, `signs.txt` every closing sign, `gaps.txt` classes
with no counted kind). Today's code on today's caches gives the same 33,746 Wikidata rows as the shipped file, so the
closing half below is a real dry run. **The "in" half needs new Wikidata answers**: step 0 and step 2. Nothing was sent.

## Step 0 is done (world data, 01-01; scratch/t7201/step0.txt); this wins over the text below
- **Amanohashidate (Q259727) is a shoal (Q28337), nothing else**, so the sandbar kind is Q28337 (no item is filed under a class called sandbar). Wat Pho (Q1059910), Wat Arun, Wat Saket (Q2063818) and Wat Benchamabophit (Q2165719) are
  wat (Q427287); Tottori is dune (Q25391). None is also a beach.
- Items with coordinates and 5 or more editions: waterfall 1,205, cave 1,032 (both counted today), rock formation (Q631305) 546, shoal 431, canyon (Q150784) 232, wat 126, natural arch (Q954501) 48, geyser (Q83471) 42, dune 38,
  spit (Q217101) 32, tombolo (Q498274) 4. None is larger than both, so all go in. Gorge has no class of its own here. How many already have a counted kind wasn't asked: step 2's report shows it.
- **Shoals are mostly banks out at sea** (Dogger Bank). `ATTRACTION_REACH_M` gives one over 2 km from homes and jobs no visits, but it would still take a share of its country's tourists and stand on the map. So a shoal, spit or tombolo counts
  only within that reach of a pack's homes or jobs, if the script can tell; if it can't, the worker reads every shoal kept and says how many stand at sea, before step 2 lands.
- **The Grand Canyon (Q118841) is a canyon by class but does not come in yet**: the limit on visits per area (`AREA_MAX`) cuts it to about 51,000, under the 100,000 floor. T-8634 brings it in. Change no limit here, and expect no row for it. Uluru (inselberg) and Ha Long Bay (bay) stay out; that question is with Anita and doesn't hold the build. Jiuzhaigou is in already.
- Jurong Bird Park has an official closing date (P3999 = 2023-01-03), so the rule drops it. Syonan Jinja has no sign: it gets its `LEFT_OUT` line. The Istana goes by OSM's office tag.
- The script's `UA` names this project to an outside service: make it `python-requests (data script)`.
- **From the plan check** (T-7201-check.md), all taken:
  - What spares a place depends on its sign. Destroyed, dissolved or closed: a ruin, a heritage listing, a visitor figure or `STILL_STANDING` spares it. Government office: only a museum class does (the Istana is a listed monument and must
    go). Proposed: nothing does.
  - The business kinds include theme park (Q2416723).
  - Shoals, spits and tombolos are kept only within `REACH_M` of a pack's cells, with `pack_cells()` and `nearest()` from attractions_osm.py. That is settled; the "if the script can tell" above falls away.
  - Say what `--no-osm` does once the OSM places are read before `gone_ids`.
  - `PV_UA` becomes neutral too: one `UA` for the whole script.
  - The new test cites `docs/data-register.md` "Which places are attractions".
- **The build now is step 1 only.** Step 2's files (attractions.json, the changelog item) are not touched.
- Step 2's two small map files and the 4.0 GB page view stream need Anita's yes first; world data asks when the time comes.

## The rule
- **In**: a place counts when its class is one of `KINDS`. `KINDS` gains the wat and the landforms people travel to stand in front of: dune, sandbar (with spit and tombolo), canyon (with gorge), geyser, natural arch, rock formation.
- **Out**: a place leaves when Wikidata or OSM says it is gone, shut or a government office, and nothing says it is still visited.
- Nothing simpler: both halves extend a list that exists (`KINDS`, `gone_ids`). No new floor, factor or pass. Track rule rows: 0 added, 0 removed.

## 1. Where each place is lost or kept today (pipeline/attractions_json.py unless said)
| Place | Today | Why |
|---|---|---|
| Tottori Sand Dunes (Q780905) | not in the file | Never fetched: `PATTERN` (:205) asks for `KINDS` (:60), which has no dune. OSM has it (8 languages), but `counts` (attractions_osm.py:434) drops it for `leisure=nature_reserve` |
| Amanohashidate | not in the file | Never fetched, same line. Not among the OSM places read either. Its classes aren't on disk |
| Wat Arun (Q724970) | 398,000, as an OSM place | Never fetched from Wikidata: class wat (Q427287) is under no counted kind in the cached `ancestors`. The OSM fill gives it residents only, no tourists |
| Wat Pho | not in the file | Never fetched, same cause (inferred: its class isn't on disk). No OSM place for it in the harvest |
| Syonan Jinja (Q7662965) | 411,000 | Kept: no end date, no state, class only "Shinmei shrine". **No closing sign on disk** |
| Jurong Bird Park (Q1547682) | 684,000 | Kept: no end date, no state. **No closing sign on disk** |
| The Istana (Q843531) | 1,044,000 | Kept: class only "palace", so `RESTRICTED` (:84, :806) misses it. OSM tags it `office=government` |

The wat gap is general: only 6 items in the answers have class Q427287, each let in by a second class. OSM names 130
Wikidata temples in Thailand, Laos, Cambodia and Burma that the file lacks (Wat Phra Kaew, the White Temple, Ayutthaya's).

## 2. What the class rules let in
**The floors do not carry this.** Of places with 5 or more Wikipedia editions, the file keeps 94% of Buddhist temples
(median 434,000 visits), 74% of caves (254,000), 58% of waterfalls (259,000), 47% of hot springs (358,000). Tourists follow
views to the power 0.4, so 100,000 visits takes only 68 views a year in Thailand and 794 in Japan. The choice of class
decides, so count each class before adding it (step 0).
- **Left out on purpose**: cape, cliff, valley, bay, peninsula, forest. Those are mostly articles about geography. Mountains, lakes, islands, beaches and national parks stay in `NOT`. Also monastery (245 rows are in through a second class; it would bring Europe's abbeys): a possible later task.
- **Class ids**: wat Q427287, dune Q25391 and canyon Q150784 are confirmed by their members on disk. The others come from step 0.
- **A landform also classed as a beach** would still drop (`NOT`). If step 0 shows that for Amanohashidate, free `beach` for the landform kinds only, beside `NOT_UNLESS_KIND`. A park or protected-area class is already freed for every kind.

What the named places would draw, by page views a year (their real views aren't on disk; Senso-ji has 169,000 views and
2.59M visits, Tottori Castle 65,000 and 646,000):

| Views a year | Tottori Sand Dunes | Amanohashidate | Wat Arun and Wat Pho, each |
|---|---|---|---|
| 20,000 | 412,000 | 390,000 | 1.64M |
| 60,000 | 624,000 | 593,000 | 3.31M |
| 150,000 | 877,000 | 843,000 | 5.04M |
| 400,000 | 1.27M | 1.23M | 6.71M |

All are within 2 km of homes in a pack (835 m, 1,184 m, 40 m, 191 m), so the game gives them trips.

## 3. The closing signs
| Sign | Rows in the file | Rule | Out |
|---|---|---|---|
| End date (P576) or state "demolished" | 0 left (617 candidates, 349 rows, went out 12-18) | as now | 0 |
| Class "destroyed building or structure" (Q19860854) | 159 | out, unless spared | 116, 47.4M |
| State permanently closed, abandoned, closed to the public, out of service | 90 | out only for a business kind (museum, zoo, aquarium, amusement or water park, planetarium, casino, opera house, big wheel, observation tower) | 4 more, 1.7M |
| State "proposed" | 1 | out | 1, 1.9M |
| OSM `office=government` on the same Q-id | 11 | out, unless a museum | 9, 4.9M |

Spared: a ruin or archaeological site, a heritage listing (P1435), a visitor figure, `STILL_STANDING`.
- **Destroyed class**: Yokohama Dreamland 2.10M, Odantapuri 1.54M, Multan Sun Temple 1.52M, Xuanwumen (Beijing) 1.48M, McDonald's #1 Store Museum 1.45M, Great Palace of Constantinople 1.34M, V-3 cannon 1.07M, Old Palace (Istanbul) 1.05M, Chateau de Saint-Cloud 0.92M, New Frontier casino 0.80M. Probably wrong: V-3 cannon, Palace of Coudenberg 0.64M (both can be visited), Bibi-Heybat Mosque 0.61M (rebuilt). Heritage was only asked for places with an end date; asking it for these too (below) should spare some. The rest go in `STILL_STANDING`.
- **Closed, business kinds**: Nara Dreamland 1.19M, Goethova vyhlidka 0.18M, Carriage Museum 0.15M, Museo Pablo Casals 0.14M (six more, such as El Rancho Vegas and Bolshoi Kamenny Theatre, are in the destroyed class). Why not every kind: the state also sits on ruins people visit (Haapsalu, Balvenie, Blackrock and Dundrum castles).
- **Proposed**: Disneyland Abu Dhabi 1.89M. "Under construction" is not used: Legoland Shanghai 6.06M has it and is open.
- **Government office**: Cipanas Palace 1.17M, The Istana 1.04M, Warsaw's Presidential Palace 1.02M, Ajuria Enea 0.41M, Grassalkovich 0.32M, Lithuania's Presidential Palace 0.31M, Goldstein Palace 0.28M, Dar Hussein 0.16M, Summer Archbishop's Palace 0.15M. Kept as museums: Bandeirantes 1.60M, Museum Mulawarman 0.20M.
- **Not used**: class "official residence" (25 rows; at least 8 open, such as Madrid's Royal Palace and Holyrood); OSM `building=`, `landuse=` and `shop=` (Fallingwater is a house, Suzhou Museum is commercial land); "decommissioned" (heritage railways).
- **Syonan Jinja and Jurong Bird Park**: ask for the official closing date (P3999) beside P576. If either still has no sign, it gets a line in `LEFT_OUT`, as Oatlands Palace did ("gone, and Wikidata has no end date"). That names a place to drop, never to draw.

## 4. Dry list
- **Closing rule alone (done)**: 130 places out by the rule, 55.8M; 4 more go with them (three at the 100,000 floor, and Warsaw's Mickiewicz Monument 0.38M, probably merged into a neighbour that comes back). 52 come in, 8.5M: neighbours no longer merged into a dropped place (Prahladpuri Temple 1.44M, Fort Winiary 0.47M, Oratoire du Louvre 0.38M) and places at the floor. World 18,882.1M to 18,875.7M. Japan 771.5M to 770.3M, Thailand 163.9M to 164.1M, Singapore 51.6M to 50.9M (about 49.8M once the two without a sign go). Out in Japan: the two Dreamlands and Miyazu Castle. None in Thailand. The 30 largest each way: `dry.txt`.
- **With the named places and two more Bangkok temples (Wat Saket, Wat Benchamabophit) at 400,000 views, the top of the range, on top of the closing rule**: Japan 771.5M, Thailand 174.5M, Singapore 50.9M. A country's total moves less than the new places' sum, since they share its tourists.
- **The whole "in" list can't be made from disk.** Step 2 makes it.

## 5. Steps
**Step 0, orchestrator, before the build: two small queries to qlever.dev** (prefixes as `PREFIX` in the script).
1. The named places: P31 with English labels, coordinates, editions, P576, P3999, P5817, P1435 and P1366 (replaced by) for
   Q780905, Q724970, Q2165719, Q7662965, Q1547682, Q843531, and the items whose en.wikipedia article is Amanohashidate, Wat Pho
   or Wat Saket. 9 items, under 100 rows, a few KB.
2. For each class with the English label wat, dune, sandbar, shoal, spit, tombolo, canyon, gorge, geyser, natural arch or rock
   formation: its Q-id and how many items under it (P31/P279*) have coordinates and 5 or more editions, and how many of
   those have no `KINDS` class yet. One row a class, under 40 rows.
   Read beside waterfall (1,202) and cave (1,031), asked in the same query. A landform class larger than both is left out.

**Step 1, code, can land now** (one worker, about 45 minutes; T-6922's and T-7070's landings were 60 to 240 lines).
- `KINDS`: the wat and the landforms step 0 confirmed. `ICONS`: the wat under temple, the landforms under nature.
- `gone_ids` takes the three new signs; `fetch_gone` asks P3999 with P576, and asks "standing" of places with any closing sign.
- `attractions_osm`: one read of the places files gives both the OSM places and the tags by Q-id, so `office` is read once.
- `report`: places out by sign, and places in by kind, each with the 30 largest. Boxes for Tottori and Singapore.
- `LEFT_OUT`: the two Singapore places if step 0 finds no sign. `GONE_STATES`'s comment says why closed is for business kinds only.
- It lands without changing the game: nothing runs this script by itself. The changed `PATTERN` makes the next run ask again.

**Step 2, data, after 0.6's release branch is made**: two queue jobs, then a landing. Ask `rebuildq.py` for the slot.
1. `attractions_osm.py run`: the world plan now names two extracts with no places file (District of Columbia, Rhode Island), and
   the build stops without them. Two small downloads.
2. `attractions_json.py --report --out <scratch>`: the changed `PATTERN` clears wikidata.json and gone.json and asks about 91,000 rows
   of items plus the new ones (about 75 MB, 6 minutes on 12-18), then article titles for new items, then streams the September page
   view dump once (4.0 GB, measured 01-01; not kept). About 40 minutes, 1 core.
3. Same answers, built twice: with and without the new kinds and signs, so two weeks of Wikidata edits don't count as the rule's work.
   Write the dry list of section 4 into notes/T-7201.md.
4. Land `attractions.json`, the docs and the changelog item together.
- **Comes along**: 511 OSM places in Brazil (383) and Turkey (128), 67M visits, from extracts read on 12-25.

## Readers of attractions.json (format unchanged, so none changes)
app/src/game/attractions.ts:57; app/src/map/attractionMarks.ts:103; app/src/workers/demand.worker.ts:54; app/src/workers/demandAttractions.ts:8;
app/src/game/achievements.ts:9; sim/src/demand/pack.rs:506 to intercity/market.rs:190; sim/src/bin/calib.rs:91, demand_mem.rs:105,
trip_bands.rs:380; pipeline/longtrip_fit.py:209; checks/lib.mjs:328. `read_places` and `osm_places`: attractions_json.py:741 only.

## What the player will see
Tottori Sand Dunes, Amanohashidate, Wat Arun, Wat Pho and other dunes, gorges and Thai temples show as attractions and draw trips.
Attractions that no longer exist or never let visitors in, like Jurong Bird Park, Yokohama Dreamland and The Istana, are gone from the
map. Lines near either kind gain or lose some riders. Nothing else changes: no new text, button or setting.

## Deletes, edit time, derived state
Deletes: none (nothing is replaced). Edit time: no change, the file is only longer. Derived state: none.

## Done when
- Tottori Sand Dunes, Amanohashidate, Wat Arun and Wat Pho are in the file as Wikidata rows (source 1), not OSM ones; the three Singapore places are gone.
- Every row out by sign and the 30 largest in per new kind are read by the worker, wrong drops moved to `STILL_STANDING`.
- `check()`'s share within 3x and within 2x of published counts is no lower than the build without the rule in the same run.
- Test: one Python unit test of `gone_ids` on a handful of made items, one per sign and one per spared reason. No game run in step 1; in step 2, one look at Tottori and Bangkok on the map.

## Production files
- `trainworld/pipeline/attractions_json.py#KINDS#ICONS#LEFT_OUT#GONE_STATES#STILL_STANDING#fetch_gone#gone_ids#build#report`
- `trainworld/pipeline/attractions_osm.py#read_places#osm_places`
- `trainworld/pipeline/test_attractions.py` (new)
- `trainworld/docs/data-register.md` ("Which places are attractions": kinds, closing signs; step 2 the counts)

VERDICT: simplest
