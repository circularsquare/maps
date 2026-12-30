# The big data run: denser city centers (T-791), with T-6033 and T-1258

**Airport answers from Wikidata (Anita's yes, 12-29 evening, typed to world data: "yes"):** the passenger counts of about 1,500 airports without a saved answer, about 1 MB in all, in one go, for every country of the run (not the US, Mexico, Japan, Brazil, New Zealand). Script and log: artifacts/trainworld/scratch/bigrun/air2/fill.py, fill.log; the file from before is before.json there. New counts change the staff of some airports at the solve: name the airports that move most in the check after each batch.

**Korea on a copy (section 7, item 4):** t791k, started 12-29 19:36, brief scratch/orchestrator/t791k-brief.md. The other three tests passed in T-791's own proof.

**From T-8271 (12-29):** the trips across zones store a share of people who would walk without rail, worked out with the car's old weight for airport trips (at most 0.152% of the airport trips across zones). The run's own trips-across-zones step works them out again for the regions it touches; the rest keep the old share, which no player can see. Nothing extra to run.


**From t791's proof (12-29):** Navi Mumbai's airport (NMI) has no saved passenger answer; the solve no longer asks by itself and would stop there. Before a batch is queued, look for every airport code of its zones without a saved answer (small airports with scheduled service too: `air2/missing3.py`) and fill them in one go (`enrich_airports.fill_wikidata_boardings`, a small query, no file). Changelog draft for the first batch: "Big cities have more jobs in the center, so expect more riders on lines into downtown".


**The rest of the 171 map files (Anita, 12-29, typed to world data):** asked whether to stay with the ten or download all 171 (about 43 GB) for the big run: "run: up to you. we should do it eventually tho". World data's pick: batches 1 and 2 go with the ten and what is on disk. If their full builds go cleanly, each later batch also gets its own countries' files (Geofabrik, only files on T-6033's list, never over osm_sweep's 15 GB on disk at once), since a pass of its own later would have to solve those commutes a second time. If they don't, those places wait for their next rebuild, and T-6033 stays open until `split_zones.py --waiting` lists nothing without a cause.


**Settled (world data, 12-29):** world data fetches the ten files itself, before the run, into data/undo/keep-osm/ (scratch/bigrun/fetch_ten.py; the sizes on the site match, 1.67 GB). Straight before a batch is queued its files are hard-linked into data/raw/osm/, then `to_build` runs, and `waiting` must not name one of them. Zones whose file happens to be on disk (Pakistan, Uzbekistan, Tajikistan, the Gulf, Ireland: 47 zones, about 20 minutes) come along. With Malaysia and the ten files the run is about 29 h at 4 cores.

**Anita's yes, 12-29, typed to world data:** these ten files from Geofabrik (download.geofabrik.de), about 1.67 GB in all, for this run: Bangladesh 356 MB; India's eastern and central zones, 602 MB together; China's Anhui, Jiangsu, Shandong, Hebei, Henan and Tianjin, 375 MB together; Vietnam 336 MB. Nothing beyond these. The run fetches them. Before queuing, compare the sizes on the site: ask again if the total passes 2 GB. Malaysia's and Kyrgyzstan's files are on disk, with a second link in data/undo/keep-osm/ (delete it after the run).

**What changed (12-29, after `T-791-check.md`):** 33 zones without a joint solve are out, the undo copy left `data/work`, the first test expects no drift, and T-6033 is cut to files on disk plus a short list. The dry runs of batches 1 and 2 match the zone lists.

World data, read-only plan. Code first: `T-791-plan.md`. Tables: `../artifacts/trainworld/scratch/bigrun/`. "Measured" = from a log or data; the rest are estimates. **About 27 hours at 4 cores or 21 at 6 (estimates), in 8 batches of 2 to 5 hours. Each batch ends in a freeze that could be published. No download for T-791 itself.**

## 1. What runs
- 4,319 zones whose jobs come from the proxy, 5.71 billion people. The rule goes in at the start of each unit's solve, inside its stage; then the commute solve, trips across zones, merge, re-gate, market, routed drives, fit board, freeze. No zone is built again from map files, except T-6033's.
- So a batch is an ordinary `world_run.py solve T-791 <countries>` queue job. No new runner.
- 33 more proxy zones have no neighbour to be solved with (Lagos, Cyprus, Mallorca, Tenerife, Malta, Iceland's capital and others, 23 million people). They wait for their next rebuild. The table still counts them. Japan, the US, Brazil, Mexico and New Zealand have published job counts and aren't in it.
## 2. Hours
Measured: solves and re-gates of 141 units, 43,150 s for 3,106 zones, at 2 to 6 cores, mostly 3 to 5. India's whole job took 190 minutes at 6 cores, Pakistan's 94 at 6, Europe's 275 at 5, China's 420 at 3 (60 of them lost on routed drives).
Every batch also pays about 1-1.4 hours once for market rows, fit board, outlines, place index and freeze (3,666 to 7,585 s in four logs). So few, large batches.
- T-8341 (ced4893ab, weekend trips) touched demand code the `market_pack` program may be built from. If so, batch 1 works out every zone's market row again, once. Its figures should not change: before batch 1 ships, compare the rows of zones outside the batch and its neighbours with the undo copy. Any difference there is T-8341 or an older row, not the jobs rule: find out which first.

| Batch, in order | Zones | Solves (h) | All, 4 cores | 6 cores |
|---|---|---|---|---|
| 1. Korea, North Korea, Philippines, Indonesia, East Timor | 363 | 0.6 | 1.8 | 1.5 |
| 2. China, Macau, Taiwan, Mongolia | 739 | 3.2 | 4.8 | 3.8 |
| 3. Europe, with Ukraine, Belarus, Moldova | 578 | 2.6 | 4.0 | 3.2 |
| 4. Vietnam, Thailand, Myanmar, Malaysia, Cambodia, Laos, Brunei | 286 | 0.8 | 2.0 | 1.6 |
| 5. India, Pakistan, Bangladesh, Nepal, Sri Lanka, Bhutan, Afghanistan | 1,185 | 3.0 | 4.5 | 3.6 |
| 6. Russia, the Caucasus, Central Asia | 288 | 1.4 | 2.6 | 2.1 |
| 7. Turkey, Middle East, Africa | 490 | 1.7 | 3.0 | 2.4 |
| 8. Canada, South and Central America, Australia, small islands | 423 | 2.6 | 4.0 | 3.2 |
| **Total** | **4,352** | **15.9** | **26.7** | **21.4** |

- The 6-core column is 0.8 of the 4-core one. Solves gain little from more cores: Spain took 671 s at 4 and 664 s at 5. Turkey, Saudi Arabia, India, Pakistan, Canada and Chile have no separate solve times in the logs, so theirs come from the length of their whole jobs or from their size. Not in the table: start tiers (`start_difficulty.py --fresh`, 14 minutes) and the riders check (45 minutes at 4 cores) before each publish.
- **Routed drives, as the Korea test found them (12-29, t791k):** not 0 places but 49. Seoul and Mokpo each have 6 km zones whose centre moved over 1 km (24 of 399, 2 of 274), and Ulsan has one zone fewer; every place within 400 km of one of them routes again. That is right, not a fault, and will happen in every batch. About 12 s a place on one core (this test, 12-28 and 12-29's runs), so at most 4,900 places x 12 s = 16 core-hours, **about 4 h at 4 cores over the whole run**. China: about 450 places, 25 minutes at 4 cores, inside the 60-minute limit. If a batch does hit it: `world_run.py step market_drives build` goes on from what is done.
- **The routed-drives change in T-791-plan.md, code item 6, must be in.** Without it add about 8 hours, and batch 2 ends "not done" at the 60-minute limit. Nights at 6 and days at 4: about three days in calendar time if nothing else needs the world cores.
## 3. AWS: no
Anita paused all AWS use on 11-30 until she says otherwise. The account also gets only one virtual core at a time and no cheap spot machines, so it would be slower than her computer. Nothing to cost or ask now.
## 4. Order
- Japan is about 70% of players and isn't touched. Batch 1 is Japan's neighbours and the smallest, so it also proves the run. China follows, then Europe. Batches 3 to 8 can swap. If an update is due, publish after whichever batch froze last.
## 5. Stopping part of the way
- Each solve unit (a country or a Chinese or Indian region) is worked out in its own stage and goes live only when its re-gate passes. A stop, fault or crash leaves that unit as it was.
- `world_run.py stop <job>` ends after the current unit; the same job later keeps the units already solved. Longest unit: Russia, about an hour.
- Between batches the game is whole: some countries have the new centers, others not yet. Within a batch, units solved and units waiting mix in the live files, but no freeze is made, so nothing half done can be published. Trips over a border between a finished and an unfinished country use the finished one's new jobs and the other's old ones, as after any single-country solve today.
## 6. Undo and disk
- Each queue job makes its own hard-link copy (`backup: true`) and deletes it after a clean end. Before batch 1, also hard-link `data/packs`, `data/built/res9`, `data/built/pairs`, the registry, market rows and `start-difficulty.json` into `data/undo/T-791/`, and keep it until the last batch is published. That is outside `data/work`, which a wipe reaches, and outside `data/built`, which the nightly backup would copy whole. Those folders hold 6.8, 4.9 and 1.2 GB. Links cost nothing until a file is replaced: at most about 13 GB in all, plus about 6-10 GB for eight freezes (estimate). Free on C: 105 GB.
- To go back for one country: restore its zones and their solve files from that copy, then market and freeze. T-791's text in the pack says which version a zone has.
## 7. Smallest test first (scratch tree, under an hour)
1. **Verona, Geelong, Lethbridge, Montreal, factor off:** the step gives back today's jobs by 2 km zone within 0.5%, airports aside (my replay: 0.01% or less).
2. **Moscow, no solve:** the rule on a copy of its pack. Expect the Central Okrug to go from 17.3 to about 22% of the city's jobs; a published study says about 25%. Total jobs and people unchanged; airports at their staff figures.
3. **Istanbul, Cadiz and Mumbai, no solve:** Istanbul Airport at its staff figure; Gibraltar's jobs untouched; Mumbai has no signal cache and no fine copy, so it tests that path, errands included.
   **Done 12-29 (t791k, `T-791.md`): go, judged by world data.** Its report says no-go against two of my expectations, both too strict: the 49 drives (section 2, "Routed drives"), and staff at three airports a little under their figure (Incheon 0.3%, Busan 0.3%, Cheongju 1.8%), which today's packs have too (0.2, 0.3, 1.9%): the merge into larger cells moves some jobs past the 3 km the check looks in. All 24 zones pass both gates, people and jobs the same, no fit held, trips over 10 km 19.6 -> 21.0% (board's range 22 to 28), Seoul's three central districts 20.7 -> 24.9% of the city's jobs. For the batches: expect drives above 0, and airports within 2% of their staff figure.
4. **South Korea, whole solve** (24 zones, 174 s measured): every step in order, the routed drives finding 0 places to route, Korea's fit held or not. Go on only if all four match. If Korea's average commute moves out of its fit range, stop: that is a question about the rule.
- **Dry runs of batches 1 and 2 done 12-29:** batch 1 lists 363 zones and solves 353 in 12 units; the ten left out are the nine remote Indonesian ones and Mapun. Batch 2 lists and solves 740 in 32 units: the 739 plus Shanghai, whose jobs stay. Both as expected. Working out the units alone took about 10 minutes of one core each time, 28 on a busy computer. Still to count: the places that move 1 km.
## 8. T-6033: borders, coast, reclaimed land
Settled with its author (`T-6033-plan.md` section 5): no 171 files. A zone is built in full only when its border changes and its map files are on disk, and the short list with Vietnam is downloaded (Anita's yes, top of this note). All others wait for their next rebuild. MB = as last downloaded (our logs); hours are estimates, 89 s more a zone and 148 s a file. Once a country's file is there, its zones that only gain coast or strips are built too, so "Zones" counts them.

| Files (Geofabrik) | MB | Pieces | People in them | Zones | Core-hours extra |
|---|---|---|---|---|---|
| On disk: malaysia-singapore-brunei | 0 | 7 | 17,342 | 29 | 0.8 |
| On disk on 12-29 too: pakistan 27 zones, uzbekistan 6, kyrgyzstan 3, tajikistan 2, gcc-states 10, ireland 2 | 0 | 10 | 77,988 | 50 | 1.5 |
| **Short list:** bangladesh | 356 | 18 | 253,771 | 35 | 0.9 |
| **Short list:** india eastern-zone, central-zone | 248 + 354 | 56 | 167,651 | 179 | 4.5 |
| **Short list:** china anhui, jiangsu, shandong, hebei, henan, tianjin | 44, 81, 73, 110, 52, 15 | 16 | 102,707 | 40 | 1.2 |
| Left out: every other Indian and Chinese piece with people | 2,192 | 119 | 109,845 | about 325 | about 9 |

- **The short list is 9 files, 1.33 GB, and fixes 524,129 of the 816,684 people in misplaced pieces** for 6.7 core-hours, about 1.7 h at 4 cores. Smaller still: Bangladesh with eastern India, 604 MB, 354,681 people, 0.7 h.
- Pieces over 5,000 people elsewhere, one file each: Vietnam (336 MB; Thuy Nguyen to Ha Long, 26,139), Egypt (179 MB; Ismailia to Al-Arbiin, 6,622), the Philippines (617 MB; Dalaguete to Cebu, 8,024). I'd add Vietnam only. Mexico's (Ixtlahuaca, 5,574) has published job counts and isn't in this run.
- **Expected on today's files: 29 Malaysian zones, about 11 minutes more at 4 cores.** Kyrgyzstan's 3 zones are kept too. Pakistan, Uzbekistan, Tajikistan, the Gulf and Ireland (47 zones, about 20 minutes) come along only if the sweep hasn't deleted their files by then. **With the ten downloads: 262 more zones, 6.9 core-hours, about 1.7 h at 4 cores**, most of it in batch 5 (India's two files, 179 zones). Section 2's hours don't include any of this. T-6033's own code must have landed first.
- **How a batch runs it:** first the batch's downloads, since `to_build` only looks at what is on disk and never fetches; they need a second link in `data/undo/keep-osm/` like the two there, or the sweep may take them. Then `zone_borders.to_build(ids)` splits the batch's zones into `build` (border changes and map files on disk; for a piece, both zones' files) and `jobs` (all the rest; together exactly `ids`). `waiting` names those in `jobs` that lack a file, and which. Next `world_run.py build T-6033 <build>`, which builds and gates but doesn't solve, then one `world_run.py solve T-791 <ids>` over all. Zones built in full get T-791's rule from the build itself. No freeze or publish between the two.
## 9. T-1258: do the 114 medical zones here
Yes. All 114 (89 in China, 25 in North Korea) are solved again here, and a solve redraws trips across zones. Doing medical just before saves the smaller run about 20 minutes of redraw and the market files of 18 Chinese regions.
- **The smaller run shrinks to the US:** 228 zones changed, 236 redrawn, about an hour at 4 cores (estimate, was 1.5-2). Drop `t1258-med`, take the medical zones and `near7.txt` out of `cross.txt`, rename the last two jobs.
- `t1258-med` becomes two jobs of a few minutes (command: `trainworld/pipeline/light_pass.py run ...`; the queue refuses `world_run.py step`), straight before batch 1 (North Korea) and batch 2 (China). No freeze may fall between it and its solve.
- The cost: China's medical trips stay wrong until batch 2. If T-791's code is not in within a few days, keep the smaller run as it was planned.
## 10. Queue
One solve job per batch, each `after` the one before (and after its `build T-6033` job, if `to_build` names any zone), `"min":4`, `"locks":"own"`, `"backup":true`, `"writes":["packs","registry"]`, command `{py} -I trainworld/pipeline/world_run.py solve T-791 <places> --jobs {cores}`. Batch 1: `KR,KP,PH,ID,TL`. Batch 2: `CN,MO,TW,MN`. `start_difficulty.py --fresh` after batches 2 and 8, or before any publish.
## 11. Checks after each batch
- Every zone asked for is `shipped`, and its jobs text names the rule. Total jobs, people and commuters within 0.1% of before. Fit board: no country held that wasn't before. Mean commute by country, before and after.
- `freeze.py moved`: list zones over 20%. Expect few outside the largest cities; look at each one that is under 1M people.
- One big city per batch by its center's share of jobs: Seoul, Beijing, Madrid, Bangkok, Mumbai, Moscow, Istanbul, Buenos Aires. Beijing's two central districts: 10.7 to about 12.9%. Routed drives: only places that moved 1 km, and their neighbours. Airports at or above their staff figures.
- Before publishing: `tools/release/riders_check.py`. Up to 16% on one line is expected in Seoul, 12% in Moscow.
- **As one script:** `artifacts/trainworld/scratch/t791after/after.py <old freeze> <new freeze> <batch id> <countries>` (read only, about 2 minutes a part). Commuters may move up to about 1.5% per zone in countries of T-7041's list while the country's total holds.
- **Korea and the Philippines (12-30, freeze 20261230-035528):** good. Seoul's center 20.7 to 24.9% of jobs, Pyongyang 41.9 to 45.7, Manila 11.7 to 14.4; mean commute KR 5.96 to 6.64 km, PH 5.78 to 6.20.
## 12. What Anita is told
- **Before:** the hours, that Japan doesn't change, that saves keep working but riders on lines into big centers go up and outer lines go down, by up to 16% on one line in Seoul (estimate).
- **After batches 1 and 2, then at the end:** what is in, one city's before and after, and that it is ready to publish. Publishing waits for her word.

VERDICT: simplest
