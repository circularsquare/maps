# T-6922 plan: smaller museums, zoos and parks join the attractions list (Leeds's Royal Armouries)

Planner, world data orch 18, 12-17. Written against master 76e0d1582. Nothing here was run. Diagnosis:
artifacts/trainworld/scratch/t6922-diag/report.md (cause: the Wikidata query's 10-sitelink gate).

## Mid-build calls (orch 18, 12-17 ~19:40; these override the plan below)
- **Her call: every kind drops to 5 sitelinks, with a cap instead of the ticketed split.** Her words: "i think we can
  maybe just lwoer bar. perhaps we set a safety like... maybe like a city shouldn't have more than 1 attraction per
  100k people. but yeah i think we can loer bar, churches and statues whatever." So: TICKETED and
  MIN_SITELINKS_TICKETED go; one floor of 5 for all kinds (a usable visitor figure still passes on its own).
- **The cap**: a city keeps at most ceil(people / 100,000) attractions, at least 1, the largest by visits first. A
  place with a usable Wikidata visitor figure is always kept and counts toward the cap. "City" is the game zone the
  place falls in and its people; if the pipeline has no clean place-to-zone lookup at this step, use the place's own
  people within POP_KM and the kept places within POP_KM, and say which in the report. Applied once, after the
  100,000 floor and the merges; OSM fill places count toward it too. Report how many places the cap drops, by country.
- **Done when, changed**: item 5's flood check becomes: no city over its cap, and the Leeds, London and Kyoto boxes
  list every added place by name and class in notes (she can judge churches and statues herself). Items 1-4 stand.
- **Shared data is written by the rebuild queue, not the worker** (orch 18): worker runs may not write data/built
  (twpaths.writable, T-5727). So this task lands in two: landing 1 is the code (gate, cap, cache paths, the hard
  stop), with --left; then the orchestrator queues the harvest and the fetch as rebuild-queue jobs on master's code;
  landing 2 is the build from those caches, the report, the same-run master comparison and attractions.json.
- **12-17 ~21:10, her call: no cap.** Her words: "actually lets just drop the cap and see how it goes." (The cap as
  built would have cut existing places too: Prague 52 to about 20.) cap_by_people goes; the floor of 5 for every kind
  stays. Done when item 5 becomes: the Leeds, London and Kyoto boxes list every added place by name and class in notes.

## Simplest model and invariant
- **Invariant: a Wikidata place is a candidate when it has a visitor figure, or 10 or more sitelinks, or 5 or more
  if it is a ticketed kind** (museum, zoo, aquarium, amusement park, theme park, water park, botanical garden,
  planetarium: `KINDS` keys Q33506, Q43501, Q2281788, Q194195, Q2416723, Q740326, Q167346, Q148319, matched with
  subclasses, so "military museum" and "local authority museum" count). Everything after the gate is unchanged.
- **Ticketed variant, not the general 5.** In the code, the only guard against a small place is `MIN_VISITORS`
  (100,000). Through the world tourist pool (`budget`: shared by views^0.5 over every place, wherever it is) that
  floor works as a page-view floor, and class plays no part in it. Churches, temples, statues, monuments and
  fortifications are the largest classes in `KINDS`. A general 5 would let in every one with a well-read English
  article. Nothing in the code stops that, so the general rule is not simpler. The ticketed rule is one set and
  one number, and churches, statues and monuments keep the gate they have now.
- **The gate moves from the SPARQL `PATTERN` into `build()`.** The query asks once at the lower floor for every class.
  `build()` applies the rule from the item's own sitelinks, matched kinds and figure rows. Why not a per-`?k` filter
  in the query: it would drop an item's other kind rows (a museum that is also a church, at 7 sitelinks, would
  lose "church"). Then `kinds` would be partial, and a master comparison would need a second fetch. With the gate
  in Python, master's list is the same build on the same answers with the ticketed floor set to 10.
- **Two cousins of the "caches are gone" problem, fixed at the root:**
  - The page views (6.3 GB dump, 25 min) and the OSM places (the T-2667 harvest: 78 GB downloaded, 2.5 h) were kept
    in `data/work/`, which a wipe clears. docs/world-run.md says costly inputs belong in `data/built/`. Both move
    to `data/built/attractions/` (`views/` and `osm/`), named once in `built_dirs.py`. In a tree, `data/work` is
    the tree's own and empty, but `data/built` is shared, and the nightly backup copies it.
  - `attractions_osm.osm_places` skips an extract whose places file is missing, and says nothing. Run today, it
    would write a file with none of the 18,497 OSM rows. New invariant: the file is written only from every
    shipped extract's places file. A missing one stops the build and names the harvest command.
  - `fetch()` reuses cached answers by part name, so a changed query without `--fetch` silently reads old
    answers. The cache stores the query text, and a different query starts fresh.
- Track rules rows: none added, none removed (not track work).

## The places that change
- `pipeline/attractions_json.py`
  - New `TICKETED` (the eight kinds above) and `MIN_SITELINKS_TICKETED = 5`. `MIN_SITELINKS` stays 10.
  - `PATTERN`: its sitelink filter asks for `MIN_SITELINKS_TICKETED` or a figure (the query's floor only).
  - `build`: right after `by` is filled (kinds, figure rows), drop items that fail the invariant, before the class
    rules and before `osm_rows` gets `by`. The OSM fill then sees exactly the candidates it would see from a
    query-side gate. A 5-9 sitelink church must not block OSM places within 300 m.
  - `fetch` / `main`: the cache records `PATTERN`. If it differs from the cache, start empty.
  - `PV_DIR` from `built_dirs`. Module docstring and the comment above `PV_DIR` updated.
  - `report`: add a Leeds box (lon -1.70 to -1.40, lat 53.70 to 53.90) to `boxes`. Each box line also gives its
    count of ticketed rows, so the flood check reads straight off the report.
- `pipeline/attractions_osm.py`: `WORK`'s places folder from `built_dirs` (`PLACES`; `DL` and `cells.npz` stay in
  `data/work`, since cells are rebuilt from packs). `osm_places` refuses missing places files. Docstring paths
  updated.
- `pipeline/built_dirs.py`: one constant for `data/built/attractions`.
- **Left out on purpose: tourism=gallery in the OSM fill.** The fill's comment holds ("mostly a shopfront"), and
  Leeds Art Gallery is also tagged shop=art;gift, which `NOT_TAG` drops anyway. Once it is a Wikidata candidate, its
  OSM node is dropped by its wikidata tag.

## Readers (grep, 12-17), one owner each
| Thing | Owner | Readers |
|---|---|---|
| sitelink gate | attractions_json.build | attractions_json.py:45 `MIN_SITELINKS`, :167-172 `PATTERN`, :178-182 the five `fetch` queries; :485 `views_of` reads `sl` (unchanged) |
| views cache | built_dirs (new constant) | attractions_json.py:251 `PV_DIR`, :275 sitelinks, :305 pageviews, :344 world_bank, :291/:334/:349 mkdir; docstrings :23, :250; docs/data-register.md:456 |
| OSM places cache | built_dirs | attractions_osm.py:35-38, :105-106 `places_path`, :168-172 `harvest`, :209-211 `read_places`, :332 `osm_places`, :390 `main`; docstring :7, :13; notes/T-2667.md:41 |
| Wikidata answers | attractions_json.fetch | attractions_json.py:41 `CACHE`, :355-356 `keep`, :700 `main` |
| attractions.json (format unchanged) | attractions_json.main | app/src/game/attractions.ts:37; app/src/map/attractionMarks.ts:11; app/src/workers/demandWorkerState.ts:5; sim/src/demand/intercity/build.rs:691 to market.rs:186 `set_tourism`; checks/ceiling/t1056_ceiling.rs:117-118 |

## Deletes
- The sitelink clause's `MIN_SITELINKS` in `PATTERN` (the rule now lives in `build`).
- `data/work/t1766` and `data/work/t2667/places` as cache homes (both already gone on disk).
- The silent `continue` for a missing places file in `osm_places`.

## The "0.03 views a resident" and the tourist pool
- A longer list thins two pools. Residents: each place's share of `near`, with `UNLISTED` standing in for the
  places not listed. Tourists: `weight`, the sum of views^0.5. Both constants mean something that depends on list
  length: `UNLISTED` is the views of the places not listed, and `SEEN` is how many listed places a trip sees.
- **Measure: `check()` (the budget against Wikidata's figures), new against master's, in the same run.** Master's
  figure is the same `build()` on the same answers with the ticketed floor at 10 and master's constants. It comes
  from a scratch script in the worker's scratch folder that imports the module, sets the constant and calls
  `build`/`check`/`report`. It is never checked in.
- **Retune only if new is worse.** "Worse" means the within-3x or within-2x share is lower, or the median is
  further from x1.00. Then, first, set `SEEN` to 0.6 times (new weight / master weight), worked out from the run.
  This keeps every master place's tourist part as it was. If still worse, lower `UNLISTED` in 0.005 steps until
  the median of master places' residents' part, new over master, reaches 1.0. If it is still worse after that,
  stop and report it. No new factor, no per-class factor.

## Done when (stated before any run)
1. Royal Armouries Leeds (Q7373689) is a kept row. Leeds Art Gallery (Q6515835) and Leeds City Museum (Q6515923) are
   kept, or the report names the larger neighbour each was merged into by the 100 m rule. **Expect City Museum to
   meet that rule:** it sits 94 m from Leeds Cathedral (Q1736191, 452,790 a year now), so whichever is smaller goes.
   Not "all three kept" for that reason (see Not asked for).
2. The diagnosis' named misses (New England Aquarium, Detroit Zoo, Museum of Liverpool, Kyoto Railway Museum,
   Ghibli Park, Osaka Museum of History) are kept, or each has its rule named (under 100,000, or merged).
3. `check()` is no worse than master's same-run line (within 3x, within 2x, median), after any retune above.
4. `osm_report`'s share of built people in packs with no attraction is no higher than master's same-run figure (it
   can rise if new sub-100,000 candidates block OSM places within 300 m).
5. Flood: in the Leeds, London and Kyoto boxes, the non-ticketed row count equals master's same-run count (by
   construction; a difference means the gate leaked). The added ticketed rows are listed by name and visits a year
   in notes/T-6922.md. Read the list: anything closed, a shop or an office is a finding to report, not hand-list.
6. Player check: no box where the new rows outweigh the old (box visits a year, new against master's), and the
   OSM row count against master's same run.

## Rebuild: time, cores, no Overpass
- Sources: QLever (Wikidata), dumps.wikimedia.org (page views), api.worldbank.org, download.geofabrik.de.
  **No Overpass.**
- pyosmium is not in the venv (`import osmium` fails), so the harvest needs it, as T-2667 did:
  `pip install --target <worker scratch>/pylib osmium`, with `OSMIUM_PATH` set in the harvest's `.cmd`. If the
  permission check refuses it, stop and report (the refused-command rule).
- Sitting 1 (worker, about 40 min): code and docs, then two detached runs from the tree, each with a log and a
  progress line, written into notes/T-6922.md:
  - (a) `attractions_osm.py run --jobs 6` with TW_SCANS=2: claim 2 cores (`cores.py claim 2 t6922-harvest`). About
    2.5-3 h, about 80 GB downloaded, each download deleted as it goes. There are more extracts than T-2667's 396,
    since countries shipped after 11-29. Check free disk first (6 downloads in flight).
  - (b) at the same time, `attractions_json.py --fetch --no-osm --report` (1 core): QLever parts, sitelinks, the
    25 min dump read, people near the new places. About 60-75 min. It fills the views cache, and the `check()` and
    retune work needs no OSM.
- Then the worker hands back. The orchestrator waits on (a) with wait.mjs.
- Sitting 2 (resume the same worker, about 45 min): final `attractions_json.py --report` with OSM (about 12 min,
  offline), the master same-run script (about 12 min), any retune reruns (about 12 min each, offline), then
  notes and the report.
- Wall time about 4 h. Worker time about 85-90 min.
- **How it reaches master.** attractions.json is not a world game file (`freeze.GAME` doesn't list it), so
  `run_commit.py sync` never touches it, and agent-tree's game-file refusal doesn't apply. It lands with the code in
  the tree's `agent-tree.mjs finish`, as T-2667's commit 54c5bc3bd did. One landing.

## What the player will see
About a few thousand more attractions worldwide (the diagnosis guesses 3,000-5,000), all museums, zoos, aquariums,
theme, amusement and water parks, botanical gardens and planetariums: Leeds's Royal Armouries, the New England
Aquarium, Kyoto Railway Museum. They show as attraction marks and draw attraction trips, and they nudge
touristiness between cities (`set_tourism`). Existing places may shrink a little where the pools thin, within the
`check()` stop rule. Trip figures move, NYC included (many small Manhattan museums), so the orchestrator's usual
real-NYC figure diff runs at landing. No new or changed player text. One raw changelog item (a list change a player
would notice).

## Not asked for
- **The 100 m merge** keeps one of two different places 94 m apart (Leeds City Museum and Leeds Cathedral). It was
  meant for one place drawn twice (the Louvre Museum and Palace). Should it merge only places that share a kind,
  so a museum and a cathedral both stay? Leaving it as is costs little: both sit in the same 2 km reach and zone.
- **Closed places.** Lower-sitelink museums include more that have closed. Casinos already need "not dissolved"
  (P576). Should every kind need it? Count first in this run's new rows.

## Edit time, derived state
- Edit time: nothing. It is pipeline only, and the game reads attractions.json once at load. The file grows about
  0.2-0.4 MB on 1.98 MB.
- Derived state: none in the game. In the pipeline, the Wikidata cache carries its query, and two caches move to
  `data/built`.

## Production files
- trainworld/pipeline/attractions_json.py
- trainworld/pipeline/attractions_osm.py
- trainworld/pipeline/built_dirs.py
- trainworld/app/src/game/attractions.json (the run's output)
- trainworld/docs/demand-sources.md (4.1: the gate, which no doc states today), docs/demand-worldwide.md
  "Attractions" (one clause), docs/demand-plain.md "Attractions" (the place count), docs/data-register.md (cache path,
  counts), notes/T-2667.md "Rerun" line, notes/T-6922.md (run state and results)

## Done command and tests
- No unit test: one data run checks the gate rule better, and it is unlikely to break quietly again.
- Gates: `node trainworld/checks/gates.mjs --change fix`. Budget row "Trip figures, sim": no Rust change, so no
  cargo suite. The NYC figure diff is the orchestrator's, at landing.
- Fixture: none. The run itself is the check (done-when 1-6), read from the `--report` output saved to
  artifacts/trainworld/t6922/.

## Goals
Serves D3 ("Beaches and other attractions count as places people travel to"): tag `--serves D3`. Makes no goal
less true: Performance 2 (loading within 20% of 0.4.7) is not at risk from 0.2-0.4 MB of JSON loaded once.

## Estimate and builder
About 85-90 min of one agent over two sittings (T-2667, the nearest, took 135 min including its harvest wait),
about 4 h wall. Builder: Claude Sonnet. The plan settles the design calls, and every stop rule is a number from the
same run. Move it to Opus if its master same-run figures and its claims don't match.

VERDICT: simplest
