# T-6814 plan: the US rebuilt with no cut, California first

Planner t6814, 12-17 ~10:30, read-only. Template notes/T-6793-plan.md (Korea, shipped 12-17) and notes/T-6709-plan.md
(China). Reach stage 1 in notes/T-6293-us.md (California's 17 packs, 7 km guess). Scratch:
artifacts/trainworld/scratch/t6814/ (us_rows.py/.txt: plan rows and headers; units_us.py/.txt: solve units, 306 s;
fit_us2.py/.txt: the board's US record; info.py/.txt: disk, recent run times).

## The simplest model
**Invariant: every US pack's commute gravity comes from one joint solve at borders.json's US reach, power 1, no flat
near end, factor 1 everywhere inside the US (no state factor in any header or between packs); a pack is built again
only when its own inputs changed.** Today all 237 US packs carry the old curve d^-0.8 exp(-d/30 km) with factor 0.23
(Washington 0.45, us_rows.txt), from builds of 10-23 to 11-26 and joins with the state cut. Since e72b634b0 (12-15)
the joint solve itself gives every solved pack its country's reach, power 1, no flat end and factor 1 inside the
pack and across packs, and writes them to the header (joint_gravity.rs `domestic`, `pg.border_factor = p.border`).
The US has no newer people or jobs to take (2020 blocks, LODES 2023-2016). So the switch is **a solve, not a
rebuild**: building all 237 rows would download and read 50 state extracts (none is on disk) for nothing the switch
needs. Ten packs are built, each for a reason of its own: the nine hand metros (bal bos nhv nyc phl pvd spf wdc wor),
whose held work is all build-time (airports, water, hospitals), and Kauai (kuc), which sits in no solve unit (no
pack within 150 km: intercity.solve_auto prints "no joint gravity"), so only a build gives it the reach.

**State lines need nothing more.** admin1_default left borders.json on 12-15; build_city.add_gravity builds every
country with a reach at factor 1; the solve writes factor 1 over 0.23 and Washington's 0.45. Pack headers keep their
`regions` (states), which then weigh nothing. CA-US 0.05 and MX-US 0.08 stay.

**California runs alone first, in scratch, not as its own job.** It is the reach measurement (the brief's 7 km), as
Korea's southeast and China's Jiangsu were. A shipped California-only solve would solve 17 of the Pacific unit's 27
packs, then the US solve would solve them again: a second fit settle, market step and freeze (about 1.5-2 h) for a
state the board does not show (its US row is national).

Landings and jobs: **one Sonnet worker** (sweep, then the prep landing), **two queue jobs** (build the ten, solve
the US). Track rules: not touched.

## 1. The worker (Sonnet, Tooling, in a tree; before any US job)
**Step A, the reach sweep** (scratch, nothing live written; stops and reports before step B on a surprise below).
- Copy artifacts/trainworld/scratch/t6293/kr/sweep.py to its scratch (claim name `fitus`, `--cores 3`), units.json
  with two sets from units_us.txt: `ca` = the 17 California packs (lsn riv veu snd snc ken tlr fru mny ssl snq scy
  snf smu sca bte ssa), fixed = the Pacific unit's 10 other members and its 20 fixed (CA, MX, US packs); `ne` = the
  Northeast unit as listed (35 members, 37 fixed).
- Runs `ca:US:7 ca:US:10 ne:US:7` on 3 world-pool cores. Times seen: Jiangsu 41 packs 12.6 min, Korea's southeast
  9.2, Brazil's centro-oeste 82.5 on one thread: **about 20-90 min wall**, plus 3 min to build the two programs.
- Reads: CA between against the census's **3.12** (17 packs, ACS 2016-2020, T-6293-us); CA far (all trips over
  10 km) beside NHTS 2017's national 0.262; CA mean commute (copy t6293/kr/mean_km.py, straight x 1.3 for route)
  beside NHTS 2017's California home-to-work trip length from the microdata the board's targets came from (read only
  if it is on disk); NE between against its census **3.37** (unit) and the Boston-Washington core's 2.28 (bal bos
  hfd nhv nyc phl pvd spf wdc wor, summed from report.json's by_pack).
- **The reach R**: where the line through CA's 7 km and 10 km points meets 3.12, to a whole km, never under 5 (her
  floor). If R falls outside 6-11, one more CA run at R to confirm.
- **Surprises that stop the worker and wait for her** (each would end with the board holding the US after a 5-8 h
  queue): CA far at R under 0.17 (the national bar is 0.157, 40% under 0.262: between and far then pull apart and
  she picks); NE between at 7 km over 4.72 (1.4x its census: the state lines' removal overshooting where it matters
  most, NYC); CA's mean commute route under 0.6x NHTS's. Otherwise step B.
- Results go into notes/T-6293-us.md as "Stage 2" (table as Korea's in T-6293-asia.md), data-register.md line 234.

**Step B, the prep landing** (code and docs; no job may run while it lands, since borders.json is a hand input the
solve stage hashes).
- `pipeline/borders.json` `commute_reach_km`: add `"US": R`.
- T-3568's stage 2: `build_city.build_water` passes `water.build_mask(..., source=cfg["water_source"])` when the
  config has one (the Canada branch stays), and the nine configs take `water_source` = OSM water with piers cut
  over their world_plan row's `extracts` (one copy of each state list, read at use); the TIGER branch
  (`water.water_geometries`, `TIGER_AREAWATER`, the AREAWATER `sources` entry at build_city.py:1121) goes if nothing
  else calls it (grep first).
- Dead US curve keys (every country has a reach since T-6640, so add_gravity's else branch is reached only by test
  fixtures with no reach): `BORDER_FACTOR_US`, `DECAY_POW_US`, `DECAY_KM_US` (build_city.py:81-95, 975-979),
  Washington's `border_factor` 0.45 (build_city.py:191), usa.plan_hooks' three keys (usa.py:326). Grep found no
  other reader in pipeline, tools, checks or app. If a test pins one, the worker asks before changing it.
- Queue: `rebuildq.py drop t1933-us` (its work rides in job 1), then add job 1 (section 3).
- Docs, the US's curve and factor written as current rules today: demand-kernel.md 17-27 and 57-60 (rewrite to the
  reach rule, factor 1), demand-worldwide.md 444-453 and 476-482 (the US curve and "Border factor": the US takes its
  reach R from ACS between, T-6814), adding-a-city-by-hand.md 330 and 332 (US regions factor, water from OSM),
  data-register.md 35 (US rebuilt in T-6814), 234 (LODES OD no longer the curve's source), 410 (hospital relations
  in the nine). zones.md 127 and 378 quote d^-0.8 exp(-d/30 km): check whether 378 is the joint solve (rewrite) or
  the zone planner (keep). wiki: grep "state line" and "0.23".
- Done: `node trainworld/checks/gates.mjs --change tooling`; `venv/Scripts/python.exe -m unittest
  trainworld/pipeline/test_crossunit_borders.py trainworld/pipeline/test_osm_water.py`; `rebuildq.py check`.
- **Time**: sweep 25-95 min wall mostly waiting, code and docs 25-35 min (T-6793's prep worker, about 30 min). Landing 10.

Callers and readers checked for what step B changes: `commute_reach_km` (borders.py:42 `commute_reach`, cross.rs
`commute_reach`, fit_board.py:43, 344, 410, 442, build_city.listed_reach, tier0.choose_curve: all read any entry);
`water_source` (build_city.py configs 123-534, tier0's water step; build_water is the hand-US and hand-tier path's
only water reader); `BORDER_FACTOR_US`/`DECAY_*_US` (build_city.py and usa.py only); `border_factor` header field
(read_pack.py:67, fit_board.py:329, coarse_zones.py:46, curves/t314_loo.py: all read whatever the solve writes).

## 2. Everything held for the US, and how it folds
- **Queue** (notes/rebuildq.json read 12-17 ~10:00): one job touches US rows, **t1933-us** (the nine rebuilt so each
  airport's jobs sit on its terminals; task T-1933 closed; hold "until T-5548, T-1189, T-203, T-548, T-235", the
  old one-US-rebuild-with-0.3 plan, D-US, now void: her 12-12 took the state cut out). Dropped; its rows are job 1's.
  No other job names a US or PR row.
- **T-1933**: airport_jobs.move_to_terminals runs in build_city's block path (build_city.py:1095), so job 1 does it
  for the nine (JFK, LGA, EWR and the smaller ones, notes/T-1933.md).
- **T-203** (P3, hospitals mapped as relations): world_run's build clears each row's t142b caches
  (clear_row_caches, T-2437), so job 1 refetches the nine's medical sites with the fixed query and re-enriches them
  (build_city.py:1147). Then `hospital_beds.py pool` once after job 1 (writes pipeline/hospital_beds.json, read by
  later builds only). T-203 closes then.
- **T-3568** (P2, OSM water for the nine TIGER packs): its code is step B, its build is job 1. Its goal's measure
  (NYC shore error p99 within 13-20 m) needs T-3553's scripts, not kept: T-3568 stays open for that measure only.
- **T-548, T-235, T-142, T-1019**: closed 11-30, nothing to do.
- **Not in this run**, all needing a build of the 228 zone rows: T-315 (IPEDS in US rows), T-6712 (where US long
  trips go, after T-6716, market work), T-1345's LODES lumps (P4), T-4918 or T-6033 for US islands and exclaves (not
  measured here). The 228 zone rows keep their November builds; only their gravity changes.
- **Puerto Rico** (5 packs, its own registry country and solve unit viq-pr, not on the fit board) is left out: see
  "Not asked for".
- **No `--her` hold touches the US.** Her standing calls: 12-12 one reach per country, state lines removed.

## 3. Queue jobs, in order (6 cores; `{cores}` = world_cores, 6 now)
Job 1 is added at step B's landing. Job 2 is added once job 1 has ended clean (it holds the nine and kuc too, and
`add` refuses rows two unfinished jobs share), with no `after` and no rebuildq.py change.

| # | Job | Command | Rows | Est. |
|---|---|---|---|---|
| 1 | t6814-us-build | `world_run.py build T-6814 bal,bos,nhv,nyc,phl,pvd,spf,wdc,wor,kuc` | 10, end gated | 1.5-3 h |
| 2 | t6814-us-solve | `world_run.py solve T-6814 US` | 237, 10 units (kuc in none) | 3-5.5 h |

```json
{"id": "t6814-us-build", "task": "T-6814",
 "what": "the nine US metros built again at the US reach (airport jobs on terminals, OSM water with piers cut, hospitals mapped as relations) and Kauai, which no solve reaches; no solve",
 "kind": "rebuild",
 "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "build", "T-6814", "bal,bos,nhv,nyc,phl,pvd,spf,wdc,wor,kuc", "--jobs", "{cores}"],
 "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "need_gb": 4, "est_min": 150,
 "note": "replaces t1933-us (T-1933, T-203, T-3568); 14 state extracts to download (about 1.8 GB); rows end gated and wait for t6814-us-solve; world_run backs up the countries the rows touch"}
```
Job 2, added after job 1 ends clean:
```json
{"id": "t6814-us-solve", "task": "T-6814",
 "what": "the US solved with no cut at its fitted reach: all ten solve units, the market, the fit settle and a freeze; ships the ten rows job 1 gated",
 "kind": "rebuild",
 "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "solve", "T-6814", "US", "--jobs", "{cores}"],
 "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "need_gb": 3, "est_min": 270,
 "note": "fixed in the solve: CA (Canada) packs beside the Northeast, East North Central, West North Central, Mountain and Pacific units; MX beside West South Central, Mountain and Pacific; PR not touched"}
```
- **kuc ships from job 2 with no unit**: world_run.solve_places ships every gated row no failed unit blocks
  (`ship = set(gated) - blocked`, world_run.py:1356), after the market step.
- **Units** (units_us.txt, intercity.solve_units read directly, 12-17): nyc-us-northeast 35 packs 68.2M (fixed 37:
  22 CA, 15 US), atl-us-south-atlantic 42 53.4M, cic-us-east-north-central 38 46.4M, snd-us-pacific 27 51.4M,
  hos-us-west-south-central 29 40.4M, pho-us-mountain 22 24.3M, sts-us-west-north-central 18 21.7M,
  nal-us-east-south-central 21 19.6M, hoo (hoo hwa) 1.4M, anm (anm fab) 0.6M; kuc alone. Again after job 1
  (`--dry`, section 4).
- **Nothing else writes US, CA or MX packs from job 1 to job 2**: `hold` any other packs writer meanwhile (the ten
  sit gated, built at R but not jointly solved, until job 2).
- **Hours.** Job 1: 14 extracts to download one region at a time (Korea's 0.23 GB took 6.6 min, read 4.8), so
  download and read 40-80 min; builds on 6 slots, nyc the long one (seo's 26M took 8 min, 5.3 of them routes; nyc's
  network is larger), 20-45 min; Overpass fetches for terminals, medical and hospital buildings per row; gate 10-15
  min. Job 2: China's solve ran 7.0 h for 716 packs in 28 units (25,099 s): units 4.3 h (9 min a unit of about 40
  packs), market 44 min, drives an hour (China's places had moved), outlines to place index 20 min, fit refresh
  25 min. The US: 10 units 1.5-3.5 h (larger, sparser packs than China's), market 15-30 min, drives short (only the
  nine's places moved), 10 min of outlines and names, fit refresh 15-30 min, freeze up to 30 min. **Queue about
  5-8 h**, after the worker's 1-2 h.

## 4. Before the US run
1. Read each job again: age, task T-6814 open and not taking, kind, places against this plan; t1933-us gone.
2. `--dry` (read-only): `world_run.py build T-6814 <ten ids> --dry --jobs 6` before job 1 (two regions: the nine's
   13 state extracts, Hawaii for kuc) and `world_run.py solve T-6814 US --dry --jobs 6` before job 2 (10 units as
   above).
3. **The with-cut measure exists**: the board's US record, measured 12-17 07:38 (label "T-6732 rule, 12-17", reach
   10, packs on the old curve): trips **3.152** (NHTS 3.132), far **0.234** (NHTS 0.262), between **4.212** per 100
   (ACS 3.313). Job 1 re-measures the US under the packs lock with ten new packs in it, so the board's "before"
   column after job 2 is that mixed state: compare against the three numbers here. No extra measure step.
4. **The smallest test of the riskiest step is job 1's first minutes**: the nine are hand configs world_run has not
   built (seo was the first hand row it built, 12-17), with a new water source and Overpass fetches. Look 5 minutes
   in and again when nyc's build step ends: build_city's water line names OSM, `pop` and jobs totals as before
   (T-1933: totals unchanged by the terminal move). The no-cut solve itself was shown in scratch (step A); a solve
   that misses SETTLED writes nothing, so a failure costs one `again` of job 2.

## 5. After job 2
- **The three numbers against the with-cut game** (3.152, 0.234, 4.212; never against the 10 km default): *between*
  expected **3.0-4.3** per 100 (California's own fall from 4.14 to 3.12 by construction; the state lines add back
  what 0.23 held down, most in the Northeast, step A's NE run says how much) against ACS 3.31; *far* expected
  **0.17-0.21** (a 7 km reach shortens commutes; Korea went 0.301 to 0.199) against NHTS 0.262, inside the bar
  (0.157); *trips* within 2% of 3.152 (commute counts do not move with the reach). Inside these, with the board
  accepting it: `fit_board.py yes US` is not needed (no miss) and carry on. **Surprises that wait for her**:
  between over 4.64 or under 1.99, far under 0.157 (the board holds the freeze), trips moved over 2%.
- Headers: all 237 US packs at decay_km R, power 1, flat 0, border_factor 1 (kuc from its build, the rest from the
  solve); a script over data/packs/*.json.
- Airports (T-1933): the nine's terminal cells carry the moved jobs (notes/T-1933.md's table: JFK's 27,472 on 6
  terminal sites, LGA 10,547, EWR 4,370); jobs within 3 km of JFK, LGA, EWR, BOS, PHL, BWI, DCA, IAD unchanged
  within 1%.
- Hospitals (T-203): the nine's medical audit lines name relation sites (none before); then `hospital_beds.py pool`.
- Water (T-3568): each of the nine's header names OSM water; a look at Manhattan's and Brooklyn's piers on 8800.
- **Riders on real networks before any publish** (world-run.md "Riders on real networks", about 45 min on 4
  cores): `riders_check.py` with the NYC real save named, so she sees NYC's daily rail trips and the lines that move
  most. Expected: commuter rail (LIRR, Metro-North, NJ Transit) down as commutes shorten, PATH and the subway up;
  the size is not known before the run. NYC is the test save for perf_bench and figure diffs: from this freeze its
  data differs from v0.4.7's, which a bench note should say.

## 6. Disk
57.1 GB free (12-17 ~10:00), floor 40 (rebuildq MIN_FREE_GB), so 17 GB of room before the Philippines' run takes
its share. Job 1's backup: the US and the countries its rows' units touch, under 0.84 GB (all of US, PR, CA, MX, VG,
VI's 402 packs). OSM: 14 extracts about 1.8 GB plus their caches (water, piers, admin) about 1 GB until the run
ends. Rebuilt packs and res-9 copies about 1 GB; solve stages are hard links; the freeze about 1 GB. **Low point
about 52-54 GB.** pre-T6709 (China's) can go once checked if room runs short.

## Risks
- **Overpass**: the nine refetch terminals, medical sites and hospital buildings; a down server fails a build step
  (retried once after 60 s), the row fails and job 1 ends failed: `again` once it answers.
- **pop_vs_plan parks**: the nine have no plan people (as seo); kuc's people do not change (2020 blocks). Water from
  OSM can move a shoreline cell's people; the gate's people checks read it.
- **The solve's settle**: nyc's 22M and lsn's 15M solving at power 1 for the first time; SOLVE_STEPS, SETTLED
  unchanged without her word. Brazil's centro-oeste oscillated in scratch (sweep.py's note); step A shows the US
  sets' steps.
- **The freeze's 30-minute limit**: Korea's own freeze timed out re-measuring about 40 stale fit rows (T-6802).
  If T-6802 has not landed, the same can happen here: freeze by hand as Korea's was.
- **The hour rule**: nyc's routes step and the Northeast unit's solve are the long steps to watch.

## What the player will see
American commuters cross state lines as freely as county lines (New Jersey into Manhattan, Camden into
Philadelphia, Virginia and Maryland into DC, Rhode Island into Boston), on shorter commutes fitted to the census's
commuters between counties (reach R km, from 30 km on a flatter curve); airport jobs at the terminals of JFK,
LaGuardia, Newark and the other airports in the nine metros; the nine metros' water from OSM with piers as land;
hospital campuses mapped as relations drawing medical visits. Saves in the US shift, NYC's most.

## Not asked for
- **Puerto Rico**: its 5 packs still have the old cut curve (power 1.4, 16 km, flat 2) and would take the 10 km
  default at a solve of their own (unit viq-pr, minutes). The same ACS table has Puerto Rico's county flows (left out
  of T-6293-us), so a PR reach could be fitted the same way. Its own small job later, under T-5548.
- T-1933's terminal move reaches the nine only: the 228 zone rows (with LAX, ORD, ATL, DFW) take LODES jobs through
  usa.jobs, which does not call airport_jobs. Whether their airport jobs sit on the airfield was not checked.

## Deletes
`build_city.BORDER_FACTOR_US`, `DECAY_POW_US`, `DECAY_KM_US`; wdc's `border_factor`; usa.plan_hooks'
`decay_pow`, `decay_km`, `border_factor`; the TIGER water branch once the nine are on OSM (`water.water_geometries`,
`TIGER_AREAWATER`, the AREAWATER source line) if unused; queue job t1933-us. Derived state: none new (every
header's curve and factor written by the solve, as every no-cut country). Files:
- `pipeline/borders.json#commute_reach_km`, `pipeline/build_city.py#CITIES#build_water#add_gravity`,
  `pipeline/usa.py#plan_hooks`, `pipeline/water.py#build_mask#water_geometries`
- docs/demand-kernel.md, docs/demand-worldwide.md, docs/adding-a-city-by-hand.md, docs/data-register.md,
  docs/zones.md (if 378 is the solve), notes/T-6293-us.md, notes/T-3568.md

## Done when
Every one of the 237 US packs is shipped with a header at decay_km R, power 1, no flat, border_factor 1, and the ten
rows built in job 1 carry `rebuilt_for` T-6814; the fit board's US row has the reach-R measure as live (reach R, packs reach R, chosen), its three
numbers told to her against the with-cut 3.152, 0.234, 4.212 and the surveys, no bar missed (or her look asked, if a
surprise); the nine metros' airport jobs on their terminals, their water from OSM, their medical sites with relations,
`hospital_beds.py pool` rerun; t1933-us gone from the queue; T-1933's note, T-203 and T-3568 updated (T-3568 left
with its measure); the riders check on the NYC real save done before the publish; and no player would see something
obviously wrong in the US (New York's commuters crossing the Hudson both ways, Kauai and Hawaii quiet).

VERDICT: simplest
