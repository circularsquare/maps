# T-6793 plan: Korea rebuilt with no cut at its fitted 5 km reach

Planner kr-plan (world data orch 23), 12-17 ~05:30, read-only. Template notes/T-6709-plan.md (China, shipped 12-17 00:14).
Reach from notes/T-6293-asia.md (5 km, her floor). Scratch: artifacts/trainworld/scratch/kr-plan/ (rows.txt, units_kr.txt,
state_gaps_kor.txt, seo_pop.txt, dry_rebuild_kr.txt and the scripts that wrote them).

## The simplest model
**Invariant: every Korean pack is built once in T-6793, at borders.json's KR reach, on one population table (KOSTAT's
2025 census by si, gun and gu, admin_totals KR); then one solve of Korea's one unit (seo-kr), one fit settle, one
freeze.** Korea's 24 rows were last built 10-25 to 11-18 (T-1238, T-1262, T-3455) on old code with per-pack curves
(seo 164.7 km power 1.4; bus dae daj gwn 80 km power 1.8; the 19 zone rows 16 km power 1.4) and the old line cut.
Every held Korea item is a row rebuild (ICN's staff in seo; T-2714's census on the 19 zone rows; six islands into
their zones), so building all 24 rows covers them, and the build is where a reach and a population source take
effect (build_city.add_gravity builds at borders.commute_reach; tier0 scales people at the build). A solve alone would
fix the cut but not the people or ICN. Nothing simpler: no giver/taker pairs (the island moves take free units,
plan_edit `a is None`), one build region, one solve unit. **Two queue jobs** after a two-minute plan edit: a small
test build of the three population paths, then `rebuild T-6793 KR`, which keeps the test's gated rows
(rebuild.rebuilt_already: rebuilt_for T-6793 and gated) and builds the other 21 before the solve. China needed a
separate build and solve job only because its 711-row build ran 11.5 h. Track rules: not touched.

## 1. The prep landing (one Sonnet worker in a tree, Tooling; before any Korea job)
- `pipeline/borders.json` `commute_reach_km`: add `"KR": 5` (Korea's entry; today KR is unlisted, so any Korean build
  or solve runs at `commute_reach_default_km` 10). Committed while no job runs, as China's CN 8 was.
- `pipeline/build_city.py` CITIES["seo"]: `population` (korea.registered_population, MOIS registration, Nov 2020) ->
  `"admin_totals": lambda boundary: __import__("admin_totals").hook("KR")(boundary)`, so seo takes the same 2025 census
  as the other 23 rows (kr_units.gpkg holds Seoul, Incheon and Gyeonggi: 25 + 8 + 31 units, 26.38M against seo's
  26.02M registered, +1.4%, mostly registered foreigners the MOIS count leaves out; seo_pop.txt). Its `curve`
  (mean_km 15.7) goes: dead once KR has a reach (tier0.choose_curve returns on listed_reach), as sha's went in T-6709.
- `pipeline/korea.py`: `registered_population` goes (its one caller was seo's hook); `units`, `districts_file`,
  `boundary_file` and `fetch` stay (seo's outline is built from the MOIS district list). Module text: population line
  says the 2025 census.
- `notes/T-6793/KOR.json`, one plan_edit spec (task T-6793, iso KOR): T-2714's `set` for the 19 zone rows (module
  korea, archetype C, copied from notes/T-2714/plan_edit_KOR.json) and `moves` for six free island units, each
  `[id, name, null, row]` (state_gaps_kor.txt, people outside every pack): 71637012B45084009332043 Nambu-myeon 2,027 ->
  geo (touching it, on Geoje); 71637012B95657568578562 Hansan-myeon 1,878 -> too (Tongyeong's islands);
  71637012B15993592788981 Yaksan-myeon 2,351 -> mop (holds Wando-gun); 71637012B51587404199178 Jeungdo-myeon 1,820 ->
  mop (holds Sinan-gun); 71637012B89866521784698 Okdo-myeon 1,133 -> iks (holds Gunsan-si); 71637012B13260790376089
  Dongil-myeon 1,052 -> sne (holds Goheung-gun). The worker runs the spec dry (`plan_edit.py <spec>`, no --go): a
  unit the plan state lacks is refused by name; drop that move and say so.
- Docs: data-register.md South Korea population cell (line 127: seo now on the 2025 census too; the MOIS line goes)
  and its row line 43 (rebuilt in T-6793, reach 5 km); demand-worldwide.md 1414-1415 lists reaches by hand and is
  already stale (no CN 8, ID 5, MX 5): replace the list with "each country's entry in borders.json", not add KR.
- Done: `node trainworld/checks/gates.mjs --change tooling` passes; `admin_totals.py check KR` passes; the dry spec
  lists 19 sets and the moves it keeps. About 25-35 min of one Sonnet agent (T-6709's tooling worker 30-40 min with
  more to do), landing 10.

## 2. The reach
5 km, settled in notes/T-6293-asia.md: the southeast's 9 packs solved alone at 5 km gave between 3.22 per 100 against
the census's 2.25 (commuters only), still 1.43x; the line through the long-commuter floor meets the census at about
3.3 km, under her 5 km floor, so no second run. Route-distance mean 9.1 km at 5 km against the Korea Herald's 9.2 km.
Entry: `pipeline/borders.json` `commute_reach_km` "KR": 5 (where CN 8, ID 5, MX 5 are). Nothing else holds a reach.

## 3. Everything held for Korea, and how it folds
- **Queue** (`rebuildq.py status`, notes/rebuildq.json read 12-17 05:20): one job touches Korean rows,
  **t4876-seo** (seo built again so ICN gets its staff figure; task T-4876 closed; hold "until T-6646", the
  orchestrator's own, not hers). `rebuildq.py drop t4876-seo` before adding these jobs (`add` refuses rows two
  unfinished jobs share); ICN rides along in job 2 (seo has proxy jobs, so tier0.airport_staff tops ICN up to
  AIRPORT_STAFF RKSI 94,000; 10.7k within 3 km today). No other job names a KR, KP or JP row.
- **T-2714** (Korea's part): spec notes/T-2714/plan_edit_KOR.json and config KR landed 12-06, never queued. Folds in
  through job 1; T-2714 stays open for Peru, Chile, Saudi Arabia, Oman, Egypt (its left text drops Korea at landing).
- **T-4918** (islands, her 11-30 rule): Korea's Misu-dong is no longer in `checks/state_gaps.py KOR` at 1,000+; six
  islands of 1-2k are (above) and join in job 1. Left: Poseung-eup 4,270 and Daebu-dong 1,153, slivers between seo's
  OSM outline and dnj, not plan units of any row; not worth a seo outline change.
- **T-4020** (seo had no airport.sites): stale for seo, its pack has ICN and GMP sites today; kept by the build.
- **TASKS "Korea's next rebuild"**: T-1344's Seoul item (T-504, KOSIS establishments for jobs) needs a download she
  would make and code; not in this run. T-1243 and T-564 (registration counts) are superseded by T-2714's census.
- **From trainworld** (handoff-world.md): North Korea's Chagang shown as Jeogang-do (Discord 1581283195847049350) does
  not ride along: KP rows are only fixed in this solve, and no pack, places file or game json holds "Jeogang" (grep of
  data/packs *.places.json, *.market.json, app/src/game); likely the basemap's label. It goes back as its own item. No
  player request names South Korea.
- **No `--her` hold touches Korea**, so nothing here waits for her word.

## 4. Queue jobs, in order (6 cores; `{cores}` jobs take world_cores, 6 now)
First `rebuildq.py drop t4876-seo`. Add jobs 1 and 2 together; job 3 is added once job 2 has ended clean (it holds
seo, jej, bus too, and `add` refuses rows two unfinished jobs share), with no `after` and no rebuildq.py change.

| # | Job | Command | Rows | Est. |
|---|---|---|---|---|
| 1 | t6793-kr-plan | `plan_edit.py notes/T-6793/KOR.json --go`, cores 1, writes plan | 19 set planned, 6 islands joined | 2 min |
| 2 | t6793-kr-test | `world_run.py build T-6793 seo,jej,bus` | 3 | 20-35 min |
| 3 | t6793-kr-rebuild | `world_run.py rebuild T-6793 KR` | 24 (21 built, 3 kept gated), 1 unit | 60-110 min |

```json
[{"id": "t6793-kr-plan", "task": "T-6793",
  "what": "Korea's plan edit: the 19 zone rows take the 2025 census (module korea, T-2714's spec) and six small islands join their zones (T-4918)",
  "kind": "rebuild",
  "cmd": ["{py}", "-I", "trainworld/notes/T-3688/kit/plan_edit.py", "trainworld/notes/T-6793/KOR.json", "--go"],
  "cores": 1, "writes": ["plan"], "est_min": 2,
  "note": "sets the 19 zone rows planned; the islands are free units (no giver), so no waves"},
 {"id": "t6793-kr-test", "task": "T-6793",
  "what": "Seoul, Jeju and Busan built again at Korea's 5 km reach on the 2025 census (hand config, zone row, metro row), ICN's staff in Seoul's jobs; no solve",
  "kind": "rebuild",
  "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "build", "T-6793", "seo,jej,bus", "--jobs", "{cores}"],
  "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false,
  "after": ["t6793-kr-plan"], "need_gb": 2, "est_min": 30,
  "note": "the three population paths and ICN's top-up; rows end gated, kept by t6793-kr-rebuild; world_run backs up KR,JP,KP (94 packs, 0.25 GB)"}]
```
Job 3, added after job 2 ends clean:
```json
{"id": "t6793-kr-rebuild", "task": "T-6793",
 "what": "the other 21 Korean rows built again, then Korea solved with no cut at 5 km (unit seo-kr), the join, the fit settle and a freeze",
 "kind": "rebuild",
 "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "rebuild", "T-6793", "KR", "--jobs", "{cores}"],
 "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "need_gb": 3, "est_min": 90,
 "note": "seo, jej, bus gated by t6793-kr-test are kept (rebuilt_for T-6793); fixed in the solve: JP fuk ngs, KP 17 packs (KP|KR factor 0); exit 3 names the restore.py undo"}
```
- **Fixed neighbours** (intercity.solve_units read directly, units_kr.py, 317 s, 12-17): one unit `seo-kr`, all 24 KR
  rows; fixed 19: JP fuk, ngs; KP hej hmh hwn kgd ksc kyx nmp peh phy pyc pyg pyo pyx sch sny srw woa. CN none
  (over CUT_KM 150 from every KR pack). KP-KR is closed (borders.json "KP|KR": 0), so KP's packs add nothing to
  commuting; JP takes the 0.05 default. Again after job 2.
- **Nothing else writes packs from job 1 to job 3**: `hold` any other packs writer meanwhile (the 19 rows sit planned
  on old packs until job 3; no Korean row may be re-solved at the default 10 km in between).
- **Hours.** China's actuals: test 5 rows in 4 regions 32 min (2.4 min a row's steps, 5-8 min of download, read and gate
  a region); build 711 rows 11 h 29 min plus 28 min of gates again (about 1.0 min a row on 6 cores, downloads in);
  solve 7 h for 716 packs, of which fixed costs: @groups 9 min, realms, outlines, aliases, place index 7 min, fit settle
  26 min, freeze 1.5 min, market 43 min, drives over an hour. Korea: one region (asia/south-korea and
  asia/north-korea for cuc, both to download, about 5 min with read); job 2 3 rows, seo the long one (sha 2.7 min);
  job 3 21 rows at 2-3 min each on 6 slots, 10-15 min, plus gates; sne's last build took 1,418 s (24 min, an
  outlier among 15-186 s), which would set the build's length if it repeats. Solve: Korea's unit (51.4M) beside
  Jiangsu's 253 s and Xinjiang's 193 s on 3 cores, 3-8 min; market and drives scaled by packs (43 of 716 with the
  fixed ones) 10-25 min; fixed costs 15-20 min; fit settle of 24 packs 2-5 min. **Queue about 1.5-2.5 h**, after the
  prep's landing and the measure.

## 5. Before Korea's run
1. Read each job again: age, task T-6793 open and not taking, kind, places against this plan; the 19 zone rows show
   module korea and status planned after job 1 (`dry_rebuild_kr.txt` shows them shipped, archetype D, today).
2. `--dry` (read-only, about 10 min, most of it solve_units): `world_run.py build T-6793 seo,jej,bus --dry` before
   job 2 and `world_run.py rebuild T-6793 KR --dry` before job 3 (run 12-17 05:40: 1 build region, asia/north-korea
   and asia/south-korea, both to download, 24 rows, seo hand-built; one unit `seo-kr` of the 24 KR rows). Run with `--jobs 6` to see the queue's slots (the dry's
   default is 2).
3. **The with-cut measure, before job 1** (KR is not on tools/fitboard/fit.json): from the maps root,
   `venv/Scripts/python.exe trainworld/pipeline/fit_board.py measure KR --label "With cut, 12-17"` (plain python;
   trip_bands over 24 packs, about 5-15 min with its build). It must run before job 2 touches seo, jej, bus. Korea has
   no travel survey (survey_targets.json) and no census_targets/kr.json, so the board compares it with the default
   ranges (trips 1.93-3.13, far 0.22-0.28, between 0.6-10), and reach shows 10 (unlisted) with packs_reach none.
4. **The smallest test of the riskiest step is job 2.** The risky parts are the build paths none of these rows has run:
   seo through world_run with its new census hook (seo has never been built by world_run; t4876-seo never ran), a zone
   row on admin_totals KR (jej, the largest census swing, 1.34 of GHSL in T-2714's dry, inside pop_vs_plan's 0.70-1.50),
   a metro row on it (bus), all at 5 km; and the "sim/ did not compile" class of fault, which shows within minutes.
   Look at it 5 minutes in. Pass: 3 gated, seo's people about 26.4M, ICN jobs within 3 km near 94,000, each pack's
   header decay_km 5, power 1, no flat. The no-cut solve itself was shown on the southeast's 9 packs in scratch (130
   steps, 0.23%, T-6293); seo's 26M in the unit is the new part, and a solve that misses SETTLED fails without writing,
   so a failure costs one `again` of job 3's solve, not a rebuild.

## 6. After job 3
- **The three numbers against the with-cut game** (the "With cut, 12-17" row; never against 10 km): expected
  *between* down about 20-30% (whole Korea with cut 3.24 per 100 by kr/live_between.py; the southeast fell 26% at 5 km;
  the capital's packs lose more, since seo's curve was 165 km): about 2.2-2.6, still 1.5-1.8x the census's 1.48
  (commuters only, the census comparison by hand since the board has no KR census target), as her 5 km floor
  accepted; *far* down a few points (the southeast's commute share over 10 km went 0.294 to 0.195), about 0.18-0.21,
  under the range's 0.22 but inside its 40% slack (0.132); *trips* per person flat (within 2%; the census moves
  Korea's people by +0.8%, 51.40M to about 51.8M, not trips per person). Inside these: `fit_board.py yes KR` and
  carry on. Between up, or far under 0.15, is a surprise and waits for her look.
- `admin_totals.py shipped KR` (read-only): each census unit's packs' people against its 2025 total, within 1%
  (China's provinces came 0.1-0.5% over).
- Airport staff (copy artifacts/trainworld/scratch/cn-checks/air.py): jobs within 3 km of ICN against 94,000 and of
  GMP against 800 a million passengers (T-4876's rule, short under half); the other KR sites (PUS, CJU, TAE, CJJ, KWJ,
  MWX, RSU, USN, KPO, HIN, KUV, WJU, YNY) as listed.
- `checks/zone_origins.py`: no KOR row over 25 km. `checks/state_gaps.py KOR`: only Poseung-eup and Daebu-dong left.
- `checks/split_zones.py --ids geo,too,mop,iks,sne`: 0 split on land (the islands are water pieces).
- Korea-specific: mean commute length (artifacts/trainworld/scratch/t6293/kr/mean_km.py) near 9 km route, against the
  Korea Herald's 9.2; Jeju's commuters out stay small (an island, 1,574 out today); too's relaxed top-zone jobs share
  (0.2501) gates again.

## 7. Disk
50 GB free (12-17 05:25; 55 at the handoff), floor 40 (rebuildq MIN_FREE_GB), so 10 GB of room. world_run's backup
copies KR, JP, KP packs: 0.25 GB (units_kr.py: 94 packs). OSM: asia/south-korea and asia/north-korea extracts and
caches, about 1-1.5 GB until the run ends (only their admin.fgb files are on disk). Rebuilt packs (Korea's 24 total
about 0.03 GB plus res9 copies) and a freeze of hard links: under 1 GB. **Low point about 47-48 GB.** need_gb: job 2
2, job 3 3. pre-T6709 (China's backup, kept as one of the newest two) can go once checked clean if room runs short.

## Risks
- **pop_vs_plan parks**: T-2714's dry put every one of the 23 rows inside 0.70-1.50 (Jeju 1.34, Busan 0.95); seo has
  no plan people. A park ends job 3 failed (exit 3): relax as T-1185 did, then `rebuildq.py again t6793-kr-rebuild`.
- **sne's 24-minute build** last time; if a step passes an hour the hour rule's read-only diagnosis applies.
- **The solve's settle** with seo's 26M solving (not held) for the first time at 5 km: SOLVE_STEPS, SETTLED unchanged
  without her word.
- **Drives**: China's market_drives hit its 60-minute STEP_LIMIT; Korea's 43 packs are far under it.

## What the player will see
Korea's commuters cross zone lines as freely as inside a zone, on shorter commutes (about 9 km by road on average,
from about 19 km), so fewer long commutes between zones; people from the 2025 census everywhere (Seoul's area 1.4% up,
Sejong and Jeju-si up from GHSL's undercount); about 94,000 jobs at Incheon airport; six small islands (Yaksan,
Jeungdo, Hansan, Nambu, Okdo, Dongil) in their zones. Saves in Korea shift.

## Not asked for
- Korea's census between (kr/between_kr.json, 1.48 per 100) could become `pipeline/census_targets/kr.json` so the board
  compares it itself; at 5 km it would hold Korea (about 1.6x against the 40% bar), which her floor already accepted,
  so it stays a hand comparison unless she wants the board to show it. data-register.md line 242 says the figure is
  "for the fit board's between", which the board does not read today.
- The KOSIS table she downloaded for T-6293 (commuters by si-gun-gu of home and work) is the commuting half of T-504.

## Deletes
`korea.registered_population`; seo's `population` and `curve` keys in build_city.py; queue job t4876-seo; the hand
reach list in demand-worldwide.md. Derived state: none new (people from the census table at each build, as the other
admin_totals countries). Files:
- `pipeline/borders.json#commute_reach_km`, `pipeline/build_city.py#CITIES`, `pipeline/korea.py#registered_population`
- `notes/T-6793/KOR.json`
- docs/data-register.md, docs/demand-worldwide.md

## Done when
Every one of the 24 KR rows is shipped with `rebuilt_for` T-6793 and a pack header at decay_km 5, power 1, no flat;
the fit board's KR row has the "With cut, 12-17" measure as its before and the 5 km measure as live (reach 5, packs
reach 5, chosen), its three numbers told to her against the with-cut game, and `fit_board.py yes KR` given (or her look
asked, if a surprise); `admin_totals.py shipped KR` within 1% per unit; ICN's jobs within 3 km at 47,000 or more;
zone_origins and state_gaps as above; t4876-seo gone from the queue; T-2714 and T-4918 no longer list Korea; and no
player would see something obviously wrong in Korea (Seoul's commutes crossing into Gyeonggi's neighbours, Jeju quiet).

VERDICT: simplest
