# T-6809 plan: the Philippines rebuilt with no cut at its 5 km reach

Planner t6809 (12-17 ~09:00, read-only, design round only). Template notes/T-6793-plan.md (Korea, shipped 12-17) and
notes/T-6709-plan.md (China). Reach from notes/T-6293-asia.md (5 km, her floor). Scratch:
artifacts/trainworld/scratch/t6809/ (rows.txt, headers.txt, dry_census.txt and the scripts that wrote them; units_ph.py).

## The simplest model
**Invariant: every Philippine pack holds people from one table (the 2020 census by municipality, admin_totals PH)
and every joined Philippine pack is solved once at borders.json's PH reach, 5 km, factor 1 across its own lines; then
one fit settle and one freeze.**

What the packs hold today (headers read 12-17, every PH pack built 12-07 to 12-10):
- 87 rows already have module admin_totals and were built on the census (T-4686's regrouping with T-5056's edits,
  12-08): `admin_totals.dry_pack` gives census/now = 1.000 on all 87, so they need no build.
- 12 rows are still GHSL alone, module none, archetype D: the four metros mai, ceb, ang, dav and eight hand-kept
  zones smg, lpa, spb, nab, tna, ctg, ler (Luzon around Manila) and kpa (Kapatagan). The metros are not zone rows,
  and the regrouping kept the hand-kept zones as shipped, so none took the zone rule's module.
- Every pack carries the old curves and the cut: zones 16 km power 1.4 with a 2 km flat; mai, ceb, ang, dav 80 km
  power 1.8. PH is not in borders.json `commute_reach_km`, so a solve today would run at the 10 km default.

The joint solve, not the build, sets a solved pack's curve (joint_gravity writes decay_km, power 1, flat 0 and border
factor 1 into every solved header), so the 87 census rows need only the solve. The 12 GHSL rows need a build, since
people are fixed at the build. So: one plan edit setting the 12 rows on the census, then `rebuild T-6809 <the 12>`,
which builds them and solves their unit ceb-ph, all 98 joined PH packs. Nothing simpler: a solve alone leaves 12
rows on GHSL (two of them over T-6056's 10%), and `rebuild T-6809 PH` would rebuild 87 rows already right (about an
hour more of builds and gates for nothing). Building only the two rows over 10% (spb, kpa) was weighed and left: it
keeps two population sources in one country, and Manila's own municipalities are off by 0.56-1.20x on GHSL (T-4656:
Pandi 0.56x, Quezon City 1.20x), which the census puts right where players build most. No test job (Korea had one
because seo and the zone rows took a population path none had run; here the path is the one 87 PH rows shipped on).
Track rules: not touched.

Mapun (mpn, 30k, one municipality on its own island) is in no solve unit (no pack within 50 km) and keeps its 16 km
curve by the fit board's rule for never-joined islands (fit_board.reach_of): there is no line to cross. It is
already on the census (1.005).

## 1. The prep landing (orchestrator or one Sonnet worker, Tooling, about 15 min; before any PH job)
- `pipeline/borders.json` `commute_reach_km`: add `"PH": 5`. Committed while no job runs, as KR 5 was.
- `notes/T-6809/PHL.json` (written in this round): plan_edit `set` for the 12 rows (module admin_totals, archetype C);
  kpa also `gate_relax` pop_vs_plan (census 0.67 of plan, below 0.70). No moves, no retirements. Run it dry:
  `venv\Scripts\python.exe -I trainworld/notes/T-3688/kit/plan_edit.py trainworld/notes/T-6809/PHL.json`: 12 sets,
  0 moves, one wave.
- `docs/data-register.md`: the Philippines row line (68: "mai Manila 29.9M ... no module" and "built on the 2020
  census" for four rows only) becomes every row on the 2020 census by municipality, rebuilt and solved in T-6809 at
  5 km with no cut; the population cell (152) loses "28 rows moving over 10% queued (T-2106,
  notes/T-2106/plan_edit_PHL.json), the rest still GHSL" and "so no hook for the rest (T-4656)".
- Delete `notes/T-2106/plan_edit_PHL.json` and `plan_edit_PHL.waves.json`: superseded, they name 22 ids the
  regrouping retired (T-4686).
- demand-worldwide.md needs nothing: its reach text already says "each country's entry in borders.json".
- Done: `node trainworld/checks/gates.mjs --change tooling` passes; the dry spec prints 12 sets.

## 2. The reach
5 km, settled in notes/T-6293-asia.md: no municipality-to-municipality table is open (2010 microdata only, by request;
IPUMS blocked). The 2010 census sample gives 3.72 per 100 residents working in another city or municipality, a
ceiling (Metro Manila's city-to-city moves are in it and are inside mai in the game); by Mexico's and Brazil's ratio of
between-packs to another-municipality (0.15-0.16) the true figure is near 0.6. Both Mexico and Brazil stayed above
their census at 5 km, so a sweep cannot settle more; her 5 km floor decides. Entry: borders.json `"PH": 5`.

## 3. Everything held for the Philippines, and how it folds
- **T-6056** (2020 census by municipality, rows moving over 10%): the 12 GHSL rows against the census (dry_census.txt,
  `admin_totals.dry_pack` on today's signal caches): mai 1.036 (24.99M to 25.90M), ceb 0.962, ang 1.030, dav 0.914,
  smg 0.954, lpa 0.998, **spb 0.858**, nab 1.005, tna 0.945, **kpa 0.774**, ctg 1.055, ler 0.937; the 12 sum 40.64M
  to 40.93M (+0.7%). The two over 10% are spb and kpa; all 12 go on the census (above). Its queued jobs
  (t2106-ph-plan, t2106-ph) were dropped in T-6646's queue migration; T-6056 closes when job 2 ships.
- **T-5056** (her PH zone fixes on zonediff): already in the game. The live plan has all 59 moves of
  notes/T-5056/PH-edit.json in their target rows, its 8 retired rows are gone, Sibalom is oto's name and origin, and
  zone-names.json names cfm Masbate; every PH row was built 12-07 to 12-10 after it. Nothing to fold; T-5056 drops
  the Philippines from its text (it stays open for the rest).
- **Queue**: no job names a PH row (notes/rebuildq.json read 12-17 09:10, 39 jobs). Nothing to drop.
- **T-4918** (islands): `checks/state_gaps.py PHL` on the live plan: 1 unit in no row, 0 with 1,000+ people outside
  packs. Nothing to join.
- **T-5059** (zones in pieces): its two PH items (Cebu's Tabogon to tot, Oslob to dag) went in with t3033-ph-plan
  (12-06) and are built since.
- **T-5810** (pop_vs_fua's upper limit): ang carries its pop_vs_fua relax (1.502 on 12-08); the census moves ang +3%,
  the relax holds it (plan_edit merges gate_relax). dav's pop_vs_fua relax likewise (census -8.6%).
- No other open task names a Philippine row or place for a rebuild (TASKS.md grep: Philippines, Manila, Cebu, Davao,
  Mindanao, Visayas, PH, PHL, the row names); T-5907's Palawan band is a map look task. No `--her` hold touches PH.

## 4. Queue jobs, in order (6 cores; `{cores}` jobs take world_cores)
Add both together, after the prep landing:

| # | Job | Command | Rows | Est. |
|---|---|---|---|---|
| 1 | t6809-ph-plan | `plan_edit.py notes/T-6809/PHL.json --go`, cores 1, writes plan | 12 set planned | 2 min |
| 2 | t6809-ph-rebuild | `world_run.py rebuild T-6809 mai,ceb,ang,dav,smg,lpa,spb,nab,tna,kpa,ctg,ler` | 12 built, unit ceb-ph (98) solved | 80-130 min |

```json
[{"id": "t6809-ph-plan", "task": "T-6809",
  "what": "The Philippines' plan edit: the 12 rows still on GHSL (Manila, Cebu, Angeles, Davao and eight hand-kept zones) take the 2020 census by municipality; Kapatagan's pop_vs_plan relaxed for it",
  "kind": "rebuild",
  "cmd": ["{py}", "-I", "trainworld/notes/T-3688/kit/plan_edit.py", "trainworld/notes/T-6809/PHL.json", "--go"],
  "cores": 1, "writes": ["plan"], "est_min": 2,
  "note": "sets the 12 rows planned; no moves, so one wave"},
 {"id": "t6809-ph-rebuild", "task": "T-6809",
  "what": "the 12 rows built again on the 2020 census, then the Philippines solved with no cut at 5 km (unit ceb-ph, 98 packs), the market, the fit settle and a freeze",
  "kind": "rebuild",
  "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "rebuild", "T-6809", "mai,ceb,ang,dav,smg,lpa,spb,nab,tna,kpa,ctg,ler", "--jobs", "{cores}"],
  "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false,
  "after": ["t6809-ph-plan"], "need_gb": 4, "est_min": 110,
  "note": "one region asia/philippines; fixed in the solve: ID ktt, MY kta sep sna tua; mpn in no unit; world_run backs up ID,MY,PH (335 packs, 0.48 GB); exit 3 names the restore.py undo"}]
```
- **Solve unit** (intercity.solve_units read directly, units_ph.py, 288 s, 12-17): one unit `ceb-ph`, 98 PH members
  (every PH pack but mpn); fixed 5: ID ktt; MY kta sep sna tua. CN none. borders.json has no `seamless` list now, so
  the old mai-smg 0.869 and mai-spb 0.515 seam factors in today's headers are not read again; border_pairs.json has
  no PH pair.
- **Nothing else writes PH packs from job 1 to job 2** (12 rows sit planned on old packs until job 2; no PH row may
  be re-solved at the default 10 km in between).
- **Hours** (PH's own runs on 12-08 at 4 cores, Korea's 12-17 at 6): backup and @groups 5-6 min (PH 223 s); download
  and read of asia/philippines 4-8 min (only its admin.fgb is on disk); builds mai 5.2 min, the other 11 0.4-2.1 min
  each, about 6-8 min on 6 slots; gates of 12 rows in two chunks 5-10 min; the solve 10-25 min (12-08: 1,320 s on 4
  cores on the old curves; Korea's 51M at 5 km 174 s on 6); market (register) 15-20 min (12-08: 1,257 s on 4);
  drives, realms, outlines, aliases, place index 6-10 min; fit settle and refresh 3-8 min (T-6802 threads
  trip_bands); freeze a few minutes. **Queue about 1.3-2.2 h**, after the prep landing.

## 5. Before the run
1. Read each job again: age, task T-6809 open and not taking, kind, places against this plan; after job 1 the 12 rows
   show module admin_totals, archetype C, status planned, kpa's relax beside its old ones.
2. `--dry` (read-only, about 5 min, most of it solve_units): `world_run.py rebuild T-6809
   mai,ceb,ang,dav,smg,lpa,spb,nab,tna,kpa,ctg,ler --dry --jobs 6` before job 2: expect 1 build region
   (asia/philippines) and unit ceb-ph of 98.
3. **The with-cut measure exists**: the board's PH live row was measured 12-17 12:31 UTC on today's packs (with cut,
   reach 10): trips 2.576, far 0.176, between 3.81 per 100. It becomes the board's "before" when job 2 changes the
   packs. A labelled copy (`fit_board.py measure PH --label "With cut, 12-17"`, 5-10 min) only if the label is
   wanted; it must run before job 2.
4. **The smallest test of the riskiest step is job 2's first 10 minutes**: a "sim/ did not compile" class of fault
   and mai's first build on the census both show by then. Look at it then: mai's build line names the U.S. Census
   Bureau's 2020 tables and about 25.9M people. The no-cut solve at 5 km ran clean this week on Indonesia's,
   Korea's and China's units; a solve that misses SETTLED fails without writing, so a failure costs an `again` of the
   solve, not the builds.

## 6. After job 2
- **The three numbers against the with-cut game** (trips 2.576, far 0.176, between 3.81; never against 10 km). The
  nearest cases: Indonesia (archipelago, same zone curves, 5 km): far 0.180 to 0.142 (-21%), between 4.70 to 3.24
  (-31%), trips flat; Korea: far -34%, between -42%; central Mexico between -39%. Expected for PH:
  *between* 2.2-2.7 (down 30-42%), under the 2010 ceiling of 3.72 and about 4x the 0.6 analogue, as her 5 km floor
  accepted for Mexico and Brazil; *far* 0.13-0.14 (down 20-26%); *trips* within 2% of 2.576 (the census moves the
  country's people +0.3%, not trips per person). The range is 0.22-0.28 for far, so the board's miss line is 0.132
  (40% under 0.22): far may land either side of it. Over 0.132 and the rest in range: the run's freeze accepts PH as
  it did Korea, and the numbers are told to her. Under 0.132 the board holds PH (a held freeze can't be
  published) and it waits for her look; that is the one likely surprise. Others that wait for her: between up, or
  under 1.5; trips moving over 3%.
- `admin_totals.py shipped PH` (read-only): units of 50,000+ inside the packs within 0.80-1.25x, median about 1.00;
  with the prefix of Metro Manila's province code, Quezon City and Pandi near 1.0x (0.56-1.20x on GHSL).
- The 12 headers name the census in their population source and hold the dry figures to 1% (mai about 25.90M, kpa
  418k, spb 1.04M); the 98 solved headers decay_km 5, power 1, no flat, border factor 1, `joint.seamless` empty.
- Airports (artifacts/trainworld/scratch/cn-checks/air.py with PH): NAIA (mai), Mactan-Cebu (ceb), Clark (ang),
  Davao (dav) staff within 3 km at STAFF_PER_MPAX against their boardings, as before the rebuild or better.
- `checks/zone_origins.py`: no PHL row over 25 km. `checks/state_gaps.py PHL`: still 0 with 1,000+ outside packs.

## 7. Disk
57.6 GB free (12-17 09:15), floor 40 (rebuildq MIN_FREE_GB), so about 17 GB of room. world_run's backup copies ID,
MY, PH packs: 0.48 GB (units_ph.py: 335 packs). OSM: the asia/philippines extract and its caches, about 1-2 GB until
the run ends (only its admin.fgb is on disk). Rebuilt packs (12, mai the big one) with res-9 copies, and a freeze of
hard links: under 1 GB. **Low point about 54-55 GB.** need_gb: job 2 4. pre-T6793 (3.3 GB, Korea's) goes first if
room runs short, once Korea is checked clean.

## Risks
- **pop_vs_plan parks** (fail outside 0.70-1.50): the census moves only kpa past it (0.671); spb 0.773 and dav 0.845
  are the next nearest, the other nine 0.87-1.07. The 87 census rows are not rebuilt (sjt keeps its 1.92 relax). The
  dry's figure is the pack's own (the 87 shipped rows came out at census/now 1.000), so no gap like Jeju's (whose
  1.34 was a ratio to GHSL, not to the plan). A park ends job 2 failed (exit 3): relax as T-6793 did for Jeju
  (notes/T-6793/KOR-relax.json), then `rebuildq.py again t6809-ph-rebuild`.
- **Other gate checks on the new people** (checks/pack_gate.py): top_zone_jobs_share was 0.11-0.17 on these rows
  on 12-08 (fail over 0.35); jobs follow people, so the shares hold. pop_vs_fua (metros only, fail outside 0.7-1.5):
  mai and ceb were inside its 0.8-1.3 warn band on 12-08, so +3.6% and -3.8% keep them clear; ang and dav are
  relaxed. mai keeps its top_cell_jobs relax.
- **The far miss** (section 6): not a fault; the freeze is held until her yes.
- **The solve's settle** with mai's 25.9M solving at 5 km for the first time: SOLVE_STEPS, SETTLED unchanged without
  her word.

## What the player will see
The Philippines' commuters cross zone lines as freely as inside a zone, on shorter commutes, so fewer long commutes
between zones. People from the 2020 census everywhere: Manila's zone about 0.9M up (25.0M to 25.9M; Quezon City
down, Bulacan's and Cavite's growing towns such as Pandi and General Trias up), Davao City 0.19M down, San Pablo and Kapatagan down 14% and 23%. Saves in the
Philippines shift.

## Not asked for
- The 2010 ceiling (3.72 per 100) could become a census target for the board's between, as Indonesia's Sakernas
  2.7 is an "at most" one; then the board checks PH's between itself. Not done: it is a ceiling over a different count
  (Metro Manila's city-to-city moves, inside mai in the game), so it would hold nothing.
- Mapun keeps its 16 km curve (no line to cross); a rebuild would put it on 5 km for its own commutes only.

## Deletes
`notes/T-2106/plan_edit_PHL.json` and its waves file; the data register's "the rest still GHSL" and T-2106 queue
lines for the Philippines. Derived state: none new (people from the census table at each build, as the other 87 rows).
Files:
- `pipeline/borders.json#commute_reach_km`
- `notes/T-6809/PHL.json`
- docs/data-register.md

## Done when
All 12 rows shipped with `rebuilt_for` T-6809 and the census named in their headers; the 98 joined PH packs at
decay_km 5, power 1, no flat, border factor 1; the fit board's PH row with the 12-17 with-cut measure as its before and
the 5 km measure live (reach 5, packs reach 5, chosen), its three numbers told to her against the with-cut game, and
accepted by the freeze or her yes asked (a far under 0.132); `admin_totals.py shipped PH` within 0.80-1.25x for the
big units, median about 1.00; zone_origins and state_gaps as above; T-6056 closed and T-5056 no longer naming the
Philippines; and no player would see something obviously wrong in the Philippines (Manila's commutes reaching San
Pablo, Lipa and Tanay without a wall at the zone line, the islands quiet).
