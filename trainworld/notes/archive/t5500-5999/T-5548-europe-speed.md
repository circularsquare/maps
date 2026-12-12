# T-5548 Europe: where the queue time goes, and what would cut it

Read-only survey (helper speed-eu, 2026-12-11), for her 12-11 "we could also try looking to potential speedups of any
of these stages?". Plan surveyed: notes/T-5548-europe-plan.md (19 jobs, est. 63 h on 6 cores). Sources: the rebuildq
logs and world_run batch folders of t2297-ru (12-11), t5657-ru (12-09), t4823-th (12-11, faulted then rerun),
t4647-uz (12-08), t4656-ma (12-10), t4659-es (12-07), jp-b1..b5 and jp-join (12-09/10). Step starts are each log's
`###` line, ends its file time. Scripts: `%TEMP%\claude\dce1fefcc1d43aef\2e934148-d18c-4657-8c0a-e209e977fd67\scratchpad\speed-eu\`
(`survey.py <rebuildq logs>` prints each job's timeline; `extracts.py` the extracts per Europe job; `held.py` the
held European jobs' rows). Nothing in code, data or the queue was changed.

## 1. Where a job's time goes (measured, minutes)

| Phase | Russia t2297 (61 rows, 5 cores, 243) | Thailand t4823 (67 rows, 6 cores) | Morocco t4656 (38 rows, 4 cores, 153) | Uzbekistan t4647 (36 rows, 4 cores, 139) | Japan jp-join (0 rows, 66) |
|---|---|---|---|---|---|
| wait for a landing / main-tree WASM before the app copy | 0 | 0 | ~20 | 0 | 0 |
| gate's rates test compiled (`build_everyday`) | 11.7 | 13.0 (+13.4 again on the rerun) | 13.6 | 10.0 | 9.8 |
| market heal (neighbours of the rows unregistered) | 12.7 | 13.8 | 13.2 | 0 | 0 |
| first OSM download + read, serial before any build | 17 | 6 | 6.5 | 0 (cached) | 0 |
| builds and gates (rows overlap their region's gates) | 88 | 34 (+20 gates on the rerun) | 17 | 66 (37 of it the plan lock, held by an agent's world_plan.py) | 0 |
| join: seams.py (every country's plan people, every time) | 9.0 | 10.4 | 9.3 | 8.1 | 7.5 |
| join: @groups | 5.5 | 5.5 | 5.8 | 4.8 | 5.0 |
| join: joint solve + re-gate | 35 | 9.6 | 4.8 | 8.8 | 10.6 |
| join: market step (market_pack compile, market rows, local trips over every zone) | 14.3 | 9.6 | 29.0 | 23.5 | 30.1 |
| join: routed drives | 20.3 | 5.1 | 3.5 | 8.0 | 0.6 |
| join: wait for the main tree's WASM before @corridors | 15.7 | 6.2 | ~15 | 0 | 0 |
| join: outlines, realms, aliases, place index, freeze | 8.0 | 7.4 | 9.3 | 7.8 | 0.8 |

Per row, plan rows build at 1-5 core-min each (Russia 4.9 with caches cleared, Thailand 2.4, Uzbekistan 1.7, Morocco
1.0; Europe's last builds recorded 2.4 on average over 414 rows), one row per core: **about 0.5-1.5 min of wall time a
row on 5-6 cores**. The plan's 4.5 min a row came from (job time - 75) / rows and Japan's hand chains, which build one
row at a time on one core; it does not hold for plan rows.

Other costs seen:
- Every job compiles sim/ from scratch: `simbin.freeze_sim` copies sim/ to a new temp folder each run, so cargo's
  fingerprints never match (the log says "same as HEAD's sim/" each time). 529-815 s for the rates test in all 9
  jobs read; a hand chain's first `pack_gate.py` pays it too (14.4-15.0 min in each of jp-b1..b5); the first market
  step of a job compiles market_pack (inferred 4-6 min from the first register's time).
- "market rows: every row, since the sim's sources changed" (5.4-6.6 min) fired at least once in every job read: it
  follows sim/ landings, so it is by the rule (T-2095), not a fault.
- Gate chunks: snapshot 0.3, register 1-2 (the first 8-12: compile and the every-row market rows), browser gate 1-3.
- Hand chains are serial on one core: tyo's took 96 min, ngs's build_city alone 227 min (jp-b4); par, lon, ber each
  do the same while the other 5 cores wait.
- Spain's val-es solve took 72 min, par-fr 70 (plan), mos-ru 32-37.

**Europe, re-estimated from these rates** (19 jobs): fixed per job about 85 min (27 h), 419 rows at about 1 min (7 h,
range 5-12), solves about 7 h, three hand chains about 4.5 h: **about 45 h, not 63**, and about 60% of it is per-job
fixed cost, not building. No European extract is read by two jobs (157 extracts, each in one job).

## 2. Speedups, ranked by hours saved on Europe

| # | Change | Saves (of ~45 h) | Costs and risk | Whose call |
|---|---|---|---|---|
| 1 | **No whole-unit rebuilds**: a join that solves merged packs for members with no res-9 copy (`world_run.solve_staged`: `merge_cells --undo` and the re-merge only for members that have a copy), plus, only if E3 changes a country's curve, a step that writes the new curve into each header (`pack_gravity --keep-zones`, T-5548 K's "cheaper jp-all", reading the same country rule tier0 uses). Then only the 23 held rows build (airport staff fixes: mil ven, ath klm irl, sto vag osg skn, osl, pra, buc, bry bel, gra, kat, psh, spi, rse mun, and Spain's acr asr mur) and every unit is solved once. | **about 30 h** (Europe in about 12-15 h) | Code: about 20 lines in world_run plus the header step. Figures: the zone solve is the same on merged packs (zone sums are kept; `pack.with_gravity` keeps a merged pack's `zone_cells9`, T-466; cross_everyday already writes per zone and skips a missing copy), but cross-pack commutes are split over 6 km squares from cell positions, and a merged cell sits at its parent's centre, so some move between neighbouring squares (M0: 1.176M on merged packs against about 1.17M shipped for Japan). Airport catchments keep their build-time border factor (tier0 `border_factors`) if E-B moves one. Europe keeps no res-9 copies, so a later per-cell fix there still needs a full rebuild; and the packs keep their 11-28-era build code apart from the gravity. Res-9 copies cannot be made from the merged packs (merging sums sparse children into res-8 parents; the res-9 pack is build_city's own output, 80% of a row's time), so there is no cheap regeneration pass. | Hers: a figure change, and it replaces "every European unit built again on today's code". Test first: one dry joint solve of a unit that has copies (cas-ma solves in 4 min; val-es in 72), on its res-9 packs and on its merged packs, `by_pack` and commutes compared. |
| 2 | **One join for Europe**: eu-gb onward run with `--no-join` (each keeps its own task and `--rebuild` tag), then one `world_run.py join --countries ...` job after the last. The join's fixed part (seams, groups, market step with local trips over every zone, drives, corridors wait, outlines and the rest, freeze) is paid once instead of 17 times; units still solve in turn as now (T-786, kept stages resume a fault). | **about 12-14 h** (45-55 min a job) | No code: queue shape only (and the three hand chains' final `run` takes `--no-join`). Rows sit gated, with their own gravity, until the last job; nothing ships per country before it; one long final join (about 8 h with the solves). eu-ch and eu-lu stay whole jobs first (the test small). | The orchestrator's; tell her countries ship together at the end, not one by one. Fits her one-task-per-country rule. |
| 3 | **Compile once**: freeze sim/ to a folder named by its content hash (reused while sim/ is unchanged, dropped when no live run uses it) so cargo finds its own fingerprints, or at least keep `build_everyday`'s binary under that hash and copy it. | **about 4-5 h** (12 min rates test + ~5 min market_pack a job; 15 min more in each hand chain) | Small tooling change in simbin.freeze_sim / world_run.build_everyday; no figure change; a stale cache is the risk, so key on the copied files' content, not HEAD. | Safe now: tooling under her 12-11 yes to speedups. |
| 4 | **Hand chains beside the builds**: par, lon, ber's chains (build_city on one core, then routes, gate) run beside their country's `--no-join` run instead of before it. | **about 3-4 h** | Needs rebuildq to let a hand-chain job run beside a run of another row set, or a small parallel launcher (chain.py is sequential). Low figure risk. | Tooling: safe after 2. |
| 5 | **No market heal at a rebuild's start**: keep a rebuilt row's old pack registered until its replacement gates (freeze.py already carries it), so its neighbours' market packs are not rewritten twice. | **about 3 h** (13 min a job) | A change to how `--rebuild` unregisters (T-4659, T-5711); every gate's `register --market` must still accept the old place. Medium risk. | Hers (rebuild rules), or skip. |
| 6 | **Seams and @groups cached** on their inputs (both recompute every country, every join; seams found "no pair has a new factor" in every join read). | **about 4 h** without 2, **15 min** with it | Tooling; figure-neutral if the cache key is right. | Only worth it without 2. |
| 7 | **Waits**: landing and WASM-rebuild waits (Morocco 20 min at the start, 6-16 min before @corridors in Russia, Thailand, Morocco), lock waits (Uzbekistan 37 min on the plan lock). | **about 3-5 h** | Scheduling, not code: run Europe's jobs overnight, no plan edits or app landings during a join. Moving @corridors to the publish step would end that wait for good, but that is a design call. | Orchestrator. |
| - | `--keep-downloads` | about 0 | No extract is shared between European jobs. | - |
| - | Skipping unchanged steps (stations, places, routes) | about 0 | Stations, places, merge, everyday are 3-5% of a row; routes needs the new cells. | - |
| - | More cores per row build | about 0 | Rows already build one per core; building is a minority of each job. | - |
| - | One job's join beside the next job's builds | (2 gets most of it) | rebuildq refuses a second packs writer while a world run holds the packs, on purpose; changing that is concurrency risk for what 2 gets without it. | - |
| - | Several small countries in one job (plan section 7) | about 8-10 h | A `--rebuild` takes one task id: one job for several countries breaks her one-task-per-country rule unless world_run takes a tag per row. 2 saves more and keeps the rule. | Hers. |

Together: the full rebuild with 2 + 3 (+ 4) comes to about 25-28 h; route 1 with 3 to about 12 h.

## 3. What I'd do first

2, then 3. Re-shape the queue paste so eu-gb onward run `--no-join` with one final join job (no code, no figure
change, about 12-14 h off), and land the content-keyed sim freeze (small, figure-neutral, helps every queue job
worldwide). In parallel ask her about 1, with the dry merged-vs-res-9 solve on cas-ma as the evidence: it is the
only change that removes most of the building, and it is hers because it trades "built again on today's code" for
about 30 h.
