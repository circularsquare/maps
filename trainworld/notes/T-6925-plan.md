# T-6925 plan: a bubble's trips to other cities from the last finished figures (T-6924's second landing)

**Call made mid-build, 12-18 07:48 (orchestrator, answering t6925's question 1):** Yes: probe setup only. Move the camera to Tokyo before waiting for the first final, wait for Tokyo focus, and use the loading timeout for bubble setup as T-6924 did; keep every click assertion and the same-run comparison of click to longer trips against click to final. Question: "Berlin passed. In Asia the 280-line save opened and reached v2 final but my probe timed out waiting 90 s for Homes after moving to Tokyo, before any click. May I move the camera before waiting for the first final, wait for Tokyo focus and use the loading timeout for bubble setup as in T-6924, keeping every click assertion? I recommend yes since this is probe setup only. Alternative stop and resume for Asia. The rerun may need another 25 minutes."

**Call made mid-build, 12-18 08:25 (orchestrator, answering t6925's question 2):** No rerun: the run already answers the plan's question. Report the longer trips answering 853 ms after the click during the edit against the final landing 454,681 ms after the edit (v5 to v6), with wasm 1783 MB and solvePeak 1744 MB, and say the probe's own final timer read NaN because it was armed before Homes loaded (probe setup, not the game). Fix the timer arm in your scratch probe if it is a one-line change, but don't run Asia again. Then finish: gates, report. Question: "Tokyo passed the exact 4929-place comparison at 853 ms during the edit and refreshed v5 to v6 after 454681 ms with wasm 1783 and solvePeak 1744 MB, but my timing assertion failed because I armed the final timer before Homes loaded: v4 to v5 before the first click stored NaN. May I rerun Asia with timer armed at the edit against the clicked v5, same assertions, and point hit testing instead of the costly full-screen bubble scan? I recommend yes to get the exact final time. Alternative stop with the comparison left for resume per plan."

Written 12-18 against master 51e03f553 (T-6924 landed as da477e8c5) by a read-only planner. Nothing here was run.
Paths are under `trainworld/`. Goals: no goal is made less true; this serves Performance 3 with T-6924 (P3 stays
open for city loading, T-6594). Memory is no goal; the added peak goes to her as a figure. Track rules: none touched,
0 rows added, 0 removed.

## Why `icSel` still waits (from master's code)
- `icSel` (demandWorkerQuery.ts `query`) answers only when `marketLive`: every market cluster of the version asked
  holds that round, or `isHeld(c)` at the last round. After an edit `setUpPops` runs `held.delete(part)` and
  `IntercityApi::set_network_in` drops the part's periods (`*p = None`, or `refresh_window`), and a station edit
  rebuilds the pair tables (`set_access` -> `set_served`/`set_served_from`). The reply is empty and waits for T-5698's
  re-ask after the whole solve (687 s on her Asia save in T-6924's run).
- T-6924 left the market out on purpose: `holdFinal` and `setUpPops` skip `IntercityApi` (demandWorkerState.ts:305,
  demandWorkerTools.ts:72), so parts never keep a final.
- `selection_rail` (intercity/selection.rs) reads, besides the static `Market`: `solved_mask`, each period's
  `pair_rail`, `c_frac`, `e_frac`, and the pair tables `pairs`, `served`, `served_at`, `served_comp`, `cpairs`,
  `epairs` (through `cpair_of`/`epair_of`) and `chunk`. It never reads `Period::st`, graphs or loads.
- The selection's squares carry its airport terminals (`selectionSquares`, end 1): `cell_modes_of_day_terminals`
  reads the zone's everyday periods (`modes_flow`: which periods are held, each one's `part` and `probability`).
  Mid-solve they are gone, so `air` comes back empty and the airport trips across the zone line would drop out.
  Under the split (the default) these squares come from the zone's holder (`bareSquares`, today only when `live`).

## Simplest model and invariant
- **Invariant: every population, market parts included, keeps the figures of the last final it reached until it
  reaches a newer one; a selection about that final reads them, whatever the solve in hand is doing.** This is
  T-6924's invariant with its one exception removed.
- **Store once, as T-6924 did.** A part's kept copy shares each solved period's `pair_rail`, `c_frac`, `e_frac`
  (`Arc`), no copy. Its pair tables are the live ones until a rebuild moves them aside (a move, nothing copied),
  exactly as `DemandApi::clear_layout` does for subzones. Label: the cluster sig `held` already uses, beside the copy.
- **Why nothing simpler works.** Asking sooner can't help: no worker holds the old figures after set-up. The page's
  last `icSel` answers (as `lastReg`/`lastAir`) cover only a selection clicked before the edit, never a new click.
  Keeping whole `Period`s keeps graphs, loads and the per-station table (`Period::st`, 2.8 MB a period on NYC,
  T-2496), which `selection_rail` never reads. Cloning at keep time copies per edit what sharing gets free.
  Skipping the airport squares answers fast but jumps at the final, which T-6924 ruled out for the everyday half.

## Changes
- **intercity/logsum.rs `Period`:** `pair_rail`, `c_frac`, `e_frac` become `Arc<Vec<f32>>`. Writes go through
  `Arc::make_mut`: `msa_w` in `crowd_with_external`, the scaling loop in `cap_with_external`; `Arc::new` where
  `solve_at` builds the period. Reads are unchanged (deref).
- **intercity/selection.rs:** a `Shown` (sig, mask, per period the three `Arc`s, and `pairs: Option<Box<..>>` holding
  displaced `pairs`, `served`, `served_at`, `served_comp`, `cpairs`, `epairs`, `chunk`; none means the live ones).
  Exports `keep_shown(sig)`, `drop_shown()`, `shown_sig()`, `shown_mask()` with the same names and meaning as
  DemandApi's, so the worker calls them on any population. One private accessor gives the pair tables and the
  periods' three figures, live or kept; `selection_rail` takes it and keeps one body. `selection_rail_day` reads
  live; new `shown_selection_rail_day` reads kept (empty when none). `cpair_of`/`epair_of` keep one body each, a
  search over the slice the accessor gives (the methods call it).
- **intercity/setup.rs, exports.rs:** one helper moves the live pair tables into the kept copy when it has none of
  its own (as `clear_layout`). Called first in each place that changes them: `set_served`, `set_served_from`,
  `set_chunk`, `set_far_chunks`. Not in `set_access`'s renumber-only branch: `same_joins` keeps the answer (comment).
- **intercity/api.rs, pass.rs:** the `shown` field; `IntercityApi::on` starts it at none.
- **intercity/mem.rs `mem_into`:** a line "kept final's selection figures": the kept vectors not shared with a live
  period (`Arc::ptr_eq`) plus displaced tables.
- **everyday:** `Shown` keeps each period's `part` beside its `probability`. One private accessor (edge pairs; per
  period: probability and part, live or kept) is read by both `selection_parts` and `modes_flow` (one body each).
  New export `shown_cell_modes_of_day_terminals`. `cell_modes_of_day_terminals` and
  `cell_modes_of_mask_day_terminals` move to everyday/selection.rs beside the twin: everyday.rs ends shorter than
  master (it is over the 2,000-line gate).
- **demandWorkerState.ts `holdFinal`, demandWorkerTools.ts `setUpPops`:** drop the `IntercityApi` exclusions.
- **demandWorkerQuery.ts `query`:** T-6924's two lines that choose held or kept for a zone (`localHeld`, `shown`)
  become one helper (pops, sig -> held, kept or none), reused per market part.
  - Worked out for `icSel` and `bareSquares` too. `selectionSquares` reads the layer's terminals through the kept
    twin when the zone's source is kept; otherwise as now. `bareSquares` answers on `live` or the zone held or kept.
  - `icSel`, `marketFinal`: not the aux; round asked is `at.rounds`; every one of the version's market clusters
    still has its part (`forget` nulls a freed one: never a partial answer); each part live (`clusterLive`), held
    at `c.sig`, or kept at `c.sig`. Each part answers by its source (`shown_selection_rail_day`, `shown_mask` when
    kept). `stale` counts `marketFinal` as holding the version. Computed for `icSel` only, so the other market
    kinds (icStation, icTrip, airLegs, regLegs, icEveryday, icZone) are unchanged and still re-asked.
- **docs/demand-runtime.md**, T-6924's paragraph: longer trips too, from each part's kept copy; drop "a selection's
  longer trips" from what still waits.

## Readers, from a search (owner in bold)
- **`Period.pair_rail`/`c_frac`/`e_frac` (IntercityApi, written in exports.rs):** built exports.rs:191, :203, :206;
  written :448, :449, :452, :498; read selection.rs:380, :447, :797, :836, :925, :988, :1002, :1030, :1146, :1181,
  :1491; setup.rs:110; market_trip.rs:284, :419, :453; mem.rs:76; t2216.rs:81-300; tests.rs:1137, :1564, :1603,
  :1808, :1860-1981. Only `selection_rail`'s reads go through the accessor.
- **Pair tables (IntercityApi, setup.rs):** written setup.rs:162-237 (`set_served`), :252-267 (`set_served_from`),
  :512 (renumber), exports.rs:89, :231. Read via accessor in `selection_rail` (selection.rs:746, :759, :773-775,
  :785, :815-818, :847, :864, :899, :909, :940, :956, :975); every other reader (pass.rs, market_trip.rs, setup.rs)
  reads live, unchanged. `cpair_of`/`epair_of` callers: market_trip.rs:271, :283, :418, :452; selection.rs:446,
  :909, :956, :975, :1029.
- **`selection_rail_day`:** demandWorkerQuery.ts:289; intercity/tests.rs:323, :1193, :1271, :1342, :1670, :3112.
- **everyday `Period.part`/`probability` in `modes_flow` (EverydayApi):** everyday.rs:2785, :2792-2803; callers
  :2714, :2718, :2767. `selection_parts` everyday/selection.rs:89-93. Terminals read: demandWorkerQuery.ts:107, :301;
  everyday/tests.rs:718.
- **`held` (demandWorkerState.ts, one writer `holdFinal`):** set Solve:81, :536, :571, Plan:373; deleted Tools:73
  (the keep point), Plan:49, Packs:249, Solve:498, Aside:278. `selectionSquares`: Query.ts:89, :280, :344, :390.

## Deletes
- The two `instanceof IntercityApi` exclusions (State:305, Tools:72). T-5698's `staleDone` re-ask stays for the
  other market kinds and for a part with no kept copy.

## What the player will see
Click a bubble while trips are being calculated, and its trips to other cities (the panel's longer trips and their
places on the map) show at once from the figures before the edit. Before, they waited for the calculation to end
(687 s on her Asia save in T-6924's run). They come within the worker's current pass: about a second, up to about
9 s during a market pass on her Asia save. The trip panel's longer trips (same query) come sooner too. When the
calculation ends they change to the new figures without another click. A recalculation uses a little more memory.

## Not asked for
- Should a station's longer-trip riders (`icStation`) also answer from the last figures? It needs `Period::st`
  kept (2.8 MB a period on NYC), a memory cost; by her 12-17 answer on station riders, no unless free. Left out.
- Idea (tooling): perf_bench records each worker's heap peak after its fixed edit too, so an edit's memory shows.

## Edit time and memory
- **Edit time.** Per part set up: 15 `Arc` clones and a mask; a rebuild's tables move. A kept period crowded again
  while shared copies once (T-124 kept periods are not re-solved, as in T-6924). No whole-world scan, no cache
  skipped, nothing per preview.
- **Memory.** From a part's set-up to its next final, each recalculation holds the old periods' pair figures, plus
  after a station edit the old pair tables. An NYC-sized market (T-2496): about 5 MB (pair figures over five periods),
  up to about 12 MB plus commute and everyday pair lists after a station edit. WASM memory never shrinks. Measured on
  her Asia save (asianita-day633; US packs are offline) as: the Asia probe's solving-worker WASM and `solvePeak` after
  the edit's final, and the orchestrator's `perf_bench compare --edit-trips`, `tabPeak` and `chromePeak`, master
  against tree in one run (the settled figure is read before the edit and won't show it).

## Derived state
None. The copy and its label live together in the part (Rust); `held` keeps one writer, `holdFinal`.

## Production files
- sim/src/demand/intercity/logsum.rs#Period
- sim/src/demand/intercity/api.rs#IntercityApi
- sim/src/demand/intercity/pass.rs#on
- sim/src/demand/intercity/exports.rs#solve_at#crowd_with_external#cap_with_external#set_chunk#set_far_chunks
- sim/src/demand/intercity/setup.rs#set_served#set_served_from#cpair_of#epair_of
- sim/src/demand/intercity/selection.rs#Shown#keep_shown#drop_shown#shown_sig#shown_mask#selection_rail#selection_rail_day#shown_selection_rail_day
- sim/src/demand/intercity/mem.rs#mem_into
- sim/src/demand/intercity/tests.rs#shown_rail_selection_survives_a_new_network
- sim/src/demand/everyday.rs#Shown#modes_flow#cell_modes_of_day_terminals#cell_modes_of_mask_day_terminals
- sim/src/demand/everyday/selection.rs#keep_shown#selection_parts#shown_cell_modes_of_day_terminals
- sim/src/demand/everyday/tests.rs#shown_selection_survives_a_new_network
- app/src/workers/demandWorkerState.ts#holdFinal
- app/src/workers/demandWorkerTools.ts#setUpPops
- app/src/workers/demandWorkerQuery.ts#query#selectionSquares
- app/src/workers/demandWorkerQuery.test.ts#*
- docs/demand-runtime.md

## Done command, tests, measurement
- **Rust.** `shown_rail_selection_survives_a_new_network`, on the world_packs fixture `selection_all_and_rail_match_selection`
  uses, both chunk settings: solve the five periods, take `selection_rail_day`, keep; then a network with run times
  changed (layout kept), one with a station added (pairs rebuilt), one after `set_chunk` changes. After each, solve a
  period: `shown_selection_rail_day` equals the answer before, bit for bit; `shown_mask` is 31; empty after
  `drop_shown`. Extend `shown_selection_survives_a_new_network` onto the airport fixture (`facility_fixture` with an
  airport, as the T-4658 test) to compare `shown_cell_modes_of_day_terminals(AIRPORT, day)` too.
- **Worker test** (demandWorkerQuery.test.ts): a market cluster whose part is displaced and kept answers `icSel` (with
  `sq`) not stale, at `shown_mask`; with the part held, at `solved_mask`; with the part forgotten (null), empty and stale.
- **Commands:** `agent_cargo.py test --demand`, then `--full` (moves demand state); `agent_cargo.py wasm`;
  `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change feature`.
- **Game run:** fresh Berlin, own Vite, `play.mjs --cores 2`, artifacts/trainworld/scratch/bubble-click/click2.js (it
  times `longerMs`). Lay a line, `wait.final()`, Homes on, click a bubble, note the longer trips; change the transfer
  fare and click the same bubble while `demandUpdating`. Stop rule: the longer trips come before the final with the
  same place totals as before the edit, and new ones come after the final with no second click.
- **Asia:** asianita-day633, Tokyo at T-6924's point, `--cores 2`: the same probe; report click to longer trips
  against click to final in the same run (master's wait), the totals before and during, and the memory figures.
- **Landing:** new WASM exports, so land with the shipped WASM rebuilt, as T-6924 did.

## Estimate
Similar: T-6924, Astra 112 min (+425/-242 lines, four questions, two Asia runs); T-6762 Astra 43 min (+123); T-4265
54.6 min. T-6925: about 150 Rust and 40 TS lines plus the Asia probe (load final about 6.5 min, solve about 11):
**about 90 min.** Past 90, the Rust tests passing is the safe point; the Asia run can be a resume.
Builder: **Astra.** docs/orchestrator.md sends a change to both `sim/` and app code to Astra, and the worker query
predicate and the Asia probe are half the risk. Astra built T-6924, whose pattern this copies.

VERDICT: simplest
