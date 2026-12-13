# T-6345 plan: a stop click reuses its hover's pick (T-6342 plan L2, cut down)

Read-only planner, 12-13, master 11098d8e5 (T-6342 L1 landed as 5adcd4af5; T-6283 L1 not yet on master). Nothing was
run. Paths are under `trainworld/sim/src/track/` unless they start with `app/` or `docs/`. Figures are from
notes/T-6342.md "Final L1 result" (native, Belgrade's 58-stop line) unless marked guessed.

## What changed since T-6342's plan

- **L1 landed** with the bound: native add 0.74-1.49 s, hover 0.44-0.54 s (was 16-22 s each). Every add was still
  short of the 36x goal; T-6345's goal is the browser bench, not that factor.
- **L3 already landed** (3fbc6c8c2): `clockQueries.ts#handleQuery` answers `loopTiers` skipped while an edit waits.
  Nothing app-side is left.
- **Turn offers are dropped from this task.** L1's probe timed `turn_offers` at 0.82 ms with zero route searches on
  Belgrade's line; a bound there saves nothing. `close_offer` (0.89 s, 9 searches, one capped) still has no cost rule,
  and L3 already keeps it off the edit's path, so it stays as it is (no ask).
- So T-6345 is one thing: the click stops working out again the slot its hover just worked out.

## The cause it removes

The game always hovers before it clicks: T-6320's log shows each click queued "behind:question clickPath". The hover
(`lines.rs#click_path`) is `dry` around `toggle_stop` -> `add_stop` -> `add_stop_with` -> `best_runs`, so it prices
every slot (`slot_cands` + `platforms.rs#choose_runs`: 65 route searches on Belgrade). The click then runs
`best_runs` again on the same model state (67 searches) and gets the same answer. Of the add's ~286k settled states,
~253k are that second pricing (the hover's own count), so about 85% of the click's routing is repeated work. Guessed
saving: 0.4-0.5 s of a 0.74-1.49 s native add.

## Simplest model and invariant

**Invariant: `best_runs` is worked out at most once per model state for each (line, station, `no_pick`,
`turnbacks_enabled()`). The answer is kept on `TrackWorld`. Any later add in the same state reads it. Every committed
or refused edit (`TrackApi::done`) and every re-derived or new world (`TrackWorld::reload_with`, a new `TrackWorld`)
drops it. It is read and written only while no trial edit is applied: outside a dry run, or inside one before its
first trial commit.**

- `best_runs` is a pure function of the network, the line and `turnbacks_enabled()` (`slot_cands` and
  `choose_runs_in` read only `net`; the `Bound` mode never changes the pick, `Bound::Check` asserts that). A single
  kept entry is storing the answer once instead of deriving it twice.
- **"No trial applied" is a flag set by `dry_commit` and never reset in that dry run.** Using "undo stack empty" would
  call a state clean after a trial's `take_back`, but `dry` restores `line_broken` only at its end, so that state can
  differ. One bool, no repair.
- Owed services (`pay_owed`, `settle_owed`) change rates, trains and timings, which the slot price doesn't read, so
  they don't drop the pick (dropping it there would lose the reuse whenever a click pays owed work first). The builder
  confirms by reading `choose_runs_in`'s inputs. The `Bound::Check` assert below catches it in the suite if wrong.
- **Under `Bound::Check` (every test's default)** a reused pick is worked out again and asserted equal, the same pattern
  as `choose_runs_in`'s Check arm. Every test that hovers then clicks (t5685's eleven fixtures, route_tests, stand_in
  and mend tests) then checks the invariant.
- **Why nothing simpler:** not pricing in the hover breaks R36 (the hover must show the click's slot). A memo inside
  `choose_runs` keys on candidate lists, which is more state for the same hit. Having the click commit the hover's
  whole dry result (routed line, crossovers) would also save `commit_line_in`'s route, but rewrites the commit path that
  T-6283 L3 is about to change. A shared model-generation counter for all memos (kept.rs `gen`, T-6283's hop table,
  this pick) is the more general shape. It is a bigger refactor for the code health review, named in the report.

## Places that change

- **`world.rs#TrackWorld`**: one field, the kept pick: key (line, station, `no_pick`, turnbacks) and the winning
  `Runs`. Never saved. `world/load.rs#loaded` starts it empty; `reload_with` empties it at the top.
- **`wasm/edits.rs`**: `DryRun` gains the "tried" flag, set in `dry_commit` (success or refusal). A small helper
  (`untried`) is true outside a dry run, or inside one before any trial commit. `done` empties the kept pick in both arms.
- **`wasm/lines.rs#best_runs`**: when `untried()`, read the kept pick on a key match, else price and keep the answer.
  It becomes `&mut self` (its only caller, `add_stop_with`, already is). Under `Bound::Check` a hit is priced again and
  asserted equal.
- **`wasm/lines.rs#add_stop_with`**: no logic change beyond the `&mut` call.
- **`wasm/scan_tests.rs#edit_scans_real_nyc`**: the warm-up hover (`click_path` before `take()`) becomes the measured
  "stop hover" phase, since a second hover would read the kept pick. Then a "stop click after hover" phase (add, undo).
  Then the existing "stop click" phase runs with no hover before it: the undo dropped the pick, so it prices fresh and
  keeps its budget. `BUDGET` gains the new row by the file's own max(2n, n + 10) rule from the passing run.
- **`wasm/scan_tests.rs#belgrade_stop_probe`**: after the hover and add, undo and add again (no hover) and print both
  adds' ms and route searches. That shows the browser bench's expected split natively.
- **`docs/track-rules.md` R36 row**: Code column adds `wasm/lines.rs` `best_runs` (the click commits the hover's
  pick), Check column adds `t6345_click_reuses_hover_pick`. No new rule, no DECISIONS line (no lie: same answer). No
  changelog item from the worker. The orchestrator writes one item for T-6311 if the bench shows the speedup.

**Stop rules (each compared in the same run):** (1) in `edit_scans_real_nyc`, "stop click after hover" must run
fewer `RouteCycle` scans than "stop click"; if not, stop and report. (2) Any existing test whose expected result
changes, or a `Bound::Check` reuse assert firing: stop and ask (a firing assert means something besides `done` changes
the slot price's inputs; report which edit).

## Readers, from a search (one owner each)

| Thing | Owner | Readers |
|---|---|---|
| kept pick (new) | `wasm/lines.rs#best_runs` :1164 | lines.rs:1197 `add_stop_with`; its callers lines.rs:513 `add_stop`, :598, :601 `one_way_stop`; `add_stop` from lines.rs:445 `toggle_stop`, :536 `one_way_stop`; `toggle_stop` from lines.rs:462 `click_path` (in `dry`) and the app's toggleStop edit |
| hover (`click_path`) | lines.rs:452 | clockQueries.ts:19; edit_fuzz.rs:374; derived_route_tests.rs:151; runs_tests.rs:183, :393; mend_tests.rs:321, :341; oneway_tests.rs:418; perdir_tests.rs:365; scan_tests.rs:46, :171, :175, :210; stand_in_tests.rs:148, :182; stop_edit_tests.rs:390, :517, :535, :537, :541, :578; stop_order_tests.rs:195; tests/route_tests.rs:141, :171, :179, :203 |
| key input `turnbacks_enabled` | crossovers.rs:1491 | set by `set_auto_crossovers` crossovers.rs:2381 (no `done`, hence in the key); test `auto_turnbacks` read at :1497 |
| dropping it | edits.rs:21 `done` | reached from `settle` edits.rs:370, :374 (every run, run_priced, step, run_answered), crossings.rs:54, :689, edits.rs:745, :1096, stations.rs:354, :381, :596, :648, :840 |
| new world / re-derive | world/load.rs:13 `loaded`, :27 `reload_with` | saves.rs:170, :181; world_data.rs:49, :295; copy.rs:113; daily.rs:358, :437, :482, :563, :616; wasm.rs:750; load.rs:449, :777, :791, :813 |
| "tried" flag | edits.rs:1203 `DryRun`, set at :1240 `dry_commit` | read by `best_runs` only. Other dry runs (lines.rs:309 `order_gap`, links.rs:667, oneway.rs:82, :252, platforms.rs:943) never reach `best_runs`. No `sketch` wraps `add_stop`, `toggle_stop` or `one_way_stop` (their callers above) |

## Deletes

- Nothing goes. The T-6342 plan's `turn_offers` bound and `close_offer` ask are not built (measured at 0.82 ms with
  no searches).

## What the player will see

On a long line in a big shared network, clicking a station into the line shows up sooner: the click uses the slot its
hover already worked out instead of working it out again. Natively on Belgrade's 58-stop line that is guessed at about
0.4-0.5 s of a 0.7-1.5 s add (about 35-50% of the add's own time). In the browser the click queues behind the hover,
so the whole wait drops by the same seconds. Where the station goes is exactly what it was. NYC plays the same, a little
quicker.

## Edit time

- No whole-world scan inside a loop. Per hover: one `Runs` clone into the kept pick. Per click after a hover: no slot
  pricing at all (fewer route searches than master, never more). A click with no hover is unchanged.
- No new whole-save work per edit or preview: `done` empties one field.

## Derived state

- One kept pick on `TrackWorld`, never saved. It is kept in sync by being dropped in `done` and `reload_with`, and by a
  new world starting empty. It is used only while no trial is applied. `Bound::Check` re-prices every reuse in tests.

## Production files

- `trainworld/sim/src/track/world.rs#TrackWorld`
- `trainworld/sim/src/track/world/load.rs#loaded#reload_with`
- `trainworld/sim/src/track/wasm/edits.rs#done#dry#dry_commit#DryRun#untried`
- `trainworld/sim/src/track/wasm/lines.rs#best_runs#add_stop_with`
- `trainworld/sim/src/track/wasm/scan_tests.rs#edit_scans_real_nyc#BUDGET#belgrade_stop_probe`
- `trainworld/sim/src/track/wasm/stop_edit_tests.rs#t6345_click_reuses_hover_pick`
- `trainworld/docs/track-rules.md` (R36 row only)

## Tests and done

- `t6345_click_reuses_hover_pick` (stop_edit_tests.rs; copy `y_fixture` and the line from
  `t6342_bounded_pick_matches`: [s0, t], then b3, b1, b2), under `with_bound(Bound::On)` so Check's re-pricing doesn't
  count. It must show: (a) hover s1 then click s1 runs fewer `RouteCycle` scans than the same click after an undo with
  no hover, and both give the same runs; (b) a hover, then an unrelated committed edit and its undo, then the click,
  prices again; (c) a hover, then `set_auto_crossovers` flipped, then the click, prices again; (d) a hover on s1, then
  a click on another station, prices that station.
- Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`;
  `... agent_cargo.py test edit_scans_real_nyc -- --nocapture`;
  `... agent_cargo.py test belgrade_stop_probe --save artifacts/trainworld/perfbench/saves/belgrade-df9whrkk-r1.save -- --ignored --nocapture`
  (report both adds per station); `node trainworld/checks/gates.mjs --change fix`. Budget row: "Trip figures, sim"
  (picks unchanged, so no NYC figure diff).
- **Final bench (orchestrator's Sonnet builder, after landing; T-6345's goal and T-6320's rest):**
  `bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/edit_bench.mjs --save <belgrade-df9whrkk-r1.save> --only stop,burst --steps --runs 3"`:
  stop rows within 1.2x of v0472's in T-6320 (line path: single add 973, remove 876 ms; bursts long 0.4 s 1860, long
  1.5 s 787, short 0.4 s 3176, short 1.5 s 1103), and NYC's (`--save nyc --only stop,burst`) not above master's in the
  same session. Tokyo's split with the same command for T-6320. If Belgrade still misses, the next step is the click
  committing the hover's routed line too (saves `commit_line_in`'s route), after T-6283 L3.

## Fit with T-6283 (plan 3)

- **L1 (hop table, about to land) touches the same functions:** `wasm/edits.rs#done` (both drop a memo there),
  `world.rs#TrackWorld` with the literal in `world/load.rs#loaded` (both add a field), and
  `wasm/scan_tests.rs#edit_scans_real_nyc` (L1 adds a "table" phase). L1 also clears in `saves.rs#load`; T-6345 uses
  `reload_with`, which every load reaches. If L1 added a clearing helper on `TrackWorld`, the kept pick joins it.
  **Launch T-6345 after L1 lands**, not in parallel. These are text conflicts in three functions, not design ones.
- **L2 (Sort and dragging removed)** shares only `edit_scans_real_nyc` (its drag, order and sort phases).
- **L3 (every stop edit re-orders):** **T-6345 goes first; it should not wait for L3.** No function in common except
  `edit_scans_real_nyc` and track-rules rows near R36 (L3 adds E33, an exception to R36). They compose. The kept pick
  is the slot pick (`best_runs`), and L3's re-order runs afterwards in `platforms.rs#commit_line_in`, on the click only
  (not dry runs). So the hover still shows where the click puts the station (E33), and the click re-orders from the
  same pick. L3's warm-click stop rule compares with `with_order(Off)` in the same run, so a cheaper base click doesn't
  move it. L3 needs the edit's own cost as its starting bound. `best_runs` already has it from `choose_runs_in` and
  throws it away. L3 can add it to the kept pick so it doesn't route again (its call; T-6345 stores only the runs).
- T-6361 also edits `world/load.rs` (launch queued after T-6283 L1): a text conflict at most.

## Estimate

From T-6123 (82 min, +169/-204) and T-6342 L1 (about 120 min of launch to landing with three repair stages, +197/-44):
about 70 min for Astra (+90 lines guessed: one field, a flag, the read and write, the Check assert, one test, the
scan-test phases). The builder is Astra.

VERDICT: simplest (store the slot pick once per model state; nothing else changes).
