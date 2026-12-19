# T-6972 plan L2: the pick keeps its route and price, and an accepted click replays its hover's op

**Call made mid-build, 12-19 05:45 (orchestrator, answering t6972's question 1):** (a). Keep with_detour_offer unchanged: the real detour offer stays intact and hovers gain no detour work. In the new test assert 0 search states on a second dry click_path, and strictly fewer states on toggle_stop after the hover than on its no-hover twin. In your report give check_detour_offer's capped propose on accept (711k states on Daebang) as a follow-up with its title, context and goal, and put the Daebang timing (4.282 -> 1.727 s) in notes/T-6972.md. Question: "The plan requires replay to run under with_detour_offer and the new test t6972_accepted_click_after_hover_replays_its_op to assert take_search_counts().0 == 0 on toggle_stop after click_path. On real commits (dry is None), with_detour_offer calls check_detour_offer, which runs route_cycle and propose_cycle whenever a 2+ track hop changed: 56 states on t5916_one_way_double_line and 711k states (1 capped propose) on Seoul L14 Daebang (where click_after_hov still drops from 4.282 s to 1.727 s, -60%, hitting outcome.accepted=1 and pick.price=1). Options: (a) keep with_detour_offer unchanged, asser"

**Call made mid-build, 12-19 06:05 (orchestrator, to t6972):** Review findings: artifacts/trainworld/claude-reviews/t6972-L2-code.md (FAIL). Orchestrator call on its PLAN CHANGE (accepted, narrows the plan's store rule): StopMemo keeps an Accepted outcome only when the standing op was committed by run_line_turnbacks_core through commit_turnback_op (mark the dry record there); every other op, the crossover planner's included, is not stored and its click runs master's full path. Fix finding 2 too: a test that a Priced replay refused for money falls back to master's full path, and that cash after the replayed click equals cash after the no-hover twin's. Finding 3: return the tie-kept minimum from choose_runs_cost as master does, so no answer changes outside the memo. Then run agent_cargo.py test --full and gates, and report with Fate. Ask before you change any existing test's expected result or loosen a check.

Written 12-19 against master deb7c5a6a (L1 landed as b24e2a521). Paths are under `trainworld/sim/src/track/` unless they
start with `trainworld/`. Read only: nothing here was run. Figures: notes/T-6972.md (native `agent` profile, `Bound::On`,
her Seoul save `artifacts/trainworld/scratch/discord-seoul/fetched/trainsworld-seoul-day-113.save`).

## What is left after L1
| Stop | Answer | Hover / click after hover / click without hover | Capped, same order |
|---|---|---:|---:|
| L14 Yongsan | NoRoomForCrossovers | 3.5-4.0 / 1.3-1.7 / 4.4-5.2 s | 3 / 0 / 3 |
| L14 Geumjeong | LinePath | 4.7 / 0.14-0.23 / 4.5-4.6 s | 2 / 0 / 2 |
| L15 Yongsan | LinePath | 4.0-4.4 / 1.0 / 5.1-5.3 s | 0 / 0 / 0 |
| L14 Daebang | accepted | 3.9-4.6 / 3.4-4.0 / 5.0-5.8 s | 4 / 1 / 5 |
- **An accepted click lays everything again.** The hover is a dry run of the click (R36) that commits one op and rolls
  it back; L1 stores only refusals, so Daebang's click works the same op out a second time.
- **The pick's own route is searched up to three times on one world**: by `price_slots` for the winning slot, by
  `commit_order_body`'s `route_on_track` (same settled line data), and by the click's stop-order check
  (`quickest_runs`' `current_best`, which prices the pick again). Where the pick can't close, each is 200,000 states.
- The rest of a refused click after its hover is the stop-order check itself (R77, click only by E25): L15 Yongsan
  spends 1.0 s there with no cycle search.

## Simplest model and invariant
- **Invariant:** on an unchanged world, each answer a stop click needs is worked out once and kept in `StopMemo` until
  the next model change: the pick, with the price and existing-track route it won with, and `commit_order`'s outcome,
  a refusal or the one op it committed. Every later step, in the hover or the click, reads them.
- **The pick:** `price_slots` already computes the winner's price and route; it hands them out and `best_runs` keeps
  them with the runs. `commit_order_body`, called fresh with the same settled data, takes the route instead of
  searching (the seed for `lay_line` comes with it, as in L1). `quickest_runs` takes the price as `current_best` when
  the clicked runs are the pick's.
- **The outcome:** L1's refusal slot becomes one slot of either kind. A fresh dry `commit_order` that ends `Ok(0)`, with
  no crossover offer and exactly one trial op standing, keeps that op and the turnbacks it placed. The next fresh
  `commit_order` with the same key commits that op through the commit the lay would use, under `with_detour_offer`, and
  notes the turnbacks. If that commit does not return 0 (money on a Priced edit), it runs the full path, as master does.
- **The dry run keeps its record** (ops applied, turnbacks placed) beside its undo list; `take_back` pops both. R36
  says the dry run is the real edit, so its op is the click's op; test builds check that they agree (below).
- **Why nothing simpler works:**
  - Passing the route down by argument: `best_runs` and `commit_order` meet only through `commit_runs`,
    `commit_line`, `commit_line_in`, shared by about 20 callers, and hover to click needs a store anyway.
  - A route cache by input on the network: needs a version every write bumps and every unsketch restores. `StopMemo`,
    cleared on every model change and read only while untried, already is that version for these repeats.
  - Replaying the whole `toggle_stop`: skips the stop-order check and changes clicks it reorders (R77, E25).
  - Cheaper capped searches (smaller cap, early proof): ruled out in T-6934 plan 3, "Capped searches".
- **Track rules:** adds 0 rows, removes 0, rewrites 0. R36 is the rule; its Check cell gains the new test.

## Changes
- **wasm/platforms.rs:** `price_slots` keeps the winner's own price (not the tie-kept `min`) and its `route_on_track`
  answer with seed; `choose_runs_in` returns them, `choose_runs` and `choose_runs_cost` drop them. `route_on_track` takes
  an optional known answer and returns it unsearched for an unlimited ask with equal line id and data. `commit_order`:
  one `CommitKey` and `CommitOutcome` (Refused, Accepted); store and hit as above; `commit_order_body` passes the pick's
  route when fresh. In test builds under `Bound::Check` every hit computes in full and asserts equal (the `stale stop
  pick` pattern): the route against a fresh search; a replay against the body's own op (dry) or line data (real).
- **wasm/lines.rs:** `best_runs` keeps the price and route in the pick; `toggle_stops` saves and restores the whole pick
  as now; the stale-pick check prices without the known answer.
- **wasm/order_table.rs:** `quickest_runs` seeds `current_best` from the pick (same line, equal runs), checked as above.
- **wasm/crossovers.rs:** `run_line_turnbacks_core`'s `commit` closure becomes a method the replay also calls. Its
  success branch and `apply_offer_inner` note placed turnbacks through one method that also fills the dry record.
- **wasm/edits.rs:** `DryRun` gains the applied ops (pushed in `dry_commit`, popped in `step`) and placed turnbacks.
- **world.rs:** `StopMemo` holds the pick (key, runs, price, route) and the outcome.
- **Temporary:** L1's Seoul probe again (wasm/load_timing_tests.rs `t6972_seoul_stop_click_breakdown`), per action:
  seconds, answer, settled, capped by caller (price, quickest, commit.route, lay.existing, plan_xo.existing, propose),
  route and outcome hits by kind; plus L1's Asia sweep. Removed after.
- **trainworld/docs/track-rules.md** R36 Check cell. **trainworld/notes/T-6972.md**: the figures.

## Readers, from a search on master (each with its one owner after the change)
Owner of the store: world.rs `StopMemo`, cleared only by kept.rs `note_model_change` and world/load.rs; pick written by
`best_runs`, outcome by `commit_order`. Owner of the record: edits.rs `DryRun`, for one dry run.
- `stop_memo`: world.rs:392-394 (def), :403; world/load.rs:24, :42; wasm/kept.rs:486; wasm/lines.rs:341, :352, :362,
  :1176, :1184; wasm/platforms.rs:1090, :1130; tests wasm/buildings.rs:244, :248, :251, :254; wasm/stop_edit_tests.rs:178,
  :187, :192, :200.
- `RefusedCommitKey` / `RefusedCommit`: platforms.rs:649, :660, :1129-1130; world.rs:394.
- `price_slots`: platforms.rs:825 (def), :796, :797, :812. `choose_runs_in`: :779 (def), :936, :947; order_table.rs:454.
  `choose_runs`: lines.rs:1167; platforms.rs:1328, :1438, :1451. `choose_runs_cost`: lines.rs:534, :535.
- `route_on_track`: platforms.rs:666 (def), :703 (`route_existing`), :861 (`price_slots`), :998 (`plan_removal_ops`),
  :1142 (`commit_order_body`); only :861 and :1142 pass a known answer.
- `quickest_runs`: order_table.rs:423 (def); platforms.rs:1026. `current_best`: order_table.rs:457, :465, :507, :529.
- `DryRun`: edits.rs:1214 (def), :1238, :1241, :1255-1260 (`dry_commit`), :1175 (`step`); wasm.rs:103.
- `placed_turnbacks.extend`: crossovers.rs:1219, :1742; stations.rs:908, :1329; kept by `dry` at edits.rs:1235, :1242.
  stations.rs keeps its two (t7062 rewrites that file; no stop edit stores from them): a copy for the health review.
- `run_line_turnbacks_core`'s `commit`: crossovers.rs:1168 (def), :1182, :1205, :1213, :1217, :1225.
  `with_detour_offer`: crossovers.rs:1107 (def), :1104; platforms.rs:1154; vias.rs:124.
- Open trees: t7062 changes wasm/stations.rs only; none other touches these files.

## Deletes
- `RefusedCommitKey`, `RefusedCommit` and the refusals-only store rule (folded into one outcome slot).
- The inline `commit` closure in `run_line_turnbacks_core`; `quickest_runs`' re-pricing of the pick.
- The temporary probe.

## What the player will see
A stop click right after its hover tag has shown answers quickly when it is accepted too: it builds what the hover
already worked out instead of working it out again. On the Seoul save that is the Daebang click, 3.4-4.0 s native now,
expected about 1 s (about 70% off that click's wait), the rest being the stop-order check. Hovers and clicks with no
hover first skip the repeat of the pick's own route search, one 200,000-state search where it can't close (about
0.15 s native; the game is 2-4x slower). No answer changes, no new player text. Changelog, one raw item: "A stop click
right after its hover shows up faster when it lays crossovers" (`--note follows T-6972 L1`).

## Not asked for
- The first click on a stop runs the stop-order check the hover leaves out, about 1 s native on the Seoul save's line
  15 at Yongsan with no route search: worth its own task?

## Goals
Adds no refusal, rollback or undone edit: a replay the real commit won't take falls back to master's full path, with
master's answer. Track 4 and Track 9 untouched. Performance 1 gets truer.

## Edit time and derived state
- **Edit time:** removes searches and one lay. Added: one route answer kept with the pick, one key compare per fresh
  `commit_order`, one op clone per dry trial commit. No whole-save scan, no cache skipped.
- **Derived state:** `StopMemo`'s pick and outcome, dropped together by `note_model_change` (every edit, extras,
  refusal) and on load; the pick's route and price are replaced whenever the pick is. The dry record lives and dies
  with one dry run.

## Tests and stop rules
- **New `t6972_accepted_click_after_hover_replays_its_op`** (wasm/stop_edit_tests.rs; fixture
  `t5916_one_way_double_line` in the same file, D taken out first so adding it back lays D's own turnback): under
  `Bound::On` with `order_table::with_order(false, ..)`, `click_path` then `toggle_stop` on D settles no search states
  (`take_search_counts`), lays the crossover the hover drew, records it as a placed turnback, and matches a twin clicked
  with no hover (path, back path, crossovers). An edit between them makes the click search again.
- **`t6972_refused_click_after_hover_reuses_its_answer`**: its `stop_memo.refused` reads move to the outcome slot.
- **Full suite** (`Bound::Check` by default, so every hit is checked against a fresh answer).
- **Seoul probe** before production edits, then after, same session; the Asia sweep (asianita-day633, 31 pairs) after.
- **Stop rules:**
  - A `Bound::Check` assert fires in any test: stop and report it; a replay or route that disagrees is an R36 break or
    a missing key field, never patched around. If only bounded-but-uncut winners disagree, keep unlimited ones only.
  - Any Seoul answer, or any Asia pair's tier, code, issues, runs or path, differs from master's: report.
  - The fixture's click lays no crossover in 2 runs: stop and report the shape needed.
  - A test whose expected result changes: stop and report (trainworld/CLAUDE.md "A failing test").
- **Report:** per Seoul stop, before and after, hover / click after hover / click without hover: seconds (also as a
  percent of that wait), settled, capped by caller, hits by kind.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, then `... test t6972_seoul_stop_click_breakdown --
  --ignored --nocapture`, then `node trainworld/checks/gates.mjs --change fix`.
- Budget row "Edit speed": Rust tests and one `edit_bench` NYC run asked of the orchestrator; no app change, no WASM.

## Production files
- trainworld/sim/src/track/world.rs#StopMemo
- trainworld/sim/src/track/wasm/platforms.rs#price_slots#choose_runs_in#choose_runs#choose_runs_cost#route_on_track#commit_order#commit_order_body#RefusedCommitKey#RefusedCommit
- trainworld/sim/src/track/wasm/lines.rs#best_runs#toggle_stops
- trainworld/sim/src/track/wasm/order_table.rs#quickest_runs
- trainworld/sim/src/track/wasm/crossovers.rs#run_line_turnbacks_core#apply_offer_inner
- trainworld/sim/src/track/wasm/edits.rs#DryRun#dry#dry_commit#step
- trainworld/sim/src/track/wasm/stop_edit_tests.rs#t6972_accepted_click_after_hover_replays_its_op#t6972_refused_click_after_hover_reuses_its_answer
- trainworld/sim/src/track/wasm/load_timing_tests.rs#t6972_seoul_stop_click_breakdown (temporary)
- trainworld/docs/track-rules.md (R36 Check cell); trainworld/notes/T-6972.md (figures)

## Scope, estimate and builder
- **What this cannot reach:** clicks with no hover first also price every rival slot and its proposal in
  `price_slots`, distinct questions, not repeats (Daebang's pricing alone is 3-4 capped searches by the counts above).
  If the probe confirms that, report it per caller. The left part becomes its own task, "Price an end-moving slot with
  its proposal search alone" (`propose_cycle` already covers existing track), and T-6972's Goal reads "A Seoul stop
  click right after its hover runs no capped search and no lay".
- **Split if long:** at about 60 min with the replay not started, land the pick's route and price (L2a) and file the
  replay as its own task.
- **Estimate:** about +200/-60 lines plus the temporary probe. Similar: L1 (t6972, +160/-56) first report after 37 min,
  146 min launch to landing with a review round; t6932 (+143/-64) 95 min; t6974 (+251/-127) 58 min. With two Seoul runs,
  the Asia sweep and the suite: **about 90 min**. **Builder: Gemini Neon** (sim/ track work).

VERDICT: simplest
