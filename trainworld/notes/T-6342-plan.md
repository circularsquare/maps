# T-6342 plan: stop edits on long lines back within 20% of 0.4.7

**Her call (12-12 evening, after the redo hit a third repair stage):** "could we maybe land teh first build and also start
a new general survey to unify the two prices?" So T-6342 lands the first build (reversal allowance in the bound) plus a
safety: a slot cut within a narrow margin is routed unbounded anyway. The lie, for DECISIONS: in a rare network shape a
new stop may go in a slot a few seconds slower than the quickest. Unifying the router's and the round trip's prices is
T-6348, starting with a general survey. notes/T-6342-design2.md is superseded.

**Mid-build call (orchestrator 15, 12-12, from notes/T-6342-diag.md):** the bound was not admissible: the router charges
a `change_ends(false)` reversal at an open end that `cycle_cost` doesn't. `slot_bound` adds one `change_ends(false)` per
open run end (2 for an open line, 0 for a loop). Making `cycle_cost` price that reversal is its own task (T-6348).

Read-only planner, 12-12, master f1fc40b25. Nothing was run; every figure is from T-6320's Belgrade log
(artifacts/trainworld/scratch/t6320/bench-master-3saves.log, per-click `work` fields) unless marked guessed. Paths are
under `trainworld/sim/src/track/` unless they start with `app/`. Takes in T-6322 (its bound is L1 here).

**Neon's check (notes/T-6342-check.md, PASS WITH FIXES), every finding folded in:**
1. Stop rule (limits): the fixed 0.81 s is gone; L1 compares bounded with `Bound::Off` in the same probe run.
2. L2 cache key: adds `turnbacks_enabled()` (`set_auto_crossovers` calls no `done`). The pick is read and written
   only when `dry`'s undo stack is empty, never from inside a trial.
3. L2 breaks scan_tests.rs:122-128 (the second `click_path` there would hit the first's pick): that phase now
   measures the first hover, and a new phase compares a click with and without a hover before it.
4. L1 `beats_choice`: both early `false` returns (proposer candidate with no routed line, and the `stop_spread` tie)
   fall through to the candidate-index compare, so ties still go to the earlier slot whatever the order tried.
5. L1 cut flag set at all three bound sites (`push`'s `f >= ub`, the close's `c2 < ub`, the second lap's
   `rem <= 0.0`). L2's `turn_offers` bound gets the same slack as `choose_runs_in` (+ 0.002 s + its stops' tie sum).
6. L3 re-ask: on a skipped answer, stopMarkers asks again on the next task once `stopsQueued` is 0 (no wait for a
   change that may never come), and `loopTiers` leaves `STOP_READS`. Readers table: the missing test callers added.

**Bounding the slot search is decided** (her 12-11 "yeah this is fine, build with speedup", a-2026-12-11-4): not an
ask.

## The cause (from the per-click `work` laps, not the summary table)

- **One computation, run three ways.** An *added* stop on Zemun - Nis takes 14.1-17.8 s of `apply` every time
  (single adds 17847 / 14086 / 14666 ms; burst adds 14522-17441 ms). A removed stop takes 242-264 ms. The hover's
  `clickPath` is a dry run of the same add (`lines.rs#click_path` -> `dry` -> `toggle_stop` -> `add_stop_with`), so
  it costs the same 12.5-16.4 s, and the click queues behind it ("behind:question clickPath" 12459-16361 ms).
- **The 14-17 s "network wait" is not the network.** The four removes' networks wait behind the first add's 14.5 s
  apply (remove's netIn 15.2-16.4 s; the build itself, `stateMs`, is 93 + 71 ms). Each later add waits behind the
  adds before it ("behind:edit toggleStop" 14233, 15144, 17644 ms).
- **Where the add's time goes:** `lines.rs#best_runs` -> `platforms.rs#choose_runs_in` prices every slot
  (`slot_orders`: 59 on a 58-stop line) as a whole-line round trip (`route_on_track` -> `CycleInput::route` ->
  `Network::route_cycle`, unbounded, up to `CYCLE_SETTLE_MAX` 200,000 states), and a slot with no existing-track
  cycle also runs `propose_cycle` (another full search). About 250 ms a slot. Since T-6123 (12-11) deleted the
  shortlist, every slot gets a full search. NYC line 1 pays 118-137 ms for 50 slots because each line there has its
  own track; Belgrade's lines share one network (reachable 174/334), so a wrong slot's search wanders it until the cap
  (guessed: the per-slot capped/proposer split was never logged; L1's probe prints it).
- **0.4.7.2 priced slots by hops** (`best_slot` with `HopMemo`: each slot adds two hop searches, the rest reused),
  about 0.8 s for a whole add. Master does n whole-line searches, each growing with the line: quadratic in stops.
- **loopTiers** (`lines.rs#loop_tiers`: `turn_offers`, `unturn_at`, `close_offer`, each whole-line routes that can
  hit the cap) is asked again on every world while Edit stops is open (`stopMarkers.ts`, at the `markerTiers` ask),
  1.5-5.2 s each. It is the 1.7 s queued at 1.5 s gaps and 4.2-6.1 s of leaving Edit stops (the finalize edit
  queues behind it).

## Simplest model and invariant

**Invariant: a stop click routes a slot in full only while it can still beat the quickest slot found so far; a
slot's pick is worked out once per model state, hover and click alike; loop offers are never worked out ahead of an
edit already waiting.**
- Branch and bound reuses what T-6123 built (`route_cycle_under`, `Pass::search`'s admissible `f >= ub` cut,
  `Bound::Check`). Slots are tried cheapest-looking first (straight-line length of the stop order), so the bound is
  tight from the second slot on. Exact on existing track.
- **Why nothing simpler:** the shortlist was her rejected option (D4, "every one priced"); a cache of picks alone
  still pays 15 s on the first hover; skipping loopTiers alone leaves the adds.
- **Its lie (T-6123 option 2; decided, her 12-11 "yeah this is fine, build with speedup", a-2026-12-11-4):** a slot the bound cut on existing track is not tried with a newly laid crossover, so where only a
  new crossover would make a later-tried slot the quickest, the click picks the existing-track best. Written in
  DECISIONS and as exception E34 to D4.
- **If L1's gate fails** (bound too weak on this network), the next model is local pricing: each middle slot priced
  as the stored round trip with only the stretches beside the new stop routed again, the winner routed whole. That
  changes D4 ("the rest of the line is held as it runs") and needs her yes; T-6283 plan 3's hop table could feed it.

## What the player will see

On a long line in a big shared network, clicking a station into the line shows up in about a second again (Belgrade's
58-stop line: 15-40 s today), and quick clicks no longer pile up. Leaving Edit stops is quick. The loop and turn
markers at a line's ends appear once the clicks pause, not after each click. Very rarely a clicked station goes to a
different place in the list than today: only where a new crossover would have made that place the quickest. NYC
plays the same.

## Landings (each at most about 120 min; sized on T-6123 82 min, T-6073 109, T-5686 85)

**L1, the bounded slot search, with the Belgrade probe (about 110 min; Neon or Astra; sim only).**
- Probe first, an ignored test that loads the save named by `TW_PROBE_SAVE` (Belgrade's, not in git), finds the
  58-stop line, and for stations 1796, 1543, 1790, 1789, 1563 (the bench's) takes each out and times its add and
  `click_path`, with `Bound::Off` (master) and `Bound::On` in the same run: ms, route searches, settled, capped,
  proposer calls. Also times `loop_tiers`' three parts. Printed in the report.
- `Network::route_cycle_in` and `search` record whether the bound cut anything (`Pass::cut`): set at `push`'s
  `f >= ub`, at the close's `c2 < ub` test, and at the second lap's `rem <= 0.0` return. A new
  `route_cycle_bounded` returns the cycle and that flag; `route_cycle_under` wraps it, unchanged for `vias.rs`.
- `CycleInput::route_under` / `route_with`: as `route_via_cand`, a `no_partway` first try stays unbounded, so a cut
  never triggers the relaxed retry. `platforms.rs#route_on_track` takes `ub` and passes the cut flag out.
- `choose_runs_in`: candidates sorted by straight-line length of their stop order (both runs). The first is priced
  unbounded; each later one bounded at best + 0.002 s + its stops' largest tie sum (T-6123-check: `Pass::stops`
  penalties of 1.5 + 0.05 + 0.01 s a stop are in `f` but not in `line_cycle_cost`). A cut slot is skipped (no
  proposer). End-moving slots with `auto_xo` keep both arms as today. Takes an optional starting bound for T-6283 L3.
- `beats_choice` takes both candidates' indices. Its last tie-break and both early `false` returns (a proposer
  candidate with no routed line; `stop_spread` equal within 0.001) compare indices instead, so ties still go to the
  earlier slot, whatever order they were tried in.
- Under `Bound::Check`, `choose_runs_in` also prices unbounded and asserts the same pick, except where the unbounded
  winner came from the proposer arm on a slot the bound cut (that case is counted and printed, the lie above).
- docs/track-rules.md: E34 (exception to D4). DECISIONS line. No changelog (speed).
- **Stop rule:** the probe's bounded add, for each of the five stations, is compared with its `Bound::Off` add in
  the same run. If the bound doesn't cut the add's time by at least the factor the goal needs (the master add over
  v0.4.7.2's in T-6320: 29141 / 811 ms, so about 36x), stop and report. The bound alone can't meet the goal, and the
  local-pricing model is next.

**L2, one pick per model state; turn offers bounded (about 90 min; Neon or Astra; sim only).**
- `best_runs` keeps its winning runs in one entry keyed by (line, station, `no_pick`, `turnbacks_enabled()`, a
  model stamp); `click_path`'s dry add leaves it set, and the click's `add_stop_with` reuses it. Read and written only
  when `dry`'s undo stack is empty (never from a trial's own edits). Cleared in `TrackApi::done` and `load` (as plan
  3's hop table); `set_auto_crossovers` calls no `done`, hence `turnbacks_enabled()` in the key. R36 holds more
  strictly: the click commits the hover's pick.
- scan_tests.rs `edit_scans_real_nyc`: the "stop hover" phase (now `click_path` at :122, then `take()`, then :126)
  measures the first hover, since a second would read the kept pick; a "stop click after hover" phase gives the stop
  rule below.
- `route_search.rs#turn_offers`: `accept`'s route bounded by the line's own round trip converted to router seconds,
  plus the same slack as `choose_runs_in` (0.002 s for `quicker`'s 0.001 s window, plus the turn's stops' tie sum,
  which `line_real_cycle_cost` leaves out); `Bound::Check` asserts the same offers.
- `close_offer` has no cost test, so no bound without a rule. If L1's probe shows it is most of `loop_tiers`, ask
  her: "Close loop is offered only where the loop is no slower than the line's round trip."
- **Stop rule:** in the scan test, the click after a hover on the same station runs fewer route searches than the
  same click with no hover in the same run; if not, report.
- `close_offer` stays as it is unless her answer comes back yes (the only ask left in this plan).

**L3, loop offers wait for the edits (about 60 min; Astra or Sonnet; app only).**
- clock.worker.ts counts edits received and not yet started; `clockQueries.ts#handleQuery` answers a `loopTiers`
  with an edit waiting behind it as skipped, unworked (a protocol flag on `answer`).
- `stopMarkers.ts` keeps its last loop tiers on a skipped answer. If the world is still the same on the next task
  and `stopsQueued.peek()` is 0, it asks again at once. A waiting edit may be a refused one or no stop edit at all,
  and then no new world comes; waiting for one would leave `tiersFresh()` false and hang a right-click in
  `loopWait`. Otherwise the next world's ask covers it.
- clockClient.ts: `loopTiers` leaves `STOP_READS`, so it no longer passes ahead while a stop click is out.

## Readers, from a search (one owner each)

| Thing | Owner | Readers |
|---|---|---|
| slot pricing | `platforms.rs#choose_runs_in` :613 | platforms.rs:690 `choose_runs`, :701 `choose_runs_cost`; `choose_runs` at lines.rs:1175 `best_runs`, platforms.rs:995, :1104, :1133; `choose_runs_cost` at lines.rs:159 `sort_stops`, :622, :623 `one_way_stop` |
| tie order | `platforms.rs#beats_choice` :566 | platforms.rs:670 |
| bounded route | `route_on_track` platforms.rs:507 | platforms.rs:538 `route_existing`, :632, :736 `plan_removal_ops`, :818 `commit_line_in`; `route_existing` at lines.rs:168, route_search.rs:66, :127 |
| cut flag | `net/cycle.rs#search` push :715, close :841, `route_cycle_in` :1002 (second lap :1019) | cycle.rs:932, :940; propose.rs:264; cycle_tests.rs:206, :208, :240; `route_cycle_under` at vias.rs:208, :211 |
| `CycleInput::route` | net/cycle.rs:232 | platforms.rs:525, lines.rs:31, :40, crossovers.rs:2155, :2224, bin/lanes_parity.rs:215 (unchanged, `route_under` is new) |
| kept pick | `lines.rs#best_runs` :1163 | lines.rs:1196 `add_stop_with`; `click_path` :451 via `dry`, read by clockQueries.ts:19, edit_fuzz.rs:374, derived_route_tests.rs:151, runs_tests.rs:183, :393, mend_tests.rs:300, :320, oneway_tests.rs:418, perdir_tests.rs:365, scan_tests.rs:122, :126, :161, stand_in_tests.rs:148, :182, stop_edit_tests.rs:336, :463, :481, :483, :487, :524, stop_order_tests.rs:195, tests/route_tests.rs:141, :171, :179, :203; key input `set_auto_crossovers` crossovers.rs:2381 |
| turn offers | `route_search.rs#turn_offers` :112 | lines.rs:71 `loop_offers`, :996 `turn_end`; stop_pass_tests.rs:80 |
| loopTiers ask | `stopMarkers.ts` :393 | clockQueries.ts:22 `loop_tiers`; stopMarkers.ts:1278 |

## Deletes

- Nothing goes. `route_cycle_under` stays as a wrapper.

## Edit time and derived state

- Edit time: no whole-world scan in a loop. The sort is one straight-line sum per slot (59 x 58 additions on the
  long line). Fewer route searches than master, never more: cut slots skip the proposer. The scan test's
  RouteCycle budgets (116 click, 112 hover) still hold.
- Derived state: the kept pick (L2), one entry, never saved, cleared by `done` and `load`. Its key includes the
  model stamp and `turnbacks_enabled()`, and it is used only with `dry`'s undo stack empty, so a stale pick or a
  trial's pick can't be read. L1 and L3: none.

## Production files

- L1: `trainworld/sim/src/track/net/cycle.rs#route_cycle_in#search#route_lap#search_one#route_cycle_bounded#route_cycle_under#route_with#route_under`,
  `trainworld/sim/src/track/wasm/platforms.rs#choose_runs_in#beats_choice#route_on_track#choose_runs#choose_runs_cost`,
  `trainworld/sim/src/track/wasm/scan_tests.rs#belgrade_stop_probe`, `trainworld/sim/src/track/wasm/stop_edit_tests.rs#t6342_bounded_pick_matches`,
  `trainworld/docs/track-rules.md`, `trainworld/DECISIONS.md`
- L2: `trainworld/sim/src/track/wasm/lines.rs#best_runs#add_stop_with`, `trainworld/sim/src/track/wasm/edits.rs#done`,
  `trainworld/sim/src/track/wasm/saves.rs#load`, `trainworld/sim/src/track/wasm.rs#TrackApi`,
  `trainworld/sim/src/track/wasm/route_search.rs#turn_offers`, `trainworld/sim/src/track/wasm/scan_tests.rs#edit_scans_real_nyc`,
  `trainworld/sim/src/track/wasm/stop_edit_tests.rs#t6342_click_reuses_hover_pick`
- L3: `trainworld/app/src/workers/clock.worker.ts#onmessage#processMessage`, `trainworld/app/src/workers/clockQueries.ts#handleQuery`,
  `trainworld/app/src/workers/protocolState.ts#FromClock`, `trainworld/app/src/workers/clockClient.ts#queryClock#STOP_READS`,
  `trainworld/app/src/map/stopMarkers.ts#*` (the loopTiers ask only)

## Tests and fixtures

- `t6342_bounded_pick_matches` (copy `scenes` fixtures of `t5685_click_path_is_the_commit`): every slot of a
  mid-line click, bounded and unbounded give the same pick and runs; a fixture where the far slot ties gets the
  earlier slot. `Bound::Check` runs the same over the whole suite.
- `t6342_click_reuses_hover_pick`: hover then click on one station gives the click's runs equal to the hover's and
  no `choose_runs_in` call; an edit between them, or switching automatic crossovers, makes the click price again.
- Done (each landing): `python trainworld/tools/agent_cargo.py test --full`; L3 also the typecheck.
- **Done for T-6342 (after L3, orchestrator):** edit_bench with T-6320's burst mode on the tree,
  `bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/edit_bench.mjs --save <belgrade-df9whrkk-r1.save> --only stop,burst --steps --runs 3"`:
  every line path and panel rows median within 1.2x of v0472's in T-6320 (line path: long 0.4 s 1860, long 1.5 s 787,
  short 0.4 s 3176, short 1.5 s 1103, single remove 876, add 973 ms; panel rows 760 / 547 / 444 / 385). NYC's stop
  rows (`--save nyc --only stop,burst`) not above master's in the same session.

## Interaction with T-6283 plan 3

Plan 3's L3 prices up to 3 more orders a click (removals too) through `choose_runs_cost`, timed only on NYC (3.4 ms a
route). On Belgrade a whole route is guessed at 10-50 ms (remove's apply is 250 ms against NYC's 45), so unbounded
it adds about 0.1-0.6 s a click, and Belgrade's single remove is already at 1.19x of v0472 (868 / 730 ms). With L1 it
passes the edit's own cost as the starting bound, so its orders are cut fast. Land T-6342 L1 before plan 3's L3, and
add Belgrade to plan 3's stop rule 4.

VERDICT: simplest (bound plus one pick per state); local pricing is simpler to make fast but changes D4.
Edit time: fewer route searches than master; no scan in a loop; one straight-line sum per slot.
Derived state: the kept pick (L2), keyed with the model stamp and `turnbacks_enabled()`, used only outside a trial,
cleared by `done` and `load`.
Visible: speed; markers' loop offers wait for a pause; E34's rare different slot (decided, her 12-11).
Stop rules: L1 compares bounded with `Bound::Off` in the same run; L2 compares a click with and without a hover in
the same run.
Limits: the 1.2x targets are T-6320's v0472 medians; panel rows (321-633 ms) are tight, since a remove's apply on
Belgrade is already 250 ms (survey fix C) and may need T-6321.
Gaps: the 15 s split (capped search against proposer) and `loop_tiers`' split are guessed until L1's probe; the
browser/native ratio is unmeasured; T-6320's edit_bench burst mode must land before the done run.
