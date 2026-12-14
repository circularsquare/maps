# T-6460 plan: a stop click shows its stop list before its train work

## Review calls 12-14 (from Opus code review of L1)
1. **Export `TrackApi::take_back` & use in `withAutoFast`:** `take_back` (which tries `take_back_local` first) is exported to WASM and used by `back()` in `app/src/workers/clockEdits.ts#withAutoFast`, so an auto-fast flip never pays the owed train work of the click it takes back (leaving `trains_bought` and `bought_fleets` untouched). `settleOwedNow()` at `clockEdits.ts:72` stays for L2 (T-6462).
2. **PLAN CHANGE (figures, structure, drawing stay visible while owed):** per Anita's yes ("the panel's trains and round trip update a moment later"), only readers that pair the new stop list with per-stop times/indices stay hidden on `svc_line`. Figures (`lines_info`, `line_rows`, `line_tph_rest`), structure (`line_one_way`, `line_loop`, `line_stop_ways`), and map drawing (`line_polylines_in`) read the non-stale old service through `svc_geom`.
3. **`set_station_only`:** calls `pay_owed()` before reading the service to build the edit.
4. **`line_follow_segments` (`crowding.rs`):** gated through `svc_live` because its stretch indices belong to the old stop list.
5. **Test strengthening:** `refused_stop_click_takes_back_locally` asserts `owed_piece()` drops from 2 to 1 after the refused second click; add a Rust test that `take_back()` after an answered stop edit leaves `take_trains_bought` empty and cash/fleets unchanged.
6. **Second review (1) & close check — only new lines and loop one-way toggles keep money check:** callers state the edit kind via `EditKind::Priced` (`set_line_with_trains` when `!line_ok(id)` and `set_line_one_way`), which commits via `commit(op, EditMode::free(false))` with the money check intact. Every other stop or route edit (`EditKind::Add` / `EditKind::Removal`, including `turn_end`, loop-closing stop edits, platform picks, one-way stops, waypoints, and kind-changing stop edits) commits via `run_answered` and is never refused for money (matching master's plan and Anita's 12-14 "6460: sure").
7. **Second review (2) — `terminal_alt_ends`:** `crossovers.rs#terminal_alt_ends` reads `drawn_geom` instead of `drawn_run` so alternate-platform rows stay drawn while a line is owed.

Read-only planner, 12-14, master 7693867b1. Nothing was built or run. Paths are under `trainworld/` unless they say
otherwise. Her yes (12-14, T-6454-plan.md "Not asked for", idea 1): "oh yeah idea 1 makes sense, lets tr yit".
Measured (T-6454's native probe, tree t6454, boblovespi line 24, station 19): a click's apply 2.29-2.30 s, train
work 1.97-2.05 s of it (86-90%), re-order 0.10-0.25 s, routing 0.03-0.05 s.

## Check fixes and master updates (folded from T-6460-check.md & T-6455)
- **T-6455 (`EditMode`):** `TrackApi::commit(op, EditMode)` replaced `run_free`; L1 builds on `EditMode` (`run_answered`
  calls `fit_kind_op` first and uses `EditMode::free(false)` when `!self.answer_first` or `Local::Whole`).
- **Gap 1 (`meta` vs `phases` and `lineMerc` vs `run_polyline`):** `push_phases`, `stamp_phases` (`phase_stamp`), and
  `run_polyline`/`run_polyline_range`/`run_bends`/`run_bends_range` read the old service through `svc_geom` / `drawn_geom`
  (`s.ok && !(self.w.owes() && s.stale(&self.w.net))`) so phases and train-position samples match `profile_meta()` and
  running trips while a line is owed; `svc_live`/`svc_line`/`drawn_run` gate stop-indexed and service-figure readers on
  `owed_line`.
- **Gap 2 (`take_back_local` mid-settle):** `take_back_local` handles both `o.part.is_none()` and `o.later > 0` (pop
  the newest click, `apply_and_derive`, `o.later -= 1`, leaving `p.stale = true`), so a refused second click arriving
  mid-settle does not fall through to `step` and `pay_owed()`.
- **Gap 3 (missed callers/readers):** `turns.rs#drop_auto_crossover` calls `commit_line` -> `!self.line_running(line)` ->
  `take_back()`; `line_running` checks `!net.line_path(l).is_empty()` when `owed_line(l)` instead of stale `svc.lines[l].ok`.
  For L2 (T-6462): `LineInspector.tsx:751-755` should render blank instead of `0` ("0 min") on a turned loop when `times`
  is empty. Note: `editTraits.ts` is under `app/src/workers/`, and `t6454_click_split_probe` is already in master.
- **Notice (her 11-25):** a stop click that buys trains shows the short money notice "More trains bought for $X." like
  placing a station.

## What station placing does, and what it lacks for a stop click
- **The deferred path is one already** (T-4272, T-4442): `edits.rs#run_answered` -> `history.rs#commit_local` applies and
  checks the edit, pushes one undo entry, and leaves its services owed (`Owed`); the follow-up works them out in pieces
  before its state (`clockFollowUp.ts#followSteps`: `settle_owed_step`), a click between pieces is owed together and the
  work begins again over both, and the trains they need are bought then whatever the cash (`pay_owed`).
- A stop click never takes it: every rail stop or route edit commits through `run_line_turnbacks_core`'s `commit`
  closure (`run`/`run_free`) or `commit_order`'s two plain `run`s, all the whole path with the money check.
- **Station placing shows nothing calculated early either.** Its first frame is the word's guessed box and the tools'
  map patch; rows and network wait for the train work. A stop click's guessed path (`LINE_PATH_AHEAD`) was switched
  off in T-6075 because it looked wrong. So "path on the map before the train work" needs the real network first.

## Simplest model and invariant
**Invariant: a rail line's stop or route edit is an answered edit, as a station is; and nothing the page is sent
waits for owed train work except the trips and the service figures, which follow it.** Stored once: the owed work
(`Owed`, its touched lines `Owed.t.lines`), owned by `TrackWorld` (history.rs). The click's work, the train work
after it, and who runs that work are all the station path's; no second deferral. While a line is in `Owed.t.lines`
its service reads as "not worked out" through the one gate every service reader passes (`svc_line`/`svc_live`,
T-4519), so no reader pairs new stops with old times. Why nothing simpler: the probe puts 86-90% of the wait in train
work, so only moving it out of the click helps; the stand-in path drawing is already rejected (T-6075).

## Two landings (one worker run each, L2 after L1)

### L1 (sim, Neon, about 80 min): stop and route edits answered, never refused for money
1. `wasm/crossovers.rs#run_line_turnbacks_core`: the `commit` closure commits through `run_answered` (drop its
   `free` choice); `wasm/platforms.rs#commit_order`: the removal fallback and the one-station commit likewise. That is
   every caller of `commit_order` (toggle_stop(s), take_stop, add_stop, set_stops, platform_stop, one_way_stop,
   stand-ins, stop chips, turn_end, vias): one rule for the one commit path (T-5416 §2).
2. `wasm/edits.rs`: `run`'s `fit_kind` block becomes a helper both `run` and `run_answered` call first (the
   fallback commits relied on `run`'s). A kind change makes `sets_rates` true, so that edit goes whole, unrefused.
3. `world/history.rs#take_back_local` (new) + `wasm/edits.rs#take_back`: taking back the newest click of the owed
   run before its train work began puts back its inverse without services (`apply_and_derive`, as `commit_local`'s
   Whole branch), pops its undo entry, and drops the owed work if it was the only click (else `later -= 1`; the merged
   touches stay, a little more than needed); its touched records go to `done` as an undo's would. Otherwise `step`.
   Needed because `commit_line_in`'s quickest-order retry and the closure's broken-line refusal take back a commit:
   through `step` they would do the train work and buy trains for a click then refused.
4. `wasm/service.rs#svc_live` takes the line: also not live while `owes()` and the line is in `Owed.t.lines`
   (`world/history.rs#owed_line`, binary search: `merge_derived` keeps it sorted). Callers: `svc_line`, platpic.rs,
   related.rs, service.rs (two).
5. `TrackApi::owes_trains` exported (for L2).
6. Tests, `wasm/tests/answer_tests.rs` (copy `headway_and_detour`, `seen`, `short_fleet`,
   `a_quick_run_on_running_track_is_worked_out_as_one_edit`):
   - a stop added and one removed on a running headway line sharing track: `owes()` after the click, `stop_times` of
     that line empty and `lines_info`'s trains unchanged until `settle_owed`; then `seen` equal to the same click with
     `set_answer_first(false)`; one undo equal to the whole path's undo, redo again;
   - with `short_fleet` and cash 1, the whole path refuses with `Money:`, the answered click goes ahead and the cash
     ends below zero by exactly what the whole path with cash to spare spent;
   - an add that leaves the line broken is refused `LinePath` with nothing owed and the cash unchanged
     (`take_back_local`);
   - two clicks, the second after one `settle_owed_step`: owed together, stops equal to two whole clicks, two undos
     take back one click each.
   Existing tests that fail only because they read a service right after a stop or route edit get `settle_owed()`
   before the read, as T-4272's eight did; any other failure: stop and ask.
7. Stop rule (same run): `scan_tests.rs#t6454_click_split_probe` (lands with T-6454) gets a row "answered": the
   same click with the default path against `set_answer_first(false)` (master's whole path), 3 fresh loads each.
   Stop and report if the answered median is not below the whole click's median in that run.

### L2 (app, Astra, about 50 min): rows and network before the train work
1. `workers/clock.worker.ts#rowsOwed` and `workers/clockFollowUp.ts#standAside`: no settle before their rows states.
2. `workers/clockFollowUp.ts#followSteps`: when the model `owes_trains()` and the follow-up builds a network, a state
   without trips first (`stateSteps(..., trips false)`), answering waiting edits (`worldSent`); then the settle
   pieces, boarding steps and the state with trips as now (its network rebuilds what the train work moved: `forget`).
   Station clicks that move running trains take the same order (one rule).
3. `workers/clockMain.ts#buildState`'s `?patch=check` error narrowed to a state with trips built while owed.
4. `checks/t4153-net.mjs`: some rows and no-trip states before `settle()` (the new rule), as the worker now sends.
4b. **From second L1 review (for T-6462):** because `line_stop_ways`, `line_loop`, and `line_one_way` read the old service via `svc_geom` while owed, the half dot of a stop just made one-way and a just-closed loop's loop/one-way flags read the old value until the train work ends — that is the click's own feedback, so L2 should show the new value for those two (or say why it can't) and assert the value before settle on purpose.
5. Stop rule (same session): the bench builder (Sonnet) runs `bench_hold.ps1 -Cores 4 -Run "node
   trainworld/tools/edit_bench.mjs --save C:/Users/anita/Downloads/trainsworld-new-york-boblovespi-day-511.save
   --only stop --steps --runs 3"` on the tree and master back to back. Stop if the tree's single remove or add
   panel rows median is not below master's; report "built" and the last frame (trips) for both: a later last frame
   is a finding for her, not a stop.

## Readers, from a search (one owner each)
| What moves | file:line | Owner |
|---|---|---|
| stop/route commit closure | sim/src/track/wasm/crossovers.rs:1734 (callers platforms.rs:899, :944; vias.rs:80, :118; crossovers.rs:1669) | crossovers.rs |
| commit_order's plain commits | wasm/platforms.rs:909, :925 | platforms.rs |
| run, run_answered, take_back | wasm/edits.rs:44 (fit_kind :47-53), :76, :1265 | edits.rs |
| take_back callers | wasm/platforms.rs:871; crossovers.rs `commit` closure | edits.rs |
| commit_local, Owed, owed touches | world/history.rs:555; world.rs:222; reroute.rs:659 `merge_derived` | history.rs |
| svc_live / svc_line | wasm/service.rs:835, :846; platpic.rs:495; related.rs:107; service.rs:325, :637 | service.rs |
| lines_info (reads svc directly: old trains, round trip) | wasm/snapshot.rs:249 | snapshot.rs |
| row readers of svc (blank while owed) | app/src/workers/stateRowsParts.ts:607-629 `readHeavy` (stop_times, line_stop_s, stretch speeds, run rows, reversals, end turns) | stateRowsParts.ts |
| per-stop times shown | app/src/ui/inspector/LineInspector.tsx:606, :743-752 (undefined-safe); achievements.ts:357 (length-guarded); bridge.ts:672 | panel |
| rows' settle | app/src/workers/clock.worker.ts:126; clockFollowUp.ts:193 | clock.worker / clockFollowUp |
| follow-up order | app/src/workers/clockFollowUp.ts:83-110 `followSteps`; :188 `standAside`; clock.worker.ts:122 `rowsOwed` | clockFollowUp.ts |
| state-while-owed check | app/src/workers/clockMain.ts:569-570 | clockMain.ts |
| settles kept | clockEdits.ts:72 `withAutoFast`; clock.worker.ts:745 `mapPatch`; clockSaveOpen.ts:42, :68; clockPanic.ts:281 | as now |
| trains bought notice | app/src/workers/clockMoney.ts:87; clockClient.ts:1138 | clockMoney.ts |
| money refusal it removes | sim `apply_priced` -> `ChargeError::Money`; app/src/game/issues.ts:187-191 (`buys: "trains"`, editTraits.ts:45-46) | history.rs |
| check mirror | checks/t4153-net.mjs:573 | checks |
| rule text | docs/architecture.md:210-218; docs/track-and-service.md:2492-2497; docs/ui-map.md:989; wiki/train-length-and-cars.md:9 | docs |

**The refusal this removes:** a stop or route edit that makes the running lines need more trains than the cash buys
is refused today with "Not enough money to buy trains. They cost ..." (`issues.moneyTrains`, the line edit's `buys`).
Nothing else refuses a stop click for money: no page-side cash check (lineTool.ts, editCap.ts, editGuess.ts have
none), `schedule_lines` is None for `Op::Line` so no `TrackFull`, and construction is free (blueprints via
`run_free`). `buys: "trains"` stays on these ops: undo, copy line and accepting a crossover offer can still be refused.

## Deletes
- crossovers.rs `commit` closure's `free` flag and its run/run_free choice; platforms.rs removal fallback's `had_pre` branch.
- clock.worker.ts `rowsOwed`'s `settleOwedNow()` and its T-4339 comment; clockFollowUp.ts `standAside`'s settle.
- docs/architecture.md's "rows answering an edit hold its services too" (T-4339/T-4281), rewritten as the new rule.

## What the player will see
On boblovespi's save, one click on a busy shared line in Edit stops: (1) at the click, as now, the stop marker and
the panel's guessed row change. (2) About 0.3 s later (was about 1.4 s), the panel's stop list is the real one,
while the line's trains and round trip still show the old figures and the minutes beside each stop are blank.
(3) A few tenths later, the line's new path is drawn on the map; trains on the map still run the old path. (4) About
1-2 s after the click, the trains and round trip update, the minutes come back, and the trains follow the new path;
if more trains were needed, "More trains bought for $12.5M." and the cash may go below zero. A click made during (4)
applies at once and the train work restarts over both. Ctrl+Z takes the click back whole, at any point. A stop click
is never refused for money. Same for the panel's stop edits, shift-click one-way stops, platform picks, waypoints and
turn ends (one commit path); those still show up when their train work ends (their map patch settles first).

## Not asked for
- The "More trains bought" notice after a stop click that buys trains (the station's, reused; today a stop click
  buys silently). Keep it?
- The panel's stop edits, one-way stops, platform picks, waypoints and turn ends are also never refused for money.
  A stop click alone would need a second rule. A money rule players reason about: file an ack.
- Idea: an undo of a click whose train work has not begun skips that work and buys nothing (today it buys what the
  whole path bought, T-4272's equality rule). Her call.
- Idea: panel stop edits skip the map patch's settle, so they show up as fast as a click (follow-up, Astra).

## Edit time and derived state
- No whole-world scan added. The click's apply loses the train work; the follow-up does it once, as for a station.
  `svc_live` adds a binary search per service read. L2 adds one state per follow-up whose work can move running
  trains; the second rebuilds only what the train work moved. Measured by L2's stop rule.
- Derived state: none new. "Behind" is read off `Owed`, cleared by the settle that owns it.

## Production files
- L1: `trainworld/sim/src/track/wasm/crossovers.rs#run_line_turnbacks_core`, `trainworld/sim/src/track/wasm/platforms.rs#commit_order`,
  `trainworld/sim/src/track/wasm/edits.rs#run#run_answered#take_back`, `trainworld/sim/src/track/world/history.rs#take_back_local#owed_line`,
  `trainworld/sim/src/track/wasm/service.rs#svc_live#svc_line`, `trainworld/sim/src/track/wasm/platpic.rs`, `trainworld/sim/src/track/wasm/related.rs`,
  `trainworld/sim/src/track/wasm/tests/answer_tests.rs`, `trainworld/sim/src/track/wasm/scan_tests.rs#t6454_click_split_probe`,
  failing tests' files as found; docs/track-and-service.md, docs/ui-map.md, wiki/train-length-and-cars.md, DECISIONS.md.
- L2: `trainworld/app/src/workers/clock.worker.ts#rowsOwed`, `trainworld/app/src/workers/clockFollowUp.ts#followSteps#standAside`,
  `trainworld/app/src/workers/clockMain.ts#buildState`, `trainworld/checks/t4153-net.mjs`, docs/architecture.md.

## Done commands
- L1: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, then the probe as in T-6454-plan.md with
  `--ignored --nocapture`; `node trainworld/checks/gates.mjs --change feature`. Changelog: a stop edit is never
  refused for money. No new strings.
- L2: `npm run check --prefix trainworld/app`; one game run on boblovespi's save in the tree's Vite with
  `?patch=check` (no "T-4272 check", "T-4149" or "T-4291" errors), screenshot of step (2); gates `--change feature`;
  the bench as above. Changelog: stop clicks show up faster on big networks.

## Estimate
L1 about 80 min, Neon (T-4272 stage 2 92 min, T-4442 later clicks 61 min; the unknown is how many existing tests
read services right after a stop edit). L2 about 50 min, Astra, plus one bench builder run. About 65% off a click's
first frame on boblovespi (0.9 of 1.4 s, inferred from the probe's split, measured by L2's bench).

VERDICT: simplest
