# T-6412 plan: an edit lowers train counts that no longer fit, inside the edit

**Mid-build call (orchestrator 10, 12-13 12:35, from notes/T-6412-diag.md):** a quote equals its charge. The per-line Construct quote (links.rs `line_build_cost` plus money.rs `line_train_cost`, via wasm.rs `construct_cost`) prices the stored count while the commit lowers it in `cap_counts`; price it the way Construct all does (`trial_with(..)` with services, cars needed minus fleet), through one helper shared with money.rs `blueprint_cost_items`. Add a debug_assert after `settle_unpaced`'s `AUTO_ROUNDS` loop that no hand-set count is left over its cap. The other 15 failures are outdated tests by this plan's rule: update them as the diagnosis says. One edit_bench NYC run at landing for the quote's extra trial.

Written 12-13 against master f79cf2cb5 (T-6398 landed c4df0ec98); the six fixes of the Neon check (notes/T-6412-check.md
section 5) folded in after reading master's code. Read only, nothing run. Paths under `trainworld/sim/src/track/` unless
they start with `app/` (under `trainworld/app/src/`). Her yes on a-2026-12-13-35: "i think the count should change in
the edit itself." Reverses T-3165's "a cap that falls later leaves the count" (DECISIONS 11-11). Facts on what fits:
notes/her-answers-2026-12-13.md section 2 (round trip over the shortest gap the track allows, plus one that waits; the
gap grows with longer single track, another line sharing, a slower stretch; the trip shrinks when a line is cut back).

## Where the rule lives today
- **The cap:** app game/types.ts `trainCap` (whole trains the round trip fits at the limit headway, plus one; a loop run
  both ways in twos), fed by `TrackApi::line_held`'s capped headway column (`HELD_CAP`, seconds), else its limit
  (wasm/service.rs `held_rows`, `row_limits`, from `Capacity::line_limits`, and `line_limits_lone` for a line with a
  one-train level).
- **Readers of the cap:** the panel's steppers (ui/inspector/schedule.tsx: weekday rows from the capped headway, weekend
  rows from the limit) and the load's lowering (game/capLoad.ts `loweredCounts`, `lowerOverCap`, T-6398: every over-cap
  hand-set line of three rows at once, one off-history edit a round, repeated until none), run from workers/clockMain.ts
  `restart`.
- **No reader after an edit**, by T-3165's rule: an edit's settle (world/settle.rs `settle_train_counts`) moves headway
  lines' trains (`auto_counts`, `trim_auto`) but never a hand-set count.

## Simplest model and invariant
- **Invariant: after any settle, an edit's or a load's, no hand-set weekday count is above its cap, and the cap is
  worked out in one place, the sim, which the settle and the panel both read.**
- The settle already writes the trains of headway lines inside every edit, and the edit's undo step records what the
  settle moved per line, trains included (world.rs `LineRates.trains`; history.rs `put_rates` puts them back). So a
  new settle step that lowers hand-set counts over cap, shaped like `trim_auto`, is recorded and undone with the edit
  that caused it on every path: paid edits, answered edits whose services are owed (a station placed or track deleted
  on the map, settled later by `settle_owed`; `owed_worked` records `line_rates_all()` on the step), joined edits, edits
  made again after an undo, a periods switch (`reslot` reloads inside the edit), and trials (the quote sees the lowered
  count, buying nothing for it). Every pricing path reads `trains_to_buy` after the settle. No history code changes.
- The load's settle runs the same step (load.rs `resettle` calls `settle_train_counts`, or with saved pacing
  `settle_unpaced`; `retime` calls `settle_unpaced` in a scope), so T-6398's TS rounds have nothing left to do and go.
  Its rule, every over-cap line at once, settle, repeat until none, becomes the step's own loop: one place.
- Outside edits and loads the step finds nothing by the invariant: `rework_buses` re-times buses only, which use no
  capacity resource and have no cap, and `allocate_unallocated` runs on load.
- Why nothing simpler:
  - Lowering in TS after each edit with T-6398's `lowerOverCap` and folding it into the edit's undo step: answered edits
    settle later (owed), so the fold would need a second path there, and `lowerOverCap` asks `line_held` for every line
    (each call a limits read and a bottleneck pass), too slow per edit on big saves.
  - Running min(set count, cap) on every settle without storing the lowered count: undo and load would come free, but
    a later edit that frees room would raise the count again and buy trains the player didn't ask for in that edit,
    and the panel would need two numbers.

## Changes
- **world/settle.rs**
  - New `train_cap(halves, trip_s, headway_s)`: the port of types.ts `trainCap` (same rounding, 0.01 slack, the 1000
    `MAX_VEHICLES` ceiling the file already includes from app game/maxVehicles.json); None where there is no headway or
    no trip.
  - New `TrackWorld::count_caps(l, rows, most, paired)`: for each row (`(row, slots)` as `Network::row_slots` gives them,
    or one slot a row as `line_held` builds them), the least over its slots of `train_cap` over that slot's round trip
    (`drawn_trip`) at the capped headway (`paired`), else the limit headway (`most`); None for a row with neither. The
    per-row headway pick of wasm/service.rs `row_limits` (tightest capped headway, longest limit) moves here so the
    panel and the settle read one function.
  - New `cap_counts()`: for each `settled_line` in scope with hand-set counts (no headways, not daily, a level over one
    train), over every row of `row_slots(l)` (three to five rows; `trains_of`, `set_trains_of` already take them all,
    as `auto_counts` and `trim_auto` do), lower each row to its cap where over (paired lines stay even: `train_cap`
    steps in twos). Limits from `self.svc.cap.line_limits` (as `auto_counts` reads them); `line_limits_lone(net, false)`
    only when such a line has a one-train level, once a call. Returns whether it lowered any, and sets the world's
    `counts_lowered` flag when it did, in any settle.
  - **`settle_unpaced`, folded into one path.** Today it returns early (before `trim_auto`) when no headway line is in
    scope, so a step after `trim_auto` would never run for a scope of hand-set lines only. After the fold: take `first`
    (the line trains) on entry; if a headway line is in scope, the `auto_counts` rounds and `trim_auto` as now, else one
    `settle_counts(full)`; `settle_edited.clear()` on both; then loop: `cap_counts`, and if it lowered, `settle_counts(full)`
    again; up to `AUTO_ROUNDS`, stopping on a round that lowers nothing (counts only fall, so it ends); then `affected`
    gains every line whose trains differ from `first`, on both paths, so demand and the boarding account see the lowered
    lines as any settled line.
- **world.rs `TrackWorld`:** the `counts_lowered: bool` field (load.rs `loaded` builds the world literal, so it is added
  there, false). It is never gated on `settle_scope`: a load makes a fresh world (wasm/saves.rs `load` calls
  `TrackWorld::loaded`), and its settles, the scoped one in `retime` and the mend's later `resettle` calls included, all
  happen before `restart` takes the flag. An edit's lowering sets it too; nothing reads it until the next load's
  `restart`, which is a new world.
- **wasm/service.rs:** `held_rows` and `line_row_limits_rest` write the row's cap in whole trains (`count_caps`) into the
  `HELD_CAP` column in place of the capped headway in seconds, 0 where there is no cap (as every column is "0 when
  unblocked"; bus_tests.rs:966 reads a bus line's answer as all zeros). `HELD_STRIDE` stays 13. `row_limits` keeps only
  the limit's place columns. New `take_counts_lowered()` for the app (the world's flag, cleared).
- **world/history.rs:** `apply_unrecorded` goes (no caller anywhere in sim/src; grep shows only its definition), and
  `apply_off_history`'s doc stops naming it and the load's cap lowering.
- **wasm/schedule.rs:** `set_train_counts_unrecorded` goes (its only callers are capLoad.ts and its T-1071 tests,
  rewritten below).
- **App:** workers/infoRows.ts `HELD_COL.capS` becomes `HELD_COL.cap` (same column 12, stride 13, doc: whole trains, 0
  none). ui/inspector/LineInspector.tsx: `limitsFrom` stops reading the column (`Limit.capS` and its `capS > 0 ? capS : s`
  fallback go), and a new `capsFrom(v)` beside it reads each row's cap, 0 as `MAX_TYPED_VEHICLES`, for every row
  whether or not it has a limit place (`limitsFrom` returns null for a row with no limit, yet a lone train's
  single-track cap can exist there, and the settle caps it). ui/inspector/schedule.tsx: `LevelCells` and `WeekendCells`
  take the row caps beside `limits` and use them where the two `trainCap` calls are (weekend rows from
  `line_row_limits_rest`, so the weekend stepper follows the same rule as the weekday one: capped headway first); the
  `trainCap` import goes. game/world.ts drops the `trainCap`
  re-export and names "the panel's cap" in `setRowWeekendCount`'s doc. workers/clockMain.ts `restart`: always takes
  `take_counts_lowered()` (so a rebuilt model clears it too); `saves.loadLowered` is that value where `reason !==
  "rebuilt"`; the `lowerOverCap` call and import go.
- **Docs:** docs/track-and-service.md (:2019-2023): "A track edit that lowers a line's cap lowers its hand-set count
  in that edit, undone with it; on load the same step lowers older saves' counts." docs/ui-inspectors.md (:363): the
  capLoad sentence and "a cap that falls later ... leaves the count" become the same. DECISIONS.md (timetables):
  T-3165's "never after edits" and T-6398's "one off-history edit per round" replaced by one entry (her 12-13 yes),
  with the lie: a count edit on one line can lower another line sharing its track in that edit.
  checks/load-invariants.mjs WATCH drops capLoad.ts.

## Readers, from a search (one owner after: world/settle.rs `count_caps`)
| Thing | Readers (file:line) |
|---|---|
| `trainCap` (types.ts:425) | capLoad.ts:10, :21; game/world.ts:306 (re-export), :663 (doc); ui/inspector/schedule.tsx:30 (import), :167, :221 |
| `loweredCounts`, `lowerOverCap` (capLoad.ts:14, :29) | workers/clockMain.ts:29, :771; game/capLoad.test.ts:4, :75-94 |
| `set_train_counts_unrecorded` (schedule.rs:53) | capLoad.ts:26, :49; wasm/t1071_tests.rs:474, :479, :486, :489, :505 |
| `apply_unrecorded` (history.rs:97) | none (history.rs:101 doc only) |
| held rows, `HELD_STRIDE`, `HELD_CAP` | service.rs:6-9, :506, :523, :539, :553, :567-573; snapshot.rs:729-731 (stride and column parity), :798-799; fleet_tests.rs:92, :112; tram_tests.rs:355-358; bus_tests.rs:966 (all zeros for a bus line); bin/edit_bench.rs:38 (TW_ROWS bit-compare: column 12 differs from master by design); app workers/infoRows.ts:72-87; workers/clockQueries.ts:52; ui/inspector/LineInspector.tsx:128-162; checks/t2935-held-count.mjs:11-38 (reads `wait` only); capLoad.ts:18-20; capLoad.test.ts:13-17, :57 |
| `capS` | infoRows.ts:87; LineInspector.tsx:161-162; schedule.tsx:101-103, :167; capLoad.ts:20; capLoad.test.ts:16, :37, :57; snapshot.rs:731 |
| `settle_train_counts` (settle.rs:247) | world/history.rs:1332 (edits); world/load.rs:161 (`resettle`), :670 (`rework_buses`), :693 (`allocate_unallocated`) |
| `settle_unpaced` (settle.rs:528) | settle.rs:254, :259; load.rs:156 (`resettle`, saved pacing), :438 (`retime`, scoped) |
| `resettle` (load.rs:131) | load.rs:120 (`reload_with`; `reload` from `reslot` load.rs:471, history.rs:1196, inside the periods-switch edit); wasm/saves.rs:221-263 (the load); wasm/mend.rs:135 |
| `saves.loadLowered` | workers/clockMain.ts:771-772; workers/slots.ts:96, :243, :264, :456, :733 |
| undo of the settle's trains (read only) | world/history.rs:824-839 `put_rates`; :800-821 `line_rates_all`; :721 `owed_worked` |

## Deletes
- app/src/game/capLoad.ts and capLoad.test.ts; types.ts `trainCap`; world.ts's `trainCap` re-export; the
  `lowerOverCap` call and import in clockMain.ts.
- `set_train_counts_unrecorded` (wasm/schedule.rs) and `apply_unrecorded` (world/history.rs), both unread after.
- `HELD_COL.capS`, `Limit.capS` and LineInspector's fallback to the limit (the column now holds the cap itself).
- The per-row headway pick in wasm/service.rs `row_limits` (moves into `count_caps`); `settle_unpaced`'s early return.

## What the player will see
A track edit that leaves a line with more trains than its track can run (a passing loop removed, another line put on
the same single track, the line cut back) lowers that line's train count in the same edit: the panel shows the new
count at once, and undo puts the track and the count back together. Loading a game no longer lowers counts by itself
except in saves from before this update. Raising one line's count can lower another line on the same track in that
edit. Lines with four or five rows are lowered too (today's load skips them). The weekend stepper's ceiling follows
the same capped headway as the weekday one. No new string. Changelog (timetables): "When an edit leaves a line more
trains than its track can run, its train count is lowered in that edit, and undo puts it back."

## Edit time
- `cap_counts` is O(lines in scope) a round, reading limits the settle already keeps. One whole pass
  (`line_limits_lone`) a round only when an in-scope hand-set line has a one-train level; it runs a second settle round
  only when it lowered something. No scan inside a loop over lines. The fold adds one clone of the line trains per
  settle on the hand-set-only path (O(lines)). Worth one `edit_bench` NYC run at landing.
- Load: no off-history edits any more (T-6398 committed one a round); the rounds are settle rounds. Osaka's real
  network was 35 s to the first map with T-6398: one `perf_bench` on that pack and NYC, compared with master in the same
  run.

## Derived state
None new: the lowered count is the line's stored count, written by the settle and recorded in the edit's step like any
settled train count. `counts_lowered` lives from a settle that lowered to the app's next take; only a load's is read.

## Tests (fixture: wasm/t1071_tests.rs `line_api`; two lines on one track as `load_lowers_two_lines_together_for_free_off_history` builds them)
1. `t6412_a_cut_back_line_lowers_its_count_in_the_edit`: a hand-set line at its cap, no headway line anywhere (so the
   folded path is the one tested); drop its last stop (shorter round trip). Must show: in that edit the count equals
   the new cap, `line_held`'s cap column equals it, undo restores the old stops and count, redo lowers again, and no
   extra undo step exists.
2. `t6412_an_answered_edit_lowers_after_its_owed_settle`: two lines on shared track, B at its cap; a station removed on
   the map (`remove_station`, owed), then `settle_owed`. Must show B lowered and one undo restoring station and count.
3. `t6412_a_five_row_line_is_lowered`: test 1's shape with the line on five rows, over cap in a midday row. Must show
   every row at or under its cap after the edit.
4. Rewrite `load_lowers_two_lines_together_for_free_off_history` as a load: a save written with two over-cap counts
   loads with both at their caps, no undo step, `take_counts_lowered()` true then false, cash unchanged; saving and
   loading again lowers nothing (`take_counts_lowered()` false). `an_unrecorded_count_change_...` goes with the setter.
- Stop rules: test 1 passes on master before the change: the shape is wrong, stop. Tests that set a count above the
  cap through the API and expect it kept will now see it lowered: each named in the report, its expectation changed
  only where it was testing T-3165's old rule.
- Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6412`, `test t1071`, `test --full`; `npm run check
  --prefix trainworld/app`; `agent_cargo.py wasm` then `node trainworld/checks/boot-smoke.mjs --city nyc`; `node
  trainworld/checks/gates.mjs --change feature`. Budget: "Trip figures, sim" (it moves counts on a load), plus the
  orchestrator's edit_bench and perf_bench runs above.

## Production files
- trainworld/sim/src/track/world/settle.rs#train_cap#count_caps#cap_counts#settle_unpaced
- trainworld/sim/src/track/world.rs#TrackWorld
- trainworld/sim/src/track/world/load.rs#loaded
- trainworld/sim/src/track/world/history.rs#apply_unrecorded#apply_off_history
- trainworld/sim/src/track/wasm/service.rs#held_rows#row_limits#line_row_limits_rest#take_counts_lowered
- trainworld/sim/src/track/wasm/schedule.rs#set_train_counts_unrecorded
- trainworld/sim/src/track/wasm/t1071_tests.rs#load_lowers_two_lines_together_for_free_off_history#an_unrecorded_count_change_stays_off_the_undo_history_and_lowers_for_free#t6412_a_cut_back_line_lowers_its_count_in_the_edit#t6412_an_answered_edit_lowers_after_its_owed_settle#t6412_a_five_row_line_is_lowered
- trainworld/sim/src/track/wasm/snapshot.rs#t5113_ts_wasm_stride_and_price_parity (the column key `cap`)
- trainworld/app/src/workers/infoRows.ts#HELD_COL
- trainworld/app/src/ui/inspector/LineInspector.tsx#limitsFrom#capsFrom (and where it passes `limits` to the schedule)
- trainworld/app/src/ui/inspector/schedule.tsx#Limit#LevelCells#WeekendCells (and the table that passes `limits` down)
- trainworld/app/src/game/world.ts#setRowWeekendCount (and the re-export line)
- trainworld/app/src/game/types.ts#trainCap, trainworld/app/src/game/capLoad.ts#*, trainworld/app/src/game/capLoad.test.ts#*
- trainworld/app/src/workers/clockMain.ts#restart, trainworld/checks/load-invariants.mjs
- trainworld/docs/track-and-service.md, trainworld/docs/ui-inspectors.md, trainworld/DECISIONS.md

## Estimate and builder
Similar: T-6398 (Astra, +57/-30, one run of 1.7 min after its plan and a mid-build call), T-6340 (+157/-101, Astra 6.7
min a run, three mid-build calls). This is about +180/-150 across sim and app (the fold, all rows, the column swap in
place of a new one, two deletes): **60-80 min**, one landing. Builder: Astra. A wrong call here is quiet (counts on
every load), so an Opus review at code written, reading the folded settle loop and test 4.

Ask Anita (ack, the work doesn't wait): raising one line's trains can leave another line on the same track over its limit; it is lowered in that same edit (undo puts both back), so no load lowers it later without saying.

VERDICT: simplest (the settle already owns running trains and its undo record; the cap rule moves to it once)
edit time ok (O(lines in scope); one lone-limits pass a round only for lines with a one-train level); derived state: none new
