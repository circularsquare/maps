# T-6205 plan: no stop the trains make goes unnumbered (reopened one-way loop first)

**Mid-build call (orchestrator 20, 12-11 21:05):** on a closed loop, `line_visits` gives run 1's stop at `stops[0]` place 0
(its first stop), not `stops.len()-1`, which is the closing copy. This is the Code-written review's finding 5
(artifacts/trainworld/claude-reviews/t6205.md): without it a two-way ring's lap-1 start row shows the closing stop's
count. It narrows "Run 1's place column keeps its rules" by this one case; accepted as the plan's model.

Written against master ed2930716, read only; nothing here was run. Paths are under `trainworld/sim/src/track/` unless
they start with `app/`. Start: notes/exact-stops-unnumbered-diagnosis.md. Her save:
`artifacts/trainworld/scratch/exactstops/fetched/trainsworld-helsinki-day-113.save`, line 39.

## Invariant (her 12-11: "we really should be eliminating all cases with no number")
- **I-N:** on an exact line, every stop the trains make is one numbered row of the list, and every platform drawn
  lit for the line carries that row's number, whatever the line's shape or history.
- **Which stops the trains make has one owner:** run 0, plus run 1 unless `line_runs_once(d)` (net/cycle.rs). The
  `one_way` flag is a loop's setting; it is read only together with the loop's closure (`line_runs_once`,
  `Network::runs_once`, `autofill`'s `one_way && new_closed`, the service's `ls.one_way` built from `runs_once`).
  No reader asks the bare flag whether run 1 exists.

## Simplest model, and why not simpler
- **One list of the stops a line makes**, `runs::made(d)` beside `line_runs_once`: `d.runs[0]` and `d.runs[1]`, with
  run 1 empty when `line_runs_once(d)`. `line_visits` (the rows and numbers), `station_platforms`' lighting (via
  `line_platforms` and `platform_reach`) and `tiers_in`' "on" marker all read it, so circles, lit platforms and rows
  cannot disagree on which runs count.
- **Clearing the flag when a loop opens** would also make the bug disappear, but the orchestrator kept the documented
  rule (the flag carries over opening and closing, docs/track-and-service.md "One way"), and the flag would still be
  read bare in ten places that would fail again the next time anything leaves it set.
- **Renaming the field** (so the compiler lists every reader) touches about 60 sites in 30 files, many of them in the
  running trees; not worth the conflicts. The single `made` list plus the reader fixes below do the same job.

## Coordinator's question: one list for circles, lit platforms and numbers
- **Fits this landing, sim side:** `made(d)` is the one source for line_visits, station_platforms and tiers_in. About
  15 lines, three readers.
- **Its own task straight after (proposed below): the pairing of a number to a platform.** Even with one list, the
  app pairs each row's number to a lit circle with its own rule (`buildVisitLabels`, stopCircleLayout.ts), which differs
  from the sim's `runs::matches_plat`: a stop with side 2 (unset, `EXACT_ONLY`) lights both sides' platforms in the
  sim but matches no circle in the app; and a ring's lit start platform is the closing copy (`without_leave_copies`)
  while exactRows keeps the departing copy's row. Making that impossible means the sim names, per lit platform, the
  visits it lights (a column on `line_platforms`, read by stopMarkers through exactRows' `(run, runIdx)`): a stride
  change with app readers, its own test, unrelated to the run-1 fix. Separate so this landing stays small (its only
  app edit is exactRows' closing-row drop, which the ring's second lap needs).

## Paths that can break I-N (found by reading)
| Path | Cause | Covered |
|---|---|---|
| A. Reopened one-way loop (her line 39) | `line_visits` drops run 1 on `d.one_way` | here |
| B. Ring set both ways (two laps, T-6122), exact | `line_visits` drops run 1 on any closed loop; lap 1's platforms are lit (`plat_pin` reads both runs) with no row | here, by `made` |
| C. Unrouted exact line with an Auto stop of unset side (side 2), at a station where the line lights two platforms | sim lights both sides; app matches only a side-2 circle | follow-up |
| D. Ring whose departing first copy is unset or differs from the closing arrival | sim lights the closing copy; app numbers the departing copy | follow-up (routed rings settle both copies to one platform, so in practice unrouted lines only) |
| E. Two-way loop with an empty stored run 1 (trains run run 0 reversed, `run_stop_nodes`) | lap 1 stops exist only in routing | no edit path writes it that I found (`set_line_one_way` and `autofill` fill run 1); the save test below checks both real saves and stops if one appears |
| F. One-way loop with a stray stored run 1 | readers of raw runs would light it | `made` drops it |
| G. The nine raw-flag click paths and their cousins (below) | wrong edit on an open line still flagged | here |

## Changes
- **net/cycle.rs:** `made(d)` next to `line_runs_once` (or in runs.rs; the worker picks one, exported as
  `line_runs_once` is). Doc: the one answer to "which stops does this line make".
- **wasm/lines.rs**
  - `line_visits`: run 1 rows come from `made(&d)`; the `!d.one_way && !exact_closed(r0)` gate goes. Run 1's `place`
    column keeps its rules.
  - `tiers_in`: the "on" check reads `made` instead of `runs::stops_at(&line_d.runs, n)`.
  - `one_way_stop`: both `open_two` tests become `!exact_closed(..)` alone (closure already beside the flag); the
    `kept_r == 0` early return becomes `exact_closed(&d.runs[0])` alone.
  - `line_one_stops`: no flag (follows `ones_of`).
- **wasm/stopchip.rs** `set_stop_pick`: the `!d.one_way` term goes (closure test beside it).
- **wasm/platforms.rs**
  - `line_platforms`, `platform_reach`: `without_leave_copies` of `made(&d)`, not `d.runs`.
  - `plan_click`: at the `one_way_left` block, `!d.one_way` becomes `!line_runs_once(&d)` (Neon's check: a stray
    run 1 on a once-run loop, path F, must not mark `one`). The other `!d.one_way` terms go: the 1-stop side pairing
    (a 1-stop line is never closed), the `pinned` closure's `one` (base run 1 is empty on a once-run loop, as
    `autofill_in` writes it), the 1-to-2-stop pairing (fewer than 3 stops), and the terminus extensions (`!was_closed`
    beside it).
- **app/src/game/exactRows.ts** `exactRows` (Neon's check): today only run 0's closing row is dropped, and only when
  the list ends on run 0 (`loopClosed`). With run 1 listed on a ring set both ways (lap 0 `[A0,B,C,A0]` closing on
  side 0, lap 1 `[A1,C,B,A1]` on side 1) it returns 8 rows with both closing copies. Rule: each run whose stored stops
  are closed (first node = last node, 3 or more) drops its own closing row; the departing first copy keeps the number,
  as run 0's does today. `runStops[run]` stays whole, so `afterTo` of the last kept row still names the closing stop.
  The open-line shared-terminus merge and final `sameStop` pop are unchanged. Readers: exactRows.ts:76
  (`displayedStopCount`), map/stopMarkers.ts:728 (labels), ui/inspector/ExactStops.tsx:30 (the list).
- **runs.rs**
  - `ones_of`, `simple_asymmetric`, `ones_from_old_pins`: the `one_way` parameter goes (each already tests
    `exact_closed`).
  - `asymmetric`: the parameter becomes `once` (runs once); callers pass it.
  - `resplit`: the second test's `!one_way` goes (closure beside it); the parameter stays for the first test and
    `autofill_in`.
  - `LineData::sync_stops` merge: `!line_runs_once(self)` instead of `!self.one_way`. `run_rules`, `asymmetric`
    method: likewise. `Network::write_line_views`: `ones_of` without the flag.
- **net/paths.rs** `exact_asymmetric`: passes `false` (it returns early when the line runs once).
- **perdir.rs** `keep_backs`: passes the `once` it already computes.
- **world/ops.rs** (the reverse-stops daily swap, `swapped_daily`): `line_runs_once(d)` instead of `d.one_way`, so a
  reopened line's timetable swaps its two directions when its stops are reversed.
- **save/decode.rs** (`LEX1` daily block): `normalize(false)`. At that point the runs aren't decoded yet, and every
  daily reader passes the service's `ls.one_way` itself (lattice.rs, money.rs, schedule.rs, world/load.rs,
  world/settle.rs, move_train.rs), so load keeps what was saved; today it drops a reopened line's way-back departures.
- **save/migrate_runs.rs** `derive_legacy_runs_raw`: `once` drops the flag term.
- **wasm/tests/util.rs:** the `ones_of` helper call.
- **Docs:** docs/track-rules.md a new row numbered with the next free R number at landing (T-6186 and T-6206 also add
  rows) (I-N, owner `made` and `line_runs_once`, test named below);
  docs/track-and-service.md "One way" paragraph: one sentence that run 1 exists unless `line_runs_once`, and the
  ring's exact list lists both laps.

## Readers (grep `\.one_way` and `line_one_way`, master)
Changed: lines.rs:251, :544, :585, :608, :643, :968 (`stops_at`); stopchip.rs:56; platforms.rs:228, :247, :894, :927,
:954, :983, :1048; runs.rs:735, :748, :854, :915, :929, :996, :997, :1018, :1024, :1061; paths.rs:202; perdir.rs:686;
world/ops.rs:641; save/decode.rs:999, :1272; save/migrate_runs.rs:128; wasm/tests/util.rs:124.

Left, legitimately reading the flag (owner in brackets):
- closure-gated: cycle.rs:44 (`line_runs_once`), paths.rs:261 (`runs_once`), lines.rs:28, net/edit.rs:310,
  detour.rs:74, vias.rs:230, every `autofill`/`autofill_in`/`seed_empty_lap1` call (runs.rs:433 gates on
  `new_closed`).
- the setting itself: lines.rs:1016, :1025, :1030; net/edit.rs:422; store.rs:633, :826; save/encode.rs:412;
  decode.rs:366-372.
- the service's `ls.one_way` (set from `runs_once`, service/build.rs:346; bus and ferry only when closed, :445, :494):
  cycle.rs:480-1058 (`c.one_way` = `line_runs_once`), demand/network.rs:574, service.rs, timing.rs, lattice.rs,
  money.rs, schedule.rs, snapshot.rs, wasm/demand.rs:176, lines.rs:1101, hash keys (boarding.rs:768, gap_pass.rs:542,
  kept.rs:405, touched.rs:118, timing.rs:226).
- test fixture only: wasm/mend.rs:179 `cycle_line` (no fixture opens a flagged loop; t6179 has mend.rs).

Not changed, for the orchestrator: `open_loop` (lines.rs:1016) clears the flag while opening a loop by taking stops
off keeps it, and the doc says it carries over. Two answers to one setting; deleting that line makes Open loop then
close again run one way, as the doc says. Left out of this landing (it changes what a player sees on re-close); file
it with an ack if wanted.

## Deletes
- exactRows.ts' `loopClosed` (run 0 only), replaced by the per-run closing drop.
- The `d.one_way` terms at lines.rs:251, :544, :585, :608; stopchip.rs:56; platforms.rs:927, :954, :983, :1048;
  runs.rs:854, :996.
- The `one_way` parameter of `ones_of`, `simple_asymmetric`, `ones_from_old_pins`; the flag in migrate_runs.rs:128;
  the load-time run-1 clearing in decode.rs:999.

## What the player will see
On a loop that was set one way and then opened, the stops the trains make on the way back are now in the exact list
and carry their numbers on the map, and clicks there treat the line as having a way back (one-way stops,
pairing a second stop). An exact ring set both ways now lists both laps, the way out then the way back, numbered in
running order, so its second lap's platforms get numbers too. A reopened line's timetable keeps its way-back
departures across a reload. Changelog: one fix item (area: stops/lines, `--fix`). No new strings.

## Edit time and derived state
- Edit time ok: `made` is a borrow of the stored runs plus one closure test; no new scan per stop, pair or line.
  Changing the readers' tests adds no work.
- Derived state: none new. `line_ones`, `stops` (sync_stops) and `line_back` are re-derived by their existing sole
  writers; their inputs change, not where they live.

## Tests and done command
- **Her save (new, ignored, in wasm/plats_tests.rs, using `mend_tests::load_real`):** line 39 of the day-113 save:
  `line_visits` has run-1 rows at 805 and 806, and exactRows' count logic would give 4 rows (assert the Rust side: one
  row per `made` stop). Fails on master.
- **I-N over real saves (same file, ignored):** for every exact rail line of her day-113 save and `T-007-real-nyc.save`:
  every lit row of `line_platforms` is matched (`runs::matches_plat`) by some `line_visits` row; every `made` stop is a
  `line_visits` row; and no two-way closed loop has an empty stored run 1 (path E). If E fails, stop and report the
  lines: the writer fix is a design call.
- **Ring set both ways:** an existing exact two-lap ring fixture (wasm/loop_way_tests.rs, `t6122_*`, or
  wasm/exact_tests.rs `t6013_circle_on_ring`) asserts `line_visits` now holds both runs. Also run
  `app/src/game/exactRows.test.ts`; add one case shaped like `t6013_circle_on_ring`'s laps: visits
  `[A0,B,C,A0]` and `[A1,C,B,A1]` give 6 rows, A (side 0) B C A (side 1) C B, and each closed run's last kept row has
  `afterTo` = A. The existing one-run ring and open-line cases still pass.
- **Click path:** one test that a 1-stop line still flagged one way, clicked at a second station, gets both runs
  `[A,B]`/`[B,A]` (platforms.rs pairing), built from `turn_tests.rs`' loop fixture opened by taking a stop off.
- Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`; the two ignored tests by name with
  `-- --ignored --nocapture`; `npm run check --prefix trainworld/app`;
  `npm run test:ts --prefix trainworld/app -- src/game/exactRows.test.ts`; `node trainworld/checks/gates.mjs --change fix`.
- Budget: "Trip figures, sim" without `--full` (routing and service are untouched; the daily load change only keeps
  departures). One boot-smoke is enough; no figure diff needed.

## Production files (for --files)
- trainworld/sim/src/track/net/cycle.rs#made
- trainworld/sim/src/track/wasm/lines.rs#line_visits#tiers_in#one_way_stop#line_one_stops
- trainworld/sim/src/track/wasm/stopchip.rs#set_stop_pick
- trainworld/sim/src/track/wasm/platforms.rs#line_platforms#platform_reach#plan_click
- trainworld/sim/src/track/runs.rs#ones_of#ones_from_old_pins#resplit#asymmetric#simple_asymmetric#sync_stops#run_rules#write_line_views
- trainworld/sim/src/track/net/paths.rs#exact_asymmetric
- trainworld/sim/src/track/perdir.rs#keep_backs
- trainworld/sim/src/track/world/ops.rs#* (one term at the `swapped_daily` binding, ops.rs:641; the worker names the fn)
- trainworld/sim/src/track/save/decode.rs#* (one argument in the `LEX1` daily block, decode.rs:999, and the `ones_from_old_pins` call, :1272)
- trainworld/sim/src/track/save/migrate_runs.rs#derive_legacy_runs_raw
- trainworld/sim/src/track/wasm/tests/util.rs#*ones helper
- trainworld/app/src/game/exactRows.ts#exactRows
- trainworld/sim/src/track/wasm/plats_tests.rs (new tests), trainworld/app/src/game/exactRows.test.ts
- trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md

Neon's check (notes/T-6205-check.md, PASS WITH FIXES): exactRows.ts added; platforms.rs `one_way_left` gate is
`!line_runs_once(&d)`; the track-rules row takes the next free R number.

Overlap: none with t6186 (route.rs, crossings.rs), t6202 (app load bars; not exactRows.ts) or t6179 (passing.rs, progress.rs,
wasm/saves.rs, loops.rs, mend.rs, wasm.rs). Compile risk only: a new caller of `ones_of`/`simple_asymmetric` in
t6179's tree would need the shorter signature at rebase.

## Follow-up task (file straight after)
Line `track-rework`. Title: "A lit platform's number comes from the sim". Context: T-6205 left the pairing of a row's
number to a lit circle in the app (`buildVisitLabels`), whose rule differs from the sim's `matches_plat` (paths C, D
above: unrouted lines with unset sides, a ring's departing copy). Goal: each lit platform carries the numbers of the
visits that light it, by construction. Sketch: `line_platforms` rows carry the `(run, runIdx)` of the visits they
match; stopMarkers maps them through exactRows' rows. About 60-80 min, after T-6205.

## Estimate and builder
About 130 lines added, 60 removed over 12 files, mostly one-term edits. Similar: T-6171 (+122/-65, 27 min), T-6181
(+62/-20, 22 min), T-6183 (+38/-4, 51 min with a real-save test). **About 55-65 min, Gemini Neon** (the exactRows
change and its test add about 10).

VERDICT: simplest
edit time ok
derived state: none new
visible: way-back stops of a reopened one-way loop and a two-way ring's second lap get rows and numbers
gaps: number-to-platform pairing (paths C, D) is the follow-up task; `open_loop` clearing the flag is an orchestrator call
