# T-6668 landing 3 plan: v0.4 turning goes (D6)

Written against master e1aab8bff (12-17), after L2 (20929fe40) and T-6889 (a8bda9fb0). Paths are under
`trainworld/sim/src/track/` unless they start with `trainworld/`. Nothing here was run. Her calls: 12-15 "yes, this sounds
great" (trim candidate 7: D6 goes); 12-17 a-2026-12-17-53: at most 2% of running lines on 0.4.x saves may break (T-6876
measured 7 of 1,053, 0.7%), "if there are easy fixes we should try to do them".

**Goals:** none made less true. Track 3 ("Trains run only on the track you can see, and turn back only where that track
lets them") becomes true for old saves too. No refusal is added (Track 4, Track 9 untouched).

## Split: two tasks
1. **L3 (this plan): the removal.** About 90 min, Neon. Lines that need v0.4 turning load broken.
2. **New task D, "Why the 7 old-save lines find no crossover"** (read-only, Sonnet, about 35 min, can run beside L3): run
   a copy of the T-6706 probe (artifacts/trainworld/scratch/s6706/t6706_probe.rs: replays `lay_input` with v0.4 turning
   cleared, walks each spot search) on the 7 ends below, on master after T-6889. Per end: the cause, as notes/T-6706.md's
   table, and an easy fix if one exists (one landing, no new track rule), each filed as its own task. Landing L3 first
   loses nothing: the free crossover mend runs on every load of a save at level 73 or below, so a later fix brings the
   line back on the next load. Only a 0.4 save opened and saved again in a build without the fix keeps it broken, so L3
   and D's fixes should ship in the same release (0.5.0.4). The fixes can't be planned blind: day-324 L48 is the
   "junction 20 m past the platform" shape T-6706 found no task for; sandbox L21 was counted there, not classified; the
   other five were never looked at.

## Simplest model and invariant
- **Invariant:** every step of a line's cycle is a move, turn or stub turn on track (I1, no exception). No line carries
  a permission to turn elsewhere; a line whose cycle needs one is broken, on load exactly as in a new game.
- Today the exception is stored per line (`Network.line_legacy_ends`, saved in `LLT1`) and read by the router, I1 and the
  line check. Storing nothing beats any repair of it. The load's free crossover mend stays (conversion, her 12-16 "we
  still convert 0.4.7 saves"); without v0.4 turning it runs only its first trial.
- Nothing simpler: a deletion. One fold rides along: `mend_one` keeps one path for every line (today's empty-set trial,
  which the relay already runs for loops), so its loop-only branch goes.

## Track rules
- **Removed D6** ("Loaded lines without crossover space on built track turn at the last stop without added delay under
  an alert."). Added 0, rows minus 1. No other row cites the deleted code.

## Places that change
- **net.rs:** `LineData.legacy_ends`, `Network.line_legacy_ends`, the field in `same_service`. **net/store.rs:** `new`,
  `grow_lines`, `line_data`; `line_legacy_ends` deleted. **net/edit.rs:** `built_view`, `set_line_with_service`.
  **runs.rs:** `legacy_kept`, `open_ends` (no caller left) deleted.
- **net/cycle.rs:** `CycleInput.legacy`, `with_legacy`, `CycleRuns.legacy`, `Successors.legacy`, `next`'s `legacy`
  argument and exits, its computation in `search`; `apply_runs`, `on_track_with` call `runs_gap` without ends; the
  `CycleRuns` literals in `plain_cycle`, `fixture_path`, `route_cycle_search`.
- **invariants.rs:** `legacy_turn` and `gap_with_ends` go (`cycle_gap` walks); `line_gap`, `runs_gap` lose `ends`.
  Callers: `line_breaks`, net/validate.rs `check_route_with`, world/load.rs `reload_with`, wasm/vias.rs `drop_line_via`,
  `via_slot`, wasm/turns.rs `runs_join`.
- **wasm/turns.rs:** `legacy_trials`, `slow_end` deleted (and stubturn.rs `slow_turn_at`, read only by `slow_end`).
  `try_turns` loses `sets`: one attempt, today's empty set (lay, or forced write; kept when the runs join and `accept`
  passes). `write_cycle_runs` loses `ends` (callers that passed one pass `force` true). `lay_line`'s `ends` becomes a
  bool forcing the runs write, true only from `try_turns`. `terminal_scissors` drops `with_legacy`.
- **wasm/mend.rs:** `MendOut.legacy` and its fill in `mend_old_cycles`; `mend_one` loses `trials` and its plain branch
  and always runs `try_turns`, falling back to `mend_on_track` as today; `mend_on_track`, `relay_load_lines` lose the
  sets; `mend_cycles` stops calling `legacy_trials`.
- **wasm/saves.rs `load_changes`:** kind 2 goes. **wasm/snapshot.rs:** `line_legacy_ends` export deleted.
- **Field only:** wasm/copy.rs `ops_for`, wasm/bus.rs, wasm/ferry.rs, wasm/lines.rs `set_line_with_trains`, bench.rs
  `synth`, save/decode.rs `decode_read_at`, bin/realsave.rs `main` (its legacy count line goes).
- **save.rs, save/blocks/late.rs:** `LLT1` becomes `ro`; `write_llt1`, `LLT1_REVISION` go. `read_llt1` keeps its
  `share_ends` pass, then reads the block's numbers and drops them (nothing counted unread). No save level: the block
  count is unchanged and older builds already open a save without the block.
- **App:** LineInspector.tsx `RailLineInspector`'s v0.4 alert; ToolNotes.tsx `changeRows` case 2; `legacyEnds` in
  game/types.ts `LineStats`, workers/protocolState.ts `ClockLine`, stateRowsParts.ts `Heavy`, `lineRowOf`, `readHeavy`,
  clockSnapshot.ts `toWorld`, clockPatchLines.test.ts. **i18n:** `l10n.mjs drop` `lineInspector.legacyTurn`,
  `lineInspector.legacyTurnTip`, `toolNotes.changesTurning`; `toolNotes.changesLead` stays (truer now).
- **Docs:** track-rules.md D6. track-and-service.md "Old saves and turnbacks": drop "(D6)" and "If the cycle still
  fails" through "`LLT1`."; add "A line still without a cycle loads broken, as it would in a new game." ui-panels.md:
  the 4-line bullet "A loaded line that turns back without a crossover..." goes; the card lists "previously running lines
  that stopped and lines given free crossovers" (dropping L1's stale "loops made one way" too). DECISIONS.md track: one
  line, her 12-17 bar and T-6876's count, superseding the 12-13 entry's "only when a legacy save is converted".

## Readers, from a search (owner in brackets)
- `LineData.legacy_ends` [net.rs]: net.rs:627, :650; net/store.rs:655; net/edit.rs:40, :515; net/cycle.rs:133, :222, :271;
  wasm/turns.rs:550; wasm/copy.rs:376; wasm/vias.rs:114, :277; save/decode.rs:156; wasm/bus.rs:42; wasm/ferry.rs:63;
  wasm/lines.rs:98; bench.rs:218; bin/realsave.rs:352, :470; tests.rs:1200; save/tests.rs:48; wasm/built_day_tests.rs:6;
  net/cycle_tests.rs:193, :246; wasm/balloon_tests.rs:201, :273, :351; runs_tests.rs:301.
- `line_legacy_ends` field and fn [net/store.rs]: net.rs:1222; net/store.rs:116, :523, :668; net/edit.rs:515, :566;
  save/blocks/late.rs:635, :672; invariants.rs:215; net/validate.rs:583; world/load.rs:80; net/cycle.rs:1063;
  wasm/turns.rs:607, :636, :683; wasm/mend.rs:149, :206; wasm/snapshot.rs:327; bin/realsave.rs:580;
  wasm/mend_tests.rs:139, :142, :360, :367; wasm/turns_tests.rs:170, :207, :241; wasm/load_timing_tests.rs:44.
- `CycleInput.legacy`, `CycleRuns.legacy`, `with_legacy` [net/cycle.rs]: net/cycle.rs:74, :161, :168, :327, :870, :1063,
  :1088, :1121; wasm/turns.rs:598, :655; net/cycle_tests.rs:146, :168, :221; wasm/balloon_tests.rs:187, :253, :301,
  :330; wasm/cycle_price_tests.rs:61; wasm/order_table_tests.rs:79; wasm/stubturn_tests.rs:42, :54.
- `legacy_turn`, `line_gap`/`runs_gap` ends [invariants.rs]: invariants.rs:133, :145, :155, :165, :215; net/cycle.rs:222,
  :271; net/validate.rs:583; wasm/turns.rs:683; wasm/vias.rs:114, :277; world/load.rs:80; invariants_tests.rs:149, :301,
  :324; wasm/mend_tests.rs:389, :390.
- `legacy_trials`, `try_turns` sets, `slow_end` [wasm/turns.rs]: wasm/mend.rs:172, :206-210, :222, :243, :273;
  wasm/mend_tests.rs:155, :349, :351, :363; wasm/load_timing_tests.rs:46. `slow_turn_at` [stubturn.rs]: stubturn.rs:482,
  wasm/turns.rs:619. `open_ends` [runs.rs]: runs.rs:22, wasm/turns.rs:606, :617.
- `MendOut.legacy`, kind 2 [wasm/mend.rs]: wasm/mend.rs:15, :149; wasm/saves.rs:310; ToolNotes.tsx:253.
- `legacyEnds` [stateRowsParts.ts]: stateRowsParts.ts:136, :315, :678; game/types.ts:338; protocolState.ts:372;
  clockSnapshot.ts:559; clockPatchLines.test.ts:65; LineInspector.tsx:886-887.
- Strings [i18n]: `lineInspector.legacyTurn` LineInspector.tsx:887; `legacyTurnTip` :887 and ToolNotes.tsx:253;
  `toolNotes.changesTurning` ToolNotes.tsx:253. Text: track-rules.md:173; track-and-service.md:451-459;
  ui-panels.md:397-400, :413. Not touched: LLG1, `Station.legacy`, `derive_legacy_runs` (same word, other features).

## Deletes
- D6 and its doc sentences; every name the readers list above, plus `slow_turn_at`, `open_ends`, `gap_with_ends`,
  `mend_one`'s plain branch, `write_llt1`, `LLT1_REVISION`; app `legacyEnds`, the alert, case 2, three strings; tests
  `t6299_mend_rollback_keeps_the_turnback` and `rolled_back_save` (they test v0.4 turning).

## What the player will see
On a save from before full cycles (every 0.4.x save): a line with no room for a turnback crossover at an end loads
broken, keeping its stops and trains, instead of turning at its last stop under "Trains turn back at X without a
crossover." The save update card lists it under "lines stopped running"; its "lines use v0.4 turning" row is gone.
Making room and editing the line lays a crossover, as in a new game. The 7 lines: Polska day 15922 L29 (end stop 2607);
game day 324 L32, L33, L36, L55 (stop 630) and L48 (Nosappu-misaki); world sandbox day 73 L21 (stop 495). Each shows
broken unless T-6889 (landed after the count) already gives it a crossover, or D's fixes do later. Their other end no
longer gets the crossover the v0.4 trial laid there, so those saves load with slightly less track. A 0.5.0.1-0.5.0.3
save that stored v0.4 turning loads those lines broken, no new attempt (no held save has one). New games and current
saves: no change (v0.4 turning was never made by an edit, DECISIONS 12-13). Changelog, area track: "Old saves no longer
use v0.4 turning: a line with no room for a crossover at an end loads broken until there is room." No new text.

**Held saves (stop rule).** Allowed differences, only on trainsworld-polska-day-15922, trainsworld-game-day-324 and
trainsworld-world-sandbox-day-73: those 7 lines stopped, a rail loss, and other lines' routes with unchanged stop counts
(mend order: a crossover laid for a v0.4 line served a later one), each listed. Helsinki day-75/77 L30 "Line 25"
588.9 -> 5383.7 m is master's own (T-6930) only with the same figures as master's verdict. Anything else on any save
(loops included, as `mend_one`'s loop branch goes): stop and report; if a loop moved, keep the plain branch for closed
lines and say so. Landing: `--stopped "trainsworld-game-day-324:32,33,36,48,55"`, `--stopped
"trainsworld-polska-day-15922:29"`, `--stopped "trainsworld-world-sandbox-day-73:21"` (only ids that stop),
`--rail-loss` for each of those saves, `--pin` for listed routes; why "T-6668 L3: her 12-17 bar (a-2026-12-17-53), v0.4
turning removed".

## Not asked for
- Should a 0.5.0.1-0.5.0.3 save's lines that stored v0.4 turning get one free crossover attempt at load? Out of the build.

## Edit time and derived state
- Edit time ok: deletions. The route search loses one check per stop layer; no scan, cache skip or per-edit work added.
  Load does less (one mend trial, not up to four, per failing line). **Same load step as T-6930:** `mend_one`,
  `try_turns`, `relay_load_lines`, and world/load.rs `reload_with`'s gap check. Launch after T-6930's fix lands, or use
  the stop rule's master comparison.
- Derived state: one less (`line_legacy_ends`, kept in sync by `legacy_kept` on every line write). Nothing new.

## Production files
- trainworld/sim/src/track/net.rs#LineData#Network#same_service; net/store.rs#new#grow_lines#line_data#line_legacy_ends; net/edit.rs#built_view#set_line_with_service; runs.rs#legacy_kept#open_ends
- trainworld/sim/src/track/net/cycle.rs#CycleInput#of#with_legacy#runs#CycleRuns#Successors#next#search#apply_runs#on_track_with#plain_cycle#fixture_path#route_cycle_search
- trainworld/sim/src/track/invariants.rs#legacy_turn#gap_with_ends#cycle_gap#line_gap#runs_gap#line_breaks; net/validate.rs#check_route_with; world/load.rs#reload_with; wasm/vias.rs#drop_line_via#via_slot; stubturn.rs#slow_turn_at
- trainworld/sim/src/track/wasm/turns.rs#write_cycle_runs#terminal_scissors#legacy_trials#slow_end#try_turns#lay_line#runs_join
- trainworld/sim/src/track/wasm/mend.rs#MendOut#mend_old_cycles#mend_cycles#relay_load_lines#mend_on_track#mend_one; wasm/saves.rs#load_changes; wasm/snapshot.rs#line_legacy_ends
- trainworld/sim/src/track/save.rs#BLOCKS#LLT1_REVISION; save/blocks/late.rs#write_llt1#read_llt1; save/decode.rs#decode_read_at
- trainworld/sim/src/track/wasm/copy.rs#ops_for; wasm/bus.rs#set_bus_line; wasm/ferry.rs#set_ferry_line; wasm/lines.rs#set_line_with_trains; bench.rs#synth; trainworld/sim/src/bin/realsave.rs#main
- trainworld/app/src/ui/inspector/LineInspector.tsx#RailLineInspector; app/src/ui/ToolNotes.tsx#changeRows; app/src/game/types.ts#LineStats; app/src/workers/protocolState.ts#ClockLine; app/src/workers/stateRowsParts.ts#Heavy#lineRowOf#readHeavy; app/src/workers/clockSnapshot.ts#toWorld
- Tests: net/cycle_tests.rs, invariants_tests.rs, runs_tests.rs, tests.rs, save/tests.rs, wasm/{balloon,built_day,cycle_price,order_table,stubturn,turns,load_timing,mend}_tests.rs, app/src/workers/clockPatchLines.test.ts
- trainworld/app/src/i18n/ (through `l10n.mjs drop`); docs/track-rules.md, track-and-service.md, ui-panels.md; DECISIONS.md

## Tests
- Deleted: `t6299_mend_rollback_keeps_the_turnback`, `rolled_back_save`. Asserts dropped, rest unchanged:
  `t6299_old_save_end_without_room_runs` (ignored, Korea: legacy ends, kind 2, `slow_end`); turns_tests.rs's three "no
  legacy ends"; `load_timed`'s legacy and slow-end prints. `t6392_migration_keeps_partner_when_neither_run_serves_a_stop`
  loses its legacy ends line and must pass as is.
- Must pass unchanged: `t6336_old_line_reversing_onto_the_other_track_is_mended`, `t6400_load_routed_line_gets_the_edit_crossovers`,
  `t6668_old_ring_on_one_way_track_loads_broken`, `t6270_a_balloon_that_cannot_turn_at_its_first_stop_is_broken`. A test
  whose line ran only through v0.4 turning (legacy ends set on master) and now shows broken: that flip is approved here,
  named in the report. Any other changed expectation: ask.
- No new test: I1 itself loses the exception, and held saves pin the load on 40 real saves. Fixture if one is needed:
  `old_save()` in wasm/mend_tests.rs.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, then `agent_cargo.py wasm`, then
  `npm run check --prefix trainworld/app`; `node trainworld/checks/i18n.mjs --no-scan`.
- `node trainworld/checks/held-saves.mjs` (saves.rs, mend.rs, world/load.rs, save/ change), stop rule above.
- `node trainworld/checks/gates.mjs --change delete`. Budget row: Trip figures, sim; benchmarks 0. No US pack needed.

## Builder, estimate, overlap
- Gemini Neon. About **90 min**: edits 35 (compiler-led, about 30 files), full suite and WASM 25, checks 10, held saves
  15, report 5. Similar: T-6827 (delete, +84/-460, full suite, held saves) 47 min launch to landing; L2 (+14/-106) 129
  min, about 40 of it a held-saves tool gap since fixed; L1 (+3/-44) 109 min.
- Overlap: T-6930 (same load step, above). T-6881 (net.rs, net/edit.rs, wasm/copy.rs, other functions) and T-6902
  (runs.rs `RunStop::stand`): rebase only. T-6618 waits for this (both change `Network`).

VERDICT: simplest
