# T-6299 plan: a line end where no crossover fits keeps a legacy turnback (D6), stored once

Revised 12-12 for Fable's review (artifacts/trainworld/claude-reviews/t6299-design-fable.md) and Neon's check (notes/T-6299-check.md): set and cleared by outcome in `lay_line` (Fable 1, 2), ends tried one at a time (new: both at once would turn the good end without its crossover), mend rollback covered (1), button pays or refuses in one step (3), where it never runs stated (4), one store and one filter with the decoder filtering (6, Neon 3), stand-in match (Neon 1), one-way loop guard (Neon 2); the "marked" wording is in T-6300's "D6 wording for Anita". Then, on the orchestrator's 12-12 call: a 0.5 beta save's stopped lines are tried once at load; one task.

Written 12-12 against master eaddfabb4, read only; nothing was run. Paths are under `trainworld/sim/src/track/` unless
they start with `trainworld/`. Rows: D6 (this), D1, D2, R21, R27, R33, R35, R73, I1, I2. Source: the Fable assessment
(artifacts/trainworld/claude-reviews/v05-assessment-2026-12-12.md), her 12-12 yes. **Two landings, one rule:** this one
(sim: closes T-6299 and the "still runs" half of T-6300), then notes/T-6300-plan.md (panel row, Build crossover, load
notice). Publish them together.

## Simplest model and invariant
- **Store once:** `LineData::legacy_ends: Vec<u32>`, the end stations (the stop's `serves`) where the line's trains turn
  back without a crossover. Saved in a trailing `LLT1` block.
- **One filter:** `runs.rs legacy_kept(runs, ends)` keeps only stations that are an open end of the line (`open_ends`:
  run 0's first and last stop on an open rail line; none for loops, bus, ferry), deduped. `set_line` and the decoder
  both apply it; nothing else filters.
- **One writer of the decision, `lay_line`, by outcome:** it lays the line with these permission sets in turn, keeping
  the first whose cycle closes with no slow wrong-way end turn (`slow_turn_at`, R73) at an open end: (1) none, the real
  attempt (existing track, then the placer, as today, with Terminal scissors laid first); (2) the stored ends; (3) each
  open end alone, an end the real attempt turned slowly at first, then run 0's last stop, then its first; (4) both. Each
  failed set unlays what it laid. If none passes, (1) is laid again and kept as today (a slow turn, or the refusal). The
  kept set is written with the line; the filter drops nothing it used.
- **One predicate, `Network::legacy_turn(a, b, ends)`:** `a` arrives at a station in `ends` (its node, or a node in
  that station's complex: `complex_of`, so a stand-in stop matches as `Pass::search` does) and `b` leaves that node on
  the same piece, back the way `a` came (another track, or the same one). That is 0.4's turnback. Only at the joint
  between a line's two runs, never partway, never on a loop or one-way line.
- **No added delay:** the router prices it as any run-end turn (the turnaround stood anyway, then `b`'s running).
  Service, timetable and capacity need no change: each run is built on its own path and stands the turnaround at its
  end (service/build.rs `build_run`; capacity.rs `turn_at`, on the arrival track).
- **Invariant:** after `lay_line`, every open end of a rail line turns on track that is there at full speed, or is in
  `legacy_ends`; an end is stored only when the real attempt could not do that, and only while it is an end. The
  router, the line check, I1 and the stored return read it through `legacy_turn`.
- **Why nothing simpler works.** Permitting both ends at once (the review's wording) makes the router skip a real
  crossover at the good end too, since a legacy turn is free; sets in order cost searches only on lines that need it.
  `cycle_lenient` kept on for old saves waives every gap of every line and has no end to
  put a button on. Deriving it each load repeats the mend's searches on every load. Setting it from the placer's
  refusal (the first draft) misses lines: `lay_input` keeps only the last refusal, a refusal names the reversal node
  (past the end for a far turn), and a capped search offers nothing. A drawn stand-in crossover would lie on the map.
- **Declined (Fable 2, part):** clearing on track edits. A route after a track edit (world/impact.rs `rederive_ops`)
  keeps the stored ends, since a second decision point there would repeat `lay_line`'s rule outside the placer. A
  crossover the player draws at that end, a later line's crossover there at load (the T-6209 mend order), or freed
  room is used at the line's next stop edit or Build crossover click (no charge when the crossover is already there).
- **0.5 beta saves, tried once (the orchestrator's call 12-12):** every save this build writes carries an `LLT1`
  block, empty or not, so its presence means "saved by a build with D6". A save past `OLD_CYCLES` without one gets its
  rail lines stopped with no way back (`NoWayBack`) added to the load's mend set, as `link_broken` lines are; each goes
  through `mend_one` once. Saved again, it has the block and is not tried again. No level change, no new flag stored.

## Where the rule never runs (Fable 4)
- **Auto-build crossovers off:** stop edits never reach `lay_line` (wasm/crossovers.rs `run_line_turnbacks_core`,
  `cycle_on_track`); they behave as today. The load mend and Build crossover run it whatever the setting.
- **Lines that load running on a slow wrong-way end turn** are valid, so not in the mend set (wasm/mend.rs
  `mend_old_cycles`); "Waiting at busy single track" stays there until the line's next stop edit, which runs the rule.
  The builder's report counts them per save.

## Changes
- **net.rs** `LineData::legacy_ends`; `Network::line_legacy_ends`; `same_service`'s bare copy blanks it. Every full
  `LineData` literal adds `vec![]`. **net/store.rs** init, per-line push, `line_data`, getter `line_legacy_ends(l)`.
- **runs.rs** `open_ends(runs) -> Option<[u32; 2]>`, `legacy_kept(runs, ends)`.
- **net/edit.rs `set_line`:** applies `legacy_kept`; clears on delete. Undo restores the list with the line.
- **invariants.rs** `legacy_turn`; `runs_gap(is_loop, paths, ends)` and `line_gap(runs, path, back, ends)` treat a
  joint step that is a `legacy_turn` as no gap; `line_breaks` passes the line's ends. `cycle_gap` keeps its signature.
- **net/validate.rs `check_route_with`** passes `self.line_legacy_ends(l)`.
- **net/cycle.rs:** `CycleInput` gains `legacy` (from `d` in `of`, so every route of a stored line honours it, and
  `Known`'s equality in wasm/turns.rs tells sets apart) and `with_legacy(ends)`; `CycleRuns` gains `legacy: &[u32]`
  (`runs()`; `plain_cycle` from the line when given; `fixture_path` and test literals `&[]`). `Successors` gains
  `legacy`; `Pass::next` takes `legacy: bool` and, with `turn_s` Some, adds those exits as reversals at `turn_s`;
  `Pass::search` passes `!self.c.one_way && end` and whether the layer's node or serves is in `c.legacy` (Neon 2).
  `apply_runs`, `on_track_with` pass `d`'s ends to `runs_gap`.
- **stubturn.rs** `slow_turn_at(paths, s)`: the cycle's turn at end `s` runs an entry with `wrong_slow`.
- **wasm/turns.rs:** `legacy_trials(l)` lists the sets above. `lay_line` gains `trials` (`legacy_trials` for stop edits
  and the mend; one fixed set for Build crossover) and runs the loop above; `terminal_scissors` checks with none
  permitted. `write_cycle_runs` gains the permission sets to try, route only, in order, writing `d.legacy_ends` as the
  set kept, forced when that differs from the stored ends; the load repairs (wasm/saves.rs) and Terminal scissors
  (wasm/crossovers.rs `plan_terminal_scissors_ops`) pass the stored set alone. `runs_join` passes the ends.
- **wasm/mend.rs `mend_one`:** the rollback retry passes `legacy_trials(l)` to `write_cycle_runs` (Fable 1: a line
  whose other end's crossover was rolled back still gets its legacy end when existing track turns it there).
  `MendOut::legacy` (mended lines holding an end), filled in `mend_old_cycles`; **wasm/saves.rs** `load_legacy()`.
- **wasm/crossovers.rs** new `#[wasm_bindgen] build_turnback(line, station) -> u32` (Fable 3): refuses unless
  `station` is a stored end; `lay_line(line, built = true, MidRun::UntilClosed, ..)` with the one set "stored ends
  minus `station`", whatever the Auto-build setting; kept only if the line then closes with no legacy and no slow turn
  at `station`, committed with `run` (charged, undoable, one step; short of cash it is refused with the money notice
  and nothing changes), as `apply_offer_inner` commits but charged; else `NoRoomForCrossovers { line, from:
  station, to: station }`. No blueprint, no `placed_turnbacks`, no finalize.
- **wasm/vias.rs** :114, :276 pass the ends; **wasm/copy.rs `ops_for`** maps them through `ids.node` as its stops;
  **wasm/snapshot.rs** `line_legacy_ends(id)`. **save/encode.rs** `LLT1` after `LXD1` (count; per line index,
  count, node ids through `node_id`), written always, count 0 included; **save/decode.rs** reads it after `LXD1`,
  keeping it only for live non-twin rail lines and valid node ids as `LXD1` does, then `legacy_kept` (Fable 6, Neon 3),
  and notes whether the block was there in a load-only field beside `balloons_old` (decode.rs:1300 sets that one the
  same way); **save.rs** doc line.
- **Beta saves tried once:** **wasm/saves.rs** (the `mend_old_cycles` call, saves.rs:199) also runs the mend when that
  field says no block and the save is past `OLD_CYCLES`, passing the rail lines that load broken with `NoWayBack`;
  **wasm/mend.rs `mend_old_cycles`** takes them as a third list beside `link_broken` (`MidRun::Never`, as a 0.4 line);
  one that still cannot run stays stopped and is not listed in `stopped` (it was stopped already, so no new notice).
- **wasm/load_timing_tests.rs `load_timed`** prints "rail lines with a legacy turnback: [line: stations]" and
  "rail lines turning slowly on the wrong track at an end: N".
- **Docs:** docs/track-rules.md D6: code and check filled in, wording as her answer (T-6300); D1 unchanged.
  docs/track-and-service.md 6.1's turnback paragraph and the old-save mend paragraph; DECISIONS.md Track: by outcome,
  ends one at a time, free in the router, mend first, the button charges at once, not cleared on track edits, beta
  saves tried once (the `LLT1` block's presence marks a save as tried).

## Readers, from a search (file:line on master)
| Thing | Readers | Owner |
|---|---|---|
| `runs_gap` | cycle.rs:218, :254; invariants.rs:140; vias.rs:114, :276; tests invariants_tests.rs:110, :262, :285, mend_tests.rs:199, impact_tests.rs:1022, :1064 | invariants.rs |
| `line_gap` | validate.rs:427; invariants.rs:200; turns.rs:479; mend_tests.rs:200, :213 | invariants.rs |
| `check_route_with` | validate.rs:315; perdir.rs:698, :701; save/migrate_runs.rs:114; onetrack.rs:223, :268; world/load.rs:56, :59, :73, :284, :314; tests plats_tests.rs:272, route_tests.rs:340, impact_tests.rs:848 | net/validate.rs |
| `CycleInput::of` / `::line` / `::filled` | runs.rs:918, :922; crossovers.rs:1796, :2264; detour.rs:94, :112; platforms.rs:638, :658; route_search.rs:23, :30; turns.rs:399, :442, :458, :484; vias.rs:202, :344; world/impact.rs:53, :277 (all read the stored ends through `of`) | net/cycle.rs |
| `CycleRuns {` | cycle.rs:158, :944, :968, :989; tests cycle_tests.rs (9), save/tests.rs:2164, balloon_tests.rs (6), stubturn_tests.rs:42, :54, :351, turn_tests.rs:150, wrongway_tests.rs:79, impact_tests.rs:161 | net/cycle.rs |
| `lay_line` | crossovers.rs:1798, :2347; mend.rs:121, :202 | wasm/turns.rs |
| `write_cycle_runs` | turns.rs:461, :466; crossovers.rs:2037; mend.rs:152; saves.rs:216 | wasm/turns.rs |
| `Pass::next` / `lay_input` | cycle.rs:768 / turns.rs:460, crossovers.rs:2267, detour.rs:105 | cycle.rs / turns.rs |
| full `LineData` literals | bin/realsave.rs:351, :469, :820; bench.rs:214; store.rs:606; net.rs:650; save/decode.rs:139; tests.rs:1607; wasm/bus.rs:40; ferry.rs:61; lines.rs:85; save/tests.rs:21, :219, :2179 | net.rs |
| `line_xo_drops` (the pattern, T-5834) | net.rs:1221; store.rs:113, :513, :630; edit.rs:425, :473; encode.rs:1286-1310; decode.rs:1303-1326; copy.rs:368 | net/edit.rs |
| `MendOut` | mend.rs:12-19, :76-86; saves.rs:268, :272, :276 | wasm/mend.rs |
| `mend_old_cycles` / `balloons_old` (the load-only pattern) | saves.rs:199-200 / decode.rs:1300 | wasm/mend.rs / save/decode.rs |
| `apply_offer_inner` commit (the pattern) | crossovers.rs:2316, :2339-2364 | wasm/crossovers.rs |

## Deletes
None. `brokenNoTurn` and the stopped-lines notice stay for lines the rule cannot save.

## What the player will see
1. **An old 0.4 save opens** with the same loading steps. Every line end where a crossover fits gets one, free and
   built, as today.
2. **A line end where none fits:** the line runs anyway, with its saved trains and trains per hour. Its trains reach
   the last stop, wait the line's turnaround, and leave on the other track as in 0.4: no extra wait, no running back on
   the wrong track, no "Waiting at busy single track" there. On the map a turning train moves across to the other
   platform track during its turnaround, the jump 0.4 made.
3. **Lines it cannot save** (no route at all, a reversal partway) still stop, with today's notice. **A 0.5 beta save**
   gets one try the first time it opens in this version: each line it saved stopped for want of a way back is mended
   as a 0.4 line is (a crossover where one fits, else the turn without one) and runs again with its saved trains. One
   that still cannot run stays stopped, with no new notice. Saved and opened again, the save is not tried a second time.
4. **Stop edits, with Auto-build crossovers on (the default):** a click refused today with "No room for a turnback
   crossover at {station}." because the new end has no room is taken, and the line turns there without one. Where a
   crossover fits, also one past the end, it is still laid instead. A stop removal leaves the line running where today
   it stops. A line that today turns at an end by running back slowly on the wrong track ("Waiting at busy single
   track") gets the turn without a crossover at its next stop edit, when no crossover fits there. With Auto-build
   crossovers off, stop edits work as today.
5. **The turnback goes** when that station stops being the line's end, or at the line's next stop edit if a crossover
   then fits there or is already there (one the player drew): the line turns on it from then. A track edit alone does
   not switch it. Saved and opened again, it loads the same.
6. **Measured at landing:** for each of the three held community saves, lines stopped before and after, lines with a
   turnback, and lines still turning slowly. Guessed: that other 0.4 saves behave like those three.
7. Nothing in the panel says so until T-6300's landing.
8. Changelog (area track, `--fix`): "Old saves load with every line running. Where no crossover fits at a line's end,
   its trains turn back there without one, as in v0.4."

## Edit time and derived state
- No whole-world scan in a loop: one `contains` on a list of at most 2 at run-end layers; the exits are cached per
  entry with the other successors.
- A stop edit or its preview (`dry`, `platform_reach` rows) on a line that passes the real attempt pays nothing more.
  On a line holding a legacy end, it pays the real attempt (a refused search, as today's refused click) and then the
  stored set, which closes fast because the free turn ends the search. A click refused today pays at most four more
  `lay_input`s when no set passes, two when one end needs it. Lines without such an end pay nothing.
- Derived state: none. One store, one filter (`legacy_kept`, in `set_line` and the decoder), one decision (`lay_line`).

## Tests (fixture shapes: docs/test-scenes.md, exact_tests.rs t5393)
- New `wasm/legacy_turn_tests.rs` (registered in turns.rs): stations packed as t5393's so end B has no arrival room,
  other end X with room.
  - `t6299_no_room_end_turns_back_without_a_crossover`. Premise on the untouched tree: `set_line_with_trains(X, B)`
    refused `NoRoomForCrossovers` naming B. After: taken and running; ends `[B]`; a crossover at X; no `wrong_slow`
    entry in run 1; one undo removes it all; a stop added past B drops B.
  - `t6299_a_crossover_at_the_end_replaces_the_turnback`: after the above, a crossover drawn at B by the track tool
    (Fable's test), then a stop edit at X: ends empty, the cycle turns on it.
  - `t6300_build_turnback_pays_or_refuses`: refused naming B, line and cash unchanged; with cash short and room made
    (the crowding station removed), refused for money, nothing changed; with cash, one charged step lays a built
    crossover at B, ends empty; one undo restores ends `[B]` and the cash.
- `wasm/mend_tests.rs`: `t6299_old_save_end_without_room_runs` after `old_save()`: at `OLD_CYCLES` line 0 is mended,
  holds `[B]`, keeps its trains; saved and loaded at today's level: no mend, same ends and path. Premise: on the
  untouched tree line 0 is in `load_stopped()`. `t6299_mend_rollback_keeps_the_turnback` (Fable 1): X turns on existing
  track slowly, the mend's crossover at X breaks a second line through X's throat, so it is rolled back; after: line 0
  runs with ends `[B]`, the second line unchanged. `t6299_beta_save_stopped_line_tried_once`: the same line saved at
  today's level with the `LLT1` bytes cut out (a beta save) loads mended with `[B]`; saved and loaded again, no mend
  runs. Premise: on the untouched tree that save loads with the line broken. If a premise does not reproduce in 2
  tries, stop with the shapes.
- Expected to change, named in the report old -> new: exact_tests.rs t5393's comment (the removal now runs);
  plats_tests.rs `assert_click_meets` needs no edit (it checks `platform_reach` against the click, both dry-run alike).

## Done commands (allowlist-checked 12-12, Gemini and Claude workers)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6299 -- --nocapture` (and `t6300`)
- Each save on the untouched tree first, then after, in one session: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --save ../../artifacts/trainworld/scratch/t6243/fetched/trainsworld-a-realistic-united-korea-gloomilktea-day-1737.save t6179_day324_loads_in_time -- --ignored --nocapture`
  (about 8 min), the same with `../../artifacts/trainworld/scratch/t6179/fetched/trainsworld-game-day-212.save`, and
  without `--save` (day-324)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`; `node trainworld/checks/gates.mjs --change feature`

## Stop rules (each save against its untouched-tree run in the same session)
- (a) A premise above fails on the untouched tree: stop.
- (b) A rail line not broken in a baseline run is broken after, or any I1, I2, I5 break: stop, list them.
- (c) `crossover_tests.rs t5208_mid_corridor_terminus_distant_turnback_and_aggressive_short_turn` passes unchanged
  (real first). Any failing test not named above is unexpected: stop and ask with expected and got; never edit it first.
- (d) Report per save, not a stop: broken before and after; lines with legacy ends and stations; lines turning slowly
  at an end; mended lists; whole load and "mending old lines" seconds; baseline-running lines whose digest moved
  (expected for lines that turned slowly, or after an earlier line's mend laid differently).
- (e) Goal met when no line that ran in its 0.4 save is broken after (where a held save is a beta save, the lines it
  saved stopped are tried too; report them apart, mended or still stopped). Otherwise land and finish `--left`, naming each
  remaining line's cause (`CycleInput::line` None, as Korea 117; partway; capped with every set).
- Budget: "Trip figures, sim" plus the three save pairs; the orchestrator's NYC figure diff at landing.

## Interactions
- **T-6276 (building):** land it first. Shared file wasm/crossovers.rs, no shared function (it: `spot_on_piece_ex`,
  `min_radius_s_len`; this: `build_turnback`). Its test goes in turns_tests.rs, these in a new file.
- **T-6282 (building):** both edit net/cycle.rs (it: `State`, `Pass`, `Pass::search`, `search_one`, `route_lap`,
  `route_cycle_in`, `on_track_from`; this: `CycleInput`, `CycleRuns`, `Successors`, `Pass::next`, the `next` call in
  `Pass::search`). Whoever lands second rebases. A first load has no stored ends; world/load.rs is untouched.
- T-6253, T-6209: mend order and search bound untouched.

## Production files
- trainworld/sim/src/track/net.rs#LineData#same_service#Network
- trainworld/sim/src/track/net/store.rs#line_data#line_legacy_ends, net/edit.rs#set_line, runs.rs#open_ends#legacy_kept
- trainworld/sim/src/track/invariants.rs#legacy_turn#runs_gap#line_gap#line_breaks, net/validate.rs#check_route_with
- trainworld/sim/src/track/net/cycle.rs#CycleInput#CycleInput::of#CycleInput::with_legacy#CycleRuns#CycleInput::runs#apply_runs#on_track_with#Successors#Pass::next#Pass::search#plain_cycle#fixture_path
- trainworld/sim/src/track/stubturn.rs#slow_turn_at, wasm/turns.rs#legacy_trials#lay_line#write_cycle_runs#terminal_scissors#runs_join
- trainworld/sim/src/track/wasm/mend.rs#MendOut#mend_old_cycles#mend_one, wasm/saves.rs#load_legacy (and its `mend_old_cycles` call)
- trainworld/sim/src/track/wasm/crossovers.rs#build_turnback#plan_terminal_scissors_ops, wasm/vias.rs, wasm/copy.rs#ops_for, wasm/snapshot.rs#line_legacy_ends
- trainworld/sim/src/track/save.rs, save/encode.rs, save/decode.rs (`LLT1`); every literal in the readers table
- trainworld/sim/src/track/wasm/legacy_turn_tests.rs#*, wasm/mend_tests.rs#t6299_old_save_end_without_room_runs#t6299_mend_rollback_keeps_the_turnback#t6299_beta_save_stopped_line_tried_once, wasm/load_timing_tests.rs#load_timed, wasm/exact_tests.rs#t5393_exact_remove_stop_never_refuses_when_turnbacks_blocked
- trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md, trainworld/DECISIONS.md

## Estimate and builder
Like T-5834 (a per-line field, save block, API and tests: 48 min) plus a router step (T-6252: 55-74 min), the trial
loop and rollback (about 15 min more than the first draft's refusal plumbing), the beta-save try (about 20 min) and
six save loads (about 20 min of waiting): **about 145 min of one agent, one task. Builder: Astra.** Order inside the
run, each step compiling and tested before the next: (1) the stored fact, filter, router, checks and save, no
behaviour change (about 55 min); (2) `lay_line`'s trials, the mend rollback, `build_turnback` and their tests (about
50 min); (3) the beta-save try and its test, then the save runs (about 40 min). A run that outgrows its context stops
after (1) or (2), the safe boundaries.

VERDICT: simplest
