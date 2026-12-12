**Mid-build call (12-12 14:30, orchestrator 13, on the Korea diagnosis artifacts/trainworld/claude-reviews/t6299-diag-korea2.md):**
(4) The Korea test is wrong, not the code: line 24 has two open ends, 1998 and 2435, and both get legacy ends (2435 has
no turn at all on today's track). Assert both, and print for each end whether no crossover fit or `keeps_mend` refused
it. Restore the plan's rule that legacy trials keep only a cycle with no slow wrong-way end turn (`slow_turn_at`, R73,
plan step 2): the check was taken out of `try_turns` only to make this test pass, on a premise the diagnosis refuted.
A line that runs on a slow real turn without any legacy permission still keeps it (call 3).

**Mid-build calls (12-12 14:25, orchestrator 11, on the Opus Code-written review artifacts/trainworld/claude-reviews/t6299.md):**
(1) The retry never clears undo or redo: commit it outside the player's history (not `final_`), as load-time mends do.
(2) The new LLT1 block raises the save level per the LEVEL rule (`save-levels/T-6299.level`); the plan's "No level
change" was wrong. (3) A line today's mend runs keeps that result: when the trial without a legacy permission closes the
line (even slowly), keep it; a legacy turnback is only for a line that otherwise would not run. This keeps today's
behaviour; it is not a new fallback. Fix the review's other findings (neighbour check on pre-sketch state, one end per
retry, no train charge on retry) as it says.

**Her call 12-12 (orchestrator 10, a-2026-12-12-77): "retry old style turnbacks on old version i think is fine."** The retry runs only when the save was written by an older crossover-placer version (the plan's "cheaper option"); a save from the same version loads with no retry. D6 now says so. Where this plan says "every load", read "a load in a newer version".

# T-6299 plan: a loaded line end where no crossover fits keeps a legacy turnback (D6), stored once, retried each load

Revised 12-12, third time, for her 12-12 design change: stop edits never add a turnback (their refusal stays), no Build crossover button, every load retries each stored end after the game shows, the mark is a line alert (T-6300). Still folded from the reviews: set by outcome with ends tried one at a time (Fable 1), mend rollback (Fable 1), one store and one filter with the decoder filtering (Fable 6, Neon 3), stand-in match (Neon 1), one-way loop guard (Neon 2), beta saves tried once (orchestrator 12-12). Deleted this round: `build_turnback`, the stop-edit acceptance, `lay_line`'s trials on stop edits, the real-first clearing on stop edits and its "declined on track edits" note, the load notice's `MendOut::legacy` and `load_legacy`, the D6 wording proposal.

Written 12-12 against master eaddfabb4, read only; nothing was run. Paths are under `trainworld/sim/src/track/` unless
they start with `trainworld/`. Rows: D6, D1, D2, R27, R33, R35, R73, I1, I2. Source: the Fable assessment
(artifacts/trainworld/claude-reviews/v05-assessment-2026-12-12.md), her 12-12 yes and her 12-12 change. **Two
landings, one rule:** this one (sim), then notes/T-6300-plan.md (the line alert and the after-load retry loop).
Publish them together.

**D6 (hers, 12-12):** "A loaded line whose end has no room for a crossover turns at the last stop without one or added
delay, under an alert; every load retries the crossover."

## Simplest model and invariant
- **Store once:** `LineData::legacy_ends: Vec<u32>`, the end stations (the stop's `serves`) where the line's trains
  turn back without a crossover. Saved in a trailing `LLT1` block.
- **One filter:** `runs.rs legacy_kept(runs, ends)` keeps only stations that are an open end of the line (`open_ends`:
  run 0's first and last stop on an open rail line; none for loops, bus, ferry), deduped. `set_line` and the decoder
  both apply it; nothing else filters. So an end only ever goes away in play; nothing in play adds one.
- **Only a load sets or clears one, by outcome.** The load's mend (wasm/mend.rs `mend_one`, today's old-save mend) lays
  a line with permission sets in turn (`legacy_trials`), keeping the first whose cycle closes with no slow wrong-way
  end turn (`slow_turn_at`, R73) at an open end. A line with no stored end: (1) none, the real attempt (today's mend);
  (2) each open end alone, an end the real attempt turned slowly at first, then run 0's last stop, then its first;
  (3) both. A line with stored ends (the retry): for each stored end, the stored set minus that end. Each failed set
  unlays what it laid; if none passes, the line is left as today's mend leaves it.
- **Who goes through it:** a 0.4 save's lines as today (before the game shows); a 0.5 beta save's lines saved stopped
  with no way back, once (below); and every load's lines holding a stored end, through `retry_legacy` after the game
  shows (T-6300 sends it).
- **One predicate, `Network::legacy_turn(a, b, ends)`:** `a` arrives at a station in `ends` (its node, or a node in
  that station's complex: `complex_of`, so a stand-in stop matches as `Pass::search` does) and `b` leaves that node on
  the same piece, back the way `a` came (another track, or the same one). That is 0.4's turnback. Only at the joint
  between a line's two runs, never partway, never on a loop or one-way line.
- **No added delay:** the router prices it as any run-end turn (the turnaround stood anyway, then `b`'s running).
  Service, timetable and capacity need no change (service/build.rs `build_run`; capacity.rs `turn_at`).
- **Invariant:** a rail line end is in `legacy_ends` only if a load's real attempt found no full-speed turn there, and
  only while it is the line's end; every route of the line (stop edits, track edits, previews) reads it through
  `CycleInput::of`, so a stored end holds through other edits. A stop edit never adds one: its no-room refusal is
  today's.
- **Why ends one at a time:** a legacy turn is free, so permitting both ends at once makes the router skip a real
  crossover at the good end too.
- **Why the save block stays although every load retries.** Recomputing at each load from "this line is broken"
  needs no block, but a load cannot then tell a converted end from a line a track edit broke this session: it would
  add a turnback to that line (her "no newly introducing"), and retry every unfixable broken line on every load. With
  the block the lines also run while the retry waits, which is what lets it run after the game shows.
- **Why nothing simpler works.** `cycle_lenient` kept on waives every gap of every line and has no end to mark.
  Setting it from the placer's refusal misses lines (`lay_input` keeps only the last refusal; a refusal names the
  reversal node, past the end for a far turn; a capped search offers nothing). A drawn stand-in crossover would lie.
- **0.5 beta saves, once:** every save this build writes carries an `LLT1` block, empty or not. A save past
  `OLD_CYCLES` without one adds its rail lines stopped with `NoWayBack` to the load's mend set, as `link_broken` lines
  are. Saved again it has the block and is not tried again. No level change, no new flag stored.

## The retry: after the game shows, not before (her "maybe")
- **Cost on Korea.** A failed retry is a failing cycle search with the placer, the work that makes today's old-save mend
  slow: 152 s for 140 lines in the T-6252 run (notes/T-6252-diagnosis.md, 96% search), about 1.1 s a line natively and
  about 1.6 s in the browser (T-6179: WASM about 1.5x). Korea's load leaves 79 rail lines broken today (notes/T-6243-plan.md);
  how many become stored ends is unknown until this run. If most do, retrying before the game shows adds about 90 s
  natively, about 130 s in the browser, to every Korea load, against a beta exit goal of loads within 20% of 0.4.7.
  A failed retry writes nothing, so it needs no reload; a kept one adds its line to a reload (T-6209: only those).
- **After the game shows** the load's seconds are unchanged; the worker spends the same seconds after, one line per
  call, so an edit made meanwhile waits for at most the line being tried (1-2 s). It is safe because a stored end keeps
  its line valid and running while it waits. A kept retry recalculates trips once more, as an edit does.
- **Chosen: after**, one `retry_legacy(line)` per line, sent by the app (T-6300). Cheaper still, but a D6 change and so
  hers: retry only when the save was written by an older placer (a revision number in `LLT1`), so repeat loads cost
  nothing.

## Where the rule never runs
- **Stop edits** (any Auto-build setting): never add an end; "No room for a turnback crossover at {station}." stays.
- **Lines that load running on a slow wrong-way end turn** are valid, so not in the mend set; "Waiting at busy single
  track" stays there as today. The report counts them per save.

## Changes
- **net.rs** `LineData::legacy_ends`; `Network::line_legacy_ends`; `same_service`'s bare copy blanks it. Every full
  `LineData` literal adds `vec![]`. **net/store.rs** init, per-line push, `line_data`, getter `line_legacy_ends(l)`.
- **runs.rs** `open_ends(runs) -> Option<[u32; 2]>`, `legacy_kept(runs, ends)`. **net/edit.rs `set_line`** applies it.
- **invariants.rs** `legacy_turn`; `runs_gap(is_loop, paths, ends)` and `line_gap(runs, path, back, ends)` treat a
  joint step that is a `legacy_turn` as no gap; `line_breaks` passes the line's ends. `cycle_gap` keeps its signature.
- **net/validate.rs `check_route_with`** passes `self.line_legacy_ends(l)`.
- **net/cycle.rs:** `CycleInput` gains `legacy` (from `d` in `of`; `Known`'s equality in wasm/turns.rs then tells sets
  apart) and `with_legacy(ends)`; `CycleRuns` gains `legacy: &[u32]` (`runs()`; `plain_cycle` from the line;
  `fixture_path` and test literals `&[]`). `Successors` gains `legacy`; `Pass::next` takes `legacy: bool` and, with
  `turn_s` Some, adds those exits as reversals at `turn_s`; `Pass::search` passes `!self.c.one_way && end` and whether
  the layer's node or serves is in `c.legacy`. `apply_runs`, `on_track_with` pass `d`'s ends to `runs_gap`.
- **stubturn.rs** `slow_turn_at(paths, s)`: the cycle's turn at end `s` runs an entry with `wrong_slow`.
- **wasm/turns.rs:** `legacy_trials(l)`; `lay_line` gains `trials: Option<&[Vec<u32>]>` (None from every caller but
  the mend and retry: the line routes with its stored ends, as today otherwise); `write_cycle_runs` gains the same,
  route only, writing `d.legacy_ends` as the set kept; `terminal_scissors` checks with none permitted; `runs_join`
  passes the ends.
- **wasm/mend.rs:** `mend_one` passes `legacy_trials(l)` to `lay_line` and to its rollback retry's
  `write_cycle_runs`; its keep clause becomes `keeps(l, laid, ok)`, shared with `retry_legacy`. `mend_old_cycles`
  takes the beta lines as a third list beside `link_broken` (`MidRun::Never`); one still stopped is not listed in
  `stopped` (it was stopped already). New `#[wasm_bindgen] retry_legacy(line) -> u32`: on the live world, `lay_line`
  built like the hosts with `legacy_trials`; kept when an end goes and `keeps` holds, committed free and off the undo
  history (`run_free(op, true)`), else unlaid and nothing changes; 0 when kept.
- **wasm/saves.rs** (the `mend_old_cycles` call, saves.rs:199): also runs it for a beta save (no `LLT1`).
- **wasm/vias.rs** :114, :276 pass the ends; **wasm/copy.rs `ops_for`** maps them through `ids.node`;
  **wasm/snapshot.rs** `line_legacy_ends(id)`. **save/encode.rs** `LLT1` after `LXD1` (count; per line index, count,
  node ids through `node_id`), always written; **save/decode.rs** reads it after `LXD1`, keeping it only for live
  non-twin rail lines and valid node ids as `LXD1` does, then `legacy_kept`, and notes its presence in a load-only field
  as `balloons_old` is (decode.rs:1300); **save.rs** doc line.
- **wasm/load_timing_tests.rs `load_timed`** prints "rail lines with a legacy turnback: [line: stations]", "rail lines
  turning slowly on the wrong track at an end: N", and each such line's `retry_legacy` seconds after the load.
- **Docs:** docs/track-rules.md D6 as hers above, code and check filled in; docs/track-and-service.md 6.1's turnback
  paragraph and the old-save mend paragraph; DECISIONS.md Track: by outcome at load only, ends one at a time, free in
  the router, retried after the game shows, the block kept, beta saves once.

## Readers, from a search (file:line on master)
| Thing | Readers | Owner |
|---|---|---|
| `runs_gap` | cycle.rs:218, :254; invariants.rs:140; vias.rs:114, :276; tests invariants_tests.rs:110, :262, :285, mend_tests.rs:199, impact_tests.rs:1022, :1064 | invariants.rs |
| `line_gap` | validate.rs:427; invariants.rs:200; turns.rs:479; mend_tests.rs:200, :213 | invariants.rs |
| `check_route_with` | validate.rs:315; perdir.rs:698, :701; save/migrate_runs.rs:114; onetrack.rs:223, :268; world/load.rs:56, :59, :73, :284, :314; tests plats_tests.rs:272, route_tests.rs:340, impact_tests.rs:848 | net/validate.rs |
| `CycleInput::of` / `::line` / `::filled` | runs.rs:918, :922; crossovers.rs:1796, :2264; detour.rs:94, :112; platforms.rs:638, :658; route_search.rs:23, :30; turns.rs:399, :442, :458, :484; vias.rs:202, :344; world/impact.rs:53, :277 (all read the stored ends through `of`) | net/cycle.rs |
| `CycleRuns {` | cycle.rs:158, :944, :968, :989; tests cycle_tests.rs (9), save/tests.rs:2164, balloon_tests.rs (6), stubturn_tests.rs:42, :54, :351, turn_tests.rs:150, wrongway_tests.rs:79, impact_tests.rs:161 | net/cycle.rs |
| `lay_line` | crossovers.rs:1798, :2347 (None); mend.rs:121 (trials), :202 (None) | wasm/turns.rs |
| `write_cycle_runs` | turns.rs:461, :466; crossovers.rs:2037; mend.rs:152 (trials); saves.rs:216 | wasm/turns.rs |
| `Pass::next` / `lay_input` | cycle.rs:768 / turns.rs:460, crossovers.rs:2267, detour.rs:105 | cycle.rs / turns.rs |
| full `LineData` literals | bin/realsave.rs:351, :469, :820; bench.rs:214; store.rs:606; net.rs:650; save/decode.rs:139; tests.rs:1607; wasm/bus.rs:40; ferry.rs:61; lines.rs:85; save/tests.rs:21, :219, :2179 | net.rs |
| `line_xo_drops` (the pattern, T-5834) | net.rs:1221; store.rs:113, :513, :630; edit.rs:425, :473; encode.rs:1286-1310; decode.rs:1303-1326; copy.rs:368 | net/edit.rs |
| `mend_one` keep clause / `mend_old_cycles` / `balloons_old` | mend.rs:129-132 / saves.rs:199-200 / decode.rs:1300 | wasm/mend.rs |

## Deletes
None in the code. `brokenNoTurn`, the stopped-lines notice and the no-room refusal stay.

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
4. **Every later load**, once the game shows, tries again to fit a real crossover at each such end, one line at a time
   (guessed 1-2 s a line from today's old-save mend; an edit made meanwhile waits for at most the line being tried).
   Where one now fits (room was made, or a later version places better), it is laid free and built, as at step 1, and
   the line turns on it from then; Undo does not take it back. Where none fits, nothing changes. This step runs from
   T-6300's landing, which sends it.
5. **Stop edits work as today:** a click that would make a new end with no room is refused with "No room for a
   turnback crossover at {station}." A line that already turns without a crossover keeps that turn through other
   edits (stops added or removed elsewhere, track edits) until that station stops being its end. Made an end again
   later, it is refused like any new end with no room.
6. **Measured at landing:** for each of the three held community saves, lines stopped before and after, lines with a
   turnback, lines still turning slowly, and each retry's seconds. Guessed: that other saves behave like those three.
7. Nothing in the panel says so until T-6300's landing.
8. Changelog (area track, `--fix`): "Old saves load with every line running. Where no crossover fits at a line's end,
   its trains turn back there without one, as in v0.4."

## Edit time and derived state
- No whole-world scan in a loop: one `contains` on a list of at most 2 at run-end layers; the exits are cached per
  entry with the other successors. Stop edits and previews pay nothing more than today.
- Load: today's mend plus the extra sets only for lines whose real attempt failed; the retry is outside the load.
- Derived state: none. One store, one filter (`legacy_kept`, in `set_line` and the decoder), one decision (the load's
  `mend_one` and `retry_legacy`, sharing `keeps`).

## Tests (in wasm/mend_tests.rs; fixture shapes: `old_save()` there, exact_tests.rs t5393 for an end with no room)
- `t6299_old_save_end_without_room_runs`: line 0's end B packed as t5393's. Premise on the untouched tree: line 0 in
  `load_stopped()`. After: mended, ends `[B]`, keeps its trains, no `wrong_slow` entry in run 1; a stop added at the
  other end keeps `[B]`; a stop added past B drops it; a click back to end at B refused `NoRoomForCrossovers` naming
  B; saved and loaded at today's level, same ends and path.
- `t6299_mend_rollback_keeps_the_turnback` (Fable 1): the other end X turns slowly on existing track and the mend's
  crossover at X breaks a second line through X's throat, so it is rolled back; after: line 0 runs with `[B]`, the
  second line unchanged.
- `t6299_beta_save_stopped_line_tried_once`: the same line saved at today's level with the `LLT1` bytes cut out loads
  mended with `[B]`; saved and loaded again, no mend runs.
- `t6299_retry_lays_the_crossover_once_room_is_made`: with `[B]`, a track edit making room keeps `[B]`;
  `retry_legacy(0)` lays one built crossover free, ends empty, undo leaves it; before the room, `retry_legacy` changes
  nothing (line, cash, undo stack).
- If a premise does not reproduce in 2 tries, stop with the shapes tried. No existing test is expected to change.

## Done commands (allowlist-checked 12-12, Gemini and Claude workers)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6299 -- --nocapture`
- Each save on the untouched tree first, then after, in one session: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --save ../../artifacts/trainworld/scratch/t6243/fetched/trainsworld-a-realistic-united-korea-gloomilktea-day-1737.save t6179_day324_loads_in_time -- --ignored --nocapture`
  (about 8 min), the same with `../../artifacts/trainworld/scratch/t6179/fetched/trainsworld-game-day-212.save`, and
  without `--save` (day-324)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`; `node trainworld/checks/gates.mjs --change feature`

## Stop rules (each save against its untouched-tree run in the same session)
- (a) A premise above fails on the untouched tree: stop.
- (b) A rail line not broken in a baseline run is broken after, or any I1, I2, I5 break: stop, list them.
- (c) Any existing test failing is unexpected (`crossover_tests.rs t5208_...` and the no-room refusals in
  plats_tests.rs and exact_tests.rs t5393 included): stop and ask with expected and got; never edit it first.
- (d) Report per save, not a stop: broken before and after; lines with legacy ends and stations; lines turning slowly;
  beta lines tried, mended or still stopped; whole load and "mending old lines" seconds; retry seconds per line.
- (e) Goal met when no line that ran in its 0.4 save is broken after. Otherwise land and finish `--left`, naming each
  remaining line's cause (`CycleInput::line` None, as Korea 117; partway; capped with every set).
- Budget: "Trip figures, sim" plus the three save pairs; the orchestrator's NYC figure diff at landing.

## Interactions
- **T-6276 (building):** land it first (its placer fixes shrink the set of stored ends). No shared function.
- **T-6282 (building):** both edit net/cycle.rs (it: `State`, `Pass`, `Pass::search`, `search_one`, `route_lap`,
  `route_cycle_in`, `on_track_from`; this: `CycleInput`, `CycleRuns`, `Successors`, `Pass::next`, the `next` call in
  `Pass::search`). Whoever lands second rebases. world/load.rs is untouched.
- **T-6313** (her "try harder" for stop edits) changes the placer only; the retry picks its gains up at the next load.
- T-6253, T-6209: mend order and search bound untouched.

## Production files
- trainworld/sim/src/track/net.rs#LineData#same_service#Network
- trainworld/sim/src/track/net/store.rs#line_data#line_legacy_ends, net/edit.rs#set_line, runs.rs#open_ends#legacy_kept
- trainworld/sim/src/track/invariants.rs#legacy_turn#runs_gap#line_gap#line_breaks, net/validate.rs#check_route_with
- trainworld/sim/src/track/net/cycle.rs#CycleInput#CycleInput::of#CycleInput::with_legacy#CycleRuns#CycleInput::runs#apply_runs#on_track_with#Successors#Pass::next#Pass::search#plain_cycle#fixture_path
- trainworld/sim/src/track/stubturn.rs#slow_turn_at, wasm/turns.rs#legacy_trials#lay_line#write_cycle_runs#terminal_scissors#runs_join
- trainworld/sim/src/track/wasm/mend.rs#mend_old_cycles#mend_one#keeps#retry_legacy, wasm/saves.rs (the `mend_old_cycles` call)
- trainworld/sim/src/track/wasm/vias.rs, wasm/copy.rs#ops_for, wasm/snapshot.rs#line_legacy_ends
- trainworld/sim/src/track/save.rs, save/encode.rs, save/decode.rs (`LLT1`); every literal in the readers table
- trainworld/sim/src/track/wasm/mend_tests.rs#t6299_old_save_end_without_room_runs#t6299_mend_rollback_keeps_the_turnback#t6299_beta_save_stopped_line_tried_once#t6299_retry_lays_the_crossover_once_room_is_made, wasm/load_timing_tests.rs#load_timed
- trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md, trainworld/DECISIONS.md

## Estimate and builder
Like T-5834 (a per-line field, save block, API and tests: 48 min) plus a router step (T-6252: 55-74 min), the load's
sets, rollback and beta try (about 30 min), `retry_legacy` (about 15 min) and six save loads (about 20 min of
waiting): **about 135 min of one agent, one task. Builder: Astra.** Order inside the run, each step compiling and
tested before the next: (1) the stored fact, filter, router, checks and save, no behaviour change (about 55 min);
(2) the load's sets, the rollback, the beta try and their tests (about 45 min); (3) `retry_legacy`, its test and the
save runs (about 35 min). A run that outgrows its context stops after (1) or (2).

VERDICT: simplest
