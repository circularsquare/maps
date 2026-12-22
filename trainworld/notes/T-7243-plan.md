# T-7243 plan: the game's own train shifts stop at midnight too

**Call made mid-build, 12-21 00:54 (orchestrator, to t7243):** On the Early case of the_games_shifts_stop_at_midnight: the plan's expected +150 s for b was worked out by hand and is wrong, since b has only +90 s of later room at stop 4 (your range shows hi 90, Leaves). The plan's own rule covers it: the gap shift takes the nearest clear place inside the day, else moves the other line's train. So you may change that one expected result: b stays at 0:00:20, a is the one that moves, and state a's exact new departure after checking by hand that it is a's nearest clear place inside its own day. Keep the day invariant and the 90 s gap asserts as they are, for both cases. If a's move isn't its nearest clear place, or crosses midnight, that is a real fault: stop and report it. Write the change in your notes.

**Call made mid-build, 12-21 01:09 (orchestrator, to t7243):** review findings: C:/Users/anita/projects/maps/artifacts/trainworld/review/t7243-opus-review.md; fix them and report. In short: put the 1e-4 s slack back in space_one (first and steps) and in autospace_noop_reason, and keep the clamp of each candidate to [lo, hi], so a room of 120 s that comes out a hair under still offers its 120 s place. Replace the 0:00:14.99995 edge test, which passes on the old code, with one that checks the 120 s place on a line set by train count (it must fail with the slack removed), or drop it if that can't be built from the existing fixture in one go. This replaces the plan's added line about the widening. Then your closing steps, and the Fate line.

From master's code on 2026-12-21; nothing was run. Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`.
What she said yes to (a-2026-12-20-5 item 3: "yes i think? since this causes bugs"). No goal is made less true. Track rules: 0 rows added, 0 removed.

**Added after the check (12-21), part of the plan:** `space_one` and `autospace_noop_reason` (`gap_pass/auto.rs`) widen the range by 1e-4 s, so a train a hair after midnight could still step onto the day before. Hold each candidate inside `[lo, hi]` and use the same bounds in both. Test: a departure at 0:00:14.99995 stays on its day.

## Model
- **Invariant: no shift, the player's or the game's, is allowed past the local day of the train's pattern departure** (from
  that day's midnight up to 0.5 s before the next).
- **One owner**: a new `moves::day_room(dep, shift) -> (lo, hi)`, the seconds a departure may move and stay on its day (`lo` at
  most 0, `hi` at least 0). `move_range` rule 4 and the game's one range (`gap_pass.rs Model::range`) both read it.
- Why nothing simpler works: a game move is stored per kind of day and run on every such day, and the pass works one day at a
  time, so a train pushed past midnight is one the next day's trains never see. Clamping where moves are applied
  (`moves::secs`) would leave the pass and the hover believing in shifts that don't run, and pairs it thinks it cleared.

## Every automatic shift
| Shift | Can it cross midnight today? | At the limit |
|---|---|---|
| 90 s gap (`clear_shift`) | yes, up to 30 min | Takes the nearest clear place inside the day, often the other way. If none, the other line's train is tried. If neither can, both stay put and the pair stays under 90 s, as at any other limit |
| Space trains evenly (`space_one`) | the range allows it; rare since T-7212 holds each stop's last train of the day | Takes the best scoring place up to midnight |
| Train timed with a shifted one (`Model::group`) | yes | The pair shares the tighter of the two limits, each by its own line's local day, and moves together or not at all |
| Partner of a train the player moves, and stored moves (`move_room`, `clamp_moves`) | no, T-7213 | unchanged |
| Row placement and row nudges (`spacing::place`, `nudge_op`) | they move the pattern itself, so a train past midnight is the next day's own | unchanged |
| `Service::shifts` after an edit, `retime` | trains already running, and waits along the way; no timetable departure moves | unchanged |
| Exact lines | the pass never moves them (`fixed`) | unchanged |

- A shift stops at midnight and never half clears a gap: there is no separate "leave it where it was" rule.
- **Old saves**: gap and even-spacing moves are never saved, so trains they pushed past midnight come back inside their day on
  load, with no conversion. The player's stored moves have been clamped since T-7213. A train whose pattern leaves at 0:10
  belongs to the new day and can move no earlier than 0:00.
- **Weekends**: the pass already solves weekdays and weekends apart, each on its own day, so each gets its own midnight.

## Changes
- **moves.rs**: add `day_room`, and `MIN_MOVE_S` (0.5 s, "a move under this is none"), which replaces two copies.
- **move_train.rs `move_range`**: rule 4 takes its two ends from `day_room(me.dep, ls.shift)`, plus `me.dep - base` (a train
  carried over an edit is drawn off its pattern). `Why::Midnight` and the order of the rules stay.
- **gap_pass.rs**: `Tr` gets `day: (f64, f64)`, filled in `build_row` from `day_room(t.dep, lat.shift)`. `Model::range` starts
  each train from the tighter of `SHIFT_MAX_S` and `day`. Module doc: "(rule 1), (rule 2)" gains "and its own local day (rule 4)".
- **gap_pass/auto.rs**: the constant's new name, and the `auto_space` doc. No logic: `auto_range` reads `range`.
- **trainworld/docs/track-and-service.md**: in "The 90 s gap", "within the range's first two rules" becomes "within the range's
  first two rules and its own local day (`moves::day_room`)"; the same in "Auto-space". Both caveats that trains either side
  of midnight are not spaced against each other stay true and stay.
- **trainworld/wiki/scheduling.md** "Ninety seconds apart": add "The game never moves a train past midnight either." Then `wiki_build.py`.
- **trainworld/DECISIONS.md**: "2026-12-20 (T-7243, her yes a-2026-12-20-5): the 90 s gap and auto-space keep a train on its own local day, as a player's move does; a pair that can't clear inside it stays under 90 s."

## Readers, from a search
| Thing | file:line | Owner after |
|---|---|---|
| midnight limit | move_train.rs:183-192 | `moves::day_room` |
| `MIN_STEP_S` | move_train.rs:32, 189, 256, 292, 297, 301, 302, 310, 320; move_train/tests.rs:489 | `moves::MIN_MOVE_S` |
| `MIN_SHIFT_S` | gap_pass.rs:40; gap_pass/auto.rs:9, 80, 81, 449 | `moves::MIN_MOVE_S` |
| `Model::range` | gap_pass.rs:222 (`clear_shift`), 407 (`unchanged`); auto.rs:205 (`auto_range`, read at 216, 439) | gap_pass.rs |

## Deletes
- `MIN_STEP_S`, `MIN_SHIFT_S`, and the day arithmetic inside `move_range`. No switch, probe or old path is left.

## Production files
- trainworld/sim/src/track/moves.rs#day_room#MIN_MOVE_S
- trainworld/sim/src/track/move_train.rs#move_range#move_op#MIN_STEP_S
- trainworld/sim/src/track/gap_pass.rs#Tr#range#build_row#MIN_SHIFT_S
- trainworld/sim/src/track/gap_pass/auto.rs#moves#auto_space#autospace_noop_reason
- trainworld/sim/src/track/gap_pass_tests.rs#the_games_shifts_stop_at_midnight, trainworld/sim/src/track/move_train/tests.rs#a_train_stops_at_midnight (constant's name only)
- trainworld/docs/track-and-service.md, trainworld/wiki/scheduling.md (and wiki/read/), trainworld/DECISIONS.md

## Tests and done
`the_games_shifts_stop_at_midnight`: `five_stops`, Headway lines a (30 min) and b (40 min) all day, as in
`auto_space_uses_a_trains_end_waits`. `Op::Nudge` holds every slot at phase (line's `lead` + T) modulo its headway, so run 0
leaves T seconds from midnight. The two meet every 2 h. Write it first: on unchanged code both cases must fail on the day assert.
- Late, T = -60 (a) and -20 (b): b's 23:59:40 goes 130 s earlier, to 23:57:30 (today 50 s later, to 0:00:30); its train 2 h before goes 50 s later, as today.
- Early, T = +80 (a) and +20 (b): b's 0:00:20 goes 150 s later, to 0:02:50 (today 30 s earlier, to 23:59:50); its train 2 h after goes 30 s earlier, as today.
- Both cases, days 2 and 6 (weekday, Saturday), then again with even spacing on for b: every trip's `draw` is on the local day of its `dep`, and with even spacing off `least_gap` is at least 90 s.
- If b lacks the room, or the phases don't land, stop and report the departures and ranges; don't tune further. Every existing test keeps its expected result, `a_train_stops_at_midnight` and `a_stored_move_past_midnight_runs_before_it` above all.
- Done: `agent_cargo.py test`, `gates.mjs --change fix`; no app run or benchmark. The orchestrator runs the NYC figure diff at landing: only trains near midnight on shared track should differ.

## Player text, edit time, derived state
- Strings: none new or changed. "Can't move past midnight" and "Too close to the {time} on {line}" are reused as they are.
- Changelog, one raw item (area schedule, `--fix`): "The 90 second gap and Space trains evenly no longer move a train past midnight."
- Edit time: one floor per train when the day is built, two comparisons per range. No scan or cache skip; `comp_key` already holds the line's shift and pattern, so kept passes stay right. Derived state: none new.

## Left as they are
- Last trains of one day and first of the next are still not spaced against each other (a documented caveat).
- Where weekend trains differ, the last few minutes before a Friday or Sunday midnight already run the next day's pattern, and a move made for a nearby train can land there and cross by minutes. The player's moves do this too. It is a matching fault, rare, not worth a task unless seen.
- Found on the way: a train moved to the limit (23:59:59.5), on a line then switched to Exact, rounds to 0:00 of the same day's list (`daily.rs from_lattice`). Small; the orchestrator's call.

## Estimate
45 min of one agent (T-7212 took 52 min and T-7213 81, launch to landing, for +35/-9 and +22/-6 lines). Builder: Neon, sim only.

## What the player will see
On lines sharing track around midnight, a train the game used to push to 0:05 now leaves just before midnight, or a little earlier than its usual time, on its own day. Now and then two lines' trains near midnight stay closer than 90 s because neither can move. For the same reason a manual move near midnight can be stopped a little more often, with the hover it has today, "Too close to the 23:58 on Red". Old saves change the same way on load. Nothing else looks different.

VERDICT: simplest
