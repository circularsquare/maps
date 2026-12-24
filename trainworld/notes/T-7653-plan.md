# T-7653 plan: the wait at a line's end is what its trains need by themselves

Written 12-24 (Opus, read-only: no code changed, nothing built). Findings and background: notes/T-7653.md.
Counted in Node on master's track model (app/src/wasm/track, 07:16) and seven saves. Anything a changed build would do is
simulated from those trains, not run, and says so.

**Rule:** a line set by headway stands, at each end and in each period, the smallest number of whole gaps with which every
train makes its next trip on its own timetable, counted on the trains as they finally run.

**Exceptions** (both exist today, both kept):
- A train whose next trip is in another period of the day doesn't count. The number of trains changes there anyway.
- A train that was moved (by the player, or by the 90 second rule) doesn't count (T-5536), so moving one never buys a train.

Lines set by train count keep their own search (`count_end_wait_k`). The "1 in 4" rule and count lines at junctions are not in here.

## What is wrong today

1. **The number is counted before the trains get their final places. Traced.** `retime_with` (world/load.rs:621) counts,
   stores, settles, and times everything once more. The pass that keeps trains 90 s apart (`gap_moves`) runs again in that
   second timing, and it lets a train move as far as its stand at the end allows. The stored wait makes that stand longer,
   so it moves other trains (on the A 173 before the wait is stored, 180 after), the waits on the way change, and nobody
   counts again. Counting again on day 511 gives the A 7 at Marble Hill, not 10. The comment on `gap_and_time` ("nothing
   it moves feeds back into it and one round is enough") has been wrong since T-7202.
2. **Trains share timetables.** `MAX_VARS` (timing.rs:32) allows 16 per direction and period. Past that, two timetables
   merge into one with the longer wait of each at every station (`cluster`, timing.rs:1055). The A has 47 different ones
   toward Marble Hill in the rush, and 32 the other way.

## The three questions

**1. What the 16 are for, and can the end wait read the trains' own waits instead?**
- A trip names its timetable by one number, `((line * 2 + run) * SLOTS + slot) * PROFILE_VARS + var`, so every line has the
  same number of places in the table the map draws from. 16 keeps that table small. It was 8 until 11-21, raised because
  sharing made waits too long (notes/T-3931.md).
- **Reading own waits only for the number would be wrong.** The train still runs the shared timetable, arrives as late as
  that says, and misses the trip. The timetable itself has to be its own.
- **So the limit goes up, to 64.** The most found on a headway line with an end wait is 47 (simulated). `var` is a u8, so up to 255 fits.
  Taking the limit away needs a table with a different length per line, in the sim, the page and the shaders. Not worth it for this.
- Sharing, simulated on the A's own waits, most gaps any train needs at Marble Hill: 16 timetables 5 (the game has 7), 24
  gives 4, 32 gives 3, 48 gives 2.

**2. Can counting after the last timing go around forever?**
- It could: the wait moves trains (the 90 s pass), and moved trains change the wait. T-7202 stored the number to stop that.
- In the seven saves it doesn't: in four of them one more count gives the same number, in the other three (New York) two more do. Starting from no wait: day 511 gives 2 and 10, then 2 and 7, then 2 and 7.
- **What makes it end by itself:** the second count may go up or down. From the third on, a number may only go up. A train's
  wait on the way has a cap at each station, so it can't go up forever, and it stops when a count changes nothing. Then no
  train misses a trip, which is what matters. At worst a line keeps a gap too many.
- Not chosen: letting the 90 s pass ignore the wait. Nothing could loop then, and only 13 more pairs in about 13,600 stay
  closer than 90 s, but it goes against her yes of 12-20 that a train may move "as far as its real end waits allow"
  (T-7212, DECISIONS.md:256).

**3. What it gives**

| | Today | Part 1, count again | Parts 1 and 2, this rule | 1 in 4 rule |
|---|---|---|---|---|
| Lines with a wait, 7 different saves | 38 | 38 | 38 | 19 |
| Gaps, all their rows | 144 | 136 | 130 | 60 |
| Extra rush trains, New York day 511 | 41 | 37 | 31 | 20 |
| The A in the rush, Marble Hill and Battery Pl | 10 and 2 | 7 and 2 | 2 and 1 | 2 and 1 |
| The A's trains in the rush | 37 | 34 | 28 | 28 |
| The A in the evening | 1 and 2 | the same | the same | 0 and 1 |
| Cranford, rush and evening | 1 at each end | the same | the same | none |
| The 1 in the rush | 6 and 4 | the same | the same | 5 and 4 |

- **Part 1 is measured:** the game's own search, repeated until it gives the same number (`game.mjs`). Over the
  three New York saves the A, Main Line X, Main Line DT, New Haven and Newark Heights go down, 8 gaps in all. New Haven's
  evening on day 506 goes up by one, as it is one short today. In Belgrade the 8 loses one that a fresh search doesn't find.
- **Part 2 is simulated, and only the A is certain.** Its waits come out within half a second a stop where no timetable is
  shared, and the result holds for every spacing tried. The LIRR Main Line DT may lose one more. The 1 loses nothing: it
  has 16 to 20 timetables of its own. Cranford has 15, so nothing is shared there.
- The 1 in 4 column is counted on today's timetables. For the A both rules end at the same number.
- The 55 saves with copies (69 lines today) were not counted again.

**4. Tests**

| Test | Today | After |
|---|---|---|
| `cluster_keeps_every_departure_under_its_variant` (timing/tests.rs:175) | 40 departures, merged to 16 | 40 no longer merge: use 200 with `(i * 3) % 11` in place of `% 5` (143 different), so it still tests merging |
| `t7202_headway_end_gaps_are_stored` (:710), `t7192_*` (:297, :338), `headway_pairs_wait_both_ways_at_every_phase` (:264), `headway_locals_make_their_next_departure` | pass | the same result expected: no number is written out, and "every train makes its next trip" stays |
| `counted_expresses_never_run_through_locals` (:105) | no bad pass | the same expected; with 60 timetables T-3929 measured none |

No test has been run on a changed build. If any other expected result changes, stop and report it with old and new.

## Build it in two parts, each its own landing

**Part 1: count again after the last timing** (sim only)
1. `retime_with` (world/load.rs): keep the list of lines first owed. After `gap_and_time` at the end, owe the same lines
   again and go back to the top, until no number changes. From the third count on, `k = max(stored, counted)` at each end.
   With nothing owed, or nothing changed by the first count, it does what it does today: one timing.
2. On the second and later counts only headway slots are counted. A count line keeps what its first search gave
   (`search_end_k`, timing.rs:589), since its wait changes its rate and that is T-7192's own search.
3. Correct the comment on `gap_and_time`.
4. Old saves: a save level file (`T-7653.level`), and `END_GAPS_LEVEL` (save.rs:491) raised to the new level, so saves from
   before search once on load. That is the path they already have. Without it a stored 10 stays until the player edits near the line.
5. New test beside `t7202_headway_end_gaps_are_stored`: a headway pair where the 90 s pass moves trains; after an edit,
   forcing one more count (`end_k_owed` set to both lines, `retime`) changes nothing, and no unmoved train misses its next
   trip. It must fail on master. (timing/tests.rs needs no rule row: `UNKEYED`, checks/track-rules.mjs.) If the shape doesn't reproduce in 2 tries, stop and report the shape you need.

**Part 2: 64 timetables**
1. `MAX_VARS = 64` (timing.rs:32) and `PROFILE_VARS = 65` in app/src/map/profiles.ts. The shaders, workers and checks all
   read these two; `clockPanic.ts:196` reports it if they disagree.
2. The merge test's longer list (section 4).
3. The two "at most 16" sentences in docs/track-and-service.md (:1470, :1528).

Part 2 also gives count lines their own timetables up to 64 (T-3931 counted 50 to 80 per period on some). They wait less
at stations where nothing passes, and some may need fewer end gaps. So its trip figures can move on count lines too.

If only one part is wanted: part 2 alone takes the 41 trains to about 32, part 1 alone to 37.

## Cost

- **Edit time, part 1:** an edit that changes no end wait costs the same as today. One that does change it costs one more
  timing of the lines it touches, and two more where the number changes twice. No whole-world scan is added: lines that
  haven't changed keep their timing (`note_moved_lines`).
- **Edit time, part 2:** up to 4 times the timetables to build, on lines that are full today. Not measured.
- **Memory, part 2, in each copy of the tables:** the fixed table grows 3.8 times: New York 511 0.24 to 0.92 MB, Belgrade
  0.66 to 2.5, Asia 568 0.63 to 2.4. The timetables themselves are 2.9 MB on New York 511 and 6.6 on Asia. They can grow by at
  most 2.2 and 4.9 MB, if every full period used all 64. The A adds about 0.2.
- **Kept from other state:** nothing new. The number is already stored, and an undo still puts it back without a search.

Time to build: about 40 minutes for part 1 and 30 for part 2, for one agent, landing not counted.

## Budget row

- Part 1: **Trip figures, sim**: Rust tests, with `--full` as fleets move. The orchestrator runs the one figure diff at landing.
- Part 2: **Loading, memory**: the same, and 1 `perf_bench` NYC run judged on bytes and memory. Ask the orchestrator for it.
- Edit speed, both: `node trainworld/checks/edit-work.mjs <tree>`, compared with master's count from the same day.

Commands:
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test timing`, then `test --full`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
- `npm run check --prefix trainworld/app`
- part 1, as it touches loading: `node trainworld/checks/held-saves.mjs` (its result on master first)
- done: `node trainworld/checks/gates.mjs --change fix`

## Proof, with the numbers that end it

Load artifacts/trainworld/held-saves/saves/trainsworld-new-york-boblovespi-day-511.save and read the A's row.

| | Master | Part 1 | Parts 1 and 2 |
|---|---|---|---|
| A, rush, gaps at Battery Pl and Marble Hill | 2 and 10 | 2 and 7 | 1 and 2 |
| A, trains in the rush | 37 | 34 | 28 |
| Main Line X, rush | 1 and 1 | 0 and 1 | 0 and 1 |
| Cranford, rush | 1 and 1 | 1 and 1 | 1 and 1 |
| Departures of the A | as they are | the same | the same |

- Part 1 is right when those numbers match and one more forced count changes nothing in any of the seven saves.
- Part 2 is right when the A is at 2 and 1, give or take 1 at an end, as that part is simulated.
- **Stop and report** if a line's departures move, if a save needs more than 4 counts, if an unmoved train misses its next
  trip away from a change of period, or if an edit on day 511 does clearly more work than on master.

## What a player sees

- The A needs 9 fewer trains in the rush and stands 12 min at Marble Hill in place of 60. It leaves just as often.
- After part 2 its trains also stop standing at stations where nothing passes them. That shortens the average A trip by about 7 min
  in the rush (simulated). The time in the route planner may move with it: not checked.
- Cranford, the 6 and the 1 look the same. The spare trains go back to the player's depot.
- Changelog, area `scheduling`, part 2 only: "Trains on a line passed by faster ones no longer wait at stations where nothing passes them."

## Goals

None further away. No new refusal, and no edit is undone.

## Production files

Part 1:
- trainworld/sim/src/track/world/load.rs
- trainworld/sim/src/track/timing.rs
- trainworld/sim/src/track/save.rs
- trainworld/sim/save-levels/T-7653.level
- trainworld/sim/src/track/timing/tests.rs
- trainworld/docs/track-and-service.md

Part 2:
- trainworld/sim/src/track/timing.rs
- trainworld/sim/src/track/timing/tests.rs
- trainworld/app/src/map/profiles.ts
- trainworld/docs/track-and-service.md

**Shared with other trees:** T-7200 adds a test to timing/tests.rs. T-7655 (count lines at junctions)
changes the same search, so it goes after part 1.

**For DECISIONS.md, the orchestrator's:** line 270 gets "as many as the latest train needs on its own timetable, counted
after the last timing (T-7653)".
