**Call made mid-build, 12-20 04:33 (orchestrator, answering t7214's question 1):** Orchestrator answer: (1) A: ref_trips computes ready on var=0 so hand_over pairs on the slot's departure and floor sees the real miss. (2) Gap 1 is confirmed by your numbers, so land this design now with the test re-premised per T-7214-design.md lines 53-55: the test shows that floor and rule 1 agree on the real stand (the move is refused, or the variant dropped, at the same point on a fixture with no new express catch inside the walk), plus a second case that pins today's gap-1 behaviour on the shinkansen fixture with a comment naming it (a +60 s step that catches a new express drops the variant). Don't loosen anything else. In your report, end with Fate: left: gap 1, with a title, context and goal for the rest (a move limit that also stops before a step that would catch a new express, which needs a trial retime per step), so I can file it. Then run the full suite (agent_cargo.py test --full) and gates.mjs --change fix, and report. Question: "Design check found two things on a_moved_local_keeps_its_own_waits: (1) In service.rs run_deps_with, ready uses trip_len_var(..., var). When ref_trips runs inside floor before floor has dropped a too-long var, a var whose duration+stand exceeds mean pushes ready past the train next departure (906053.05 on 30/10), so hand_over jumps next by a full headway to 907853.05 (+1800s on 30/10, +1200s on 20/10). stand_left then sees +1512s instead of -287.5s, so floor never drops it and the test only passed because the train silently stood an extra headway. (2) Those numbers also prove the fixture hits "

**Call made mid-build, 12-20 04:48 (orchestrator, to t7214):** Review findings: C:/Users/anita/projects/maps/trainworld/notes/T-7214-review.md (Opus, FAIL with one PLAN CHANGE). Mid-build call, decided by the orchestrator: take the review's fix for finding 1. Floor keeps a variant only if its unmoved readiness also makes the var-0 next departure (t.dep + dur_v + stand <= at(next) + 1, i.e. min(next, at(next)) - max(t.draw, t.dep) - dur_v >= need), so floor counts what moves take and never what they give, matching hand_over's pairing; moved_draws becomes a map from draw to moved so at(next) can be looked up; rule 1 stays as it is. Add the review's assertion to test 1b (after the earlier walk, t2.next is unchanged), and fix any other finding it lists that you agree with after checking the code. Then run the full suite (agent_cargo.py test --full), gates.mjs --change fix, and report with Fate: left: gap 1 as before. As always: ask before changing any test's expected result, loosening a check or changing a rule beyond this call.

**Call made mid-build, 12-20 04:57 (orchestrator, answering t7214's question 1):** Orchestrator: B. Assert that t2_now.next equals its var-0 hand_over pairing from ref_trips, which tests finding 1's invariant directly whatever end_wait does. The +1200 s end_wait step is the existing whole-headway end rule (own_ends; DECISIONS T-3346/T-3931), not this task: don't change it, but name it in your report (on 20/10 moving t2 earlier adds a whole headway at the end) so I can judge whether it deserves its own task. Then finish the full suite and gates and report. Question: "The new assertion t2_now.next == t2.next in test 1b passed on 30/10 (897021.54 -> 897021.54) and all other 1171 tests passed, but failed on 20/10 earlier: t2.next moved from 896414.30 to 897614.30 (+1200.0 s). Diagnostic output shows this is NOT finding 1: t2.var stayed 1 (dur0=3434.5, durv=3464.2), and t2.ready jumped by +1200.0 s (896406.5 -> 897606.5) because moving t2 (and its timed express partner) earlier caused own_ends to raise end_wait[0][0] from 0.0 to 1200.0 (one headway). Options: (A) assert t2_now.next == t2.next + delta_end_wait (where delta_end_wait = ls.end_wait[lev][run] after"

Mid-build call 2026-12-20 05:10 (orchestrator 1): build this design with the check's two section-5 fixes; keep the me.var/prev.var change, docs and test; if the test still fails, an eprintln tells gap 1 from gap 2, then report.

# T-7214 design round: one fit test on the real stand

Read-only round, 12-20, after the worker's report r-fd16e7c3 (tree t7214: rule 1 of `move_range` reads `me.var` /
`prev.var`, test `a_moved_local_keeps_its_own_waits`). Against master 6bbefb38e. Nothing here was run. Paths are
under `trainworld/sim/src/track/` unless they start with `trainworld/`.

## What happened, read from the code
- Two places decide the same fact, "does this moved train's own timetable fit before its next departure":
  - **rule 1** (`move_range`, move_train.rs:120-135 on master) on the **real stand**: `next - (base + move) - dur_var`,
    with `next` the departure `hand_over` really gives the train;
  - **floor** (timing.rs:729-757) on a **model of it**: `slot_stand + end_wait - excess - lost`, where `lost`
    (`train_lost`, timing.rs:809) finds "the next departure" by its own search (from `trip_len`, without `end_wait`)
    and counts losses only, never stand a move gives (plan gap 2).
- The worker's numbers: at step 0 rule 1 gave `hi = 140.5` on variant 1, so the real stand there is 200.5 s (140.5 + the
  60 s turn). After the first +60 s step floor dropped the train, so floor's figure for the same train was under about
  119 s (59 s need + 60 s lost). Either floor's model sits ~80 s under the real stand on this fixture (gap 2), or the
  step brought a new, ~85 s longer catch by an express (gap 1). The log can't tell them apart (it prints `var` after
  floor). Either way the fault is a second copy of one rule, and gap 3 (rule 1 reads 0 after a drop) follows from it.

## Simplest model and invariant
- **Invariant: a train keeps its own timetable exactly when, on it, it still stands at least `TURN_MIN_S` (less 1 s)
  at its far end before the departure it really takes next; the move's limit is that same test solved for the move.**
- One function owns the test, on the drawn trips:
  `LineSvc::stand_left(&Trip) -> Option<f64>` = `t.next - t.draw - prof_of(t.run, t.level, t.var).duration`
  (None when the train leaves service: no stand to keep).
  - floor: a moved trip, or one whose next departure is moved, with `var != 0` and `stand_left < need` runs the slot's
    timetable alone (need is `TURN_MIN_S.min(close_stand) - 1`, as now).
  - rule 1 later: `hi = stand_left(me) + me.moved - stand(run)`; earlier: `lo = me.moved - (stand_left(prev) - stand(prev.run))`
    (same numbers as the tree's code, written through the one function).
- Floor gets real trips from the same code that draws them: a new `Service::ref_trips(net, l)`, the line's trips
  over the reference weekday as it stands (`run_deps_with` with `row = Some(WEEKDAYS)`, no eras, then `hand_over`),
  read after `passing_waits` is installed (install sets `timed`, and `timing_key` ignores the calendar, so the trips
  carry the variants just fitted). A failing trip's (slot, place) is looked up by its `dep` the way `var_now` does.
- Why this is store-once: the stand already exists once, in the drawn trips. Floor stops keeping its own model of
  it, so nothing is derived twice and the two can't disagree. The variant stays `retime`'s, as now.
- With it, a move the arrow stops at rule 1's limit leaves the train 1 s inside floor's test, so floor never drops it
  for that move. Gap 2 is gone; gap 3 can only follow a drop that has some other cause (below).

## Alternatives
- **(b) the limit on the variant the train would have after the step**: only `retime` knows that variant (waits are
  fitted against the other line's trains, then grouped into at most 16 variants), so every range query (hover,
  partners in `group`, `clamp_moves` on load) would need a trial retime. Costly, and it would still stop the move
  where floor's model says, which is ~80 s short of the real stand on this fixture if the cause is gap 2. Loses.
- **(c) rule 1 reads floor's model** (shared test, cheap side): consistent, but limits the player to a figure no train
  runs and keeps counting no gains (gap 2 moved into rule 1). Loses.
- **(c') delete floor's moved-train check, rely on rule 1**: a train that goes short some other way (an edit, a stored
  move clamped before retime) would miss its next departure and stand a headway; T-4546 added the check for that. Loses.

## What this leaves
- **Gap 1, possibly the fixture's own cause.** Waits are refitted at the new time; a step that brings a new catch can
  lengthen them past what rule 1 counted. Only a trial retime per step fixes that (a step is refused where floor would
  drop the train). That is its own design: worth it only if the test below shows gap 1 on this fixture, since a
  first-step drop means a player meets it often. If it shows, the orchestrator decides between landing this with the
  test re-premised (each step: the trip keeps its variant, or the variant fitted there doesn't fit its real stand) and
  holding T-7214 for the gap-1 design.
- **Gap 3, narrowed:** a train dropped for gap 1 or by an edit reads variant 0 in rule 1 and gets the plain limit.
- **Copies left (for the code health review):** `train_lost` (timing.rs:809, still read by `lead_in`, `following`,
  `tail_follow` for faster trains' room) and `end_waits` (timing.rs:616-639) each search for "the next departure"
  by hand, as floor did. Folding them onto `ref_trips` would change the express's timetables; not this task.

## What the player will see
Moving a slow train later in the schedule window, the arrow now stops where its own waits for faster trains still fit
before its next departure, measured on the departure it really takes; the express keeps passing it the whole way.
On this fixture that is about +140 s (before: average waits from +60 s, stop at +146 s). The same when moving a train
earlier behind one with waits, and for an express moving with its local. Stored moves on lines with passing waits or
timed followers (the player's and the 90 s gap pass's) may switch between own and average waits where the old model
and the real stand disagreed. Hover text is reused (`trainMove.leaves`, `trainMove.arrives`); no new strings.

## Changes, by file and function
- service.rs: `LineSvc::stand_left` (new, about 5 lines, beside `trip_len_var`); `Service::ref_trips` (new, about 15,
  beside `line_window_as`, sharing `run_deps_with` and `hand_over`).
- timing.rs `floor`: the moved-train block (lines 729-757) builds `ref_trips` once per line and tests `stand_left`;
  doc comment above `floor` (lines 713-715) says "the departure it really takes next".
- move_train.rs `move_range` rule 1: the tree's `me.var` / `prev.var`, written through `stand_left`. Module doc as the
  tree has it.
- trainworld/docs/track-and-service.md: "The floor" sentence (lines 1546-1549) becomes "a moved train, or one whose next
  departure is moved, whose own version leaves it less than that at its last stop before the departure it really
  takes next runs the slot's timetable alone (T-4546; `LineSvc::stand_left`, the same test as a move's range)"; the
  Range sentence as the tree has it.
- trainworld/DECISIONS.md line 260: "count lines and moved trains keep the averages" becomes "count lines keep the
  averages; a moved train keeps its own waits while they fit its real stand, and a move stops there (T-7214)".

## Readers (master)
| Thing | Readers (file:line) |
|---|---|
| floor's moved-train test (replaced) | timing.rs:729-757, its only place |
| `train_lost` / `Built::lost` | timing.rs:96, :731 (goes), :1147, :1276, :1398 (stay) |
| `Built::days` | timing.rs:731 (goes), :1011, :1146, :1275, :1397 (stay) |
| `moved_places` | timing.rs:732 (goes), :621 `end_waits`, timing/tests.rs:576 (stay) |
| rule 1 variant reads | move_train.rs:122, :130 (tree: `me.var`, `prev.var`) |
| `Range` lo/hi readers | as the plan lists; they get the same limit, now matching floor |
| new `stand_left` | move_train.rs rule 1 (2), timing.rs floor (1); timing/tests.rs:585 already computes it inline |

## Deletes
- floor: the `at_end - excess - lost_at` test and its `days`, `lost`, `moved_places` fetches (about 15 lines).
- doc: "the stand moves take from it (its own move later, or the move earlier of the departure it takes next)".
- DECISIONS: "moved trains keep the averages". No switch, probe or tool goes.

## Edit time
One reference-day trip build per retimed line that has moves (two runs' departures over about 27 h, then
`hand_over`), in place of `day_deps` plus `train_lost`'s and `moved_places`' lattice scans for that line. About the
same; lines without moves skip it as now. No whole-save work.

## Derived state
None added. Variants stay `retime`'s; `ref_trips` is built and dropped inside floor.

## Trips change
Yes, on lines with moves (the player's or the gap pass's) and variants, wherever the old model and the real stand
disagreed. The NYC figure diff runs at landing (orchestrator, beside it, not blocking).

## Tests
- `a_moved_local_keeps_its_own_waits` stands as written, both halves; it is the check. If it still drops at a step,
  add a temporary eprintln in floor at the drop (the fitted variant's duration and `stand_left`): `stand_left` under
  need there, with longer waits than the step before, is gap 1. Stop and report; remove the eprintln.
- `a_run_moved_whole_makes_its_next_departures` (timing/tests.rs:559) asserts the invariant itself (line 586) and
  should hold more surely. `a_local_moved_later_keeps_its_runs_other_timetables` and
  `a_local_moves_the_express_timed_behind_it` pass unchanged or are reported under the stop rule.
- Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (the full suite, `--full`, since moved trains'
  timetables change), `node trainworld/checks/gates.mjs --change fix`. Budget row "Trip figures, sim".

## Production files
- trainworld/sim/src/track/service.rs#LineSvc::stand_left, #Service::ref_trips
- trainworld/sim/src/track/timing.rs#floor
- trainworld/sim/src/track/move_train.rs#move_range
- trainworld/sim/src/track/move_train/tests.rs#a_moved_local_keeps_its_own_waits (unchanged)
- trainworld/docs/track-and-service.md, trainworld/DECISIONS.md (wiki lines already in the tree)

## Track rules, goals
- docs/track-rules.md: 0 rows added, 0 removed (a timetable rule, in docs/track-and-service.md).
- GOALS.md: none less true. Lines and trains 4 ("Trains are always drawn on the track they run on") gets a little truer: fewer
  expresses drawn through a moved local. Performance 1 holds (cost scales with the retimed line).

## Estimate and builder
- One landing, about 60-80 min, continuing tree t7214 (its rule-1 change, test, wiki and doc lines stay). Similar sim
  fixes from launches.jsonl to landings.jsonl: T-7188 (+59/-35) 88 min, T-7207 (+33/-15) 79, T-7213 (+22/-6) 81,
  T-7206 (+52/-43) 46. This adds about +40/-25.
- Builder: Gemini Neon, resume the same agent (t7214) so it keeps the fixture and its numbers.

VERDICT: simplest
