# T-7212 plan: Space trains evenly uses the trains' real end waits

**Call made mid-build, 12-20 02:36 (orchestrator, to t7212):** Review findings: C:/Users/anita/projects/maps/trainworld/notes/T-7212-review.md (Opus). Mid-build call on its PLAN CHANGE (finding 1), decided by the orchestrator: Space trains evenly never moves a train whose gap on either side is at or past the score's 90 min cap (GAP_CAP_S), that is a service period's first and last trains, and any train beside a pause over 90 min: their range for auto-space is zero, so the service day never gets shorter or longer. One rule in the auto-space range, no second cap. First confirm finding 1 the way the review says (print the 40 min line's first and last weekday departures with auto-space on and off), then make the change. Also: finding 2, make the test show a mid-day train using its end wait and assert the first and last departures don't move; finding 3, give the Auto-space entry in docs/track-and-service.md the same midnight caveat as the Gap entry; finding 4, correct the wiki sentences and the doc so they match (period edges held; a weekday partner on an unticked line moves with its ticked partner). Then run your full tests (agent_cargo.py test) and gates.mjs --change fix, and report. As always: ask before changing any test's expected result, loosening a check or changing a rule beyond this call; fix everything else and carry on.

Written against master 4dab25106 (T-7151 landed as a4676e7bf). Paths are under `trainworld/sim/src/track/` unless they
start with `trainworld/`. Nothing here was run.

**One difference from her words, said plainly.** She said yes to "Space trains evenly uses the same room T-7151 found"
(a-2026-12-19-49 b). T-7151's room is the train's real stand at each end and its own line's order, with a 12 h outer
cap. This plan gives auto-space the same two rules but keeps the game's own 30 min cap (`SHIFT_MAX_S`), which T-7151
kept on purpose for the game's shifts. So an end wait up to 30 min is used in full, and a longer one up to 30 min. Lifting
that to 12 h is the first question under "Not asked for".

No goal in GOALS.md is touched: no refusal, nothing undone.

## Simplest model and invariant
- **Invariant: auto-space moves a train anywhere in its gap-pass range (`Model::range`), and nowhere else.**
- That range is already the same rule as a player's move (move_train.rs `move_range` rules 1 and 2, as the gap pass
  module doc says): the train still makes its next departure standing `TURN_MIN_S` at the far end, the train before it
  stood that long, it stays `own_gap` from its own line, and the game's shifts stop at `SHIFT_MAX_S`. A train going into
  or out of service has no stand to keep, as in `move_range`.
- The only thing between auto-space and that range is a second, smaller cap: `REACH_S` = 360 s in gap_pass/auto.rs,
  applied in `space_one` and in `autospace_noop_reason`. It has no stated basis beyond "a little"
  (notes/space-evenly-2026-12-19.md, "Odd old numbers"). The fix is deleting it, so the range is the one owner.
- Why nothing simpler works: there is nothing to add. Raising `REACH_S` keeps two caps where one already exists.
- Track rules: none touched. 0 rows added, 0 removed.

## Places that change
- **gap_pass/auto.rs**
  - `REACH_S` and its doc line go.
  - `space_one`: the search runs over `Model::range` as it comes (no clamp to ±`REACH_S`).
  - `autospace_noop_reason`: "has room" reads `Model::range` as it comes, so "packed" means what the search can use.
  - `auto_space` doc: "within `REACH_S` of its pattern's" becomes "within its range (`Model::range`: its stands at the
    ends, its own line's order, at most `SHIFT_MAX_S`)".
- **gap_pass.rs**: no code change. `SHIFT_MAX_S`'s doc already says it is the furthest the game's own shifts (Gap,
  Auto) move a train.
- **trainworld/docs/track-and-service.md** "Auto-space": "within 360 s of the pattern (`REACH_S`, 15 s steps)" becomes
  "within its range, 15 s steps: as far as it stands at the ends and stays clear of its own line's trains, the first
  two rules of a move, and at most 30 min (`SHIFT_MAX_S`)".
- **trainworld/wiki/scheduling.md** "Spacing evenly": add "A train moves only as far as it waits at the ends, and at
  most {{sim/src/track/gap_pass.rs:SHIFT_MAX_S/60|0}} minutes. Trains on a line set by train count wait only to turn
  back, so they barely move." (If `wiki_build.py` can't divide, write 30.) Then
  `venv/Scripts/python.exe trainworld/tools/wiki_build.py`.
- **trainworld/DECISIONS.md**, timetables area, one line: "2026-12-20 (T-7212, her yes): auto-space moves a train as far
  as its range allows (its real end waits), within the game's own 30 min cap; the 6 min `REACH_S` had no basis."

Stop rules: the existing gap_pass tests pass unchanged. Watch `a_line_sharing_two_stops_of_twenty_moves_little` (mean
under 40 s, 35.6 s measured) and `auto_space_evens_out_lines_at_eleven_and_fourteen_minutes` (under 1.15, and move counts
from pass to pass within 4). If one fails, stop and report the figure it got (CLAUDE.md "A failing test").

## Readers, from a search
| Thing | Readers (file:line) | Owner after |
|---|---|---|
| `REACH_S` | gap_pass/auto.rs:15 (def), :98 (doc), :190 (`space_one`), :413 (`autospace_noop_reason`) | gone; `Model::range` |
| `Model::range` | gap_pass/auto.rs:188, :412; gap_pass.rs:222 (`clear_shift`) | gap_pass.rs |
| `SHIFT_MAX_S` | gap_pass.rs:37 (def), :156 (`Seen::new` pad), :188, :191 (`range`), :234 (`clear_shift`) | gap_pass.rs, unchanged |
| `Tr::room` (rule 1 in the model) | set gap_pass.rs:766; read :193, :197 | gap_pass.rs `build_row`, unchanged |
| auto move sizes in tests | gap_pass_tests.rs:285-301, :330-340, :382-389 | tests, unchanged |
| the rule in docs | docs/track-and-service.md:2319; wiki/scheduling.md:25 | docs |

## Deletes
- gap_pass/auto.rs: `REACH_S` and both clamps to it.
- docs/track-and-service.md: "within 360 s of the pattern (`REACH_S`...)".
- No switches, probes or scripts.

## What the player will see
On a line with "Space trains evenly with other lines" ticked, trains that wait at the ends now move up to that wait to
even out gaps with the other lines, instead of 6 min at most. That is a Headway line's trains with spare time, and the
first and last trains of the day, up to 30 min. A line set by train count still moves its trains about 2 min, since they
stand only the turnaround. A ticked line's train hover reads "Moved 14 min later to even out gaps with other lines"
where it said at most 6 min. Riders, crowding and fares follow those trains, so trips change on ticked lines only.

Player text: no string changes. Changelog, one raw item (area schedule): "Space trains evenly can move a train as far as
it waits at the ends, up to 30 min, up from 6 min."

## Not asked for
- Lift the game's own 30 min cap to 12 h, as for a player's move? I'd keep 30 min. The score counts a gap over 90 min as
  90 min (`GAP_CAP_S`), so once a gap passes about 2 h it stops favouring the middle and prefers a train beside another
  line's. Moves longer than about an hour would rarely even anything out, and every minute of reach adds search on each
  edit near the line.
- Midnight: the game's shifts (the 90 s gap and Space trains evenly) can push a train across midnight, the bug T-7213
  refuses for a player's move. Raising auto-space from 6 to 30 min makes it likelier. Give `Model::range` the same day
  limit, after T-7213 lands? It changes trips near midnight on lines that share stops, so it would be its own task.
- The game's shifts size a train's room on the plain timetable (variant 0, gap_pass.rs `build_row`), the fault T-7214
  fixes for a player's move. A longer auto-space move can cut a slow train's waits for faster ones, so it falls back to
  average waits. Count its own waits there too? Its own task, after T-7214.

## Edit time
- No whole-world scan or cache skip. The pass stays per component and cached (`GapCache`), on ticked lines only.
- What grows: a ticked train whose range is wider than 6 min tries up to 241 places (15 s steps over ±30 min) instead
  of 49, and each scored hop's window widens by the same. A lone train's cost per hop is a sum over the window plus a
  term per step. A train timed with another costs places times window. Count lines don't change (2 min range).
- No measurement is in this budget. If the NYC figure run shows a ticked line with spare time, the orchestrator's
  builder adds one `edit_bench` NYC run.

## Derived state
None new. Auto moves stay derived and never saved (`MoveKind::Auto`), worked out again each pass. Longer auto moves widen
lookups through `Service::move_reach` (it folds every move, the game's included), as T-7151 set up.

## Production files
- trainworld/sim/src/track/gap_pass/auto.rs#REACH_S#auto_space#space_one#autospace_noop_reason
- trainworld/sim/src/track/gap_pass_tests.rs#auto_space_uses_a_trains_end_waits
- trainworld/docs/track-and-service.md, trainworld/wiki/scheduling.md (and wiki/read/ by wiki_build.py), trainworld/DECISIONS.md

## Tests and done
Fixture: `five_stops` and `headway_line` from gap_pass_tests.rs, as `eleven_and_fourteen` builds them, with headways that
leave long end waits: one line every 30 min and one every 40 min (`[3600.0 / 1800.0; 3]`, `[3600.0 / 2400.0; 3]`).
- `auto_space_uses_a_trains_end_waits`, gap on, auto-space on for the 40 min line:
  - at least one `MoveKind::Auto` move is over 360 s;
  - `shape` of both lines is unchanged (no train enters or leaves service: the moves stay in range);
  - `least_gap` is at least `MIN_GAP_S`, and `unevenness` at stop 0 run 0 is below the gap-only figure, both read in
    the same run;
  - auto-space off puts every train back to the bit.
- Write the test first and run it before deleting `REACH_S`: the "over 360 s" assert must fail there. Print it. If no
  auto move passes 360 s after the change either, try 40 and 50 min once; if still none, stop and report the auto moves'
  sizes and the trains' range. Don't tune the fixture further.
- Existing tests pass unchanged (stop rules above).
- Done:
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
  - `node trainworld/checks/gates.mjs --change feature`
- Budget row "Trip figures, sim": Rust tests, no app check (no app change). Trips change on lines with "Space trains
  evenly" ticked, so **the orchestrator runs the NYC figure diff at landing** (total rail trips, lines that move most). If
  no NYC line has it ticked, the diff is zero, which is itself the check.

## Overlap with T-7213 and T-7214
- No shared file with T-7213's or T-7214's code: they edit move_train.rs, wasm/schedule.rs and the app; this edits
  gap_pass/auto.rs only.
- Docs: T-7213 and T-7214 edit docs/track-and-service.md "Moved trains" and wiki/scheduling.md "Moving one train"; this
  edits the "Auto-space" bullet and "Spacing evenly", other paragraphs. DECISIONS.md: a new line, no clause they touch.
- **Landing order is free.** It can run beside T-7213. If the midnight question above gets a yes, that task lands after T-7213.

## Estimate and builder
- About 35-45 min of one agent: one constant and two clamps out, one test of about 40 lines, three doc lines. The last
  small sim landings took 43 min (T-7195, +12/-7, landings.jsonl:1280) and 60 min (T-7210, +13/-7, landings.jsonl:1273).
- Builder: **Gemini Neon** (sim only).

VERDICT: simplest
