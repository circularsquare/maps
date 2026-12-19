# T-7117 plan: a way set on a single carries on past a crossover end

**Call made mid-build, 12-19 15:00 (orchestrator, to t7117):** Review passed: trainworld/notes/T-7117-review.md (on master). Fix any nit it lists that is a real fault, then run your full tests (agent_cargo.py test), agent_cargo.py check and gates.mjs --change fix, and report. General rule: fix your own code and carry on; ask before changing any other test's expected result, loosening a check or changing a rule.

Planner p7117, 12-19, read-only, against master 75807370b (T-7112 landed). Paths are under `trainworld/sim/src/track/`
unless they start otherwise. One landing, separate from T-7128 (own plan): this one only moves where a way the player
sets stops; T-7128 changes how the automatic way is read, and needs a design call first.

**Differs from the task's Goal in one word.** The Goal says "never past a fork or station". A set way has spread past
stations since T-3957 (her decision 10: "a one-way segment is never one way only part of the way"; wiki "Setting a
way"), and T-7112's automatic run does too. This plan keeps that, so the Goal's "station" is read as a station where the
track forks (a passing loop is a fork). Nothing else differs.

## Simplest model and invariant
- **Invariant:** on single track, a set way covers exactly the pieces the automatic way treats as one run: through
  plain joints and stations, and through a node where a crossover meets the track (`past_crossover`), never into the
  crossover, never past a fork. One step decides "where this single carries on", used by both.
- Today there are two walks along a single: `run_through` (automatic way, T-7112 taught it to pass crossover ends) and
  `track_trace` (set way, pick, `agreed_way`), which stops at any node with other than two ends. That second copy of
  the same step is the whole bug.
- **The change:** pull `run_through`'s next-end step into one function (`single_step`: the other end at a 2-end node,
  else `past_crossover`), and have `track_trace` use it on single track. `track_trace` keeps its own checks (same track
  count, not seen, `joint_slot` pairing), so a joint whose rails have no pair still stops it, as today.
- **Why nothing simpler works:** making `track_trace` call `run_through` outright would also walk across unpaired
  joints (`run_through` doesn't read `joint_slot`), which T-6551 made the trace respect. Special-casing crossovers in
  `spread_ways` would leave the pick and `agreed_way` on the old stretch: three readers, three answers.
- **2+ track is not changed here.** One track of a double also stops at crossover nodes today (T-6562 found it); see
  "Not asked for".

## Track rules (docs/track-rules.md): 0 added, 0 removed, 0 reworded
No row says how far a set way spreads (it lives in docs/track-and-service.md "A set way spreads"). R12 ("Setting a
track's direction changes only its direction") still holds: only ways change. Its Check column gains the new test.

## Goals
Serves T2's spirit (one rail, one way) and her 12-19 "i just want things to work without me thinking about it so much."
No refusal or rollback added; no goal less true.

## Changes
- **ways.rs**
  - New `single_step(n, here)`: the end a single carries on to at node `n` from end `here`, or none (the 2-end other
    end, else `past_crossover`). Owner of "where a single carries on".
  - `run_through`: calls `single_step` in place of its inline choice. Same result.
  - `track_trace`: on single track (`edge_tracks[e] == 1`), the next end comes from `single_step`; on 2+ unchanged.
    The piece across must not be a `crossover_across` piece (as in `run_through`). Doc comment: "through nodes where two
    pieces with as many tracks meet, stations included, and on single track past a crossover end; never into a
    crossover."
  - Module doc line 3-4: "spread to the branch points ... past crossover ends".
- **wasm/oneway.rs** `spread_ways`, `trace_track`: doc comments only ("nearest branch points, past crossover ends on
  single track").
- **docs/track-and-service.md**, "A set way spreads": the `track_trace` parenthesis gains "and on single track past
  a crossover's end".
- **wiki/tracks.md** "Setting a way": "goes along it to the junctions at both ends, carrying on past a crossover." Then
  the wiki's own regeneration step for `wiki/read/` (wiki/RULES.md).
- **docs/track-rules.md** R12 Check column: add the new test.

## Readers, from a search (master)
| Thing | Reader (file:line) | Owner |
|---|---|---|
| `track_trace` | ways.rs:310 (`agreed_way`); wasm/oneway.rs:229 (`trace_track`, the app's double-click pick, app/src/game/blueprintPick.ts:114-115 via app/src/workers/clockQueries.ts:64); wasm/oneway.rs:439 (`spread_ways`, read by `oneway_plan`, `oneway_reach` :223, `track_way_reach` :89); wasm/oneway_tests.rs:190, :239; wasm/tracksel_tests.rs:46 (`leg_ways`) | ways.rs `track_trace` |
| `past_crossover` | ways.rs:449 (`run_through`) | ways.rs |
| `crossover_through` | ways.rs:155 (`flip_reversals`), :421 (`past_crossover`), :634 (`single_junction`) | ways.rs |
| `run_through` | ways.rs:622 (`merged_leg`), :640, :653 (`run_group`). (wasm/beside.rs:272/:363 is its own `run_through`, unrelated.) | ways.rs |

The readers of `track_trace` all want the same stretch: `agreed_way` reads the neighbours at its two ends (now the true
ends of the rail), the pick shows what a way would cover, `oneway_reach` names it in the notice.

## Deletes
- `run_through`'s inline next-end choice (moves into `single_step`).

## What the player will see
Set a single track one way (Run trains one way, Reverse direction, or Use automatic way) where a crossover joins it
partway along, and the whole single takes the way, out to the junctions or track ends, past the crossover's end. The
crossover keeps its own way and so does the other track it joins. Before, the way stopped at the crossover's end, so the
rest of that single kept its old way. Double-clicking a single picks the same stretch (it reads the same walk), so the
pick now also carries on past a crossover's end. That is the stretch a way set there covers, and the + that T-7157 adds
along a picked stretch then covers it too. Changelog, one raw fix item: "Setting a single track one way now sets it all
the way past a crossover, not only up to it." No new player text.

## Not asked for
- One track of a double also stops at a crossover's nodes when you set its way (T-6562 met it: a crossover splits the
  double's piece in three). The same fix there would use `track_on_past_crossover`, the step crossover placement already
  uses. It changes how far Reverse on one track of a double reaches, on every double with a crossover, and the
  double-click pick on doubles. Do it as a follow-up (about 20 min)? I'd say yes.

## Edit time
No whole-world scan in a loop. `single_step` at a 3-end node runs `crossover_through` (three `crossover_across` calls,
each walking one single to its next junction), only at nodes the trace reaches, once per click or pick. No cache skipped,
no per-edit work added (ways set are stored, as today).

## Derived state
None. Set ways are stored on each piece (`TrackRec::way`) by the edit, as today.

## Production files
- `trainworld/sim/src/track/ways.rs#single_step#run_through#track_trace` (and the module doc)
- `trainworld/sim/src/track/wasm/oneway.rs#spread_ways#trace_track` (doc comments)
- `trainworld/sim/src/track/wasm/oneway_tests.rs#t7117_set_way_carries_past_a_crossover_end#t7117_set_way_stops_at_a_fork`
- `trainworld/docs/track-and-service.md`, `trainworld/docs/track-rules.md` (R12 Check), `trainworld/wiki/tracks.md`

## Tests (each says what it must show)
Fixture: `split_singles_scene` and `draw_single_between` in wasm/turns_tests.rs (T-7112: two singles split off a double
west and east, a crossover drawn between them). Make both helpers `pub(super)` or move them to wasm/tests/scenes.rs
beside `legs`; no new scene.
- `t7117_set_way_carries_past_a_crossover_end`: legs two-way (`[3, 3]`), crossover drawn. Set one piece of the upper
  leg west of the crossover one way. Every piece of the upper leg, both sides of the crossover's end, runs that way
  looking east; the crossover and every lower-leg piece keep their ways; `oneway_reach` names the whole upper leg; a
  second call with way 0 (Use automatic way) clears it on all of them.
- `t7117_set_way_stops_at_a_fork`: the passing-loop scene of `t7112_passing_loop_keeps_its_ways` (a single splitting
  into two singles): a way set on the trunk stops at the fork, as on master.
- Existing tests that read `track_trace` (`t6069_two_way_track_takes_its_neighbours_way`,
  `t6135_fallback_is_one_way_along_the_run`, tracksel_tests.rs `leg_ways` callers): unchanged results. If one changes
  (tracksel_tests turns automatic crossovers on), stop and ask with the test, what it expected and got.

## Stop rules
- An existing test's expected result changes: stop and ask (CLAUDE.md).
- `held-saves.mjs` is not needed: nothing on the load path changes (set ways are stored; the trace runs only on an
  edit or a pick).

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7117`, then `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `node trainworld/checks/gates.mjs --change fix`
- Budget row: "Trip figures, sim" (Rust tests; routes don't move unless a player sets a way, so no `--full` needed).

## Estimate and builder
About 30 lines of code (ways.rs about 15, tests about 50, docs 4 lines). Similar: T-6135 (`agreed_way` and the spread
fallback, same files) landed in one run. **About 40 minutes, one landing.** Builder: Gemini Neon (sim, track work).
Overlap: T-7157 (building) reads the double-click pick of a single; it doesn't edit ways.rs, so no conflict, but land
T-7117 after it or tell t7157 the pick now passes crossover ends.

VERDICT: simplest
