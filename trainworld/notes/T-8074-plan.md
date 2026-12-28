# T-8074 plan: a new line isn't sent back past a crossover you drew

Track lead, 2026-12-27. Read on master of that evening; nothing was run, so **step 1 proves the fault before anything is changed.** From `notes/T-7229-diagnosis3.md`, whose list was checked again (last section). One landing, Opus, about 60 min; 20 if step 1 finds nothing. Paths are under `trainworld/sim/src/track/`.

## What a player would see

A single track joins one track of a built double. You draw a crossover on the double between that join and the first station, and don't construct it yet. Then you make a line from the branch to that station. The game lets its trains turn at the station and run back against the track's direction, straight past your crossover, and says nothing. Once the crossover is built, trains may not do that (`turn_step_clear`, `pair_walk.rs`), so by reading the line then has no way back and stops running. Had the game seen the crossover, it would have laid one at the join when you made the line, as it does today where the crossover stands at a real joint.

## Why

`stub_walk` (`stubturn.rs`) looks for crossovers only at the end of each path entry. A crossover drawn on built track no longer cuts the piece (T-7227, T-7422): it stands on a planned junction inside it. One entry runs over it, so the walk never asks about it, and the turn isn't marked as going past anything (`StubTurns.past`). A planned line then takes the turn as good as any other, so no crossover is proposed. Rows: D1, R33. No row changes, no player text.

## Steps

1. **The test, on master's code.** One more case in `t7401_line_through_a_one_way_join_gets_its_crossover` (`wasm/crossover_tests.rs`), or a short loop beside its cases if the flow doesn't fit: built double, `Fork` at 2,000 m, station e1 at 2,500 m, automatic crossovers on. Draw a crossover from 2,200 to 2,350 m with the route tool (`draw_crossover` in `wasm/tests/answer_tests.rs`), once for each hand and for both branch sides, and leave it unbuilt. Then make line B to e1, and `construct_all`. Must hold: the line isn't broken before or after, and a crossover was laid at the join if and only if the line needs it once all is built.
   - **If every case holds on master, stop**: report the routes, change nothing, the task closes.
   - In the same scratch run, not kept: B to e1 running first, then the crossover drawn and constructed. Report whether the line stops. Don't fix it here: a running line keeps its turn until Construct on purpose (R33), so that would be a fault of Construct and needs its own answer from me.
2. **The mark.** In `stub_walk`, right after `out.push(p)`: for each planned junction inside `p`'s window, in the direction of travel (`windows_ahead(p)` without its first gives them, each by its far node), push `None` to `passed` if a single there links to the track the walk is on. The test for "links to the track" is the one inside `turn_step_clear_with`: take it out as one helper used by both, with the node's ports and the ends to look for as arguments (`stub_links` for a crossover, `linked_ends` where the join is a hand link). No second copy. The walk still goes on: only the mark is new, so running lines keep their turn until Construct (`StubPast::in_way`).
3. A planned junction doesn't end the walk, isn't counted as a fork and changes no distance.

The table is refreshed by itself: a drawn crossover's two junctions are among the edit's nodes, `stub_reach` starts from them, and the test build compares with a full compile after every edit (`net/derive.rs`, `compile_stub_turns`). If that comparison fails, stop and report.

## Done when

- The new case passes, and fails with step 2 taken out. Every other case and expected value of the suite stays: `agent_cargo.py test --full`. A changed route in another test is a stop: report which line, before and after.
- `edit-work.mjs` on the typical save, then the big one, no rise over 1% on any edit.
- Changelog: one raw item if step 1 fails on master, "a new line past a crossover you drew but didn't build could stop running once it was built".

**Stops and waypoints:** no difference; neither is touched.

## The rest of the list, read again: no player is hurt

| Place | Today |
|---|---|
| `shunt_next`, `shunt_onward` | Fine. `shunt_ok` refuses an entry ending at a planned junction, so these only see ways that run to the piece's or the station's end. |
| `far_turn_run` | Fine. It measures the same metres with or without the junctions, and a shunt may run over them. |
| `walk_turnback_side` | Fine. Whoever calls it looks at the drawn crossovers itself (`crossover_stretches`). |
| Waypoint repeat guard (`net/cycle.rs`) | Mended: it compares windows since 41e3cdb02 (12-23). |
| `lay_far_end` (`wasm/turns.rs`) | Can pair the wrong two stretches of a piece. It then lays a trial crossover, finds the trip no quicker and takes it off: lost work, nothing wrong left. |
| `crossing_at` | Can only differ where a train crosses twice between the same two tracks of one piece. No case known. |
| `other_lines_on_end` (`spacing.rs`) | Reads the whole piece, so a line past the next station on it counts as sharing the end. True without any planned crossover too. It only moves which end spare waiting time stands at first. No task. |

T-7229 (a planned crossover as a real junction, held until T-8050, T-8054, T-7781 and T-7302 are in) would make step 2 needless: the walk would then meet the junction as a piece's end. It is about 10 lines to take out.

## Production files

- `trainworld/sim/src/track/stubturn.rs#stub_walk`
- `trainworld/sim/src/track/pair_walk.rs#turn_step_clear_with`

VERDICT: simplest
