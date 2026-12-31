# T-8399: joining two pieces of track is not a change of track

**Settled mid-build (12-31 01:26):** cutting a piece follows the same rule as joining: a cut by itself changes no track, so the new half counts as changed only if the piece already was (`Op::Split`). It replaces the special handling of forced cuts in `apply_host_edit`. Every reader of `built_edges` and `Touch` is listed first with what it needs from a cut; one that needs the new ids gets them from the edit's remap, not from the changed list. The test then draws the crossover with no `misplaced` line put back by hand. **02:05:** the cut carries the end ids of its halves, handed out by whoever plans it together with `node` and `new_edge` (one helper for all planners), and `Op::Split` writes the ends and straight pairs for both kinds of cut. No exception in `passing_stations_touched`. T-8404 needs no code (its big save count is 43 M above master, 155 M when planned).

Read only, from `.tw-trees/stack100` (T-7193). Nothing built or run. Paths are under `trainworld/sim/src/track/`.
Not the same answer as T-8404 (notes/T-8404-plan.md), but both edit `passing.rs`: give them to one builder, in one tree.

## What happens now
1. A planned crossover on built track is only a mark on the piece. A later edit there (a station on that piece) makes the mark a real cut: two pieces.
2. Deleting the crossover joins them again (`wasm/turns.rs#drop_turnback_ops`, `world/join.rs#join_within`).
3. The joined piece has another length and end, so `net/edit.rs:496` lists it in `Touch::built_edges`, and `passing.rs#passing_stations_touched` sorts the passing stations on every piece listed.
4. A lone express left on the inner track then moves to the passing track, from an edit that only removed planned track.
T-7193 already handles lines (`CarryLine` is not a reroute) and forced cuts (`world/ops.rs#apply_host_edit`). Joins are the missing third.

## The rule
**A join by itself changes no track. The joined piece counts as changed only if one of its parts was changed in the same edit.**
It follows from "Planning never sorts" and from R32. No track rule is added or reworded.

## Who shares it
| Edit | Joins built track at | Today |
|---|---|---|
| Deleting a planned crossover, or an automatic one no line wants any more | `drop_turnback_ops`, 4 callers | sorts |
| Placing a planned station near a joint | `wasm/stations.rs:1751` | sorts |
| A longer platform at a station on a joint | `wasm/stations.rs:1541` | sorts, though T-7193 says length doesn't |
| Removing a station that stands on a joint | `wasm/links.rs#station_joins` | sorts the neighbours |
| Removing a station placed along a piece | nothing to join, only the line's parts are renumbered | fine |
| Undo and redo of any of these | replays the stored edit, never sorts | fine |

One fix at the join covers the first four rows.

## Changes
1. **`world/ops.rs`, the `Op::JoinSpread` arm of `apply_raw`** (every join has one, right after it writes the joined piece):
   - Note `built_edges.len()` at the start of the arm and cut back to it at the end: moving a station's spread to the joined piece lists it again.
   - Take out the last `target` in `built_edges`, which is the join's own write.
   - If any of `parts` is still in the list, put `target` back. So passing tracks laid and joined in one edit still sort.
   - Timetables are still worked out again: a joined piece is refitted, and `net/derive.rs:262` adds refitted pieces to `built_moved` itself.
2. **`net.rs`, `Touch::joins`** holds `TrackRemap::Join` instead of the target and piece ids. Its one reader, `made_of` in `world/reroute.rs#faults`, takes the ids from the parts.
3. **`passing.rs#passing_stations_touched`, the `Op::Station` arm:** take the old platforms through each of `t.joins` (`TrackRemap::platform`) before comparing track keys and faces. Two pieces drawn apart can have other keys or run the other way, and then a station carried along looks changed. A cut piece joined again has the same keys, so this matters only for the station rows of the table.
4. **`docs/track-and-service.md`**, after "Planning never sorts.": "Cutting a piece or joining two is no change of track."

Left alone: a 16th planned junction on one built piece cuts it for real (`wasm/draw.rs#cut_at`, limit 15) and still sorts. No player will notice.

## Tests
- `world_tests.rs#a_renumbered_line_is_not_rerouted`: clear `touch.built_edges` before the join. After it, `edge` is not in the list. Then the same join in a batch that first changes the speed limit of both halves: `edge` is in the list.
- `wasm/passloop_tests.rs#planned_crossover_cut_keeps_the_express_inside`: keep the id from `draw_xo`. After the last line, delete the crossover, assert the pieces at 2,300 m and 2,900 m are one again, then `passing_slots == inside`. Undo and redo: still `inside`. If the pieces don't join, stop and report: the test would prove nothing.
- Same file, new `removing_a_joint_station_keeps_the_express_inside`, called from `t7193_which_stops_move_at_passing_stations` (R117 keeps its 5 named tests): remove a built station on a joint beside the passing station's piece, the two pieces drawn in opposite directions, the express not stopping there. If the scene can't be made in 2 runs, leave it out and say so.
- Must pass unchanged: all `t7193_*`, `t7403_*` and `t4858_*`. They show that laying real passing tracks still sorts.

## What a player sees
Deleting a planned crossover, or placing a planned station, no longer moves a running train to another platform. T-7193 is not published, so no changelog item.

## Budget row: Trip figures, sim
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (platforms change). No game run, no edit-work: joins do a few list lookups more.

## After the check (this wins over the steps)
notes/T-8399-check.md has file and line. Starts when T-7193 is on master; T-8404's plan is built in the same tree.
1. `wasm/stations.rs` 1751 is a longer passing loop at a station: one of its parts was changed, so it still sorts. "Placing a planned station near a joint" goes from the table and from "What a player sees".
2. The test must make the join for real: lay an automatic crossover as a blueprint and take it away (`drop_auto_crossover` or `finalize_line_crossovers`), not `draw_xo` and a delete, which joins nothing.
3. In `Op::JoinSpread` touch `built_edges` only when the target piece is built.
4. T-8404: build the WASM first (`agent_cargo.py wasm`); compare the hover with T-7193's own run, artifacts/trainworld/edit-work/stack100-big-2026-12-30T06-01-39.json, or its landing's if that is newer, about 40 M fewer.
5. T-8397, if it is built first, rewrites the same function: then read these plans against it again before starting.

## Production files
- trainworld/sim/src/track/world/ops.rs
- trainworld/sim/src/track/world/reroute.rs
- trainworld/sim/src/track/net.rs
- trainworld/sim/src/track/passing.rs
- trainworld/sim/src/track/world_tests.rs
- trainworld/sim/src/track/wasm/passloop_tests.rs
- trainworld/docs/track-and-service.md
