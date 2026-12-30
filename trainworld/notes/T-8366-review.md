Read only, nothing run. I read the branch through its diff and took the surrounding code from master, so line numbers outside the diff are master's. "Diff N" means a line of `t-8366.diff`.

**Faults**

1. **Built track moved whole and also reshaped before Construct: the waypoint doesn't ride, but the station does.** `rides_whole` (`net/move_plan.rs`, diff 159-169) compares only laid with final.
   - The plan's "once, however many drags" causes this. It conflicts with its own "rides along", and with stops and waypoints working the same way.
   - Example: drag a built piece 300 m along its own direction, then nudge one corner 20 m. A station keeps its place on the piece, because each drag uses its own `rigid` (`wasm/move_plan.rs:82-116`). The waypoint is projected from its original spot.
   - Player sees: at Construct the waypoint ends about 300 m back along the track, or 5.1 m from a station's middle. The same two drags on planned track carry it along.
   - Same function, second hole: it ignores `Corner.radius`. A radius-only change on built track counts as "whole", so the waypoint slides with the length. The note's "900 m to 150 m, waypoints move 0 m" can't hold there. I found no app control that sends only a radius, so this part is API-only today.

2. **Planned `s` leaks into the laid network.** `move_plan_ops` now puts moved waypoints into the planned view (diff 178-182). Edits made in that view copy whole lines out of it, and `laid_ops` passes line ops through unchanged (`wasm/move_draw.rs:378`, and `:208-210` when the edited pieces don't move).
   - Rail to tram or back on planned track: `wasm/rebuild.rs:768-772` through `wasm/links.rs:602-614`.
   - A new planned branch drawn before an existing one on the same built piece, where a line uses the existing one: `wasm/draw.rs:19-24`, `world/ops.rs:83-85`, `wasm/draw.rs:778-783`.
   - Player sees: with a move pending, that edit shifts the waypoint on today's track. Construct then moves it a second time, from the wrong spot. Discarding the move leaves it wrong.
   - Fix: in `laid_ops`, give line ops the laid network's spots back. Test: reshape, make one of these edits, then discard; `s` must match to the bit.

3. **The dot disagrees with Construct while a move waits (points 3 and 7).** `line_vias` sends `s / laid length` (`wasm/vias.rs:141-153`). `placeVias` puts that share on the points as drawn (`app/src/map/stopMarkers.ts:1035-1043`).
   - For planned track in a move, those points are the planned shape. So the dot still slides in proportion, which is the reported bug, and jumps to the nearest point at Construct.
   - On built track, T-8183 part 2 draws a waiting line at its planned place, but its dot stays on the old track. Its `ui-map.md` text says waiting things are marked only at their planned places.
   - Fix: send the waiting lines' waypoints from `in_move_layout` with the line rows, whichever task lands second.

**Simpler model: on the edge.** `MovePlan` could hold each waypoint's planned place, as `anchors` does for stations, written in `merge_op_into_plan` with that drag's `rigid`. That removes `rides_whole` and the refit in every view, fixes fault 1, and gives fault 3 its number. The cost is a save field, plus following cuts and line edits while a move waits. I'm unsure it ends up smaller, so I don't call for a redo.

**What holds**
- **(1) Order: PASS.** "On the same track of the piece" fits the call, since a station on another track doesn't bound where the line runs. The 5.1 m is needed: `via_hits` counts a waypoint on a cut as before it. The end clamp keeps it on its own piece.
  - If two neighbours come out swapped, `lo` wins and the waypoint passes one, but that line already had to turn back.
  - Tiny gap: a waypoint under 5 cm past a cut can round onto it (`hop_via` is in decimetres).
- **(2) Shapes: PASS.** Both runs' waypoints go through `all_vias`. Sorting is by `s`, not direction, and equal spots stay equal. `near_x` covers 180 degrees. Reshaping never swaps a piece's ends. An empty fit gives 0.
- **(3) Built track, the rest: PASS.** Price, trial and Construct share `move_plan_ops`. Undo uses `RestoreLine`, which puts the line back verbatim. Cancel stores nothing.
- **(4) Other lines: PASS** for the reshape itself: only pieces in `shapes` count, and a line is written only if a spot moved. Fault 2 is the exception.
- **(5) Cost: PASS.** With no waypoint nothing extra is fitted. Planned track costs one scan of the lines' entries per call. `move_plan_ops` does two, and a built drag calls it twice a frame. Returning early on empty `shapes` halves that. The big-save `edit-work.mjs` count is still owed.
- **(6) Sharing: PASS.** Only the `project` plus `near_x` step is common, about 5 lines. The station's platform room and 0.5 m test are its own.
- **(7) T-8183 part 2:** its line rows and click preview read the same planned view, so they agree with this. Only the dot in fault 3 doesn't.

VERDICT: FIX 3
