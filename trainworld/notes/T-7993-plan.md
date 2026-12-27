# T-7993: a waypoint past the new end of a line comes off with the end stop

Track lead, 12-27, from the code on master (30b2e9be6) and `T-7993-diagnosis.md`. Read, nothing run. **Start when T-7977 is on master and Anita has said yes to E5's new wording** (section 5). About 60 min, Sonnet can do it. No new text in the game.

## 1. The rule

**A waypoint sits between two stops. When a removal leaves no stop of its run on one side of it, the line now ends before it, and it comes off.** Otherwise it stays, as today.

- **What gives way to what:** taking the stop off is the player's act too, the newer one, and it takes away the stretch the waypoint was for. If it were a stop it would become the line's new end; a line can't end at a waypoint. She said yes to the same thing for loops on 12-24: "yes ok to take off waypoints that work in other direction".
- **Why not keep it when a route passes it:** finding that out is the 142 G search. And where there is a route, it runs past the new end to the waypoint and back again, a detour nobody asked for.
- **Why not keep it out of use and say so:** that is a third state to save, draw and explain, for something one click puts back.
- Today's behaviour ("to the new first or last hop, as today", `T-7782-plan.md` line 47) was carried over in the planning, not something she decided.

| Case | Waypoint |
|---|---|
| End stop taken off (either end; a click, the list, a group of clicks, a platform click) | those between it and the new end come off, on both runs |
| "End line here", or a station deleted with its track, several stops gone at once | all those past the new end come off |
| Stop taken off in the middle | stays, between the stops on each side of it |
| End replaced: new end added first, then the old one off | stays, the old end is a middle stop by then |
| End replaced: old one off first, then a new one added | off. Undo brings it back, and so does clicking the same stop straight back on (normal lines) |
| Another platform of the end station picked, or a stop moved | stays, no stop went |
| Track deleted without a stop going | as today: only a waypoint on the deleted track goes (E5) |
| Loop that loses a stop | stays; it closes again on the stops left |
| Loop set to One way | as today (T-7956) |
| An end stop shift-clicked to one way (`one_way_end`) | normal line: as today. Exact line: comes off, since the stop is taken out and put back. Rare, accepted |

A waypoint no route passes still costs about 142 G a search and breaks the line, when the player puts it there or a middle stop goes. That stays: the player set it, and the line says it has no route.

## 2. The code

One question, asked before the runs change: does `v`'s run keep a stop at or before its hop's first stop, and one at or after its hop's second? Find the hop with `hop_vias(&own[run], from_ref(v), v.run)` on the old stops, as `recut` does, not from `hop_idx` alone. A run that is a closed loop always answers yes. Put it in `vias.rs`, and ask it in two places:

1. **`LineData::recut`** (exact lines): a stop is kept where `edit.to[ring.places[run][i]]` is `Some`. Such a waypoint is left out of `d.vias`. Don't use `gone` for it: that keeps the waypoint, at the back of the list.
2. **`LineData::drop_stops`**, the branch without a ring, before `drop_stops_where`. An open line's shared end has two copies, and `drop_stops_where` lets the arriving copy decide for the departing one (`keep_dep`): use the same answer.

Then the callers that go round those two:

- **`end_line_at`** (`wasm/lines.rs`): call `drop_stops` with `keep[r][idx]` instead of its own `drop_stops_where` on cloned runs. Shorter than now.
- **`line_without_in` and `end_line_at`: give `refill` the shortened line**, not `d`. `refill` searches with the line's waypoints, so the old list would bring the slow search back.
- **`toggle_stops`** (a group of clicks) ends in `commit_runs(id, d.runs, ..)`, which takes only the runs and reads the waypoints from the stored line, so they would come back. Use `commit_line(id, d, ..)`.
- **`remove_at` on a normal line** (`wasm/platforms.rs`, a click on the end's lit platform; twice, and a third copy in `remove_exact_stop_in`): the three `if !drop_ring_stop { remove_at }` become one method on `LineData` that asks the question for the stop and its twin (`end_twin`) and then does what they do now.

`wasm/lines.rs` and `wasm/platforms.rs` are at 1,999 lines: both must come out no longer than they are. Undo and `row_back` put the whole line back already. No save change; a line saved with a waypoint already moved stays as it is.

**Not in this task:** asking the same search twice in one click (diagnosis, fix 2), and a shorter limit on the search. After this fix neither is needed for these clicks.

## 3. Tests

- `t6040_one_way_waypoint_moves_on_reverse_or_refuses`, its last block ("An open line that loses its first or last stop keeps the waypoints past it"). **Expected results change, approved here once E5 is:** first stop off, `[((x2, b), 1)]`; last stop off, `[((a, x1), 0)]`. Rewrite its comment.
- In the same block, no new `#[test]`: a waypoint each way on the last hop, last stop off, both gone and the line runs; undo, both back; stop off and straight back on, both back; `end_line_at`; a group of two clicks; the end's platform clicked off; the same removal with Exact stops.
- These stay as they are: the two loop cases above that block, `t7785_broken_line_waypoint_survives_stop_edit_and_save`, `waypoints_keep_their_order_without_a_stop`, and "A waypoint stays between the stops it was between" in `exact_tests.rs`. Any other changed expected result is a stop.

## 4. Done when

- `scratch/t7951/slow.mjs` on Boston's line 94, Auto-build off and on: 5069 off, then 7651 off. Each under 5 G (144 and 520 G today, 401 G with it on), and the line has a route after each. The hover on 5069 is under 5 G too. Over that is a stop, with where the work goes.
- `edit-work.mjs` typical, then big, as the edit-speed row in `CLAUDE.md` asks.
- One picture of line 94 after both clicks.
- Changelog: one raw item.

## 5. The rule row and the docs

`docs/track-rules.md` E5, exception to R25. Asked 12-27, waits for her yes; put in the wording she approves:

- **Old:** "Deleting a waypoint's track takes the waypoint out."
- **New:** "Deleting a waypoint's track takes the waypoint out, and so does taking off every stop past it."

Its "where" cell gains `ring.rs` `recut`, `drop_stops`. R25 keeps its words. `docs/track-and-service.md`, Waypoints: "only a waypoint whose track is gone is dropped" gains the second case, and the comment on `hop_vias` loses "only for an open line that lost the stop past its end" if nothing reaches that branch any more (`set_stops` may).

**Stops and waypoints:** a stop past the new end can't exist, so there is nothing to match.

## Production files

- `trainworld/sim/src/track/vias.rs#hop_vias`
- `trainworld/sim/src/track/ring.rs#recut#drop_stops#drop_ring_stop`
- `trainworld/sim/src/track/runs.rs#remove_at#end_twin`
- `trainworld/sim/src/track/wasm/lines.rs#end_line_at#toggle_stops#line_without_in#refill`
- `trainworld/sim/src/track/wasm/platforms.rs#remove_exact_stop_in#plan_click`
- `trainworld/sim/src/track/wasm/vias_tests.rs`
- `trainworld/docs/track-rules.md`
- `trainworld/docs/track-and-service.md`

## Fixes from the check (T-7993-check.md, 12-27; they win over the text above)

1. `LineData::recut` returns early when fewer than 2 stops are left: drop the waypoints before that return, so a 2-stop exact line behaves like a normal one.
2. `end_line_at`: read `routes_simply(&d)` before `d.drop_stops(...)` changes the line, as master and `line_without_in` do.
3. `edited_stops_in` can read the stored line's old waypoints when taking an end off closes the list (`A - B - C - B` to `B - C - B`): give it the shortened line's, like `refill`.
4. The work limits in section 4 are compared with master in the same run, not with a fixed 5 G: the clicks at line 94 should cost about what they cost with the line's waypoints taken off first.
5. `slow.mjs` is copied into the worker's own scratch folder (`worker_copy.py`), pointed at its own WASM and master's.
6. T-7977 lands first and moves code out of wasm/lines.rs and wasm/platforms.rs: read both again before writing.
Goal Track 6 says anything the player picks, a waypoint too, stays through later edits. This is an exception to it: the question to Anita must say so, and the goal's text or the row names it after her yes.
