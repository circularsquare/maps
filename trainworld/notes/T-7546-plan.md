# T-7546: drawing onto track that has a planned move

I read the code and ran nothing, so anything marked "check first" is from reading only. Rust paths without a prefix are under `trainworld/sim/src/track/`.

**Anita, 12-26:** yes, and "if it could be simplified that would also be nice". Before landing 3 starts, the track lead looks at which special case can go. First to weigh: a move that is switched off (steps 5 and 7, R78), and the discard that is refused.

## Context

Moving built track or a station leaves a planned move until Construct. Drawing track or placing a station onto it is refused with "Construct or discard the pending move first." Anita, 12-23: that shouldn't be a refusal. The T-4864 design agent added it as a "scope guard" (`notes/T-4864.md:99, 184`); she never asked for it.

## The simplest model

**A moved piece is one thing with two places.** The game already stores it this way: the network holds the old place and `MovePlan` (`net/move_plan.rs:14`) holds the new one, under the same ids.

- **Trains** use the old place until Construct.
- **The drawing and station tools** use the planned place, always.
- **Track drawn onto a move** is stored like any other blueprint track at a moved joint: its planned shape is in `MovePlan`.

Two separate things (new track plus old track to demolish) would be worse. Lines, stops and stations would have to change over at Construct.

**One stored fact is missing.** A branch off built track is a joint stored at a distance along the piece (`BlueprintNode.s`). A station on a moved piece stores two distances, old and planned; a joint stores only the old one. Storing the second in the map that already holds the stations' distances (`MovePlan.anchors`) fixes it, with no new save block.

**Cost:** 3 landings, about 4 to 6 hours of one agent.

## What the player sees

1. **After the move, before Construct.** As today: the old track stays and trains run on it. The planned place is drawn in blueprint blue.
2. **Drawing.** The track and station tools snap to the blue place. The old rails no longer catch the pointer for these two tools.
3. **What it joins.** The same track, where it will be. The running line's piece isn't cut.
4. **Moving after drawing.** The joint and the end of the new track follow the move.
5. **Construct the new piece.** The move it joins is built with it, and the price includes both. This happens even if the move is switched off, because Construct on a selected thing builds it either way (R81).
6. **Construct move alone.** The track moves, the line runs on the new place, and the new piece stays planned and joined.
7. **Construct all with the move switched off.** The move waits, and so does everything joined to it.
8. **Discard move alone.** The new track stays joined, and its end bends back to the old place.
9. **Undo.** Undoing the drawing removes only the drawing. Undoing a discard brings back both shapes exactly.

**The running line** keeps its track, route and trains through steps 1 to 5 until Construct. A planned line over the new piece waits, as any planned line does.

## What refuses or special-cases a move today

**13 refusal checks, all of which go:**

| Where | Count | Landing |
|---|---|---|
| `wasm/route.rs:44, 45, 51`: start or end at a node, on a piece, drawing beside | 3 | 2 |
| `wasm/stations.rs:156, 169, 467, 489, 504, 535, 1015`: station preview, placing, sliding | 7 | 3 |
| `wasm/stations.rs:194, 201, 207`: returns nothing, with no reason | 3 | 3 |

`Issue::PendingMove` (`net.rs:1086`), its entry in `app/src/game/issues.ts:94` and its string go in landing 3.

**Special cases that aren't refusals:**
- **Goes:** the second hand-written copy of "apply the plan" in `construct_ops_with_plan` (`wasm/links.rs:435-506`). It should call `move_plan_ops`.
- **Stays:** sending drags of built track into the plan (`wasm/edits.rs`), pricing (`world/history.rs`), dropping entries for deleted track (`world/reroute.rs:318`), the save block and the map drawing. Each handles the second place itself.

## What stays impossible

**Discarding a move when the new track doesn't fit at the old place**: the curve back would be too tight, or it would run through a platform there. The discard is refused, because otherwise the bad shape would be stored and a later Construct would let it through: checks forgive problems that were there before the edit (`world/history.rs`).

Ordinary refusals (too tight, no room for a platform) still apply, judged at the planned place.

## Landing 1: a joint has two places (70-110 minutes)

**Check first:** write the test below and run it on master. From reading, a joint on a moved piece keeps its old distance along the new shape, so the branch may end off the track or the move may be refused. If master already passes, stop and report.

1. `MovePlan.anchors` also accepts joints. Widen `touches_node`, `touches_edge`, `groups` and `prune` to match, so the branch belongs to the move's group.
2. `move_plan_ops` writes the joint's planned distance and position along with the piece's new shape.
3. `merge_op_into_plan` moves joints as it already moves stations: project the planned point onto the new shape. The branch's end then follows through `moved_by_inner` (`wasm/edits.rs:945`). Where the host has turned, the branch's first corner turns with it.
4. `construct_ops_with_plan` calls `move_plan_ops` instead of its own copy.
5. Save: `LMP1` keeps its format. Its reader drops entries that aren't stations and may run before joints are loaded (`save/blocks/late.rs`), so do that clean-up after the joints are read.

6. **Every other reader of `MovePlan.anchors` takes joints too** (from the check; line numbers of 12-25). Each looks the entry up with `anchor_of`, which knows only stations, and would skip or drop a joint:
   - `net/move_plan.rs:85, 121, 232, 306`, and `anchor_group` in `move_plan_rows` (`wasm/move_plan.rs`), which leaves out the joint's place;
   - `save/blocks/mid.rs:772` (reading) and `save/frame.rs:155` (rescaling), `world/reroute.rs` `anchor_pieces` (pruning);
   - `world/ops.rs`, which checks every moved entry as a station: joints are left out there;
   - `app/src/ui/Blueprint.tsx` `moveGroupLabel`, which counts every entry as a station: count only stations.
   One function on `Network` gives an entry's piece and distance for both kinds, and all of them ask it.

**Test** (R3): `t7546_a_branch_follows_its_moved_track`. Draw a branch off a built curve with a running line, then move the curve.
- The joint is on the planned rail, and the line's path is unchanged.
- Save and load keeps both places.
- Construct move puts the joint on the rail; undoing the move restores everything exactly.

## Production files

- `trainworld/sim/src/track/net/move_plan.rs`
- `trainworld/sim/src/track/wasm/move_plan.rs`
- `trainworld/sim/src/track/wasm/edits.rs#moved_by_inner`
- `trainworld/sim/src/track/wasm/links.rs`
- `trainworld/sim/src/track/save/blocks/mid.rs`
- `trainworld/sim/src/track/save/blocks/late.rs`
- `trainworld/sim/src/track/save/frame.rs`
- `trainworld/sim/src/track/world/reroute.rs`
- `trainworld/sim/src/track/world/ops.rs`
- `trainworld/app/src/ui/Blueprint.tsx`

## Landing 2: drawing onto a move (110-160 minutes)

**Before this landing starts** (from the check, not yet worked into the steps below): the planned view is entered only where `move_plan` isn't empty, or every hover scans all nodes; `t4864_off_group_and_off_blueprint_station_not_constructed` changes with step 7; `app/src/map/trackSnap.ts` reads nodes from `clickWorld()`, not from `pickNet`; the new R37 and R78 wordings are over 30 words. Anita's two answers below are needed for it. Landing 1 needs none of this.

**Sim**
1. `preview_route` and `add_route` plan inside `try_with_planned_view` (`wasm/move_plan.rs:19`) and check the result there. The preview and the edit use the same path (R36).
2. One function splits the finished edit in two and commits both parts as one undo step:
   - planned shapes go to `MovePlan`
   - new pieces, joints and track records go to the network, with built pieces keeping their old shape. Without this, `route_op` would write the planned shape onto the track trains are using.
3. A new joint's old distance is worked out once and stored. Scale between the nearest fixed points on the piece (its ends, platform edges, other joints), so the order along the piece never changes.
4. The new piece's old-place shape is made by dragging its joint back with `moved_by_inner`. No edit is refused for a problem only that shape causes, whether or not the edit writes the plan: the player can't see it (changed 12-26; it was only for edits that write the plan). A problem is let off per piece and cause (`Network::causes`), only where each cause involves planned track of a move. Built track at its old place still refuses as today.
5. **Real cuts.** Past 15 joints on a piece, on blueprint track, or drawing on from a station at a dead end (`end_station_shift`), the piece is really split. Make the same cut in both places with the same ids, so neither half loses its move.
6. **Any edit that ends a move without building it is a discard** (12-26, with the track lead): a discard, deleting the moved built track, cutting it. The commit checks the unbuilt track that stopped moving, stations it crosses included, for every kind of problem it was let off (`Network::stuck_at_old_place`, which asks `validate` and `Network::causes`), and refuses with "Track or stations added to this move don't fit at the old place. Delete them first, or keep the move." Where it fits, the edit goes in and that track stays at the old place. Built track through a platform must never come out of it.
   An edit that cuts unbuilt track of a move cuts its planned shape too (`Network::cut_moving`), with the platforms on it kept whole.
   A joint or station planned elsewhere on built track that itself stays follows a cut of that track to its new piece (`after_cuts`), so constructing one branch leaves another's planned move alone. Not covered: a joint dragged past the other branch's joint. The cut then falls between its two places, which `MovePlan` can't hold on different pieces, so that move ends as a discard.
7. Constructing a selected piece includes its move even when switched off. Construct all leaves out track joined to a switched-off move.

**App**
- Add a network for tools beside `pickNet` (`app/src/map/tools.ts:432`), with moved pieces at their planned points and rails. `move_plan_rows` already sends both. Build it the way `clickMap.ts` `rebuild` lays patches over the drawn network.
- `trackSnap.ts` and `trackDraw.ts` read it, including node positions. The delete and line tools keep `pickNet`.

**Tests**
- R37: `t7546_track_drawn_onto_a_move_joins_the_planned_place`. The line still runs, the ghost matches the result, Construct brings the move, and undo is exact.
- R102: `t7546_discarding_the_move_keeps_the_drawn_track`. One case bends back; one is refused with nothing changed.

One game run with a screenshot: move a curve, draw from it, construct.

**Unbuilt track has one place on the map** (added 12-26 by the orchestrator, after the game run showed the branch twice)
- An unbuilt piece with a planned shape is drawn, marked and picked only at its planned place, also one that was there before the move. Built track keeps both: its old place, and the planned one in blueprint blue.
- One place decides it: `readPlan` in `workers/clockMain.ts`. Where the worker reads a piece's points and rails for the map, an unbuilt piece's come from the plan, for the network and for the edit patches (`clockPatch.ts`). The sim leaves the crossings of such a piece out of the crossing rows by its id (`Network::crosses_unseen`). The patch carries the plan rows its points were read with, so the page never lays a new shape on an old plan (`clickMap.ts`). The plan rows hold the planned shape's speeds, for the speed view.
- `map/movePlan.ts`: the blue overlay is built track only. `workers/clockSnapshot.ts`: a moved node with nothing built at it is at its planned place. `map/networkEdges.ts`, `networkStations.ts`, `networkMarks.ts`: where built and unbuilt track meet, an unbuilt junction's mark goes with the unbuilt track.
- Not covered, all left to landing 3 or later: a station on such a piece, a line's stroke over it, and the length, levels, cost and speed limits its panel gives, which are still the old place's. A crossing symbol at the planned place shows only once it is built.

## Landing 3: stations onto a move (60-90 minutes)

- Station preview, placing and sliding use the same planned view and the same split function. A new station stores both distances.
- `stationTool.ts` reads the landing 2 network.
- Delete the 10 station checks, `Issue::PendingMove` and its string in every language file.
- **Test** (R43): place a station on a moved piece. It sits at the clicked planned point, and the line is unchanged until Construct.

**All landings:** `agent_cargo.py test --full`, `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `gates.mjs --change feature`. Landing 1 also runs `held-saves.mjs`, since it touches loading. If a rule row already has 5 tests, fold the new one into an existing test.

## Rule rows and text

| Row | Old | New |
|---|---|---|
| R37 | "...and the track tool snaps to those same paths." | "...and the track and station tools snap to those same paths, at the planned place where track has a planned move." |
| R78 | "...on a piece builds that piece alone." | "...on a piece builds that piece alone, plus any planned move it joins." |

R33 and R56 don't change. `docs/track-and-service.md:125` says constructed track can't be reshaped, which line 134 contradicts; fix it in landing 1.

**Strings**
- Removed: "Construct or discard the pending move first."
- Added: "Track or stations added to this move don't fit at the old place. Delete them first, or keep the move."

**Changelog:** "You can draw track and place stations onto track with a pending move. They join it where it will be."

## Order and overlap

**12-25 (track lead):** landing 1 can start. It shares no file with T-7727, T-7847 landing 1 or T-7852 as known today; T-7806 may touch `wasm/links.rs` and `wasm/edits.rs` lightly.

All of this lands after 0.5.1, T-7487 and T-7508.
- **T-7487** also edits `wasm/links.rs`, but in `turned_past`, not the Construct code. Expect a simple rebase.
- **T-7508** (now landing 1 of `notes/T-7554-plan.md`) edits `wasm/mend.rs` and `wasm/saves.rs`; no shared files. It skips lines on a planned move because Construct would carry the move out. That stays true.

## Risks

- **On the edge:** the stored old-place shape of new track (landing 2, step 4). The map leaves it out (landing 2, "Unbuilt track has one place on the map"), so nobody sees it unless the move is discarded. I keep it because blueprint track at a moved joint already works this way, and Discard then only has to check a shape.
- **Largest risk:** step 2's split. If a planned shape leaks onto built track, running trains jump. The R37 test must compare the built piece's points and the line's times before and after drawing.

Ask Anita: ack: constructing a piece joined to a planned move also builds that move, even if the move is switched off, and the price shown includes it.

Ask Anita: ack: discarding a move keeps the track you drew onto it and bends its end back to the old place. If it can't fit there, the discard is refused with the message above.

VERDICT: PASS
