# T-8183 plan, landing 1: new track joins the track where Construct will put it

By the track lead, 12-29, second version (the first one's check failed, `T-8183-check.md`: it fitted the line to the new place in the sim, which today's layout can refuse). Its own check passed with fixes (`T-8183-check2.md`), worked in. [R] = read in tree t8179c (T-8179 landing 2, not on master yet), [I] = inferred, nothing run. Landing 2 (lines and stations of moved track drawn at their new place) gets its own plan. **Start after T-8179's landing 2 and T-8235 are on master.** Sim paths under `trainworld/sim/src/track/`.

## The question
A planned station pushes built track. The map shows that track where it is and, in blue, where Construct will put it. The track tool snaps to today's place; for a pending move it snaps to the new one. Should a waiting push count as a planned move? **Yes, for what the player points at and sees. The line itself is still fitted as today.**

## Rule
**The track tool picks and shows new track where Construct will put it.** T-8179 draws what isn't built by this rule already. R37 says it too ("at the planned place where track has a planned move"), so no rule row changes.

## Cause [R]
- `clickMap.ts#layPlan` lays only `WorldView.movePlan` over the click map, never the pushed rails in `WorldView.heldRails`. With an island planned on a double, the blue rails lie 7.1 and 1.8 m left of the middle and today's 2.6 m each side, so the pointer on the right blue rail is nearest to today's left one: **the wrong track is picked.**
- A drawing's preview is a trial, and a trial keeps the waiting pushes from before it. So the preview's end is on today's rail, and after the click it is drawn on the blue one.

## Why the sim's fit stays
A join is stored by track, not by place. The end is laid onto today's rail, which has to be valid too, since the branch can be constructed without the station. Construct's layout then lays the end again on the pushed rail (`stale_ends`; for a branch partway along a piece once T-8235 is in). That is what a branch gets that was there before the station.
Fitting to the pushed rail instead would make the end a little straighter, but the edit could be refused for a place the rail won't be in, and every other maker of an end (crossovers, flyover legs, quad) would need the same.

## Change
1. **App, one list of new rails.** `map/movePlan.ts`: the list per piece that `buildMovePlanDraw` makes and `trackUnder` reads (pending moves first, then waiting pushes) becomes a function of the world view alone. `clickMap.ts#layPlan` uses it in place of `plan.rails`, and `plannedMap` also runs when there are only waiting pushes. A push moves only a piece's rails, never its line or nodes.
   Built and planned track alike: `buildMovePlanDraw` keeps leaving out unbuilt pieces itself (they are drawn once already), the list doesn't; the track tool snaps to the new place only, as for a move. Select, delete, stops and the station tool stay as T-8179 leaves them.
2. **Preview (R36).** What the preview gives back about the new track is read in Construct's layout with the new track's joined ends laid there: one function in `net/spread/held.rs` (`end_eases` for those ends only) around the reads in `wasm/draw.rs#preview_drawn`: `preview_route_pieces`, `start_rows` (it reads the stored eases itself and has to ask the layout, `eases_laid`) and `drawn_off_line`. The rings on the picked tracks are set earlier, in `wasm/route.rs#bundle_ends`, from `e.place`: read that one place in Construct's layout there, for the ring only. No station is solved in a hover. With nothing waiting, nothing changes.

If 2 needs more than about 40 lines or a solve per hover, stop and report. 1 doesn't land without 2.

## What the player will see
Plan a station on a double, then draw a branch from the track beside it before constructing. The pointer takes the blue track under it, and the preview starts there and stays where it is on the click and on Construct. Today it starts from the old place, sometimes from the other track, and jumps over on the click.

## Tests
- Rust, rows in `t7230_held_rails_rows_are_constructs_rails` (R104), no new names. A built double with a planned island; a single and a double branch partway along, and one carried on from an end. Each: the preview's points are the placed track's, its end is on the pushed rail within 1 mm, and after Construct no point of it has moved. The same with the pushed double unbuilt.
- App: a waiting push alone changes the click map; a piece with both takes the move. No test file exists for either; a new one names the docs heading in its comment.
- Game: the scene above with real clicks on each blue rail, one picture before and one after Construct.

## Edit time and derived state
A hover near a waiting push lays one or two ends more; elsewhere nothing. One `edit-work` count, typical and big. Nothing new is stored.

## Deletes
`layPlan`'s own reading of `plan.rails`.

## Readers
`plannedMap`: `map/tools.ts#snapMap` only. `preview_route_pieces`: `wasm/draw.rs`, `wasm/edits.rs`, and `preview_reshaped` (from `wasm/edits.rs`, `wasm/move_plan.rs`); those two stay as they are.

## Not asked for
Where the new track itself changes the station's push, the blue rails move on the click, as today. A reshape's preview beside a waiting push.

## Production files
- trainworld/app/src/map/movePlan.ts#buildMovePlanDraw
- trainworld/app/src/map/clickMap.ts#plannedMap#layPlan
- trainworld/app/src/map/trackPick.ts#trackUnder
- trainworld/sim/src/track/wasm/draw.rs#preview_drawn#start_rows
- trainworld/sim/src/track/wasm/route.rs#bundle_ends
- trainworld/sim/src/track/net/spread/held.rs

Docs: trainworld/docs/track-and-service.md, the sentence "Track drawn onto such track joins it at the planned place" also names track a planned station pushes. Changelog: one item, area track, `--fix`: "Track drawn beside a planned station joins where the track will be."

Budget row "Edit speed". `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test held`, then `test --full`. About 75 minutes, Astra, with an Opus review.

VERDICT: simplest
