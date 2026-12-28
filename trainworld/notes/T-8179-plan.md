# T-8179 plan: blueprint track pushed by a planned station shows once

**Replaced 12-28 by `T-8179-plan2.md`: one layout for all of it. Build nothing from here.**

**Call made mid-build, 12-28 13:56 (orchestrator, answering t8179's question 1):** Hand back now with Fate: left: the after pictures. Name your before picture's full path in the report. I resume you at once, and the runner opens a fresh game on your present code. Question: "The pre-started game on :6124 runs dev-nowatch.mjs so play.mjs reload nyc still serves the pre-edit movePlan.ts and clockMain.ts (verified via fetch). I cannot run play.mjs stop/start. Could you restart the :6124 Vite/game on my tree t8179 so I can capture the real after-fix screenshots (after, off, undo, construct), or advise how you want me to verify in-browser? All code edits, tsc, movePlan.test.ts, and gates.mjs are already green."

**Call made mid-build, 12-28 13:57 (orchestrator, to t8179):** A fresh game on your present code should now be open, on the port this run gives you. Check first that its movePlan.ts is your edited one; if not, hand back at once. Then the after pictures: the same case and view as your before picture, planned; the plan taken off; after undo; after Construct. Report the full paths of all pictures, with Fate: done.

Track lead, 12-28, from reading master; nothing was run. Outside check: pass with fixes, worked in (`T-8179-check.md`). [R] = read in the code, [I] = inferred, check first. App paths are under `trainworld/app/src/`.

**What Anita saw (12-28).** A built double (orange line). Beside it she planned a double, then a station on that double, joined to the built one. The map drew her planned double twice: where she drew it, and where the station pushes it.
The built tracks also showed their new place, which she expects: "it also shows the existing orange line's tracks shifting but thats fine / expected". Constructed, all was right.

## Cause [R]
- A planned station that would push built track keeps its push for Construct. `TrackApi::held_rails_rows` (`sim/src/track/wasm/move_plan.rs`) gives the new rails of every piece the push touches, built or not.
- `map/movePlan.ts#buildMovePlanDraw` draws all of them as blueprint. Its loop for moves (`plan.rails`) skips pieces that aren't built; its loop for held stations (`held`) doesn't.
- For moves the skip is right because `workers/clockMain.ts#readPlan` puts the unbuilt pieces' new rails in `planned`, and every read of a piece's rails uses those. Held stations never get into `planned`, so the unbuilt piece is
  also drawn from its stored rails, at the old place.

## Rule
**Blueprint track is drawn once, where Construct will lay it, whatever moves it. Built track keeps its own place, and its new one is drawn in blue over it.** No track rule changes; R37 already says it for planned moves.

## Landing 1: whole pieces (what Anita saw)
1. **The worker keeps each held station's rows** (`heldRows`, by station, in `clockMain.ts` beside `planned`; the page's `lastHeldRails` is the same thing on its side and stays, since the overlay is built there). `readPlan` brings it up to
   date once per edit and then puts the rails of pieces that aren't built into `planned` (rails only, no `shape`: a push changes no centre line). A piece in both comes from the move plan, as in the overlay.
   - Its early return (`!planRows && !planned.size`) must also ask for held stations: Anita's case has no move at all.
   - The loop at its end already marks a piece stale when it enters, changes or leaves `planned`, so a station switched off, removed, undone or constructed puts the track back. The sim sends an empty row for each of those [R, plan check].
   - `forget(true)` clears it with the rest on load.
2. **Which stations to ask about.** `readPlan` takes the touched pieces and nodes from its caller: `clockPatch.ts` has them from `peek_touched()`. `buildStateSteps` calls it after `stateRows.begin` has emptied that list, so it gives
   `stateRows.log.since(...)` counted from the worker's own last read, and nothing at all (a whole read) on load or when everything was touched.
3. **What goes to the page.** Never one edit's rows alone: a state read that is interrupted would lose them. The worker keeps the ids of the stations whose rows changed since the last state that was posted (`posted.read` moves there), sends those from
   `heldRows`, and forgets the ids only then. `buildStateSteps` no longer calls `held_rails_rows` itself.
4. **The overlay's `held` loop skips pieces that aren't built**, with the test the loop above it has. One shared function for both loops if it comes out shorter.

Known and accepted: where a switched-off or removed station didn't touch the pushed piece itself, clicking there follows a few ms after the picture, as it does for neighbours of any push today.

## Landing 2: a planned track inside a built piece
Add a track beside a built one, then plan a station that pushes them: that planned track shows twice too, for moves as well as held stations [R, plan check]. After landing 1, about 60 min, its own run.
- `planned` works by piece, so here the rails are put together track by track in `drawnRailsNow` and `putRails`: planned tracks (`a.planned_tracks_of`) from the new rows, built ones as stored. `edges_info_of` doesn't name them.
- The overlay then leaves out the planned tracks of such a piece, so nothing is drawn twice on the same spot and a switched-off move keeps its look.
- If this needs a new path beside `planned`, stop and report.

## Landing 3: the planned station's own box
Added 12-28 from landing 1's pictures (`scratch/t8179/after.png` against `after_construct.png`): the tracks are where Construct lays them, but the planned station's box is still drawn for the old place of its tracks. In the picture the box spans 506 to
571 px and Construct's 492 to 584, so the upper planned track runs outside its own station. Master does the same (`before.png`); landing 1 only makes it easier to see.
- **Cause** [R]: `held_rails_rows` sends rails only. A pending move also sends its stations' boxes (`move_plan_rows`' anchors: slot offsets and platform way, read inside the sketch), which `buildMovePlanDraw#addStation` draws. A held station has none, so
  the map draws its box from the stored network.
- **Rule**: the same as for track. What isn't built is drawn only where Construct will lay it; a built station keeps its box and shows the new one over it.
- **Sim**: inside the sketch it already makes, `held_rails_rows` adds each active member station's anchor record. One function writes that record for both callers; don't copy it.
- **App**: `heldRows` keeps the records with the rails. An unbuilt station's offsets and line replace the stored ones where its row is read (`station_platform_way`, `platformLines.ts`, and the slot offsets of the node row), so box, hover, click and
  arrows agree. A built station with planned sides goes to `addStation` as a moved one does. [I]: that the node row is the one place every reader takes the offsets from. If it isn't, stop and report the readers.
- A switched-off station isn't held, so its box goes back to the stored place, as its tracks do (`after_off.png`).
- Check: the same scene. The box and its platform lie as in `after_construct.png`, to 1 px; then off, undo and Construct; click the box at its new edge. One Rust test: the record of a held station equals the station's own after Construct.
- About 75 min, after landing 2 (same functions). Production files: trainworld/sim/src/track/wasm/move_plan.rs#held_rails_rows#move_plan_rows, trainworld/app/src/workers/clockMain.ts#readPlan, trainworld/app/src/workers/platformLines.ts#*,
  trainworld/app/src/workers/clockSnapshot.ts#*, trainworld/app/src/map/movePlan.ts#buildMovePlanDraw#parseHeldRails

## Check
- Clicking and snapping follow by themselves, since the click map reads the same rails [I]: point at the planned double at its new place, and draw a track off its end.
- Test: there is none for `buildMovePlanDraw` or `readPlan`, so one new one, its comment naming R37 (`docs/track-rules.md`): a held station over an unbuilt and a built piece; the unbuilt one's rails come from the held rows and it isn't in the overlay, the built one is in both.
- `play.mjs` with a screenshot of her case before and after: a built double with a line, a planned double beside it, a station on the planned one. Two planned tracks, not four, and the built ones with their new place. If four don't show on master in 2 runs, stop and report the shape you need. Then switch the station off,
  undo it, and construct it: a screenshot each.
- Edit time: `held_rails_rows` is asked as often as now, for the same pieces. If the patch path adds a read, show that an edit with no held station near costs nothing more (`edit-work.mjs`).

Size: landing 1 about 75 min, Gemini Neon. Changelog: "fixed planned track showing twice when a planned station moves it".

Production files: trainworld/app/src/workers/clockMain.ts#readPlan#drawnRailsNow, trainworld/app/src/workers/clockPatch.ts#*, trainworld/app/src/workers/clockSnapshot.ts#*, trainworld/app/src/map/movePlan.ts#buildMovePlanDraw#parseHeldRails

VERDICT: simplest
derived state: `heldRows` in the worker, refreshed in `readPlan`, so an edit doesn't ask every held station again
visible: as asked
goals: none further away
