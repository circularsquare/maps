**Faults**

1. **New: sliding a built station paints its whole piece of track as blueprint.**
   - `sim/src/track/wasm/move_plan.rs:57` adds the piece under each slid station to `drawn`. That set decides which lines are read again, but it is also what `move_plan_rows` packs as rails (`:708`).
   - `app/src/map/movePlan.ts:231-243` strokes every built piece in `plan.rails` as blueprint (`built: false`). It never checks whether the rails moved, and nothing after it does.
   - *What a player sees:* slide a terminus 300 m along straight track. All the built track on that piece, possibly kilometres, gets blueprint track drawn over it, though only the station moves. Dragging a planned branch's joint along unmoved track does the same.
   - On master, and in the last diff, such a piece was in the set only if the station pushed its tracks. The last review's own suggested mend causes this.
   - *Mend:* keep two sets in `HeldMoved`: pieces whose rails change (packed as rails), and those plus the slid stations' pieces (for `lines_over` and the hover). In `waiting_line_to_sliding_station`, also assert that the rails part is empty. That test passes today because it reads only the lines.

**Checks**

1. **The two earlier faults are gone.**
   - Planned slot: `readPlan` (`clockMain.ts:404-411`) swaps in only the planned slots, each by its own read's order, and the overlay skips those slots for moves and pushes. It is drawn once, at the new place. The test covers a push, a move, and both.
   - Slid station: rows and hover both follow it, and the test compares the rows with Construct. The mend brings the fault above.
2. **The scene change hides no fault in this work.**
   - T-7546's own asserts are untouched, and every assert from the last diff is still there. Two are stricter (the hover must have rows), and two are new (a nonempty path, and offsets that really change).
   - If both layouts had [2, -2] m, as the note says, today's line was already right and there was nothing to redraw. I ran nothing, so those figures are the note's.
   - **The note's reason doesn't match the code.** It says the solver takes the middle of the outermost faced tracks, Other included. But `lanes_around_in` (`lanes.rs:252`) ends a row at a gap over 8.5 m (`corridor.rs:12`) unless the pieces share a bundle. Other is 28 m from Mid's tracks, and I found nothing in this scene that bundles them.
   - So why joining at +40 m stopped the push is unexplained. The diff doesn't change the solver, so I don't count it. Correct `notes/T-8183.md` and the comment at `move_plan_tests.rs:305`, and give the question its own task: a player might get an island that doesn't push the track beside a joined station.
3. **Work: nothing added without moved track.** `readPlan` returns before the new reads, `dry_click` checks for an empty plan first, and `plannedTracks` is the old loop moved out. With a move waiting, an edit adds one read of planned tracks, plus one rail read if there are any.
4. **Leftovers:** no prints or dead code (`pushed` is still used at `clickMap.ts:116`). "Before rerun 1" and "Before rerun 2" in `notes/T-8183.md` are a diary, and the first still says "this diagnostic run prints". Cut them to one line on the scene.

VERDICT: FIX 1
