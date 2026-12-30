**Simplicity:** the model is right: one set from `in_move_layout`, with rails, lines, stations and hover derived from it. Both faults are kinds the set or its reader leaves out, so neither needs a new stage. I read code only and ran nothing.

**Faults**

1. **A planned track beside a built one (`plannedSlots`) is drawn twice while a move waits.**
   - `app/src/workers/clockMain.ts:405` (`readPlan`) skips every built piece. The added track on it therefore keeps its pre-move rail, from `rail_polylines_drawn` (`sim/src/track/wasm/polylines.rs:205`).
   - The overlay then draws all the piece's tracks at the new place. `app/src/map/movePlan.ts:238` leaves out planned slots only when `pushed`, and rails from the plan are added with `pushed` false (`movePlan.ts:212`).
   - *What a player sees:* add a second track to built track, then drag that track. The planned track shows at the old place and the new one, and a waiting line on it runs only at the new one.
   - On the dragged piece this is as on master. On a neighbour it is **new**: `held.rs:139` now puts re-pushed pieces in the plan's rails, where master took them from the held overlay with the planned slots left out.
   - *Mend:* on built pieces, `readPlan` takes the plan's rail for the planned slots, and the overlay leaves those slots out whatever the source.

2. **A built station slid along its track changes no piece, so waiting lines that end there are missed.**
   - Such a plan has only `anchors` (`move_plan_tests.rs:963` has one). `move_plan.rs:54-55` builds the set from `plan.edges` and pushes. If the station pushes nothing (side platforms on a double, say), the set is empty.
   - `lines_over` (`move_plan.rs:709`) then finds no line, and the hover test (`click_path.rs:83`) falls back to today's layout.
   - A line's end is cut at the station's middle and runs on by half a platform (`shunt.rs:514`, `polylines.rs:285`), so its rows do change.
   - *What a player sees:* plan a line ending at a built terminus, then slide the terminus 300 m. The line still ends at the old place, the preview agrees with that, and Construct moves the end.
   - *Mend:* in `in_move_layout`, add the piece of each `plan.anchors` entry (`place_on_piece`) to `drawn`. Rows and hover both follow.

**Checks**

1. **One set: yes, but for the two faults.** Rails, lines, unbuilt stations, joined stop nodes, new sides and the hover all read `HeldMoved`. Labels, stop targets and planned crossover markers follow from the placed rows and points. Two things still work from today's track: flat-crossing marks (`wasm/kept.rs:1621`) and cable towers (`wasm/snapshot.rs:283`). Those of a planned branch or cable stay at the old place. That is as on master and outside this design, so I don't count it; it is worth its own task.
2. **Third cause: gone in general.** `stations_about` is asked before the move around the plan's pieces, and after it around the whole set. Losing and gaining a neighbour are both covered, built or not. Its search reach (16 track widths) is well past the 16 m that `station_beside` looks. A finished built station gets no second box, as decided.
3. **No move waiting: as on master.** `readPlan`, `nodesAsPlanned`, `dry_click` and the new `boxChanges` test are all skipped. One difference: `rows_after` now also builds the hovered line's service inside Construct's layout when a push waits. That layout only shifts track sideways, so I expect no visible change, but no test pins it.
4. **Construct gives what was shown,** but for the two faults. Undo, Discard and a second move mark the ids that left the plan as stale, so old places go. A load clears all the kept maps (`clockMain.ts:138-145`), and reading leaves the save unchanged (tested). A move group switched off is still drawn moved, though Construct all leaves it out; planned track already does this on master.
5. **Tests: most kinds are shown against Construct.** Covered: a line on the branch, a line on a released neighbour, an unbuilt station, a joined pair, new sides, and hover equal to rows. Missing:
   - both faults: a slide alone, and a planned slot on a built piece under a move (`clickMap.test.ts:58` has it only for a push);
   - a platform that **gains** a neighbour (only the loss is tested);
   - `readPlan` and `lineLists` in the worker, which only the game run covers.
6. **What could go: little.** `MovePlanView.lines` is parsed on the page too, but only the worker reads it. The "Landing 2 review" and "Design round" parts of `notes/T-8183.md` overlap and could be one.

VERDICT: FIX 2
