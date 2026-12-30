# T-5987 plan: a bus on a rail line's street drawn beside it

**Call made mid-build, 12-30 02:08 (orchestrator, to t5987):** The fault you found in your own new code (thin.ts:314, the entry-side vote's sign) is yours to mend: fix it and go on, no need to stop for a failing test of new code when the test is right. Then the rest of the planned fixtures, among them: a bus that comes and leaves on one side doesn't cross the rail; a short unmoved jog doesn't switch sides; a short shared stretch stays as today. If you can read a rule twice in thin.ts, take one out: 166 new lines is the most this look should cost. Then typecheck, gates and the one New York schematic picture from the plan (before and after of the same view if it costs no second game), saved in artifacts/trainworld/scratch/t5987/. No cores within ten minutes: Code written, with the commands under Left.

**Call made mid-build, 12-30 02:25 (orchestrator, to t5987):** The picture is right. Review trainworld/notes/T-5987-review.md in the main folder, FIX 4, all in thin.ts: (1) the straightness test 1e-7 is absolute, fitOcti and joinStraight use 1e-9 * L: use the same scaled test, from one place; (2) an out and back bus: at a U-turn the second stretch overwrites the first one's end, so the bus could cut across the rail: both sides of the fold take one side, or the fold has two points; (3) a loop route starts and ends at one point: treat it as closed, no gap at its terminus; (4) a jog that collapses to nothing between two directions leaves the corner out in rounded: drop the zero piece before rounding. Read each first: where the review is wrong, say why instead. One test for each that holds, no more; if one general form of the join covers (2) and (3) (a list of legs, closed or not, each joined to the next), prefer it to two special cases. Typecheck, thin tests, gates, no second game run unless the New York drawing changes.

**Worth building:** yes. It adds one function in one file, plus a small change to a helper. Nothing was run. Pitch = the spacing between neighbouring rail lines.

**How rail lines do it.** Lines between the same stations form a piece with one slot per line, a pitch apart (`layout.ts` `Piece.strokes`; `draw.ts` `drawing`, `offsetKeep`). Pieces drawn over each other are pushed apart by `besideShifts` and `apart`.
**Can buses join in?** Only by entering the layout, which "Redraw with buses" (`busGraph.ts` `mergeBuses`) already does, and it moves the rail. `busGraph` itself is only for buses with no rail near.
**Cause.** Since T-5647, `railMap` puts a bus on the middle of the rail hop, and rail paints over it. An offset inside `railMap` fails: it also moves buses a block away, some of them onto the rail.
**The model.** Once a bus is fitted, any straight run lying along drawn rail moves sideways to the nearest clear place. It reads the finished drawing and stores nothing.

## Steps
1. `thin.ts`, new `besideRail(fit, legs, pitch)`, called in `thinLines` after the stubs, for buses only (ferries skipped).
   - **Legs:** straight stretches of `d.ribbons` over a pitch long, at 0, 45 or 90 degrees, grouped by direction, built once per call. These are the lines as drawn, so shifted pieces and stubs are included.
   - **Blocked:** `LANE` either side of each leg, for legs that run beside the bus for over a pitch. Touching strips merge, so a rail bundle is one strip. `LANE` = 0.5 + (`THIN.stopR` + `THIN.stopOutline`) × `STROKE_SHARE`, about 0.89 pitch: a bus stop's dot just clears the rail's casing.
   - **Side:** consecutive moved runs keep one side round corners, whichever needs less total movement. Within half a pitch, it is the right-hand side going from the stretch's west end (south end if level). A U-turn starts a new stretch.
   - **Joining up:** neighbouring runs are extended or cut to where they meet. If a run would turn back on itself, or needs over 6 pitches, that stretch stays as today.
2. `borders.ts` `rounded`: the radius may be a function of the corner. Bends with the bus inside the rail's curve use the rail's radius (`RADIUS_W` strokes, exported from `draw.ts`), or the rail's wider curve would cover the bus. All others keep 2 pitches.
3. `thin.ts`, stop dots: on a moved bus, a stop at a station gets the usual white dot if the bus no longer touches that station's pill (`pillSize`).
4. `docs/ui-diagram.md` "Buses and ferries": add the rule. Changelog through `tools/changelog.py`: "Buses on the same street as a rail line are drawn beside it in the schematic."

## What a player sees
- **Along the street:** a thin bus line next to the rail, with a small gap. It can now be hovered and clicked at normal zoom.
- **Stops:** the bus runs straight past without dipping in. It touches a normal pill's edge; at a small local stop, or with an express line between, it gets its own dot.
- **Corners:** it follows the rail round on the same side.
- **Joining and leaving:** the side street's run meets the moved run. If it leaves on the far side it passes under the rail, like any crossing. A straight run moves whole, so there is no kink where the rail ends.
- **Several buses on one street:** one shared place, the last drawn on top, as on streets without rail. "Redraw with buses" is the way to separate them.
- **Bus-heavy networks:** the bus band is never wider than one bus, so it can't outgrow the rail.
- **Nothing else moves:** rail, stations, names, water, borders and ferries are finished before this and only read. A saved picture's frame may grow by the bus's shift.

## What can go wrong
- Two buses sharing only part of a street may take opposite sides. Both stay visible.
- Between tightly packed rail bundles a bus moves to the outside of them all, or stays under past 6 pitches.
- A station name beside the line can cover a bit of the bus (names already may).
- At 2x line width the rail covers about half of the bus. Far out, rail and bus blur together as rail lines do.

## Tests
- New `app/src/diagram/thin.test.ts`, on hand-made drawings: `bus on one rail line sits LANE away`, `bus on a four-line bundle clears its edge`, `same side round a corner`, `both drawing directions give the same side`, `side street meets the moved run`, `bus away from rail is unchanged`, `ferry is unchanged`, `local stop gets a dot`, `fold leaves the bus as it was`.
- **Budget row: App logic**: typecheck + 1 game run, no benchmarks. With `checks/play.mjs`, in a new New York game: a rail line up 6th Avenue with a turn, two buses along it, one joining from a side street, one crossing. One schematic screenshot.

## After the check (this wins over the steps)
notes/T-5987-check.md.
1. **Legs** come from the straight pieces of `d.lines[i].cmds`, with coinciding ones kept once, sorted per direction by their sideways position; a bus run looks only at those within 6 pitches. 300 bus lines on 300 rail lines must stay a few milliseconds.
2. **Which side:** first the side with less movement, then the side its neighbouring unmoved runs lie on, so that a bus that comes and leaves on one side doesn't cross the rail twice; the compass rule only when neither decides.
3. **When it moves:** only if the run shares more street with the rail than it would move sideways. Anything shorter stays as today, and a short unmoved jog between two moved runs doesn't end the stretch: both keep one side.
4. Moving past a second bundle may cross that bundle on the way in and out: accepted.
5. The shared diagram carries no buses at all today: unchanged. Changelog: `--area schematic`. The test file's top names docs/ui-diagram.md "Buses and ferries".

## Production files
trainworld/app/src/diagram/thin.ts
trainworld/app/src/diagram/borders.ts
trainworld/app/src/diagram/draw.ts
trainworld/docs/ui-diagram.md
trainworld/changelog/next.json

VERDICT: simplest
