# T-8181 plan: a cable runs straight between its towers and stations, and the towers' blocks get slimmer

**Parts 3 and 4 were checked again on 12-28 (notes/T-8182-check.md, Check 2, pass with four fixes): its item 6 is part of this plan.**

New modes planning session, 12-28, from reading the cable builder's tree (`.tw-trees/t7883b`) and `towers.png`. Nothing was run. [R] = read in
the code, [I] = inferred, check first. Simulation paths are under `sim/src/track/`.

**Anita, 12-28:** "for cable car looks, i see the line bends a little befoe and after the like main towers. i'd prefer if they were perfectly
straight until they reached a waypoint or station, as thatshow cables work. still rounded caps ofc."
And: "also i think the cable car like gray blocks are too thick. they dont have to be much thicker than the wire. conceptually theyre juts the
little guide things on the wire."
And, on the first sketch: "i think the issue is that we're drawing them relative to the circle tower when really they should be relative to the wire.
cuz they sit on the wire. so like ideally the wire goes to the center of the endpoint of the block, you know? so like the blocks distance from the
circle can change a bit depending on the angle."

## Cause [R]
A cable is laid by the track tool's rule: leave along the last heading, turn on the target speed's radius until facing the click, then run
straight to it (`wasm/stroke.rs` `tangent_arc`). At a cabin's 21.6 km/h that radius is 33 m, and the kind's smallest is the busway's 12 m. So a
cable curves for 9 m after a 30 degree tower and 33 m or more after a right angle, and the tower stands in the middle of the curve.

## The one rule
**A cable turns only at a tower or a station's end: every corner of it is laid on 3 m, whatever the target speed.** Its two
ropes are 2 m either side of the middle, so the inner one turns on 1 m and the outer on 5. A corner is over within 1 m of the tower at 30
degrees and 3 m at a right angle. No new kind of joint and no new edit: the pieces, undo, the ghost and Shift work as they do.

## What changes
1. `params.rs`, the cable's row: `min_radius` 2.5 (12 now), and a new column, the radius its corners are laid on: 3. The half metre between them is for rounding:
   places are kept to the millimetre, which moves a slight corner's radius by a few percent, and a corner a hair under the smallest is refused
   (`geom.rs` `at_least`, 1e-6 m of slack) [R]. `BUSWAY_MIN_RADIUS` stays the busway's.
2. **The radius a corner is laid for** is worked out in several places as "the target speed's radius, never under the kind's smallest". It becomes one
   method on the kind, `lay_radius(aim)`: the column's radius where the kind has one, else today's rule. Callers [R]: `edit_cap` and `design_corners`
   (`stroke.rs`, reshape and node drags), the route's `cap` (`wasm/route.rs:981`; keep its `.max(r_min)`, `r_min` is under 3 for a cable), `trace_kind` (`wasm/draw.rs:635`), the ghost (`ghost_tangent`, `stroke.rs:813`), the lead-in shapes in
   `wasm/beside.rs:164, 211, 227`. Never a test on the cable by name.
3. **The wire is drawn through every point of its corner.** The map drops points closer than 8 m to the last one kept (`MIN_SEG_M`), which would cut a
   corner this small across. A cable's strokes keep them all (bare track, its casing and lines on it), so the wires turn as the cabins do and the
   blocks can follow the same path. A corner has 2 to 9 points, on cable pieces only.
4. **The towers' blocks are short thicker stretches of the wires** (`M_TOWER`). A block follows its own wire through the corner, so the wire always enters the
   middle of each of its ends; it no longer hangs on the tower's cross axis.
   - `cable_towers` returns two more numbers a tower: half the turn of the bend it stands in (rad, signed) and that bend's radius (m), 0 and any for a
     straight one. For a bend of several corners, the corner the tower stands on. `networkMarks.ts` carries them, `MARK_STRIDE` becomes 8 (0 for
     other marks), and `gradeMarks.ts` reads them as one more attribute.
   - The shader, with x along the mean heading (folded), y toward the outside of the bend, h the half turn, r the radius in px, o = plus and minus half the
     spacing, R = r + o: within the angle h of the bend's axis, seen from its centre (0, -r), the distance to the wire is |p| - R and the length along it
     angle x R; past it, the wire is straight: distance `x sin h + (y + r) cos h - R`, length `x cos h - (y + r) sin h + R h`. A block is where the length is under
     its half length and the distance under its half width, rounded. A straight tower (h = 0) has only the second branch, with r = 0.
     It is `wire()` in the sketch's script.
   - Sizes in shares of `track`: half width 0.25 (0.5 now), half length `min(0.4 * track, 0.28 * u_tower.x)` (0.85 now), rounding 0.08; so 1.7 times the bare wire,
     1.3 times a line on it. The dot shrinks with them: `max(0.24 * track, 0.1 * u_tower.x)`. The bar runs from wire to wire through the dot as now. Colors, fade
     and `markRadius` stay (everything is inside the same quad).
   - Sketch: `artifacts/trainworld/scratch/t7581/cable/cable-towers-2.png`, made by `blocks.py`. Anita on it, 12-28: "ok yeah that looks fine."
5. Nothing else: `cable_towers` already puts one tower at the bend by a click (any corner within 40 m of it) [R], and it now stands on the click.

**Cabins** take the corner as every vehicle takes a bend, by its radius: 6.5 km/h at 3 m, so about 3 s lost at each bent tower, none at a straight one
(21.6 km/h at 33 m today). Kept: no exception for one kind, and a real cable that turns has a slow wheelhouse there. A corner of a degree or
two costs the same 3 s [I]; if a cable clicked nearly straight shows that, say so in the report.

**Check first, before anything else:** change 1 and 2, then one picture with clicks straight on, 5, 30, 90 and 150 degrees off, and one closing on a
station that faces another way, at zoom 14, 16 and 18, with and without a line. Each stretch between towers is straight; the ropes meet at the
tower with no notch; the wire enters the middle of each block's ends at every angle; the blocks don't vanish at zoom 14; the ghost shows the same shape before the click. If a corner is refused or a rope crosses the other, stop and report.

## Readers of the smallest radius (grep, 12-28)
`validate.rs` 285, 289, 313 (refuses tighter; the inner rope's rule is satisfied at a standard double's spacing), `addtrack.rs`, `lateral.rs`, `xo_room.rs`,
`shunt.rs`, `throat.rs`, `loops.rs`, `flyover.rs`, `passloop`, `spread.rs`: crossovers, spreads, loops and passing tracks, none of which a cable can have.
The app: `issues.ts:41` names the smallest radius in its refusal, from the generated `trackSpecs.ts`: say in the report how 2.5 m reads.

## Old games
**A cable already laid in a save on 8800 loads and runs as before and keeps its
curves** [R]: a corner's place is saved, and its radius too where the tool set one, so nothing is laid again on load, and 2.5 m as the smallest refuses nothing
that 12 m allowed. Dragging one of its towers or corners keeps the old curve too (`design_corners` never narrows a corner that had a wider one). To get
it straight, delete it and draw it again. No conversion: only Anita's own test cables have the curves. The new blocks show on old
cables at once and follow their wide curves too.

## Tests
- The cable row's two radii in `params.rs` and the app's table (generated).
- `t7883_what_a_cable_refuses` (`wasm/edit_table_tests.rs`): one more allowed row, a cable with a 3 m corner. This loosens R108's refusal for the cable (12 m
  was a guess), **approved by this plan**.
- Extend `t7883_cabins_go_round_at_both_ends` (`wasm/tests/fleet_tests.rs`, R115), no new test: a cable drawn by clicks at 0, 30, 90 and 150 degrees; past 5 m
  from each tower every point is within 0.05 m of the straight between them; the same after a node drag; at target speeds of 21.6 and 160
  km/h; none refused at 0.2, 1 and 3 degrees, away from the equator with `scaled` on. `cable_towers`' new numbers for one straight and one bent tower.
- `gradeMarks.test.ts`: the new attribute, `MARK_STRIDE` 8.
- Any other expected value that changes is asked about first.

## Done when
Budget row: Trip figures, sim, plus the pictures above from one game run; no benchmarks. `agent_cargo.py test --full`; `agent_cargo.py test write_track_specs --ignored`;
`agent_cargo.py wasm`; `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app src/map/gradeMarks.test.ts`;
`node trainworld/checks/gates.mjs --change feature`.

## Docs
`docs/track-and-service.md`, "The segment's shape": a cable's corners are always laid on 3 m, whatever the target speed. `docs/ui-map.md` 140-146: the rule on
bends within 40 m stays true; "The thicker parts on the cables" gains: they follow the cable round its bend. Changelog: cable cars are new in 0.6, no line. No text a player reads.

## Production files
- trainworld/sim/src/track/params.rs#*
- trainworld/sim/src/track/wasm/stroke.rs#*
- trainworld/sim/src/track/wasm/route.rs#*
- trainworld/sim/src/track/wasm/draw.rs#*
- trainworld/sim/src/track/wasm/beside.rs#*
- trainworld/sim/src/track/wasm/snapshot.rs#*
- trainworld/sim/src/track/wasm/tests/fleet_tests.rs#*
- trainworld/sim/src/app_tables.rs#*
- trainworld/app/src/game/trackSpecs.ts#*
- trainworld/app/src/workers/clockMain.ts#*
- trainworld/app/src/map/trackStrokes.ts#*
- trainworld/app/src/map/networkEdges.ts#*
- trainworld/app/src/map/networkLines.ts#*
- trainworld/app/src/map/networkMarks.ts#*
- trainworld/app/src/map/markData.ts#*
- trainworld/app/src/map/gradeMarks.ts#*

**Order:** after T-7883 stage 4 is on master. T-8158 also edits the drawing tools' ramps: whichever is second rebases.

## Not checked
Whether anything else in the simulation takes a radius this small badly (a passage, a platform right after a corner). Close-in tram loops at 15 m are the
tightest track so far.

## The check's points (notes/T-8181-check.md), all taken
It read the version with one 3 m figure. Rounding: the two radii. The table row, the test under R115, the callers and full paths, the commands: above. Part 4's
way of drawing the blocks and the two numbers from `cable_towers` came after the check, on Anita's word.
