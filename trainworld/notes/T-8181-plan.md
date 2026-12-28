# T-8181 plan: a cable runs straight between its towers and stations, and the towers' blocks get slimmer

New modes planning session, 12-28, from reading the cable builder's tree (`.tw-trees/t7883b`) and `towers.png`. Nothing was run. [R] = read in
the code, [I] = inferred, check first. Simulation paths are under `sim/src/track/`.

**Anita, 12-28:** "for cable car looks, i see the line bends a little befoe and after the like main towers. i'd prefer if they were perfectly
straight until they reached a waypoint or station, as thatshow cables work. still rounded caps ofc."
And: "also i think the cable car like gray blocks are too thick. they dont have to be much thicker than the wire. conceptually theyre juts the
little guide things on the wire."

## Cause [R]
A cable is laid by the track tool's rule: leave along the last heading, turn on the target speed's radius until facing the click, then run
straight to it (`wasm/stroke.rs` `tangent_arc`). At a cabin's 21.6 km/h that radius is 33 m, and the kind's smallest is the busway's 12 m. So a
cable curves for 9 m after a 30 degree tower and 33 m or more after a right angle, and the tower stands in the middle of the curve.

## The one rule
**A cable turns only at a tower or a station's end: every corner of it is laid on 4 m, whatever the target speed.** Its two
ropes are 2 m either side of the middle, so the inner one turns on 2 m. A corner is over within about 1 m of the tower at 30 degrees and
4 m at a right angle. No new kind of joint and no new edit: the pieces, undo, the ghost and Shift work as they do.

## What changes
1. `params.rs`, the cable's row: `min_radius` 3 (12 now), and a new column, the radius its corners are laid on: 4. The metre between them is for rounding:
   places are kept to the millimetre, which moves a slight corner's radius by a few percent, and a corner a hair under the smallest is refused
   (`geom.rs` `at_least`, 1e-6 m of slack) [R]. `BUSWAY_MIN_RADIUS` stays the busway's.
2. **The radius a corner is laid for** is worked out in several places as "the target speed's radius, never under the kind's smallest". It becomes one
   method on the kind, `lay_radius(aim)`: the column's radius where the kind has one, else today's rule. Callers [R]: `edit_cap` and `design_corners`
   (`stroke.rs`, reshape and node drags), the route's `cap` (`route.rs:981`), the ghost (`ghost_tangent`, `stroke.rs:813`), the lead-in shapes in
   `beside.rs:164, 211, 227`. Never a test on the cable by name.
3. **The drawing.** The map drops points closer than 8 m to the last one kept (`MIN_SEG_M`), so a 2 to 6 m corner may lose its middle and be cut
   across, and the ropes, drawn 2 m off the middle, may leave a notch on the outside of a corner [I]. Look first (below). If it shows, keep
   the corner's own point for a cable's stroke, so both sides meet there on the shared axis with a round cap (hers: "still rounded caps").
4. **The towers' blocks** (`app/src/map/gradeMarks.ts`, the `M_TOWER` part of the fragment shader). Now a block is a whole track wide across the wire,
   over three times the wire, and 1.7 long. New, in shares of `track`: half length `min(0.32 * track, 0.2 * u_tower.x)`, half width 0.17, rounding 0.08, so
   half a track wide and 0.8 long: 1.7 times the bare wire, 1.3 times a line on it. The dot shrinks with them: `max(0.24 * track, 0.1 * u_tower.x)`. The bar, the
   colors, the fade and `markRadius` stay (the blocks only get smaller inside the same quad).
   Sketch, now against planned: `artifacts/trainworld/scratch/t7581/cable/cable-towers-1.png` (`towers.py`; my shares, to be judged in the game).
5. Nothing else: `cable_towers` already puts one tower at the bend by a click (any corner within 40 m of it) [R], and it now stands on the click.

**Cabins** take the corner as every vehicle takes a bend, by its radius: 7.5 km/h at 4 m, so about 3 s lost at each bent tower, none at a straight one
(21.6 km/h at 33 m today). Kept: no exception for one kind, and a real cable that turns has a slow wheelhouse there. A corner of a degree or
two costs the same 3 s [I]; if a cable clicked nearly straight shows that, say so in the report.

**Check first, before anything else:** change 1 and 2, then one picture with clicks straight on, 5, 30, 90 and 150 degrees off, and one closing on a
station that faces another way, at zoom 14, 16 and 18, with and without a line. Each stretch between towers is straight; the ropes meet at the
tower with no notch; the blocks read as small guides on the wire and don't vanish at zoom 14; the ghost shows the same shape before the click. If a corner is refused or a rope crosses the other, stop and report.

## Readers of the smallest radius (grep, 12-28)
`validate.rs` 285, 289, 313 (refuses tighter; the inner rope's rule is satisfied at a standard double's spacing), `addtrack.rs`, `lateral.rs`, `xo_room.rs`,
`shunt.rs`, `throat.rs`, `loops.rs`, `flyover.rs`, `passloop`, `spread.rs`: crossovers, spreads, loops and passing tracks, none of which a cable can have.
The app: `issues.ts:41` names the radius in its refusal ("3 m"), from the generated `trackSpecs.ts`.

## Old games
Cable cars aren't published, and don't publish them before this lands. **A cable already laid in a save on 8800 loads and runs as before and keeps its
curves** [R]: a corner's place is saved, and its radius too where the tool set one, so nothing is laid again on load, and 3 m as the smallest refuses nothing
that 12 m allowed. Dragging one of its towers or corners keeps the old curve too (`design_corners` never narrows a corner that had a wider one). To get
it straight, delete it and draw it again. No conversion: only Anita's own test cables have the curves. The slimmer blocks show on old cables at once.

## Tests
- The cable row's two radii in `params.rs` and the app's table (generated).
- New: a cable drawn by clicks at 0, 30 and 90 degrees: past 5 m from each tower every point is within 0.05 m of the straight between them; the same
  after a node drag; at target speeds of 21.6 and 160 km/h; and none is refused at 0.2, 1 and 3 degrees.
- Any other expected value that changes is asked about first.

## Docs
`docs/track-and-service.md`, "The segment's shape": a cable's corners are always laid on 4 m, whatever the target speed. `docs/ui-map.md`: "where the cable bends" stays
true. Changelog: cable cars are new in 0.6, no line. No text a player reads.

## Production files
`sim/src/track/params.rs`, `sim/src/track/wasm/stroke.rs`, `route.rs`, `beside.rs`, `sim/src/app_tables.rs` if the column is shown to the app,
`app/src/game/trackSpecs.ts` (generated); for change 3 `app/src/map/trackStrokes.ts`, `networkEdges.ts`, `networkLines.ts`; for change 4
`app/src/map/gradeMarks.ts`.

**Order:** after T-7883 stage 4 is on master. T-8158 also edits the drawing tools' ramps: whichever is second rebases.

## Not checked
Whether anything else in the simulation takes a radius this small badly (a passage, a platform right after a corner). Close-in tram loops at 15 m are the
tightest track so far.
