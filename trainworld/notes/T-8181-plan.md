# T-8181 plan: a cable runs straight between its towers and stations

New modes planning session, 12-28, from reading the cable builder's tree (`.tw-trees/t7883b`) and `towers.png`. Nothing was run. [R] = read in
the code, [I] = inferred, check first. Simulation paths are under `sim/src/track/`.

**Anita, 12-28:** "for cable car looks, i see the line bends a little befoe and after the like main towers. i'd prefer if they were perfectly
straight until they reached a waypoint or station, as thatshow cables work. still rounded caps ofc."

## Cause [R]
A cable is laid by the track tool's rule: leave along the last heading, turn on the target speed's radius until facing the click, then run
straight to it (`wasm/stroke.rs` `tangent_arc`). At a cabin's 21.6 km/h that radius is 33 m, and the kind's smallest is the busway's 12 m. So a
cable curves for 9 m after a 30 degree tower and 33 m or more after a right angle, and the tower stands in the middle of the curve.

## The one rule
**A cable turns only at a tower or a station's end: every corner of it is as tight as the kind allows, 3 m, whatever the target speed.** Its two
ropes are 2 m either side of the middle, so the inner one still turns on 1 m. At 3 m a corner is over within 1 m of the tower at 30 degrees and
3 m at a right angle, which the tower covers. No new kind of joint and no new edit: the pieces, undo, the ghost and Shift work as they do.

## What changes
1. `params.rs`, the cable's row: `min_radius` 3 (12 now). `BUSWAY_MIN_RADIUS` stays the busway's.
2. **The radius a corner is laid for** is worked out in several places as "the target speed's radius, never under the kind's smallest". It becomes one
   method on the kind, `lay_radius(aim)`: the kind's smallest for cable, else today's rule. Callers [R]: `edit_cap` and `design_corners`
   (`stroke.rs`, reshape and node drags), the route's `cap` (`route.rs:981`), the ghost (`ghost_tangent`, `stroke.rs:813`), the lead-in shapes in
   `beside.rs:164, 211, 227`. The kind says so with a column in its row (`sharp: true` for cable), never a test on the cable by name.
3. **The drawing.** The map drops points closer than 8 m to the last one kept (`MIN_SEG_M`), so a 2 to 5 m corner may lose its middle and be cut
   across, and the ropes, drawn 2 m off the middle, may leave a notch on the outside of a corner [I]. Look first (below). If it shows, keep
   the corner's own point for a cable's stroke, so both sides meet there on the shared axis with a round cap (hers: "still rounded caps").
4. Nothing else: `cable_towers` already puts one tower at the bend by a click (any corner within 40 m of it) [R], and it now stands on the click.

**Cabins** take the corner as every vehicle takes a bend, by its radius: 6.5 km/h at 3 m, so about 3 s lost at each bent tower, none at a straight one
(21.6 km/h at 33 m today). Kept: no exception for one kind, and a real cable that turns has a slow wheelhouse there. A corner of a degree or
two costs the same 3 s [I]; if a cable clicked nearly straight shows that, say so in the report.

**Check first, before anything else:** change 1 and 2, then one picture with clicks straight on, 5, 30, 90 and 150 degrees off, and one closing on a
station that faces another way, at zoom 14, 16 and 18, with and without a line. Each stretch between towers is straight; the ropes meet at the
tower with no notch; the ghost shows the same shape before the click. If a corner is refused or a rope crosses the other, stop and report.

## Readers of the smallest radius (grep, 12-28)
`validate.rs` 285, 289, 313 (refuses tighter; the inner rope's rule is satisfied at a standard double's spacing), `addtrack.rs`, `lateral.rs`, `xo_room.rs`,
`shunt.rs`, `throat.rs`, `loops.rs`, `flyover.rs`, `passloop`, `spread.rs`: crossovers, spreads, loops and passing tracks, none of which a cable can have.
The app: `issues.ts:41` names the radius in its refusal ("3 m"), from the generated `trackSpecs.ts`.

## Old games
None: cable cars aren't published, and don't publish them before this lands. A cable laid on 8800 before it keeps its curves until drawn again.

## Tests
- The cable row's smallest radius in `params.rs` and the app's table (generated).
- New: a cable drawn by clicks at 0, 30 and 90 degrees: past 5 m from each tower every point is within 0.05 m of the straight between them; the same
  after a node drag; at target speeds of 21.6 and 160 km/h.
- Any other expected value that changes is asked about first.

## Docs
`docs/track-and-service.md`, "The segment's shape": a cable's corners are always 3 m, whatever the target speed. `docs/ui-map.md`: "where the cable bends" stays
true. Changelog: cable cars are new in 0.6, no line. No text a player reads.

## Production files
`sim/src/track/params.rs`, `sim/src/track/wasm/stroke.rs`, `route.rs`, `beside.rs`, `sim/src/app_tables.rs` if the column is shown to the app,
`app/src/game/trackSpecs.ts` (generated); for change 3 `app/src/map/trackStrokes.ts`, `networkEdges.ts`, `networkLines.ts`.

**Order:** after T-7883 stage 4 is on master. T-8158 also edits the drawing tools' ramps: whichever is second rebases.

## Not checked
Whether anything else in the simulation takes a radius under 4 m badly (a passage, a platform right after a corner). Close-in tram loops at 15 m are the
tightest track so far.
