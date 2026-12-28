# T-8189: the first curve off a track has the design speed's radius (track lead, 12-28)

Checked 12-28 (`T-8189-check.md`, PASS WITH FIXES): its four fixes are worked in below. From reading master and plain geometry (`artifacts/trainworld/scratch/track-lead/e72.py`, `e75.py`). Nothing was run in the game.

**Rule.** Where drawn track leaves or meets track, the curve there has the design speed's radius whenever it fits. Where it doesn't fit, it is laid as today.
Track rows: R108, R36. No row changes. No track already laid moves.

## Cause
`lead_in_capped` (`wasm/stroke.rs`) puts a corner on the track's heading, `cap * tan(delta / 2)` from the end, `delta` being the angle seen from the end. The
curve really turns by the angle seen from the corner, which is wider, so its radius comes out under `cap`. The task says 6%. It depends on how near the click is:

| Turn | click 3 radii away | 5 | 10 | 40 |
|---|---|---|---|---|
| 20 degrees | 0.94 of the asked radius | 0.97 | 0.98 | 1.00 |
| 45 | 0.87 | 0.92 | 0.96 | 0.99 |
| 90 | 0.67 | 0.82 | 0.91 | 0.98 |

With track at both ends, each corner is aimed at the other end and not at the other corner. In some 19,000 random S curves where the full radius fits at both ends, over half came
out under 0.98 of it, a fifth under 0.9, the worst 0.64. At the smallest radius all of these are refused (R108), though the game offers that speed.

`tram_ends` (`wasm/stroke_fit.rs`) already met this and solves the same length in six rounds for its own case.

## The change
1. **`full_lead(D, delta, r) -> Option<f64>`** in `wasm/stroke.rs`: the leg whose curve has radius `r` once it turns to a point `D` away at angle `delta`. With
   `a = D cos(delta)`, `h = D sin(delta)`: `r*h / (a + sqrt(D*D - 2*r*h))`. None where the root or the divisor isn't positive: the point is inside the curve.
   (From `leg = r * tan(turn/2)` and `tan(turn/2) = (L2 - (a - leg)) / h`, `L2` the way from the corner to the point.)
2. **Room for rounding,** as `tangent_arc` has it (T-8144): the three lines that work out `more` become one helper both use.
3. **`end_leads` tries full leads first** and falls back to what it does now, unchanged. It gets the cap as an `Option`; `plan_crossover_across` passes None, so crossovers stay as they are.
   It also gets each end's own heading, never one read back from a rounded corner (0.001 rad off is 1 m on a long leg).
   - One lead, or corners between: `full_lead` toward the next point. It fits when the leg is no longer than what `geom::fit` gives that corner of the way on: all of it to an open end, half to
     another corner.
   - Two leads with nothing between: each aimed at the other's corner in turn, at most 12 rounds, until neither moves by half a millimetre. They fit when each leg is at most half the way
     between the corners. In 90,000 random cases this left 181 of 47,000 fitting pairs more than 0.01% short, and one pair as today though it would fit.
   - An end aimed at the other's corner because the other end lies straight ahead (T-4152) goes the same way: it is the two-lead case.
   The closures keep deciding whether an end gets a lead at all (`beside`, `keep`, no heading).
4. **`tram_ends`**: its loop becomes `full_lead` with `1.02 * r_min`.
5. **`tighten_leads` leaves a full lead alone.** It would pull it back by the room for rounding.
6. **Moving an end: the smallest radius counts before the corner is placed.** In `wasm/edits.rs` the cap comes from `edit_cap` (29 m at 20 km/h), and `design_corners` raises it to the piece's
   own smallest (31 m on four tracks) only after `end_leads` ran. Raise it with `min_centre_radius` where `cap` is made, as `route.rs` does. Without this the move is still refused.
`design_radii` then stores the cap, as it does for an arc since T-8144. The ghost and the laid track both come from `fit_stroke`, and moving a piece's end goes through `end_leads`, so
all three change together. `lead_in_capped`, `stretch_lone_lead` and the two `*_room` functions stay for what doesn't fit and for crossovers.

**Why not the exact length everywhere:** where the full curve doesn't fit, a longer leg takes room from the corner at the other end, and the tighter of the two gets up to 2.2 times tighter than today.

## What a player sees
In Corners mode, and when they move a track's end, the first curve is a little wider and starts the same way. It meets the speed they picked, and the lowest speed offered isn't refused for a curve
the game made. New track only. The corner itself moves by up to a few meters at 60 km/h, more at 160.

## Tests
- **Extend T-8144's sweep** to Corners mode and to moving an end: turns of 0.2 to 120 degrees, clicks 3 to 40 radii away, from an open end and between two tracks (S and U shapes); its
  track counts and kinds at the smallest radius, one wide design speed, and 160 km/h; unscaled and at 60 degrees north. Where the full curve fits: accepted, and its radius is the asked
  one. At 60 degrees north the wide speeds may be up to 0.3% under: the map scale is taken at the end and not at the curve's middle, nobody can tell, and only the smallest radius is ever refused. It must fail on master. Under a few seconds.
- **`stroke_direct_tests.rs`**, the S between parallel tracks: with `s >= cap` the least allowed goes from `0.75 * cap` to `0.99 * cap`, and the comment about 0.76 goes. Where `s < cap` it stays `0.8 * s`.
- Approved changes to other expected results: corner positions and radii of new drawn track, only where the first curve gets wider. **Stop and report** any that gets tighter, any crossover that
  moves, any track of a save that moves, or a drawing accepted today and refused after.
- One game run, on top of the budget row: at 20 km/h with four tracks, draw a corner off a track in Corners mode; then move the free end of a straight four-track piece that leaves a track
  (a piece that has its corner already doesn't come through `end_leads`). Both are accepted. If it doesn't work in 2 runs, stop and report. One screenshot.

Budget row: trip figures, sim (Rust tests). Docs: `track-and-service.md` "The design radius" (its lead-in sentence). One changelog item. Opus, 1 to 2 hours. No player text.

## Production files
sim/src/track/wasm/stroke.rs, sim/src/track/wasm/stroke_fit.rs, sim/src/track/wasm/edits.rs, sim/src/track/wasm/crossovers.rs, sim/src/track/wasm/stroke_direct_tests.rs, docs/track-and-service.md

VERDICT: simplest (one formula replaces a wrong estimate and a six-round loop; one place asks for it)
edit time: same (arithmetic only, at most 12 short rounds per drawn piece)
derived state: none
visible: new first curves a little wider
goals: none less true
