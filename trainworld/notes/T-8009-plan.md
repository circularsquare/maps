# T-8009: the target max speed has no upper limit

**Agreed while building (orchestrator, 12-27).** From the review's FIX 1: the guide circle and the end heading take their radius from the circle's centre to the preview's first point, not through the centre's latitude (map/curveCircle.ts `arcOnScreen`, with nodeDrag.ts, toolMarks.ts, trackDraw.ts and preview-strokes.mjs); a circle wider than 1,000,000 px isn't drawn. A refused preview that draws no track shows no guide circle: accepted, its refusal still says why. `DESIGN_GUARD_KMH` stands in params.rs.


Anita, 12-27 08:41: "random reauest, someone wants curve radius target to be settable no upper limit. we should do this".
In the game a player sets curves by the track tool's "Target max speed": the corner radius drawn is `design_radius(kmh)`. It stops at 320 km/h.

## The rule
The target max speed takes any number from 20 km/h up. A corner is as wide as the target asks for, or as wide as the track on both sides leaves room for.

## What a player sees
- Typing 500 or 1,000 in the target speed box stays 500 or 1,000 (today it jumps back to 320). Curves drawn, dragged or snapped after that are wider where there is room.
- The + and - steps stay as they are (20 to 320). From a typed 500, - goes to 320 and + is off, as at 320 today.
- Trains don't go faster: the track kind's own top speed still holds.
- Both today's game and the next rules. A saved setting over 320 is kept in the browser; an older build reads it as 320.
- The flyover target speed keeps its limit: she asked for curves, and a flyover's legs grow with it.

## Steps
1. `app/src/game/ui.ts` `clampDesign`: takes the maximum as an argument (one function, not two copies). The target speed's is 1,000,000 km/h, the flyover's stays 320. `ToolBar.tsx` `SpeedStepper` passes it on. A number that isn't finite falls back as today.
2. `sim/src/track/wasm/stroke.rs` `design_kmh`: the same 1,000,000 in place of 320. The flyover's own clamp in `draw.rs` `set_flyover_speed` stays; in `draw.rs` only `set_design_speed`'s comment changes.
3. Nothing for ramps or station spreads: `bridges.rs` `ramp_tries` already holds the target at the track kind's top speed, and spreads never read it (checked). Only the test proves it.

**Why 1,000,000 and not nothing:** its radius is 70 million km, straight on any map, so no player meets it as a limit. Without it a typed 1e200 overflows to infinity, and radii above about 1e12 m lose their digits in `geom.rs` `Piece::at_plane`. At 1,000,000 the radius (7.01e10 m) fits the save's format, and older builds load it with no upper clamp. Name the constant for what it is: a guard on the numbers.

## Checked by reading (T-8009-check.md)
Every reader of the radius ends at what the legs leave room for, with fixed loops and sample counts: corners, lead-ins, arcs, turn-ins beside track, real network and road snapping. Labels show the track kind's own limit. No row of `docs/track-rules.md` changes.

## Files other trees hold
T-7964 (drawn bridges) works in `stroke.rs` and `draw.rs`, T-8001 in `ToolBar.tsx` and `ui-building.md`, all in other functions. Start after T-8001; whichever of this and T-7964 lands second rebases.

## Test and run
Row: App logic plus Rust tests (`agent_cargo.py test --full`, plain and `--next`: drawing goes through it).
No new unrowed track test: extend `ramp_speed_tests.rs` `high_speed_track_at_320_gets_400_m_ramps_and_keeps_its_speed` or `bridge_tests.rs` `a_traced_line_keeps_its_wide_curves_at_a_high_design_speed`: with target 1,000, a corner with long legs is wider than with 320, one with short legs is the same as with 320, and the ramp beside it is the same as with 320.
One game run: type 1000 in the box, draw a corner with long legs, picture beside the same corner at 320, in your scratch folder.
Expected results that change: none.
Strings: none. Changelog (track): "target max speed can be set above 320 km/h, for wider curves".
Docs: the target speed's line in `docs/ui-building.md`, and "any speed from 20 to 320 km/h" in `docs/track-and-service.md`.
Size: about 40 lines, 45 minutes, Sonnet.

## Production files
- trainworld/app/src/game/ui.ts
- trainworld/app/src/ui/ToolBar.tsx
- trainworld/sim/src/track/wasm/stroke.rs#design_kmh
- trainworld/sim/src/track/wasm/draw.rs#set_design_speed
- trainworld/docs/ui-building.md
- trainworld/docs/track-and-service.md
