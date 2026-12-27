# T-8009: the target max speed has no upper limit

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
1. `app/src/game/ui.ts`: the target speed's clamp loses its upper end; the flyover's keeps it (one function with the maximum as an argument, not two copies). A number that isn't finite falls back as today.
2. `sim/src/track/wasm/stroke.rs` `design_kmh`: no upper clamp for the drawing tool, node and corner drags, and previews. The flyover's own clamp in `draw.rs` `set_flyover_speed` stays.
3. **Ramps and station spreads don't grow with it.** `route_kmh` also sizes the ramps drawn (R114): a ramp is laid for the smaller of the target and 320, as today's largest. Find every reader of the target speed and say for each whether it means the corner radius (no limit) or a length along the track (held at 320).
4. Large numbers stay sane: a radius that is far larger than any leg must end as the leg's own limit, with no overflow, no endless loop over samples and no slower search. Real network snapping (`realSnap.ts` sends the target too) is one of the readers.

## Traps
- `DESIGN_SPEEDS` has two copies: the app's steps and the sim's four; the sim's last one is used as the maximum in more than one place.
- A saved piece keeps its corners' radii as drawn: check that a radius over 7,000 m fits the save's format, and what an older build does with it.
- The speed label under a drawn curve shows the kind's limit, not 500.

## Test and run
Row: App logic plus Rust tests (`agent_cargo.py test --full`, plain and `--next`: drawing goes through it).
One Rust test: with target 1,000, a corner with long legs is wider than with 320, one with short legs is the same as with 320, and the ramp beside it is the same as with 320.
One game run: type 1000 in the box, draw a corner with long legs, picture beside the same corner at 320, in your scratch folder.
Expected results that change: none.
Strings: none. Changelog (track): "target max speed can be set above 320 km/h, for wider curves".
Docs: the target speed's line in `docs/ui-building.md`.
Size: about 40 lines, 45 minutes, Sonnet.

## Production files
- trainworld/app/src/game/ui.ts
- trainworld/app/src/ui/ToolBar.tsx
- trainworld/sim/src/track/wasm/stroke.rs
- trainworld/sim/src/track/wasm/draw.rs
- trainworld/docs/ui-building.md
