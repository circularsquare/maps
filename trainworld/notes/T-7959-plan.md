# T-7959: track stores where its ramps are

Track lead, 12-26. **A design, not ready to build**: section 5 has to be answered first. Anita, 12-26: "maybe we should store where the ramp is? that does seem potentially more honest to me."

## 1. The fault

A piece of track stores its corners, each with a level. Where a ramp lies is worked out from them each time (`geom.rs` `vertical`: centred between two corners of different levels). So whatever adds, drops or moves a corner moves the ramp, and three places work around that:

- **Cuts put it back.** `net/paths.rs` `cut_vertices` compares heights before and after, and `bridge::hold_ramps` looks for corners that lay the ramp where it was. It often finds none on a curve (T-7950: up to 32 m of slide on her Edinburgh line).
- **Joins give up.** `world/join.rs` `heights_kept` refuses to join pieces whose ramp would shift, and leaves the piece shorter. So a station or crossover there can lack room the player can see.
- **Bridges add corners.** `bridge.rs` `build` and `slice` cut a curve into arcs only to have corners where a ramp should start and end. Those extra corners are what later cuts trip over.

Sideways spacing had the same trouble and got the honest version: each track stores its profile, a split cuts it, a join puts the halves end to end (R4, R7). Heights are the odd one out.

## 2. The model

**A piece stores its shape (corners: x, y, radius) and, apart from it, its heights (the ramps: where each starts and ends along the piece, and the level after it).** Its ends' levels are its nodes', as now. Corners have no level.

- Heights are decided once, when the player draws or edits that track, by today's rule in `vertical`, so new track looks as it does now. After that nothing works them out again.
- A cut takes `profile_between` for each half. A join puts them end to end. Both functions exist and are exact.
- `edge_vert`, which nearly every reader uses, keeps its form. It comes from the stored ramps where it came from the fit.

Not chosen: storing the ramps and keeping levels on corners too. Two answers to one question, to be kept in step at every edit.

## 3. What goes

`hold_ramps` with T-7950's joining, the ramp step in `cut_vertices`, `heights_kept`, `slice` and the corner search in `build` and `one_ramp`. Bridge tools then only pick where a ramp goes. Not counted yet; `bridge.rs` is 642 lines, much of it this.

T-7950 still lands first: it fixes her line now, and its test, its scan and `scratch/t7950/line8.mjs` become this task's tests. T-7951 and T-7958 are needed either way.

## 4. What the player sees

- No edit near a ramp moves the ramp: branch, crossover, station, join, on straight or curve, any number of cuts.
- Some places near ramps that refuse a station or crossover for lack of room take it, since the pieces can join.
- New track and new bridges look as today. Old saves open with every ramp exactly where it is; ones that slid earlier stay where they slid.

## 5. To settle before it is a plan

1. **Dragging a point on track with a ramp.** Today the ramp follows its two corners. Proposal: it stays the same distance from the end of the piece that is nearer, and shortens, down to the floor, where there is no room. She sees this one: put it to her in plain words with a picture.
2. **Drawing.** Preview strokes carry levels on corners (`wasm/stroke.rs`, `beside.rs`, `route.rs`). They may keep them as the drawing's own input, turned into ramps when the piece is laid. Check that nothing reads them back from a laid piece: `wasm/edits.rs` `edge_pis` and `set_edge_level`, `wasm/rebuild.rs` (ten uses: change of kind and speed relays ramps).
3. **Saves.** A new save level: load works out each piece's ramps once with today's rule, then stores them. Count the added size and load time on the big save. The place along the piece goes on the millimetre grid.
4. **Copy and paste, undo, flipping a piece**: heights go with the piece's data; list each reader.
5. **How much T-7950's scan leaves.** It doesn't decide whether to do this, only how soon.

Likely three landings: store and load the ramps with corners still read; move cuts, joins and edits onto them; take levels off corners and delete section 3's code. Probably Opus, and after T-7935, T-7951 and T-7782, since it touches the same cuts.

Rules: keeps R3, R7, R11. R7's wording ("Splits ... cut offset profiles, while joins put profiles end to end") would cover heights too with one word changed; the wording goes to her with the plan.
