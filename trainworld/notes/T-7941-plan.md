# T-7941: pillars and busway dashes stay at their place on the ground when you zoom

**Call made mid-build, 12-26 17:24 (orchestrator, answering t7941's question 1):** Yes, the high byte, one named helper to pack and one to read it, and run shader-varyings. Two things to check: every reader of v_stroke_flags masks the low part, not only the rail read, and the value stays exact if the varying is a float (all bits together under 2^24) or is a flat int. If either fails, use your alternative and work the period out again in the fragment shader. Question: "The draft calls for a flat fade varying. A separate float would take the stroke shader from 32 to 33 components, exceeding the Firefox eight-vector budget. I would keep the plan by passing fade in the existing flat v_stroke_flags high byte, masking the rail read below it, with 256 opacity levels and unchanged full precision period. Alternative is to reuse the period slot for fade and derive period again in the fragment shader. Approve the high byte and checking shader-varyings?"

Anita, 12-26, on the monorail look (T-7924): "for these line styles with like pillars, the pillars should ideally not get closer or farther apart in world space as we zoom. to give the sense of groundedness. i guess like as the thickness of the line grows relative to world space as u zoom out, this maybe necessitates the pillars kinda disappearing so that its not that distinguishable zoomed out, that would be ok"

## The fault

Two looks have marks that stand for things on the ground, and both have a floor in pixels, so below some zoom the marks spread out and slide along the track (app/src/map/rendererShaders.ts):
- monorail pillars: `v_wire_dash = max(5.0 * e0.trackW, 30.0 * u_band_m)`: 30 m close in, about 60 m at zoom 15, more farther out;
- the busway's dashed centre line: `v_wire_dash = max(6.0, 12.0 * u_band_m)`: slides below about zoom 15.

## The rule

**A mark that stands for something on the ground has one spacing in metres at every zoom. When the marks get too close together to tell apart, they fade out; they never spread.** Cable car towers (notes/T-7883-track-design.md, stage 3) follow it too.

1. The period is `30.0 * u_band_m` for pillars and `12.0 * u_band_m` for busway dashes, with no floor.
2. One fade, worked out in the vertex shader and passed in a flat varying: 0 where the period is 2.5 track widths or less, 1 from 5, smooth between (`smoothstep` on period / `e0.trackW`; the busway: 3 to 6 px). The same value in the casing and colour passes and in a ghost's layers, so a pillar's rim and middle fade together.
3. Pillars: `pillar *= fade` right after its disc is worked out, so its coverage and its tint both go. What is left far out is the beam alone, a little thinner than plain track.
4. Busway: `wire *= fade`. What is left is the plain road grey.
5. The fade's two pairs of numbers go in strokeWidth.ts beside `BEAM_K`.

What this gives, by arithmetic at New York's latitude (30 m is about 16 px at zoom 15 and 65 px at zoom 17): on built monorail the pillars are full from about zoom 14.3 and gone by about 13; on planned track, which is wider, full from about 16.5 and gone by about 15.3.
If planned pillars go too early to the eye, lower both numbers of the pair, never bring back a floor.

**Fixed places** (Anita again, 12-26: "yeah idelly like the pillars have fixed locations"). Pillars are counted from the piece's own start (`a_full.y`, in ground units), so with one spacing in metres each has one place on the ground: at every zoom, and the same on planned track as once it is built (today the two differ,
because the spacing follows the drawn width). They move only when the piece itself is changed, as when a station splits it, or by a hair after a move of about 100 km, when the drawing's anchor and its latitude change (`u_band_m`). Both are fine.

Left alone: `v_dash` (a dash that marks a state, not a thing on the ground).

## Test and pictures

- strokeWidth.test.ts runs the vertex shader's text: one case added, that the period over `u_band_m` is 30 (pillars) and 12 (busway) at zooms 12, 14, 16 and 18, and the fade 0 at 12 and 1 at 18.
- Typecheck, and one page with the four monorail tracks and a busway of T-7924's review scene, the same spot at zooms 14, 15, 16 and 17, light. Compare two zooms: a pillar beside a street corner stays beside it. Compare planned and built on the same line too: the pillars stand at the same places. Other track is unchanged. No benchmark.

## Production files

- `trainworld/app/src/map/rendererShaders.ts#*`
- `trainworld/app/src/map/strokeWidth.ts#*`
- `trainworld/app/src/map/strokeWidth.test.ts#*`
- `trainworld/docs/ui-map.md` (line 138's "every five track widths or 30 m, whichever is farther" becomes the rule above; the busway's dashes too)

T-7934 (busway patches) edits the same shader: the two go one after the other, or together in one run.
About 25 lines, 30 minutes. Opus or Astra. Changelog: none for the pillars (players can't build monorail yet); the busway dashes are too small to list.
