# T-7971: picking one track highlights only that track
Anita 12-26: "if i have one arrow selected by clicking one of the arrows, it still shows on the map as if both tracks (presumably, all tracks) are selected."

**Rule:** the map highlights exactly the tracks selected, in every view and at every zoom. Exceptions: none for the selection. Selected means full colour and width; everything else is muted, as for a selected line (T-5748). No new mark.

## Why it breaks
`STROKE_VS` (`partSel`) measures each stroke's middle against the picked track and the rest of its piece. Bare track drawn apart is one stroke per track, so that works. Where one stroke stands for two tracks (`lm < 2 && lfm > 0.0`) its middle is as near to both, the tie counts as picked, and the whole stroke lights. Those strokes are:
- built lines on double track, in Line and Traffic, at every zoom: `laneModes(.., "line")` never gives a mode per track;
- Traffic's pale riders' band and high-speed's pale middle (mode 1);
- bare doubles below `bareApart` (about zoom 15 at New York in Line, about 16 in Level, Speed, Profit and Direction);
- a line on two tracks of a wider piece (`lr.strokes`): the middle can even lie on the third track.

Second fault, same question asked of wrong data: `sparse` (blueprintBox.ts) keeps every nth point of a long piece, up to 64. Straights carry points too, so a long intercity piece's curves lose theirs, and an error over 2 m swaps which track is nearer. The bright half would jump sides in curves.

## Model
A stroke for two tracks asks about each of the two where it lies, and keeps the half whose track is picked. Nothing stored, no new uniform or varying.

## Steps
1. `rendererShaders.ts` `STROKE_VS` `main`, the `partSel` block. For `lm < 2 && lfm > 0.0`, take the segment end where the tracks are further apart (`lane0` or `lane1`) and call `unpickedAt` twice, half of `G` to each side along that end's axis times its lane value (the shift modes 2 and 3 already use, so spacing over 4 m is right). Two calls, as now. Both picked: whole stroke kept. Neither: the vertex is dropped. One: `v_unpicked` is `v_cap.z` signed so it is positive on the unpicked side, which is device px from the stroke's middle; in the casing pass (`u_casing > 0.0`) add 1.0 to it. Without that, a closed double shows a seam: both passes are half there at the middle, which comes out as half colour, a quarter casing, a quarter muted line. With it the selected casing is gone from half a pixel inside the bright side, where the colour is still solid, so the colour fades straight into the muted line. Do not interpolate the two distances: on tracks 0 and 2 of three that puts the cut off the middle. Other strokes keep today's measure, minus `PICK_TIE_M` and half a unit, so a tie still counts as picked.
2. `STROKE_FS` `main`: replace the discard with a one-pixel fade, `clamp(0.5 - v_unpicked, 0, 1)`: discard at 0, else multiply the final alpha just before `o` is written (several branches set `a` anew). A hard cut would be jagged on diagonals, as the Direction split's comment says. Correct the comments on ties here and at `PICK_TIE_M`.
3. `blueprintBox.ts` `sparse`: thin by shape. Use `simplifyLine` at half a metre on the ground (`kAtY`), doubling the tolerance until at most `SHAPE_POINTS` are left. Move `simplifyLine` from `diagram/graph.ts` to `map/geo.ts`, which graph.ts already imports, and point its importers there; no second copy.
4. `docs/ui-map.md` "Picked": a stroke drawn for two tracks lights the half on the picked track's side. No track rule row changes.

## What she will see
**Traffic, zoomed out:** a line on double track is one band as wide as its riders both ways together. The half on the picked track's side stays bright at full width. The other half is thin and faded, as other lines are. The bright half is half the band: it says which track, not how many ride that way. Lines side by side each light their own half. **Zoomed in**, where the line parts into two, only the picked one is bright, with its half of the pale band behind it. **Line** is the same with its own widths. In **Level, Speed, Profit and Direction** the double splits down its middle until its tracks are drawn apart. Far out (about zoom 10 and below) a line is 1-2 px, so half of it is hard to make out.

## Edge cases
- Both directions of a piece: the test is by position, so a stroke running b to a picks the same side. Pick slot 0, then slot 1.
- Caps: a half ends in half a round cap over the muted neighbour, as the whole does now. The gap between parted tracks (`LINE_GAP`) is inside the cut.
- Sharp bends: each segment's round cap runs past the joint, so with the inside track picked on a wide closed band a little of the bright half can poke onto the other side. Smooth curves keep it tiny; the curve frames must show whether it can be seen.
- Tracks closing at a station or a wider joint: the wider end decides, so a segment that ends with its tracks together still knows its side.
- A traced track, or several pieces: each piece has its own shape, so all are covered. Through a station's box too (same pass, `u_cap`).
- A one-way line on one track of the double (`lfm` 0) is measured at its own track already. Unchanged.
- Cost: two distance sums a vertex as now, at most 64 points a track, only on narrowed pieces in the selected-only passes. Edit time: nothing added.

## Left out, and why
- **Hover** still lightens the whole piece: it follows the pointer and isn't the selection. With an arrow clicked in the bar the pointer isn't on the map.
- **The Select tool's outline** is drawn on the one track, but is wider than the gap far out. It is another mark, and she asked about plain selecting.
- **Crossover links** stay muted beside a picked track, and the drag handle stays at the end's middle, since it moves the whole end.

## Proof (App logic row): typecheck, one game run, no benchmarks
- `npm run test:ts --prefix trainworld/app -- src/map/strokeWidth.test.ts` (it runs this shader's text) and the typecheck. Master at 7c2cb0522 (12-26): the test passes, exit 0. The typecheck was not run on master.
- One `play.mjs` run on player-typical, one probe file, `act.pickTrack` then `act.pickSlot`, clock stopped. Pick a double with a line on it, on a curve: Traffic from zoom 14 to 18 every 0.2 on one sheet; Line at 13, 15, 16.4 and 17.6; Speed and Direction at 15 and 17; Traffic at 15 with the other arrow. Take the inside track of the curve, and look at its sharpest joints for bright bits past the cut. Then the longest curving double in view at 13, and a 3 or 4 track piece whose line takes two tracks, one of them picked, in Line at 15 and 17.6. If the save has none, lay four tracks and a line with the player's tools in the same run.
- Done when only the picked side is bright in every frame, it never changes sides along the piece, the cut has no dark or light seam (look closely at a closed double in Line at 13, light and dark theme), and no bright bits past it at bends. Send Traffic at 15 to Anita.

Model: Claude Sonnet, about 50 min, about 60 lines. Kind: logic. No clash: t7595's `networkLines.ts` is not touched.
Strings: none. Changelog (`--area schematic --fix`): "selecting one track of a double highlights only that track on the map".

## Production files
- trainworld/app/src/map/rendererShaders.ts#STROKE_VS#STROKE_FS#PICK_TIE_M
- trainworld/app/src/map/blueprintBox.ts#sparse
- trainworld/app/src/map/geo.ts#simplifyLine (moved here)
- trainworld/app/src/diagram/graph.ts#simplifyLine
- trainworld/app/src/diagram/busGraph.ts#use
- trainworld/app/src/diagram/thin.ts#use
- trainworld/app/src/diagram/waterReal.ts#use
- trainworld/docs/ui-map.md

VERDICT: simplest
