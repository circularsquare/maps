# T-8092 A player's track is not drawn, and T-7650's repair doesn't bring it back

Read again 12-28 on master and at 0.5.2 (ef1135a2e), by reading only. Report 1798319385-5834048c, 12-26 16:09, 0.5.2, Brave (Chrome 159), 8 GB, Japanese: "After the update the track part is no longer shown, and laying track has become very hard." Picture:
`C:\Users\anita\projects\maps\artifacts\trainworld\feedback\1798319385-5834048c-1.png`. One player. **The cause is not known. This is one more fact in the next report, no repair.**

## What the report shows

- **The picture (zoomed in, Direction view, one line selected): the double chevrons of two-way track are drawn, the track under them is not.** The pale grey lines are the base map's railways.
- The chevrons go into the same kept picture as the track, after it (`rendererDraw.ts#strokesPass`). So that picture was made, filled and copied onto the map. **Drawing straight onto the canvas, as the task suggests, would not help**: it runs the same stroke program on the
  same buffers.
- The `map` line is from a later moment (zoom 10.0): 68,246 strokes, **the track from the network's own buffers** ("whole"), 0 coloured pixels, no WebGL error, nothing hidden. T-7650's repair ends at those buffers, so it has nothing left to try.
- The 0 alone proves little: the network may have been out of view.

Left, and the report can't tell them apart:
1. The network's own buffers don't hold the track on that card. Then uploading them again may repair it.
2. The buffers are right and the stroke program paints nothing there. The chevrons have a program of their own.

**Doesn't bear on it:** the refused graphics of 12-27 (`notes/graphics-refused-2026-12-27.md`) are browsers that give the page no WebGL at all; this player has a map. Brave says it changes the graphics card's name and the list of extensions
([Brave, since 1.93](https://brave.com/privacy-updates/38-webgl-webgpu-fingerprinting-protections)); the map draws with no extension. Whether Brave alters what a page reads back isn't said there.

**The next update changes the suspect by itself.** Since 0.5.2 the stroke program lost its bend table and two of the three widths per segment (T-7302). It may work on that computer then, or not. So no repair is planned on a guess now.

## The rule

A report says whether the network's own track buffers hold the track, whenever the track was drawn from them.

## Change

1. `rendererStrokes.ts#checkStrokes` returns its list `bad` (empty: all right) and logs as now. Its three callers ignore it.
2. `overlay.ts#report`, in the `strokes` part: where `mapStrokesFrom.track` is `"whole"`, add `, buffers right` or `, buffers differ in seg, flags` after "(track)", from `checkStrokes` on `r.track` and `r.net.track`.
3. `notes/T-7665.md`, the reading table, two rows: "buffers differ: the card lost the network's own track"; "buffers right, coloured pixels low: the stroke program paints nothing there, or the view is away from the network".

**Why "whole" and not "0 coloured pixels", as this plan first said:** the chevrons count as coloured pixels, so a report sent from the view in the picture would have said nothing. On a healthy computer "whole" is rare: before the simplified copies are ready, or with all track in view zoomed in.
No switch, no new state, no second way of drawing. About 6 lines.

## Checks

Budget row "App logic": typecheck and 1 game run. In it, on a small new game, with the map kept to the whole buffers (`strokeCheck.wholeOnly = true` from the console):
- a report says "buffers right", also after an edit, in the Speed view and with a line selected;
- with zeros written over the track's `a_seg`, it names `seg`.

Nothing a player reads changes, so no strings and no changelog item. The privacy page covers it (graphics, recent errors).

## Stop if

- a healthy game's report says "differ": some attribute is rewritten after the upload on purpose. Then compare `seg` and `flags` only, the two that can hide track, and say which one it was;
- the comparison takes over a second on the big save: the report button would hang.

## After it

Close T-8092 when this is in, and open it again with the next report that says "buffers right" or "differ" with the track gone. If the player can be reached, one question is worth more than this change: is the track there in another browser on the same computer?

## Production files

- `trainworld/app/src/map/rendererStrokes.ts#checkStrokes`
- `trainworld/app/src/map/overlay.ts#Overlay`
- `trainworld/notes/T-7665.md`
