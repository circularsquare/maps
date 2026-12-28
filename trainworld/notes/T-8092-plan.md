# T-8092 A player's track is not drawn, and T-7650's repair doesn't bring it back

Read on master and at 0.5.2 (ef1135a2e), 2026-12-27. Report 1798319385-5834048c, 12-26 16:09, 0.5.2, Brave (Chrome 159), 8 GB, Japanese: "After the
update the track part is no longer shown, and laying track has become very hard." Picture:
`C:\Users\anita\projects\maps\artifacts\trainworld\feedback\1798319385-5834048c-1.png`. **The cause is not known. This plan finds it; it repairs nothing.**

## What the report shows

- **The picture (zoomed in, Direction view, one line selected): the double chevrons of two-way track are drawn, the track under them is not.** The pale grey
  lines are the base map's railways (streets show through them, and the chevrons lie off some of them).
- Those chevrons are drawn into the same kept picture as the track, after it (`rendererDraw.ts#strokesPass`). So that picture was made, filled and
  copied onto the map. It is not the kept picture, its antialiasing, the view or the fade (`u_mute` never makes track disappear).
- **So drawing straight onto the canvas would not help**: it runs the same stroke program on the same buffers. T-7734's fallback is for another fault.
- The `map` line is from a later moment (zoom 10.0): 68,246 strokes from the network's own buffers, 0 coloured pixels, no WebGL error. If the 0 is
  true, the whole buffers paint nothing either, which T-7650 can't repair. Alone it proves little: Brave may alter a pixel read, and the network could be out of view.
- Nothing is hidden (0 levels, 0 kinds, 0 ahead), and the smallest line size setting is 50%.

Left, and the report can't tell them apart:
1. The network's own buffers don't hold the track on that card.
2. The buffers are right and the stroke program paints nothing there (it is by far the biggest one; the chevrons have a program of their own).

Between 0.5.1.1 and 0.5.2 `STROKE_VS` gained one thing, the test that skips a segment of four zeros (T-7650). Under 1 it hides what was a dot before; it
doesn't lose track. "After the update" may also mean an older version: we don't know which one the player had.

## How the game can know safely

By asking the card, not by reading pixels. `strokeCheck.ts` already does (an occlusion query), but when the whole buffers paint nothing either it says
nothing, since that is also what an empty view gives. Reading a buffer back (`getBufferSubData`) and comparing it with our own array is exact, and as
far as I know (from memory, not checked) Brave doesn't alter it. `rendererStrokes.ts#checkStrokes` does this comparison already, for `?patch=check`.

## Change

1. `checkStrokes` returns the list `bad` (empty when all is right) and still logs it as now. Its three callers ignore the result.
2. `overlay.ts#report`: when strokes were asked for (`mapStrokes` above 0) and the picture has 0 coloured pixels, add `, track buffers right` or
   `, track buffers differ in a_seg, a_flags` after the counts, from `checkStrokes` on the track. Only then, so no other report reads a buffer back.
3. `notes/T-7665.md`, the reading table, one row: "0 coloured, buffers differ: the card lost the network's own buffers (cause 1). Buffers right: the
   stroke program paints nothing there, or the view is away from the network (cause 2)."

No switch, no second way of drawing. A repair is planned when an answer is in: for 1 upload the network again, for 2 find the part of the program at fault.

## Checks

Budget row "App logic": typecheck and 1 game run. In it, on a small new game: a normal report has no new words; with the picture emptied it says "right"; with zeros
written over the track's `a_seg` it names `a_seg`. Nothing a player reads changes (a report's text is ours), so no strings and no changelog item. The privacy
page already covers it (graphics, recent errors).

## Stop if

- The comparison takes over a second on the big save (the report button would hang).
- The player answers first that another browser draws the track on the same computer: tell the orchestrator before building, the question changes.

## Production files

- `trainworld/app/src/map/rendererStrokes.ts#checkStrokes`
- `trainworld/app/src/map/overlay.ts#Overlay`
- `trainworld/notes/T-7665.md`
