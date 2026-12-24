# T-7650 second diagnosis: the lines go when the map changes to its second set of stroke buffers (2026-12-24)

Live code read at 96d89145c (0.5.1.1). Line numbers are live; master's `rendererStrokes.ts` is one line further down, `rendererDraw.ts` the
same to line 498. One game run on 8800 (AMD RX 6600, not an Intel card). Nothing in the code was changed.

**Shown:** the kept picture that 0.5.1.1 guards was working in the player's screenshot. Only what the stroke shader draws is missing.
**Likely, not proven (about 75%):** the strokes' second set of buffers comes out empty on these computers. The map starts using that set at the
first redraw after loading, which is usually the first click. Not reproduced on this PC; losing the set by force gives the same picture.

## The three reports

| | 1798108502 | 1798119781 | 1798140188 |
|---|---|---|---|
| Version | 0.5.1 | 0.5.1 | 0.5.1.1, "since the update" |
| Graphics | Intel UHD 0x9A60, Direct3D 11 | hidden by Brave | Intel Iris Xe 0x9A49, Direct3D 11 |
| Memory, lines | 16 GB, 79 | 16 GB, 4 | 8 GB, 4 |
| Gone | the lines, soon, while clicking about | track and lines, suddenly, again and again | everything on "click on anything" or building |
| Lost context, page error | none | none | none |

Both known chips are Intel Tiger Lake (chip names from memory). That alone isn't enough: another player on 0.5.1 with the same 0x9A49 sent a
picture with track and lines drawn (1798113797, zoomed far in). So it also takes a driver version, a zoom or a state we can't see.

## What the hotfix assumed, and why it doesn't fit

It assumed the card refuses the buffers of the kept picture (`strokeCache.ts`), so everything drawn into it is lost.
In 1798140188's picture the orange shapes beside the missing lines are ramp marks (`gradeMarks.ts`). They are drawn into that same kept
picture, after the strokes and before it is closed (`rendererDraw.ts` 113 begin, 441 strokes, 444 marks, 455 end). They show, so the
picture was made, filled and copied to the map in that frame. The track is missing as well as the lines.

## What changes on the first click

`pickStrokes` (`rendererStrokes.ts` 494) chooses what track and lines are drawn from:

1. **The whole buffers**, uploaded with the network. Used for the first draw, because nothing else is ready.
2. **A simplified copy** for the zoom, below about zoom 15 (503-512; made by `workBand` 735 and `strokesLater` 688).
3. **A gathered buffer** of the strokes near the view, when part of the network is off screen (525-539, `strokeGather.ts`).

2 and 3 are made between frames, and nothing is redrawn when they are ready (comment at 808). The next redraw takes them: a click that selects or
hovers something, a pan, an edit. Both track and lines change over. Stations, trains and marks have buffers of their own.

New to main-game players in 0.5.1 (not in v0.4.7.4 or v0.5.0.2):
- The culling boxes are made after the first draw (4e4f9de9e, T-6946). Before, the first draw already used 3 when part of the network was off screen.
- Copies are allocated empty and filled in slices (4e4f9de9e, `strokesLater` 701-712). Before, each buffer was uploaded in one call.
- The gathered buffer is kept between redraws (4c420c243, T-6891). Before, it was written again for every redraw.

**Traffic coloring** changes line widths, the bands and one place table. Track uses none of them and vanishes too, so it isn't the cause.

## The game run

New Paris game, five lines (747 track and 768 line segments), Traffic, 4x antialiasing, camera set by the probe. "Painted" is the kept picture's
pixels that aren't empty. No WebGL error in any step.

| Step | Drawn from | Painted |
|---|---|---|
| Zoom 12.9, first draw after the move | whole | 109,697 |
| A line pressed | copy | 78,710 (the others fade, on purpose) |
| Escape | copy | 109,681 |
| Zoom 14.3, line, station and Escape | gathered | 68,025 to 83,562 |
| **Writes to the second set dropped:** first draw at 12.9 | whole | 109,697 |
| line pressed, then Escape | copy | **497**, both times |
| the same at 14.3 | gathered | 491 |
| **The copies' contents replaced by zeros** | copy | 497, and 0 of 12 stroke draws painted |
| Then only the whole buffers | whole | 109,697, and 9 of 12 painted |

Forced, the map shows every station and no track or line, with no error: the player's picture. Pressing empty map with nothing selected
redraws nothing here, so "any click" must mean one that selects, hovers or closes something.

- Lines lost by force: `C:\Users\anita\projects\maps\artifacts\trainworld\scratch\t7650b\lines-lost-forced.png`
- After going back to the whole buffers: `C:\Users\anita\projects\maps\artifacts\trainworld\scratch\t7650b\lines-recovered.png`

## Ruled out, for 1798140188 at least

| Cause | Why |
|---|---|
| Kept picture refused, lost or not copied (the hotfix, T-3430) | the ramp marks in it show |
| Selecting fades the others | faded lines stay visible at 45% width; here nothing is left, track included |
| Another view button | Traffic is lit, and the other views still draw track |
| Stroke shader fails to compile or link | it compiles once at start (`gl.ts` throws), and the lines show after loading |
| Stencil, depth, color mask or scissor left on | every pass that sets one puts it back; the ramp marks go through the same state |
| Texture limits, table of places too big | 4 lines |
| Profit's texture unit (12) shared with the kept picture | `strokeUniforms` binds it again before every stroke draw |
| Bad widths from Traffic | track doesn't use them |

## Left, most likely first

1. **The second set is empty or unreadable on the card** (`rendererStrokes.ts` 688-729, `strokeGather.ts` 109 and 155-160). About 75%. Fits all three:
   shows after loading, goes at a redraw, track and lines together, no error, new in 0.5.1. It can come and go with zoom, as the second player says.
   Whether the copy or the gathered buffer is at fault isn't known; the third player's view could use either.
2. **The driver runs the stroke shader wrongly after a while** (`rendererShaders.ts` 175 on, rewritten 12-18 to 12-23). About 15%. The picture would be the
   same. Against it: loading redraws the strokes many times with the same shader.
3. **Our own code asks for nothing**: culling finds no strokes in view (`strokeLod.ts` 117), or an edit's hiding never lets go (`renderer.ts` 1117). About 10%.
   By reading, no fault found, and it would hit every kind of computer.

## The fix I'd make

**Rule: track and lines in view are always painted. If a redraw paints none, the map draws them again from the network's whole buffers and stays with those.**

1. **Small networks use only the whole buffers.** At the top of `pickStrokes`: at most `GATHER_MAX` (40,000) segments, return the whole set. Both 4-line games
   would never touch the second set. Five lines are 768 segments, so it costs nothing there; near 40,000 the drawing cost isn't measured, so pick the
   limit with one count. It doesn't help a big network, and the 79-line game's size isn't known.
2. **Recovery for every size.** Put a WebGL2 occlusion query (`ANY_SAMPLES_PASSED_CONSERVATIVE`) round the stroke draws of a redraw and read its answer a frame or more
   later, so nothing waits. Nothing painted from the second set: empty the picture's key and redraw from the whole buffers. If that paints, keep to them until the
   page closes. If it paints nothing either, the view is away from the network (the run gives 0 of 12 there too), so change nothing.
   The run shows the query telling the two apart, and the whole buffers bringing the lines back. The whole recovery wasn't built.

The query notices causes 1, 2 and 3 alike. Redrawing whole cures 1 and the culling half of 3. For 2 the lines would stay gone, but the report could say so.
Both parts together are small: `pickStrokes`, `strokesPass` and one flag on the renderer. A big network held to whole buffers pans slower (T-1639, T-1644), only
for players who would otherwise see no lines. Going back to one-call uploads and a gathered buffer written each redraw is a guess at which half is broken.

## Reports: what T-7665 gives, and the two facts missing

T-7665 (master, not live) says view, zoom, selection, hidden counts, strokes asked for, painted pixels and WebGL errors. That settles cause 3 (`strokes 0`, or
"ahead hides" above 0). It can't tell 1 from 2. Its table is also wrong for this fault: "coloured pixels 0" won't appear, because marks and
buses are painted in the same picture (497 pixels were left in the run). Read a few hundred pixels with strokes above 0 as this fault.

1. **What track and lines were last drawn from**: `track copy 13, lines gathered 1,848`, or `whole`.
2. **Painted pixels as shown, and after one redraw from the whole buffers**: `497, whole 109,697` is cause 1; `497, whole 497` is cause 2.

If the recovery ships, one line does for both: `strokes recovered from whole buffers 40 s after opening`, or `not recovered`.

## Limits

- No Intel card here. The forced loss shows the picture fits, not that the driver does this.
- Only 1798140188 has a picture. The first player may still be seeing the fade on purpose (79 lines, "the lines", nothing about track).
- The probe ran 8800's build of master, not 0.5.1.1. Between the two, the map folder differs only by T-7665's report code (84 lines).
