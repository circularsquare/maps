# T-8180 plan: a maglev line gets its own middle

New modes planning session, 12-28, from reading master (`app/src/` unless said). Nothing was run. The pictures are sketches made
from the game's width and color constants, not the game. **Waits for Anita's pick of the middle; don't start before it.**

**Anita, 12-28 (through the orchestrator):** "maglev grey looks fine. my main concern is that zoomed out i think maglev lines look
identical to normal lines, when i feel like they should look kinda like high speed lines with a different middle."

## Cause
A line's stroke takes a look from its type in `map/networkLines.ts` (`strokeFlags`): high speed, tram and cable have one, maglev has
none. So a maglev line is drawn as a regular line at every zoom. Only its track has a look (`F_MAGLEV`).

## The look (my pick: a dark middle)
**A maglev line is drawn as a high speed line, with its middle in the line's own color darkened to 0.4 in place of white.** Same
share of the width (`HSR_WHITE_SHARE`, a third), same behavior at every zoom:

| Zoom | Regular | High speed | Maglev |
|---|---|---|---|
| 9 and out (about 1.4 px) | solid | solid, a bit paler | solid, a bit darker |
| 10 to about 15, tracks drawn as one stroke | solid | white middle | dark middle |
| closer, the two tracks parting | two bands, gap clear | two bands, pale middle | the dark middle fades out over the first quarter of the parting (`HSR_SOLID_BY`), then two bands with the track's gray between them, as today |
| single track, close in | solid | solid | solid |

- Far out, color alone separates them, for maglev as for high speed today: a middle of a third of 1.4 px can't be seen as a stripe.
- Against the others: tram has two thin white lines at 0.75 width, a cable car line is solid at half width. No other line has a dark
  middle. Rubber-tired metro *track* does, but lines on it are drawn as regular lines.
- Checked in the sketches: all 16 palette colors at zoom 10 to 13, light and dark; five lines side by side at their narrower width.
- Known and accepted: on a line the player colored near black the dark middle can't be seen, as white can't on a white line.
- Turned down: gray (muddy on blue and purple, gone on the gray line); a wide white middle (too close to high speed, and the line's
  color goes); a paler tint of the line's color (weak on yellow, and pale is how lines without trains look). White dashes are clear too,
  but busy on long lines, and they need their own spacing rule by zoom. She is shown dark, gray and dashes.

Pictures: `artifacts/trainworld/scratch/t7581/maglev-line/maglev-line-1.png` (each kind of line, zoom 8 to 14, light and dark),
`maglev-line-2.png` (the three middles), `palette-check.png`; made by `draw.py` and `pics.py` there.

## What changes
1. **The flag.** `networkLines.ts` `strokeFlags`: `l.type === "maglev" ? F_MAGLEV`. A maglev line runs on maglev track only, so no test
   of the piece. `lineAhead.ts:97` (the look drawn before the edit answers): the same for `look.type === "maglev"`.
   `networkTypes.ts` `lineLook`: `F_MAGLEV` returns `F_MAGLEV`; `lookWidth` stays 1 for it. Its comment says why high speed isn't there
   (it is the line's own setting) and maglev is (the track decides it).
2. **The shader** (`rendererShaders.ts`, `STROKE_VS`). Today's `maglev` means track. Split it: the track's uses (`fillGap`, the pale
   middle at line 736) take `u_kind != 1`, or a maglev line would get the track's pale middle where high speed's branch skips it.
   High speed's branch (line 704) takes maglev lines too, with one width and one fade rule for both. Three things differ for maglev:
   - `hsrMid` is false, so no pale fill opens between the tracks and the track's gray shows there as today;
   - the fade is always `1 - solid`, on a double as on a single;
   - the color is `v_color * 0.4`, a named constant beside `HSR_WHITE_SHARE` in `strokeWidth.ts`. `v_color` has been through `touchedRgb`
     by then, so planned, hovered, muted and faded lines darken their own shade.
   No new uniform, varying or pass.
3. **The schematic** (`diagram/`). `fast: boolean` becomes which middle the line has: none, high speed or maglev. Places: `graph.ts` 79,
   285, 373, 400 and 444 (a high speed and a maglev line of one color must not merge into one stroke), `draw.ts` 60, 499 and 775,
   `regions.ts` 146 and 251, `shared.ts` 67 and 125. In a shared schematic's file `f` is 1 for high speed today; maglev is 2, so
   old files read as before. `draw.ts` strokes the middle in the line's color at the same 0.4; the thin-stroke rule (`thin`) is shared.

Not changed: maglev track, the gray between its tracks, trains, line widths, the Level, Speed, Profit and Direction views (they draw
track), the eye menu (`strokeMode` is asked for track only).

## Readers (grep of `F_TRAM`, `F_MAGLEV`, `lookWidth`, `lineLook`, `strokeMode`, 12-28)
`F_MAGLEV` holds the tram's bit. Cable car lines already do too, so every reader compares the whole look: `drawnJoins.ts:79` and
`lineAhead.ts:97, 150` through `lookWidth` or `lineLook`; the shader with `==`; `rendererHidden.ts:107` reads track. A train's tram mark
comes from `l.tram`, not from the flag.

## Edit time and memory
Nothing is derived or stored that isn't today: a flag's value on strokes that are written anyway.

## Tests
- `map/strokeWidth.test.ts`: the row `[F_MAGLEV, 1, 0]` becomes `[F_MAGLEV, 1, F_MAGLEV]`: **an expected result that changes, approved by
  this plan**. The harness's `maglev` input follows the split. Add: a maglev line's middle is as wide as a single high speed line's at every
  zoom of the sweep, single and double, and it has no `MIDDLE` flag; the maglev *track* asserts (635 to 641) stay as they are.
- The schematic: a high speed and a maglev line of one color on one piece stay two strokes; a file with `f: 1` reads as high speed.
- One game run, light and dark, zoom 8, 10, 12, 14, 16 and 18: a regular, a high speed and a maglev line apart, then side by side at a
  shared station's approach, and one maglev line in the schematic. One line without trains and one hovered. Budget row: UI.

## Docs and changelog
- `docs/ui-map.md`, the maglev bullet: "A line on it has a dark middle where a high speed line's is white: a third of its width, in the
  line's color at 0.4." `docs/ui-diagram.md` line 80: the same in its sentence on high speed.
- No changelog line of its own: maglev itself is new in 0.6.
- No text a player reads.

## Production files
`app/src/map/networkLines.ts`, `lineAhead.ts`, `networkTypes.ts`, `rendererShaders.ts`, `strokeWidth.ts`; `app/src/diagram/graph.ts`, `draw.ts`,
`regions.ts`, `shared.ts`. Tests: `map/strokeWidth.test.ts` and the schematic's. Docs: `ui-map.md`, `ui-diagram.md`.

**Order:** after cable stage 4 (t7883b), which has uncommitted work in the map drawing, and after T-7911's first landing, which changes
`networkLines.ts` too. Free of T-8158. Line numbers here are from master on 12-28; find the places by name.

## Not checked
- The look in the game itself: the sketch copies the shader's edge smoothing by hand.
- Whether the white one-way arrows on a line sit well on the dark middle; look at one in the game run.
