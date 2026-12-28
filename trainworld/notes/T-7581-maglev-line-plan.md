# T-8180 plan: a maglev line gets its own middle

New modes planning session, 12-28, from reading master (`app/src/` unless said). Nothing was run. The pictures are sketches made
from the game's width and color constants, not the game. **Anita picked the middle 12-28: light gray.**

**Anita, 12-28 (through the orchestrator):** "maglev grey looks fine. my main concern is that zoomed out i think maglev lines look
identical to normal lines, when i feel like they should look kinda like high speed lines with a different middle."
Her pick, after the first sketches (dark, gray, dashes): "for maglev i think light grey would be preferable actually. its similar in concept to a
high speed line so i think it would be nice if it looked similar. like lighter than ur grey."

## Cause
A line's stroke takes a look from its type in `map/networkLines.ts` (`strokeFlags`): high speed, tram and cable have one, maglev has
none. So a maglev line is drawn as a regular line at every zoom. Only its track has a look (`F_MAGLEV`).

## The look: a light gray middle
**A maglev line is drawn as a high speed line with a light gray middle in place of white:** `#c6c3bf` in the light theme, `#b0ada8` in the
dark one, where high speed's middle is `#e6e4e0` (both shades mine; to retune, two values in the shade table). Same share of the width (`HSR_WHITE_SHARE`, a third), same behavior at every zoom:

| Zoom | Regular | High speed | Maglev |
|---|---|---|---|
| 9 and out (about 1.4 px) | solid | solid, a bit paler | solid, a bit paler, less than high speed |
| 10 to about 15, tracks drawn as one stroke | solid | white middle | light gray middle |
| closer, the two tracks parting | two bands, gap clear | two bands, pale middle | the gray middle fades out over the first quarter of the parting (`HSR_SOLID_BY`), then two bands with the track's gray between them, as today |
| single track, close in | solid | solid | solid |

- Far out, color alone separates them, for maglev as for high speed today: a middle of a third of 1.4 px can't be seen as a stripe.
- Against the others: tram has two thin white lines at 0.75 width, a cable car line is solid at half width, no other line has a gray middle.
- The light shade is close to what the track's 35% gray makes on land, so the change from one to the other as the tracks part is small.
- High speed and maglev look alike on purpose (hers); side by side they are told apart from about zoom 11 in, farther out hardly.
- Known and accepted: on gray, pink and lavender lines the middle is faint, as white is on yellow and pink.
- Turned down: a dark middle and dashes (hers), the track's own gray (hers: lighter).

Picture: `artifacts/trainworld/scratch/t7581/maglev-line/maglev-line-3.png` (regular, high speed and maglev, zoom 8 to 14, light and dark,
side by side); three shades of gray in `gray-shades.png`; made by `draw.py`, `pics.py` and `final.py` there.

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
   - the color is a new uniform beside `u_wire`, set from the shade table (`shadeTable.ts`, a value next to `tramWire`, one per theme) in
     `rendererDraw.ts`. Planned, hovered and muted lines treat it as they treat high speed's white.
   No new varying or pass.
3. **The schematic** (`diagram/`). `fast: boolean` becomes which middle the line has: none, high speed or maglev. Places: `graph.ts` 79,
   285, 373, 400 and 444 (a high speed and a maglev line of one color must not merge into one stroke), `draw.ts` 60, 499 and 775,
   `regions.ts` 146 and 251, `shared.ts` 67 and 125. `draw.ts` strokes the middle in the same gray, handed in with the theme as `wire` is; the thin-stroke
   rule (`thin`) is shared.
   **A shared schematic's file** (`encodeShared`) writes no `f` for a maglev line, so in Community pictures it is drawn as a regular line, as
   today: shonei-server refuses any `f` but 0 and 1 (the check found this). Letting it through is a server change of its own, not in this task.

Not changed: maglev track, the gray between its tracks, trains, line widths, the Level, Speed, Profit and Direction views (they draw
track), the eye menu (`strokeMode` is asked for track only).

## Readers (grep of `F_TRAM`, `F_MAGLEV`, `lookWidth`, `lineLook`, `strokeMode`, 12-28)
`F_MAGLEV` holds the tram's bit. Cable car lines already do too, so every reader compares the whole look: `drawnJoins.ts:79` and
`lineAhead.ts:97, 150` through `lookWidth` or `lineLook`; the shader with `==`; `rendererHidden.ts:107` reads track. A train's tram mark
comes from `l.tram`, not from the flag.

## Edit time and memory
Nothing is derived or stored that isn't today: a flag's value on strokes that are written anyway, and one uniform.

## Tests
- `map/strokeWidth.test.ts`: the row `[F_MAGLEV, 1, 0]` becomes `[F_MAGLEV, 1, F_MAGLEV]`: **an expected result that changes, approved by
  this plan**. The harness's `maglev` input follows the split. Add: a maglev line's middle is as wide as a single high speed line's at every
  zoom of the sweep, single and double, and it has no `MIDDLE` flag; the maglev *track* asserts (635 to 641) stay as they are.
- New `app/src/diagram/graph.test.ts` (there is none; its comment cites docs/ui-diagram.md "The drawing"): a high speed and a maglev line of
  one color on one piece stay two strokes, and the shared file of a maglev line has no `f`.
- One game run, light and dark, zoom 8, 10, 12, 14, 16 and 18: a regular, a high speed and a maglev line apart, then side by side at a
  shared station's approach, and one maglev line in the schematic. One line without trains and one hovered. Budget row: UI.

## Docs and changelog
- `docs/ui-map.md`, the maglev bullet: "A line on it has a light gray middle where a high speed line's is white, a third of its width." `docs/ui-diagram.md` line 80: the same in its sentence on high speed.
- No changelog line of its own: maglev itself is new in 0.6.
- No text a player reads.

## Done when
`npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app src/map/strokeWidth.test.ts src/diagram/graph.test.ts`; the one game run above
through `node trainworld/checks/play.mjs`; `node trainworld/checks/gates.mjs --change feature`.

## Production files
- trainworld/app/src/map/networkLines.ts#*
- trainworld/app/src/map/lineAhead.ts#*
- trainworld/app/src/map/networkTypes.ts#*
- trainworld/app/src/map/rendererShaders.ts#*
- trainworld/app/src/map/rendererDraw.ts#*
- trainworld/app/src/map/renderer.ts#*
- trainworld/app/src/game/shadeTable.ts#*
- trainworld/app/src/diagram/graph.ts#*
- trainworld/app/src/diagram/draw.ts#*
- trainworld/app/src/diagram/regions.ts#*
- trainworld/app/src/diagram/shared.ts#*
- trainworld/app/src/map/strokeWidth.test.ts#*
- trainworld/docs/ui-map.md#*
- trainworld/docs/ui-diagram.md#*

**Order:** after cable stage 4 (t7883b), which has uncommitted work in the map drawing. T-7911's first landing changes other
functions of `networkLines.ts` (the check), so it needn't wait for that. Free of T-8158. Line numbers here are from master on 12-28; find the places by name.

## Not checked
- The look in the game itself: the sketch copies the shader's edge smoothing by hand.
- Whether the white one-way arrows on a line sit well on the gray middle; look at one in the game run.

## The check's points (notes/T-8180-check.md), all taken
The server's rule on `f`; the new test file by name; the commands under "Done when". Its minor notes need nothing.
