# T-8356 plan: the shader file gets room for the next change

**After the check (12-29):** follow section 6 of notes/T-8356-check.md, its points win over the text below: `HOT_LINE_MIX` moves too, `CROWD_LOAD_FROM` and `CROWD_LOAD_STRONG` are imported, test commands end in .test.ts.

Read from master on 12-29 (031b352c6); nothing was run. Source: notes/code-health-2026-12-29-drawing.md, findings 1 and 3.

**Shaders: worth doing.** rendererShaders.ts stands at 1,999 of 2,000 lines, so the next shader change that adds two lines
fails the landing gate. 73 commits touched it since 12-13.

**Markers (stopMarkers.ts): not worth doing, drop it from the task.**
- It stands at 1,653 lines, 347 under the limit.
- The hover text builders are not "pure", as the finding says. `circleWords` alone reads the line, the platforms and who uses
  them, the reach answers, the Exact stops switch and the click guesses, all private to the class. The waypoint drag shares
  its press timer (`press`) with the loop press. Moving either out means handing over a dozen values and removes nothing.
- T-8169 and T-8209 are about to change exactly this code. If T-8169 needs the room, its own plan says what moves.

**The shape afterwards:** the track strokes have their own file, strokeShaders.ts, about 835 lines. rendererShaders.ts, about
1,175 lines, keeps the stations, platforms, selection glow, wedges and trains, and the paint and constants the files share.

One cut, where the finding made three. Strokes are the largest shader by far (800 lines). The rest then has over 800
lines of room, and two more files would add imports and nothing else.

## Steps

1. New strokeShaders.ts: `STROKE_VS` and `STROKE_FS`, with what only they use: `PICK_TIE_M`, `FULL_DARKEN`, `TOUCHED_GLSL`,
   `FULL_WIDTH_SHARE`, `PALE_SHARE`, and their comments. The text moves unchanged.
2. The imports only strokes use move along (networkTypes' track flags, strokeWidth, bandConstants, strokeSlots, levelCode,
   reachColour). strokeShaders.ts imports the shared pieces from rendererShaders.ts (`TRACK_PAINT_GLSL`, `BP_FADE_GLSL`,
   `FULL_FLOOR`, `SEL_SET_MAX`, `TEX_W`, `LINES_W`, and `SEL_GLSL`, `rampBlend` and `PROFIT_GLSL`, which get an `export`).
   rendererShaders.ts imports nothing back, so there is no cycle.
3. Importers: renderer.ts, strokeWidth.test.ts (also its two source labels, now `strokeShaders.ts#STROKE_VS` and `#STROKE_FS`)
   and bandConstants.test.ts. No re-export from the old file.

Deleted: nothing. Production lines: 1,999 -> about 2,010 in two files, the added ones being imports.

## What must stay the same

Every shader's text, character for character, so nothing on the map changes.
- Compare the moved lines with master's in the scratch folder: the two strings and the five helpers must be equal.
- `npm run check --prefix trainworld/app`
- `npm run test:ts --prefix trainworld/app src/map/<file>` for strokeWidth, bandConstants, networkEval, stationWidth and
  curvedTerminus, the five tests that read these shaders. No expected result changes.
- One game run with a screenshot of track, a station and a train, which shows that the shaders compile. No new test.

## The rest

- Docs: code-map.md, the renderer line under "Map, rendering and strokes", gains `strokeShaders.ts`. ui-map.md, "High-speed track",
  names the stroke shaders' file: change it. ui-map.md's other mention (`FULL_FLOOR` and the crowding shares) stays right.
- Player: notices nothing. No strings, no changelog line.
- About 25 minutes. Astra.
- Waits for nothing, and T-7911 no longer matters without the markers half. No open tree changes rendererShaders.ts; t7791
  changes another part of renderer.ts. Land it before T-8357, which edits the stations' shaders, and before T-8204.

## Production files

- `trainworld/app/src/map/strokeShaders.ts`
- `trainworld/app/src/map/rendererShaders.ts`
- `trainworld/app/src/map/renderer.ts`
- `trainworld/docs/code-map.md`
- `trainworld/docs/ui-map.md`
