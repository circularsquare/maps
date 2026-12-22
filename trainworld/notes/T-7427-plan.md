# T-7427 plan: Redraw 3b, line sizes and pictures of the five places

**Fixes from its check, 12-22 (notes/T-7427-check.md); these win over the text below.**
- T-7425 has landed. Starts after T-7374 lands (shares linePlace.ts and drawnJoins.ts).
- `STROKE_VS`'s `lt` also checks `bpShape` (`bpShape ? u_lanes.w : u_width.z * tw`), or a planned tram line gets rail width; the planned-against-built test covers a tram line.
- `pick.ts` is a production file too: its planned line `growth = 1` applies only without places (`!place && ...F_BLUEPRINT`).
- Dark blue edges outside a planned line are not built; Anita judges from the pictures.

Plan only: nothing was edited, built or tested. Checked against master f86cd5a3e and the whole diff of tree t7425. One landing, one worker, no split. Everything stays behind `?places=1` (off).

## Know first
- **Start after T-7425 lands.** Both edit the arrows, `rendererDraw.ts` and `renderer.ts`. TASKS.md has no such `after:`, so please add it.
- **A result Anita may not expect (9c).** She asked for planned lines to "look the same as normal lines". At zoom 15 a normal line is about 10.6 px wide, blueprint track is 6.6 to 8.5 px, and a planned line today is about 4.6 px. At normal width the planned line covers the dark blue edges of its track, and only its lighter colour says "planned". The plan builds what she asked for; the question is under "Not asked for".
- **No goal gets less true, and no refusal or rollback is added.** L1 ("A line's width depends only on how many lines run beside it") and L3 get truer with the switch on.
- **Corrections to landing B in T-7373-plan.md:**
  - The arrows (T-7425) and the width in `renderer.place` also need the new zoom.
  - The leftover "texture reads per train sample" is done (T-7372: 15.2 before, 8.8 now).
  - The leftover "segments a hover looks at" was only timed by T-7425, so count it once here, as a report.

## 1. Simplest model
**Invariant: a line's place is read at the zoom where size 1 has the ground as many line widths wide as it is on screen now, and a planned line with places is drawn at the built line's width.**

- The stored places are in line widths, made for size 1. Today size 2 reads them at the screen zoom, so moves come out twice too long on the ground; at 0.5 they are half as long as they should be.
- One new function, `placeZoom(zoom, size)`, gives the zoom to read at. From zoom 15 up it is `zoom - log2(size)`: size 2 reads one zoom out, 0.5 one zoom in. Between 13 and 15 the width ramp bends, so it repeats that sum with the ramp's correction until it settles, never going below 13. At size 1 it returns the same zoom.
- Nothing is stored per size: no new table, layout pass, message or texture (texture units stay 16 of 16).
- **Why nothing simpler works:** scaling the moves by size keeps ground positions right but changes the gaps between lines, which must be one line width at every size. Laying out per size means a new layout on every slider step.
- **Track rules: 0 rows added, 0 removed, 0 reworded.** R37, R38 and R39 are touched, and T-7302 rewords R39 at the switch-on.

## 2. What changes
- **`linePlace.ts`**: new `placeZoom`, beside `placeScale`, which it uses. `placeAt` and `PLACE_GLSL` don't change.
- **`rendererDraw.ts#strokeUniforms`**: sets the renderer's `placeZoom` and `u_place_zoom` from it, once per frame. Trains already read that field.
- **`renderer.ts#place`**: its width now comes from the real screen zoom. It divides by the scale at `placeZoom` today, which would be wrong once the two differ.
- **`oneWayMarks.ts#ChevronStyle#OneWayChevrons`** and **`rendererDraw.ts#strokesPass`**: T-7425's `placed` flag becomes the place zoom, so arrows and strokes read the same row. The arrows' own zoom still sets their size and spacing.
- **`drawnJoins.ts#BandView#bandView#drawnEnd`**: the view carries the place zoom. Its views at sizes 2 and 0.5 read the wrong row today. A planned stroke with places spreads like a built one.
- **`rendererStrokes.ts#pickStrokes`**: a line's zoomed-out copy is used only while the place zoom is at most 15. Copies are checked only at the first three keys, and at small sizes the place zoom passes 15 while the screen is just under it.
- **`rendererShaders.ts#STROKE_VS`**: `bpLine` is false while the line is drawn at its places, so a planned line takes the built line's path for width, pair, white middle and wires. Keep the condition on the `bpLine` line itself, because `strokeWidth.test.ts` cuts the shader from there. The lighter colour stays, and so does the missing white casing: planned lines are drawn last, so a casing would cut into built neighbours.
- **`rendererDraw.ts#strokeDraws`**: planned lines with places use the "line" look. Share one test with the `u_places` uniform so the two can't disagree.

Still narrow after this: planned lines in Traffic (until T-7433), with "side by side" off, and a line shown ahead before it has places.

## 3. Readers
| Thing | Owner | Readers |
|---|---|---|
| `placeZoom`, `u_place_zoom` | `strokeUniforms` | renderer.ts:256, 260; rendererDraw.ts:205-206, 1088 (t7425: 1090); rendererShaders.ts:478-479, 1555 (t7425: 1552); linePlace.ts:89; oneWayMarks.ts (t7425):441, 590, 663; networkEval.test.ts:463-465; strokeWidth.test.ts:104 |
| `renderer.place` | `renderer.ts` | renderer.ts:264, 268-269 (t7425: 263-265, 269, 274); rendererDraw.ts:1087 (t7425: 438, 1089); cameraFollow.ts:38; networkEval.ts:265-282, 316-319; pick.ts (t7425):179, 230-232, 496 |
| `placeAt`, `placeAlong` | `linePlace.ts` | bandConstants.ts:182; drawnJoins.ts:87; pick.ts (t7425):230; tests: linePlace, bandConstants:52-53, networkEval:443, crossoverPick and oneWayMarks (t7425) |
| `placeReach` | `linePlace.ts` | renderer.ts:269 (t7425: 265); rendererStrokes.ts (t7425):510; pick.ts (t7425):179; rendererDraw.ts:1016 through `bandReach` |
| `BandView` | `drawnJoins.ts` | drawnJoins.ts:11, 26, 29, 36, 82, 105, 145; drawnJoins.test.ts:20, 61, 66; clockInvariants.ts:44 through `drawnJoinBreaks` |
| `bpLine` | `STROKE_VS` | rendererShaders.ts:299, 310, 320, 323, 341, 430, 445, 452, 513; bandConstants.test.ts:366; strokeWidth.test.ts:35-41 |
| `lineScale` | `main.ts` | main.ts:370; rendererDraw.ts:66, 181; rendererParts.ts:131, 137, 206 |
| planned flag on line width | `STROKE_VS` | drawnJoins.ts:79; pick.ts:217 (old shift only, zero with places); networkMarks.ts:431 (no arrows on planned lines) |

Nothing to edit in `pick.ts`, `cameraFollow.ts`, `networkEval.ts` or the trains: they go through `renderer.place` or the renderer's `placeZoom`. The stroke cache already redraws on a size change.

## Deletes
- `trainworld/app/src/map/oneWayMarks.ts`: the `placed` flag, replaced by the place zoom.

The old drawing must stay while the switch is off. **T-7302 (switch-on) then deletes, because of this task:**
- `bpLine` and its branches, and the "band" look for planned lines
- `WIDTH_CHANGES.plannedDouble` in `strokeWidth.ts`
- the blueprint growth cases in `drawnJoins.ts` and `pick.ts`
- the size readers of the old bands (`pitchAt` with `lineScale`, `u_band_pitch`)
- the switch, and the narrow planned line wording in `ui-map.md`

T-7433 must land first for the parts Traffic still uses. Saves hold none of this, so nothing is converted.

## 5. What the player will see
Nothing changes with the switch off. With `?places=1`, the "Line width" slider makes lines thicker or thinner, and lines sharing track still sit side by side with no gap or overlap. Thick lines open out onto their own tracks at a closer zoom, thin lines earlier. Trains, arrows, clicks and hovers stay on the line. Planned lines are as wide as built ones, with the same side by side layout and the same white middle on high speed, in their lighter colour.

## Not asked for
Out of the build until Anita says yes.
- A planned line at normal width hides the dark blue edges of its blueprint track. Is the lighter colour enough, or should blue edges be drawn outside the line? (Judge from the pictures.)

Two older ideas also wait for these pictures: a bundle finishing its opening by itself in 0.2 s (T-7428-plan), and lines swapping sides between stations (T-7437-plan).

## 6. Edit time
No work per edit or preview, no whole-world scan, no skipped cache. One small sum per frame. The hover search reach grows with line size, as the drawing does.

## 7. Derived state
None new. The renderer's `placeZoom` is set on every draw, as today.

## 8. Production files
- `trainworld/app/src/map/linePlace.ts#placeZoom` (new function)
- `trainworld/app/src/map/renderer.ts#place`
- `trainworld/app/src/map/rendererDraw.ts#strokeUniforms#strokeDraws#strokesPass`
- `trainworld/app/src/map/rendererShaders.ts#STROKE_VS`
- `trainworld/app/src/map/rendererStrokes.ts#pickStrokes`
- `trainworld/app/src/map/oneWayMarks.ts#ChevronStyle#OneWayChevrons`
- `trainworld/app/src/map/drawnJoins.ts#BandView#bandView#drawnEnd`
- `trainworld/app/src/map/linePlace.test.ts#*`
- `trainworld/app/src/map/drawnJoins.test.ts#*`
- `trainworld/app/src/map/strokeWidth.test.ts#*`
- `trainworld/app/src/map/bandConstants.test.ts#*`
- `trainworld/app/src/map/oneWayMarks.test.ts#*`
- `trainworld/app/src/map/crossoverPick.test.ts#*`
- `trainworld/docs/ui-map.md` (the `?places=1` text: sizes read the same places, planned lines at normal width)
- `trainworld/notes/T-7427.md` (new)

## 9. Tests and done
**Fixtures:** the 4 m two-line bundle in `linePlace.test.ts`, `placeRows` and `placeShader` in `testPlaces.ts`, and the `closeView` setup in `drawnJoins.test.ts`. No Rust and no new test files.

- **linePlace:** size 1 gives the zoom back. At 0.5, 1.3 and 2 the ground is as many line widths wide at the returned zoom as on screen, wherever that zoom is above the 13 floor. The two bundled lines stay at least a line width apart at every zoom and size.
- **strokeWidth:** with places on, planned and built lines have the same width, pair width and middle gap, alone and bundled, single and double, at sizes 0.5, 1 and 2. With places off, existing expectations don't change.
- **drawnJoins:** ends sharing a place have no gap at sizes 0.5 and 2; a planned stroke spreads like a built one. Existing results don't change.
- **bandConstants:** zoomed-out copies stay within the test's existing 1 px at sizes 0.5, 1 and 2, read through `placeZoom`.
- **oneWayMarks, crossoverPick:** at size 2 the arrow and the click land on the drawn stroke.

**Commands**
- `npm run test:ts --prefix trainworld/app -- src/map/linePlace.test.ts` (same form for the others, plus `networkEval` and `strokePost`)
- `npm run check --prefix trainworld/app`
- Done: `node trainworld/checks/gates.mjs --change feature`

**Budget:** app logic: typecheck and one game run, no benchmarks. Start from the scripts in `artifacts/trainworld/scratch/t7425` (`off.js`, `on.js`, `pick.js`).

**Switch off:** the same comparison with master as T-7425, at sizes 0.5, 1 and 2, in Line and Traffic. Stop if anything differs from master in the same run.

**Switch on** (`?places=1&patch=check&invariants=1`), the five places at size 1, zoom 14 to 18 every 0.2:

| Place | Save | Where |
|---|---|---|
| Woodside | `trainworld/T-007-real-nyc.save` | -73.9012, 40.745 |
| Times Square | same | -73.985, 40.758 |
| al. Prymasa | `artifacts/trainworld/scratch/orchestrator/her-warsaw-day382-2026-12-20.save` | find in the save |
| Warszawa Zachodnia | same | 20.9604, 52.2195 |
| Warsaw East | same | 21.053, 52.2513 |

- **Sizes:** Woodside at 0.5 and 2 for a few zooms. Size 2 at zoom 16 should have the shape of size 1 at 15.
- **Planned lines:** use a planned stretch in either save, otherwise lay blueprint double track with two lines through `play.mjs`. Picture it beside a built bundle.
- **Look for** loose ends, gaps and jumps between neighbouring zooms. Fix what this change causes and list the rest.
- **Known, list only:** Hoboken and Warsaw lines 5 and 6 (T-7375), and the 70 "T-6673 check: crowding" console errors (T-6838).
- **Hover count:** segments looked at per hover at Woodside, sizes 1 and 2, beside switch off in the same run.
- **Pictures** go in `C:\Users\anita\projects\maps\artifacts\trainworld\review\`. The note names one best file per place, one for sizes and one for planned lines, by full path.

## Working beside other tasks
- **T-7374 landing A:** shares `linePlace.ts`, `linePlace.test.ts` and `drawnJoins.ts`. It edits `placeAt`, `placeKeys`, `placeLodError`, `placeReach`, `PLACE_GLSL` and `drawnJoinBreaks`; this task adds one function and edits `bandView` and `drawnEnd`. The only close contact is the `placeAt` call in `drawnEnd`. **They can be built side by side**, and the second to land rebases and reruns those two test files.
- **T-7425:** not side by side.

## 10. Estimate
**60 to 75 minutes, Opus**, more than half of it pictures. About 60 production lines plus tests. Similar tasks, launch to landing: T-7371 47 min (+119/-61), T-7373 59 min (+173/-44), T-7372 75 min (+227/-69). If the pictures show a layout fault in the stored places, note it for T-7375 and land this without it.

VERDICT: simplest
