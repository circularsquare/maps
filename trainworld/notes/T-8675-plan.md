# T-8675 plan: the phone's track tools fit the screen
Plan, 2027-01-01, third version, for after 0.6. Read in the code and measured on the pictures of def061ce6 (390 x 844); nothing was run. [E] = estimate.
Anita, 01-01: "phone looks fine ... swiping is fine". So the selection bar keeps its one row, its order and no scroll hint.
## Rule
**For a finger, tick, undo and cross have one fixed place, in the note row under the map. Only the figures and the drag ring stay by the point, and the figures keep clear of the bars.**
## What is wrong, and where
1. **Tick, undo and cross** (`placeTouch`, `map/toolTouch.ts`) are held 8 px inside the whole map and know nothing of the bars. In the pictures the clear map is 227 px high; buttons, figures and the 44 px gap need 152 on one side of the point, so they often land on a bar.
2. **Plus and minus** in the selection bar are 14 px, widened by T-8569 to about 21 x 17 because the two sit side by side in 40 px.
## Who shares it
Track, station, Delete, and bus, ferry and station building (`drawTool`) all use the same buttons, so step 1 covers them together. Line stops act at the first tap and the pencil has no tick: unchanged.
## Steps (about 120 minutes [E])
1. **One place for the buttons, 80 min.**
   - *Where.* In `ToolNotes.tsx`, `Notice` and `TouchBar` go together in one new box, `.tool-foot`, the last child of `#tools`: note at the start, buttons at the far end, bottoms level. `#tools` already sits right above whichever bar is at the bottom, or 10 px from the map's edge with none. Nothing is measured or searched for.
   - *Kept free from the start.* While one of the six tools is in hand and `touchInput` is true, the box is there at its full height (54 px) with a background, before any point exists. So a tap can't land where the buttons will appear, and the second tap on a point never hits undo or cross. This is the cost: about 26 px less map than with the note today, and about 60 for bus, ferry and building, which have no bar of their own below.
   - *Long notes.* They wrap and grow upward; the buttons don't move. Bus, ferry and building notes have buttons of their own (`.bus-acts`), so there the note goes above the buttons. At 320 px the plain note keeps about 140 px.
   - *Two crosses.* While the buttons show, the note's small cross (leave the tool) is hidden, so it is never beside the tick. The red cross first drops the point or ends the run, then the small one is back.
   - *Taken out.* The bar's host on `document.body`, its place in `placeTouch`, `touchActions.drawn`, `TOUCH_GAP_PX` in `toolParts.ts`, and `touchPoint()` in ferry and building, which show no figures to a finger. Keep the class `.touch-bar-host` on the new wrapper: `checks/lib` finds the buttons by it. On the globe's far side only ring and figures hide.
   - *The lower right corner belongs to the tool in hand.* While the box is there, the issues button and its list (`.trouble`) are hidden, and come back as they were when the tool is put away. On a phone the track and station bars already lie over the button, so a list left open can't even be shut there today. Moved above the row it would take map, and an open list (up to 260 px) would cover all of it. The map credit stays in view: it takes the corner as it does with no issues (the `#map:has(.trouble)` margin in `style-main.css` leaves this case out), and `#tools` ends 44 px short of the map's right edge, except in the phone layout with a tool bar below it, where the bar lies over the credit as today.
   - *Figures.* The anchor is `tk.touchAt`, else the track's or station's start as now, else the draw tool's `touchPoint()`, which becomes optional in `drawTool.ts`: only bus has one, returning its `touchAt`, the one point its figures show for. `placeTouch` puts the tag with `placeMapTagRect` (`map/labelLayout.ts`), above or below by today's rule (away from the start). Boxes to avoid: a 44 px square on the point, `.map-top-left > *`, `.map-search`, `.map-sky`, `.map-top-notices > *`, `#tools > *`, `.tool-bar`, `.tool-bar-pop`, `.tool-chip`, `.blueprint-bar`, `.blueprint-levels`, `.map-zoom`, `.demand-stopped-note`. Each is its own box, so the narrow icons at the left don't shrink the band. Read all boxes before writing. With no clear spot it takes that function's own fallback, inside the map: figures may then touch a bar, buttons can't. Tag at most the map's width minus 16 px.
2. **Plus and minus, 25 min, CSS and two class names.** In `@media (pointer: coarse)`, in place of T-8569's `::before` areas: the track picture is a grid, minus at its left, plus at its right, top pair for the top side, bottom pair for the bottom side. Buttons 40 wide x 36 high, reaching 40 through the bar's padding; icons 16 px. The bar grows about 10 px in height and 80 in width (40 on single track, which has no minus). `TrackPicture.tsx` names the pairs top and bottom, since `WholeOnly` wraps them when greyed and `:first-child` then fails; the order in the page stays, `checks/lib/reads.mjs` counts on it.
3. **Docs and changelog, 15 min.** `docs/ui-building.md`: "The control bar", the plus and minus; `docs/ui-panels.md`, "Trouble list": hidden meanwhile. One raw changelog item.
## The check's cases
| Case | Now |
|---|---|
| Landscape, or under 560 px high | The phone layout drops, tool bar on top, `#tools` at the map's bottom left: the buttons are there, with no rule of their own |
| Keyboard open | Nothing is placed by height, so nothing to go wrong; if the keyboard covers the map's bottom, the buttons are back when it closes |
| 320 x 568 | Buttons fit; the clear map is small, roughly 40 px [E], today about 60. The divider above the dock gives more |
| A pop-up open (level, type, Advanced) | `#tools` hides as today, buttons with it; the waiting point stays, and they are back when it closes |
| Closed building outline, sticky side, `lo > hi` | Gone: no side is chosen for the buttons |
| Mouse in a narrow window | Step 1 goes by `touchInput`, step 2 by `pointer: coarse`: no change |
## Is it worse for the player?
The tick is further from the point, up to a map's height on a phone and more on a tablet. I think it is still better: it is near the thumb and always in the same spot, and a second tap on the point or its ring confirms as now. The free half of the track bar's second row would cost no map, but the station bar and the bus tools have no such space.
Not in this task: no text changes, no scroll hint, no new order of the actions, no folding of the map's mode buttons.
## Tests and pictures
- New `map/labelLayout.test.ts`: with the real boxes at 390 x 844, for points every 10 px in the clear map, the figures touch no box. Typecheck, `ui/rtlCss.test.ts`.
- One touch run, `play.mjs --phone`. Pictures: 1. a segment ending just above the note; 2. the same at 390 x 664; 3. 844 x 390; 4. 320 x 568; 5. a bus line with a point waiting, on a network with issues and the list left open; 6. a double track selected; 7. a single track. A second tap at the lowest free spot must place, and a tap 15 px off a plus's middle must add one track.
- With a mouse: the track tool and a selection at 1400 and at 390 px wide, the same as before. No benchmark.
## Done when
- In pictures 1 to 5 the buttons are at the far end of the row, whole, and cover no bar; in 1, 2 and 5 the figures can be read and cover none either. In 3 and 5 the map credit is clear; the list is open again after the tool is put away.
- Plus and minus answer within 40 x 40 px, apart from each other. The mouse pictures are unchanged, and the docs say the rule.
Builder: Sonnet, one landing. Track rules: none added or removed. Goals: none made less true. Player's strings: only the changelog item.
## Production files
trainworld/app/src/map/toolTouch.ts
trainworld/app/src/map/toolParts.ts
trainworld/app/src/map/tools.ts
trainworld/app/src/map/touch.ts
trainworld/app/src/map/drawTool.ts
trainworld/app/src/map/busDraw.ts
trainworld/app/src/map/ferryDraw.ts
trainworld/app/src/map/buildingDraw.ts
trainworld/app/src/main.ts
trainworld/app/src/ui/ToolNotes.tsx
trainworld/app/src/ui/TouchBar.tsx
trainworld/app/src/ui/TrackPicture.tsx
trainworld/app/src/ui/style-main.css
trainworld/app/src/ui/style-screens.css
trainworld/docs/ui-building.md
trainworld/docs/ui-panels.md
trainworld/changelog/next.json
