# T-5764: A map of all regions by highest goal reached

**Call made mid-build, 12-30 04:16 (orchestrator, to t5764):** Good that you stopped and named the number. 219 ms, once per page, on a computer that was full, while a window opens and with the dots already there: accepted as it is, the shared outline path stays untouched. Write the number into the note and go on with what is left: the four pictures as single files in artifacts/trainworld/scratch/t5764/ (world-light.png, world-dark.png, zoomed.png where dots have become shapes, phone.png with a tapped region), the tick box with a second game, touch (tap, hold, pinch), Esc and the focus going back. Look at your own pictures before you report: are the six colors told apart at world size, do the dots of small regions read as places and not as dirt, does the key fit one row. If not, mend it. Then 'Code written'.

**Call made mid-build, 12-30 04:20 (orchestrator, to t5764):** Neon reviewed your code (main folder, trainworld/notes/T-5764-review.md, with lines): the model is right, FIX 5, all small; mend them before the pictures. (1) Draw all shapes first, tier by tier, then all dots tier by tier, so a small region is never painted over while the hover still finds it (T-5764's plan said a dot with a goal is never under one without). (2) Regions split at 180 degrees (Fiji, Chukotka, Aleutians) get a box the width of the world: give such a region its box on one side (shift the points west of it by 360 where the ring set crosses), so it can be a dot and be skipped; there may be a helper for this already, look first. (3) The first move from sea onto a region shows no tag, since ui/tip.ts reads data-tip before your pointermove: write it in the capture phase or on the window's own earlier event, as the diagram does if it has the same case, and clear it on pointerleave. (4) pctWhole from tripText.ts for the percent, not a % added by hand. (5) A share that is no known tier takes the highest tier below it, and never index -1.

**Rule.** The map colors each of the 4,950 regions by the highest goal it has reached: none, 10, 20, 30, 40 or 50% transit share. It shows this game's goals, and with "Include other games" on, the best of all your games (`notes/achievements-round-2.md` "Map of the regions").
Build after T-8346 lands. It uses `earned.goals` and `otherGames`. The map opens from the achievements view, which has already asked for the old saves' fill, so it asks for nothing itself.
## What it is drawn with
**One plain 2D canvas in the game's own centered window (`Modal`).** A second MapLibre map would hold another graphics context and tile caches, and phones run short of both. Coloring the game's own map would mean hiding the network, the bubbles and the shade of regions not shown, and moving the player's view.
- **Shapes:** the coarse outlines the game already has (`map/coarseOutlines.ts`, 300 m detail, coastal regions with their strip of sea). No new file is made or published. A game holds only the realms it shows, so opening the map calls `allPackedOutlines()`, which gets the existing `outlines.json` (17 MB, 6.6 MB with gzip) unless it is all in already. A country's view does the same. Until it comes, a region without an outline is a dot at its center, so the map is there at once. If it never comes, the dots stay.
- **Memory:** the canvas and one copy of it for dragging, about 8 MB each at 1,000 x 500 on a double-density screen, given back on closing (width and height set to 0). The outlines are the shared packed ones, about 5 MB, and stay for the page. Reading the file takes tens of MB for a moment.
- **Time:** measured in Node, reading all 1.54 million points and skipping those under 0.7 px apart takes 12 to 30 ms and leaves 43,000 (a phone's width) to 280,000 to draw. The filling comes on top: the builder times one whole-world draw and reports it. Nothing runs while the window is closed, and nothing per edit.

## Steps
1. **Best goals** (`game/goalRules.ts`): `bestGoals(stars, goals): Record<string, number>`, the highest key of `goals[zone]`, else 10 where `stars` has it. Move it out of T-8346's `earnedOf`, which then calls it. `game/otherGames.ts`: `goalsShown(others: boolean)` takes `bestGoals` of `moneyState` and, with `others`, the highest of it and every other game's `earned.goals`.
2. **Drawing** (new `map/regionMap.ts`, no Preact): `drawRegions(canvas, view, goals, colors)`. Mercator, like the game's flat map, with latitudes from a small table so no point needs a logarithm.
   - Once per outline set, each region's box (80 KB). Regions outside the view are skipped.
   - A region whose longer side is under 4 px, or without an outline, is a 2 px-radius dot at its `center`; else its rings are one path, filled `evenodd`. Zooming in turns dots into shapes by itself.
   - Order: no goal first, then 10% up to 50%, so a dot with a goal is never under one without. From 1 px = 2 km inward, a 0.5 px line in the window's background color between regions.
3. **Moving** (same file): drag to pan, wheel to zoom about the pointer, two fingers to pinch, `touch-action: none`. While it moves, the last picture is drawn shifted and scaled; 100 ms after the last move the regions are drawn again. Limits: the whole world in the box, and 1 px = 300 m, where the outlines run out of detail. `diagram/view.ts` has its own pan and wheel code tied to its picks and has no pinch: leave it, and name the copy in the report.
4. **Hover** (same file): `regionAt(x, y)`: the nearest drawn dot within 6 px, else the region whose box and outline (`inOutline`) hold the point, else none. The component writes the text to the canvas's `data-tip`, so the game's own tag shows it by the pointer, and on a phone on a tap or a hold (`ui/tip.ts`). Keep the attribute there, empty, over the sea. **A click does nothing more.**
5. **The window** (new `ui/RegionGoals.tsx`): `Modal`, class `saves-panel region-goals`, `min(1320px, ...)` wide as the schedule panel, the canvas filling the height. Under the title one row that wraps: the six colors with their labels, then the tick box. It opens on the whole world with the box off, and neither is remembered. The box is left out when no other game has a goal. It draws again when goals, outlines, theme, light or dark, or the window's size change. Pixel ratio: `drawnRatio()`. Esc, the x and a click outside close it (all in `Modal`), and focus goes back to the button. On a phone it is the same window at the screen's width less 40 px.
6. **The button** (`AchievementsView.tsx`): an icon button at the right of the title row (`ach-title`), so it is there in a sandbox too, where only other games can add color. New `Icon.world` in `map/icons.tsx`, a small world map; the globe means "country" in the game.

## Colors
CSS variables `--goal-0` to `--goal-5`, read by both the key and the canvas. Better goals stand out more from the background: darker in light mode, brighter in dark.

| | none | 10% | 20% | 30% | 40% | 50% |
|---|---|---|---|---|---|---|
| Light | #e3e3e0 | #a9dcae | #4fb9b0 | #2b8fbe | #2559a5 | #2a1a5e |
| Dark | #3b3d42 | #34569c | #2b8fbe | #4fc0b4 | #a6e0a0 | #fff3a3 |

Checked by calculation for the three kinds of color blindness: lightness only ever goes one way, and the closest two colors stay 7.0 apart (OKLab x 100; about 2 is just visible). The closest are none and 10% in light mode, for red-blind players.

## Cases
- **Old saves:** goals are in every save since they existed, and region ids that changed are carried over (`currentZones`). An older save has none until it is next opened.
- **Copies, modded games and sandboxes** give nothing to other games (T-8346). **Another player's network you are viewing** shows its own goals.
- **A goal reached while it is open** (the game goes on behind it) colors at the next draw. **A deleted game** takes its color with it.

## Strings (for Anita's review)
New: `regionGoals.title` "Region goals" (window title and the button's hover). `regionGoals.none` "No goal yet" (the key's first color). `regionGoals.others` "Include other games" (hers).
Reused: `cityDetails.trainShare` "Transit share" before the key, whose other labels are 10% to 50%. Hover: the region's name, then `achievements.goalToast` "30% transit share"; a region with no goal has only its name.
Changelog: `venv/Scripts/python.exe trainworld/tools/changelog.py add "added a world map of the goals each region has reached, in Achievements" --area other --task T-5764`
**Not asked for by Anita, listed for her:** the key with its words, and leaving the tick box out when no other game has a goal. **Left out, only if she wants them:** a click that opens the region in Cities, the other game's name in the hover, a count of regions reached.
**Docs.** `docs/ui-windows.md` "Achievements": the map, its rule and what a dot is. `docs/code-map.md`: the two new files. `wiki/points-and-goals.md`, after "The first one is the star.": "To see every region's best goal on a world map, open Achievements and click the map button." Then `venv/Scripts/python.exe trainworld/tools/wiki_build.py`.
**Tests** (App logic): `npm run check --prefix trainworld/app`; one game run with `node trainworld/checks/play.mjs` on the big player save (19 regions at 10%, 2 at 20%): the whole world in light and dark, one zoomed in where dots have become shapes, one at phone size with a tapped region, the tick box with a second game. Then `node trainworld/checks/gates.mjs --change feature`.

## After the check (this wins over the steps)
From T-5764-check.md (simplest, pass with fixes). T-8346 is on master.
- **Tests:** also `node trainworld/checks/i18n.mjs` and `npm run test:ts --prefix trainworld/app src/workers/saveFile.test.ts` (step 1 moves code out of `earnedOf`). `changelog.py add` with `--by <tree>`.
- **Touch:** `data-tip` is written on `pointerdown` too, a tap that doesn't move sends no `pointermove`.
- **All outlines arriving in a huge game:** `applyData` then follows every track into its region again (`trackZones.ts`) and posts 5 MB to the worker, once a page. Time that moment on the big player save, with the map open. Over 200 ms in one go: stop and report where it goes, before anything is changed there.
- Anita sees pictures before it lands: the whole world in light and dark, one zoomed in, one at phone size, each a single file. It stops at "Code written".

## Production files
- `trainworld/app/src/game/goalRules.ts`
- `trainworld/app/src/game/otherGames.ts`
- `trainworld/app/src/workers/saveFile.ts`
- `trainworld/app/src/map/regionMap.ts`
- `trainworld/app/src/map/icons.tsx`
- `trainworld/app/src/ui/RegionGoals.tsx`
- `trainworld/app/src/ui/inspector/AchievementsView.tsx`
- `trainworld/app/src/ui/achievements.css`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-windows.md`
- `trainworld/docs/code-map.md`
- `trainworld/wiki/points-and-goals.md`
- `trainworld/wiki/read/points-and-goals.md`
- `trainworld/changelog/next.json`
