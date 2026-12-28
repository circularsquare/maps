# T-8206: The map never draws the whole network after an edit

**Call made mid-build, 12-28 18:31 (orchestrator, to t8206):** Neon's review: PASS, no findings. The 11.6 percent is accepted by the orchestrator: the 10 percent in the plan was a rough guess, and 6.19 to 0.72 million pieces is the result we wanted. Nothing to change in the code, and don't gather ranges any further. In notes/T-8206.md replace 'Stopped at the check' by the accepted result in one line, with the cost beside it: the first draw after an edit on the big save goes from about 64 to 96 ms. Run nothing again unless you change code. Then report with Fate: done, the same changelog line and strings: none.

Written 12-28 from reading only; nothing was run. App paths are under `trainworld/app/src/`.

## Rule
**From zoom 7 (`CULL_ZOOM`) in, every draw of the network's track and lines holds only the parts near the view.** Exceptions: none. A network of at most 3,000 segments (`WHOLE_MAX`) stays whole by its own rule (T-7650).

## What happens now
- `pickStrokes` (`map/rendererStrokes.ts:499`) starts `workBoxes` in 8 ms slices after the draw (:515, :576). With no boxes yet, :533 returns the whole set.
- Nothing redraws when the boxes are ready, so that one huge draw is also the picture that stays.
- **After a load or returned graphics:** always. `restore()` (`map/renderer.ts:1318`) clears all state and calls `setNetwork`, so both take the same path.
- **After an edit:** zoomed in to about 15 or more, or whenever no simplified copy is ready. Below that, `carryLod` (:878) keeps the shown copy with its own boxes, so those edits are already fine. The finding's "most edits" is a little too wide.

## Change
1. **`pickStrokes`:** return early below `CULL_ZOOM`. Otherwise use the copy's boxes if a copy is drawn, else `st.boxes`, built there and then if missing: `chunkBoxes(src.seg, src.count, s.boxesFrom)`. Keep the `checkPatch` comparison, then clear `boxesFrom`.
2. **Delete** `workBoxes`, its call at :515 and `StrokeLodState.boxesWorking`. `chunkBoxesLater` stays for `workBand`.
3. **Keep the rest of T-6946:** `trackFull`, copies and width refreshes stay sliced. Until `trackFull` is ready, track is drawn by ranges in view.

Boxes are built only when a draw needs them, so an edit that carries its copy builds none.

## Why at once
- **Cost:** 6-16 ms for both sets on Anita's Asia save, 569,000 segments (notes/T-4262.md:125, :156), so about 10-28 ms per million. The big save has 618,000 (notes/T-7650.md:122): about 7-17 ms. That was one sample on a busy computer; weak ones will be slower.
- **Keeping boxes for what didn't move** is already there: `boxesFrom` keeps all chunks before the first change. Keeping those after it too needs run matching, to save a few ms.
- **Drawing the previous set meanwhile** doesn't work: an edit writes into the same buffers (T-4262), so the old set is gone.

**An edit's stutter becomes:** zoomed in, the one frame that shows the edit is up to 7-17 ms longer on the big save, less when the change is late in the draw order. The first zoom past 15 after a zoomed-out edit pays it once. Panning pays nothing.

## The word in the loss line
- `graphics context lost (game, step 0)` becomes `graphics context lost (game, step 0, big)` when the last redraw was over 1,000,000 pieces.
- **Figure:** `renderer.mapStrokes`, which the page already keeps (`map/rendererDraw.ts:507`). It counts every pass, as the reports' 1.2, 5.1 and 8.0 million do.
- **Where:** `onGraphicsLoss` (`game/loading.ts:272`) takes a third function, default false; `main.ts:393` passes it. It is read in the `webglcontextlost` listener beside `lossPlace` (:290), since the notice comes 6 s later. `loadGraphicsGone` sets it false. `graphicsLine` (`game/crashCount.ts:48`) adds the word.
- **Server:** `crLine` and `record` (shonei-server `trainworld_crashes.go:91`, :109) keep any line up to 120 characters without reading it. No server change or deploy.
- **`tools/ops/graphics_losses.py`:** still matches, as it looks for "graphics context", "start", "first" and "again". Add a `big` column with its own counter: in the existing one it would double the totals.
- **Privacy page:** its "one line about the error" still covers it.

## Every reader
- `st.boxes`: `pickStrokes`, its `wholeOnly` branch (:510), `keptBoxes` through `renderer.ts:778`, `checks/t4509-zoom-edits.mjs:36`. All accept null or wait for it.
- `boxesFrom`: set at `renderer.ts:778`, cleared at :504 and in the new build. It can now last over several zoomed-out edits; `keptBoxes` already takes the smallest unchanged start.
- `pickStrokes`: `rendererDraw.ts:274` only, which also serves the station panel's map and the feedback recount.
- `mapStrokes`: `overlay.ts:284` (feedback report), plus the new word.
- `graphicsLine`: `crashCount.ts:65` and `crashCount.test.ts`. `onGraphicsLoss`: `main.ts:393` and the same test.

## What a player sees
Same picture, no new text. On weak graphics, probably fewer lost maps (the finding guesses 65% that this is a main cause).

- **Edit time:** at most one pass over the two sets per edit, in one frame, bounded above. No loop over stops, pairs or lines.
- **Derived state:** nothing new; one "still working" flag goes.
- **Goals:** none further away. Performance 2: a load gains one build of 7-17 ms. No track rule touched.

## Proof: one game, before and after
Run the script in the untouched tree (that is master), make the change, `play.mjs reload`, run it again. About a minute each once the save is open.

- **Open:** `node trainworld/checks/play.mjs start <player-big.save> --port <yours> --query nodemand=1`
- **Script** (scratch folder, `do --file`): use `overlay.afterDraw` to list `mapStrokes` and `overlay.drawMs`'s last value each time `strokeRedraws` moves.
  1. At a station, zoom 16: lose and restore the graphics with `WEBGL_lose_context`. This is also the load's path. List the first 5 redraws.
  2. Same view: one `edit({ across })`. List the first 5 redraws.
- **Pass:** the first redraw in both cases is under a tenth of master's. Expect about 4 million on master (618,000 at about 6.6 draws each) and at most a few hundred thousand after.
- **Must stay the same:** once settled (`uploads++`, `invalidate()`), the count at zoom 16 equals master's; at zoom 12 with its copy ready, an edit's count equals master's and `st.boxes` stays null; at zoom 5 all counts equal master's.
- Report the first draw's ms beside master's. If the first redraw isn't under a tenth, stop and report which set came back whole.
- **Also:** `t4509-zoom-edits.mjs` (about a minute) before and after, one run over the App logic row, because it guards `boxesFrom`. Then `npm run check --prefix trainworld/app` and `crashCount.test.ts` with two added cases: the word present, and absent on a refused start.

## What is left
Below zoom 7 the full set is still drawn until its simplified copy is ready: after a load, returned graphics, a very large edit, or an edit while the copy is being made. It isn't the same small change: working out what to simplify takes about 80 ms a set (`rendererStrokes.ts:804`). The new word will show whether it matters. Suggested task: "Zoomed out, the map draws the whole network until its simplified copy is ready".

## Docs and changelog
- `docs/architecture.md:481-484`: the full set is drawn until the copy is ready, from zoom 7 only its parts near the view; boxes are made in the first draw that needs them.
- `docs/code-map.md:626`: the script also counts losses after a redraw of over a million pieces.
- Changelog, area performance, `--fix`: "fixed the map drawing all track, even off screen, right after loading a big save or building"

## Production files
- trainworld/app/src/map/rendererStrokes.ts#pickStrokes#workBoxes
- trainworld/app/src/map/rendererParts.ts#StrokeLodState
- trainworld/app/src/game/loading.ts#onGraphicsLoss#watchGraphics#loadGraphicsGone
- trainworld/app/src/game/crashCount.ts#graphicsLine#startCrashCount
- trainworld/app/src/game/crashCount.test.ts
- trainworld/app/src/main.ts
- trainworld/tools/ops/graphics_losses.py
- trainworld/docs/architecture.md
- trainworld/docs/code-map.md
- trainworld/changelog/next.json

**Builder:** Sonnet, about 25 minutes with the runs. Judge it two days after release: running losses on computers, goal 4 per 1,000 plays, and how many say "big".

VERDICT: simplest
