# T-5823 plan: a click on drawn track picks that track

## 1. Diagnosis: a real fault, and not about levels

Every track click goes through `topSeg` in `app/src/map/pick.ts`:
- **Select, plain click on bare track:** `pick` at pick.ts:505, called from main.ts:715 `selectAt`.
- **Select tool hits:** `blueprintBox.under` at blueprintBox.ts:695, and `blueprintBox.trackAt` at blueprintBox.ts:595 (One track at main.ts:719, double-click at blueprintBox.ts:610).
- **Delete tool:** toolDelete.ts:54 calls `trackAt` at pick.ts:312-323.

For strokes with no bands, `topSeg` returns the first segment within the 7 px slop. It walks from the highest index down, so the last drawn wins (pick.ts:216-218, `if (!rails) return [i, d]`).

Track is drawn in edge order: built first, then blueprint (`drawOrder`, networkEdges.ts:479-484). There is no depth test (rendererDraw.ts:51) and no ordering by level. So with the pointer right on piece 130's drawn track, a later-built piece up to 7 px away (262) wins. At zoom 13.5 in NYC that is about 70 m, while drawn track is only about 2-3 px wide (rendererDraw.ts:59).

The station tool gets it right because it ranks by distance (trackSnap.ts:183-190). The "rails" branch of `topSeg` (T-5460, pick.ts:219-227) also takes the nearest track, but only once double track is drawn apart (`laneRailPx > 0`, rendererDraw.ts:219).

The same fault shows up in three more places:
- **Delete tool:** a click aimed at the raised track can remove the tunnel (toolDelete.ts:54).
- **Bus routes:** `busLayer.linesAt` (busLayer.ts:1120-1131) is documented as "nearest first" but gets the topmost.
- **Move-plan strokes:** pick.ts:318 and 479.

The level (+3 over underground) is incidental. Any two pieces less than 7 px apart fail the same way, at any level, so a player can hit this on any dense network. The track-rules precedence rule (player act first) applies: a clicked track is an explicit player act.

## 2. Simplest model and the invariant

Nothing is stored or derived. The fix is one rule inside one function, and it removes a branch.

**Invariant:** within one set of strokes, a click takes the stroke drawn under the pointer, the last drawn where several are. Where none is drawn under it, the click takes the nearest within 7 px, measured to the drawn track. A tie goes to the last drawn.

The change goes in `topSeg`'s unbanded branch (pick.ts:216-228) and copies the shape the banded branch already has (pick.ts:230-233):
- **Drawn width known:** when `wide`/`widePx` give a width and `d <= (0.5*wide[i]*widePx)^2`, return `[i, d, true]`. This is the stroke under the pointer, as now for lines drawn wide by riders (T-227).
- **Otherwise, nearest wins:** rank every candidate by `r` and drop the early `return [i, d]`.
  - `r` is the distance to the nearer drawn track when `rails > 0`, else `d`.
  - Keep only a strictly smaller `r`, so the last drawn wins a tie.

There are no new parameters and no new renderer field. Track has no `wide`, so it counts as a hairline: the nearest wins, and pieces drawn exactly on top of each other still give the one drawn on top. I'm not proposing to draw raised track over tunnels: that changes the look, and it only matters where two pieces coincide exactly.

Docs: rewrite docs/ui-map.md:1143 ("within a layer the last drawn wins") to the invariant above. Update the `topSeg` comment (pick.ts:134-141) and the file header (pick.ts:2-3) to match.

VERDICT: simplest

## 3. What the player will see

Clicking a track with the Select or Delete tool takes the track your pointer is on, even when another track runs a few pixels beside it, like an elevated line over a subway. Before, the click could take the neighbouring track if it was built later. Where two tracks are drawn exactly on top of each other, the click still takes the one you see on top. Clicking between two nearby bus routes now takes the closer one.

## 4. Files and estimate

- **Production:** `app/src/map/pick.ts` (the `topSeg` branch and two comments) and `docs/ui-map.md` (one sentence).
- **Test:** `app/src/map/crossoverPick.test.ts`, two new cases on its existing fake overlay:
  - Two parallel single pieces 4 px apart (`pxPerM` 0.5), in both build orders. A click on each picks that piece with both `pick` and `trackAt`.
  - Two pieces drawn exactly on top of each other: the last drawn wins.
- **Changelog:** one `--fix` item, map area: "Clicking a track next to another one picks the track under the pointer".
- **Estimate:** about 25 minutes of one Sonnet worker. Similar App-logic tasks on the track-drawing line took 3, 6, 18, 30 and 41 minutes (T-4565, T-4015, T-4727, T-1917, T-4248).

## 5. Edit time, derived state, readers

- **Edit time ok.** Picking is not edit work. On each pointer move, the early exit goes, so every candidate within reach is measured. Close in, track picking already works that way (rails branch, T-5460), and so do banded lines. The box rejects (pick.ts:198-207) keep it to a few segments.
- **Derived state: none.**
- **Visible:** as asked, plus the Delete-tool and bus-route cases, which follow the same rule.

Readers of `topSeg`, from a grep:
- **Change as intended (track, move plan, buses):** pick.ts:318, 321, 322, 404, 474, 479, 487, 505; blueprintBox.ts:239, 595, 695; busLayer.ts:1116, 1126.
- **Unbanded lines:** pick.ts:262, 331, 467, 472, 482. These keep "under the drawn width, topmost" and change only between strokes. `linesNear` (pick.ts:331) ranks by the returned `d`, so it now gets the true nearest.
- **Unchanged:** the banded calls at trackHover.ts:234-235, and trackHover.ts:326, which accepts only one edge.
- **Indirect readers of `trackAt`:** toolDelete.ts:54 and `checks/lib/reads.mjs` `trackPoint` (T-5811). `trackPoint` should stop reporting "a point not on its track: piece 262".

## 6. Test, game run, fixture, done command

- **Unit test:** `npx vite-node src/map/crossoverPick.test.ts`, run from app/. The fixture to copy is that file's own `overlay()`. docs/test-scenes.md holds only Rust track scenes, none for picking.
- **One game run:** on `T-007-real-nyc.save` at zoom 13.5:
  1. Use `trackPoint` on pieces 130 and 163, then `pickTrack(..., { mode: 'track' })`.
  2. Pass: each is picked on the first press, with no "piece 262" cover.
  3. Hover the Delete tool on the same points: it should name 130 and 163.
- **Gates:** `npm run check --prefix app`, then `node trainworld/checks/gates.mjs --change fix`.
- **Done:** `tasks.py done T-5823 --outcome "a track click takes the track drawn under the pointer, else the nearest within 7 px (topSeg); before, it took the last built within 7 px"`. The report should note that T-5811's owed bench click run can now go ahead.

**Not saved:** Write is disabled in this session, so I could not save this as `trainworld/notes/T-5823-plan.md`. The orchestrator needs to save the text above itself.

VERDICT: PASS (real fault; simplest fix is one rule in `topSeg`, no stored state)

## Her call (12-08 ~14:55)
"yes the 'nearest to pointer' rule can totally apply to delete tool and nearby bus routes or lines. though clicking multiple times should still cycle selection through the options so that its possible to click things even if they overlap perfectly." So: nearest stroke wins everywhere topSeg picks; a repeat click on the same spot steps to the next candidate (keep or add the cycling, check what exists today). Check gaps (notes/T-5823-check.md): the missed test caller of topSeg, and the worker-refused commands in section 6.
