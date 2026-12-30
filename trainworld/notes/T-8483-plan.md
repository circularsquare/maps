# T-8483 plan: the map says when the city in view is deactivated

**Call made mid-build, 12-30 17:53 (orchestrator, answering t8483's question 1):** B: the small New York game on :6160. Deactivate New York in the Cities panel as a player does, one picture in each theme, plus one read with the city active again (no tag). Her big Asia save isn't needed, it takes minutes and the cores are full. Check that the tag shows when bubbles are on, and that the words are the ones from deactivatedCity.ts. Question: "diag_report.mjs --extract-save on trainsworld-diagnostics (73).json in Downloads was refused by the tool permission check. Code edits, typecheck, cityBubbles.test.ts, gates, vite-config and changelog t8483-1 are all done and passing. How should I get the deactivated-city screenshot in both themes (and the 3 tag reads)? Options: (A) Provide an already-extracted save path inside maps/artifacts or allow diag_report.mjs --extract-save so I can reload it in play.mjs; (B) Use the open nyc game on :6160 (after play.mjs reload): lay a small line, deactivate NYC via Cities panel Save and reload, then c"

**Call made mid-build, 12-30 18:13 (orchestrator, to t8483):** Opus's review: C:/Users/anita/projects/maps/artifacts/trainworld/review/t8483-T-8483-final-20261230181022299890-opus.md (FIX 1, 2). Check both in the code, then mend them. 1: the note also shows when zoomed far out if a trip purpose is picked or a bubble is selected, because cityOverview is false there. The plan wants it gone when the view zooms out, so also require !zoomedOut.value (exported in map/intercityView.ts:182); keep cityOverview for the blank map, the city picker and Travel time to here. 2: on a map column under 520 px the status tag from MapSky (TopBar.tsx) stays on top of the open network diagram: leave out its sky-status block while diagramShown is on, with no extra condition in StatusTag. If something that must be seen during the diagram is in that block, say so and ask. A test for 1 if the condition can be tested without the game (put it beside inactiveInView if that is the simplest place), and correct the docs sentence if it needs it. The tree is rebased onto today's master with your work committed as WIP: don't rebase. Then typecheck, the city bubble test, Vite config, gates, and one short game look at zoom 5 with one purpose picked, and at a phone width with the diagram open. No player text changes. The deactivate button is not yours: it becomes its own task. Update notes/T-8483.md, end with Fate: done.

Written 12-30 against master 058ec1a3c and tree t8482 as it stood. Code read, nothing built or run. One landing after T-8482, app only: no Rust, no WASM build. Cause: notes/diag-asia-bubbles-2026-12-30.md.

## Rule
**With trip bubbles on and zoomed in to where a city shows its own bubbles, a deactivated city at the middle of the view is named in the status tag whenever the tag has nothing else to say.**
Today the tag is silent there: `focusMissing` leaves deactivated cities out, rightly, since no bubbles are coming, and nothing else speaks for them. Nothing saved, no goal made less true, no track rules touched.

## What the player will see
Close in on Osaka with bubbles on, the tag right of the demand buttons (on a phone, under the day and night picture) says "Osaka is deactivated". No bar, no color, same look as "Trips recalculate when you unpause". Hover, or tap on touch: "Activate it in the Cities panel to see its trips". It goes when the view moves to an active city, zooms out, or bubbles are set to None.

## Settled
1. **Which city**: `viewedZone`, the city the middle of the view is in or within reach of. Not `activeCity`: a selected station or bubble keeps that one (and the name in the top bar) on another city while the view moves on.
2. **Several in view**: only that city counts. A deactivated city beside an active one says nothing until the view moves to it.
3. **When**: bubbles on (`display.commuters`) and `cityOverview` false. `cityOverview` already covers zoom 8.5 and under (gray bubbles there), the Deactivate cities map, Travel time to here (its own legend says the same words) and a blank map. Not with trips off (`tripsOff`) or after demand stopped (`demandStopped`).
4. **What wins**: it comes last. Failures, held edits, terrain, "Calculating trips…", loading data, the map and a click's wait go first, in today's order: they pass, this stays. While the loading card is up the tag shows it at once, since "Calculating trips…" is the card's then.
5. **No click**. Starting the pick (`startPickingCities`) zooms the map out to all cities, too much for a stray click on a tag, and the legend's same words can't be clicked either. The hover names the place.
6. **Cities outside the chosen regions: different, no tag.** They are drawn dark with a "Show {name}" button on them, so the map already says it, and they aren't deactivated. No code: `viewedZone` is null there.

## Steps
1. `app/src/game/cityBubbles.ts`, beside `focusMissing`: `inactiveInView`, a computed giving `viewedZone.value` when `display.value.commuters` and `isInactive(id)`, else null.
2. `app/src/ui/StatusTag.tsx`: the held-edits branch returns its own tag with no bar, and this would be a second copy. Instead a `note: { text, tip } | null` is set by the held branch (same place in the order) and by a new last branch, where `!stopped && !tripsOff.value && !cityOverview.value && inactiveInView.value` gives `deactivatedCity(id)`. After the chain, one exit does `waitOn(null); tickBar(false); tickSlow(false)` and returns the note's tag, or null with no note.
3. `docs/ui-panels.md` "Status and busy tags": the rule above and its place in the order, two sentences.
4. One changelog item: "the map says when the city in view is deactivated", `--area demand --task T-8483`.

## Strings
None new. Both come from T-8482's `ui/deactivatedCity.ts`, used unchanged, so tag and legend can't differ:
| Key | Where | Text |
|---|---|---|
| `cities.deactivatedHere` | status tag | "{city} is deactivated" (reused from T-8482) |
| `cities.deactivatedHereTip` | its hover | "Activate it in the Cities panel to see its trips" (reused from T-8482) |
The words are the game's own: "Deactivating cities", "Activate all", "deactivated city ({city})". Only the changelog item is new text.

## Readers (grep)
`.status-tag` is read by `workers/demandTrace.ts:55` (diagnostics, which will now record these words) and `checks/every-pack-opens.mjs:77`. `focusMissing` and `bubblesWaiting` don't change, so bubble loading doesn't either.

## Tests and done
- `src/game/cityBubbles.test.ts`, one new block: with the city in view deactivated and bubbles on, `inactiveInView` is that city and `focusMissing` is false; null with bubbles off, with only the city beside it deactivated, and over dead space; still the viewed city when `activeCity` is another. No expected value changes.
- `npm run check --prefix trainworld/app`, then `npm run test:ts --prefix trainworld/app src/game/cityBubbles.test.ts`.
- One game run on Anita's save: `node trainworld/tools/diag_report.mjs "C:/Users/anita/Downloads/trainsworld-diagnostics (73).json" --extract-save <scratch>/asia.save`, then `play.mjs start` on it. Bubbles on (D key), `wait.final()`, then read `.status-tag` at Osaka (135.50, 34.69) at zoom 11 (the text and its hover), Bangkok (100.50, 13.75) at zoom 11 (no such text) and Osaka at zoom 8 (no such text). One screenshot, Osaka at zoom 11.
- Done when those three reads are right and the screenshot shows the tag.
Budget row: UI, text, CSS (typecheck + 1 screenshot; no benchmarks), plus the one test file.
Estimate: 15 min for the builder, most of it the typecheck and the save's load (trips were final 60 s in for Anita).

## Trees at work
- t8482: must land first (`deactivatedCity.ts` and its two strings). It also edits `ui-panels.md`, in the Settings section.
- t8472: also edits `ui-panels.md`, in another section. No app file in common.
- All three add to `changelog/next.json`, through the tool.

## Production files
- `trainworld/app/src/game/cityBubbles.ts#inactiveInView`
- `trainworld/app/src/ui/StatusTag.tsx#StatusTag`
- `trainworld/app/src/game/cityBubbles.test.ts`
- `trainworld/docs/ui-panels.md`
- `trainworld/changelog/next.json`
