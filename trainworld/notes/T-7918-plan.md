# T-7918: a loading save shows what it can as soon as it's known

**Call made mid-build, 12-26 19:35 (orchestrator, to t7918):** Good, honest report. Neon's review: artifacts/trainworld/review/t7918-T-7918-final-20261226192809267814-neon.md, FIX 1, 2, 3, 4. Decided: 1: fix it: a nearby city's full copy for the helper waits for the load's own downloads like the bubble copies do, and never downloads a pack a second time that is already on its way. 2: a player can't open a save over another without a page reload (notes/T-7920-plan.md), so check that by reading; if it holds, change nothing and say so in the notes in one line. If you find a way it can happen, stop and report it. 3: approved change to the plan: during a load, bubble copies that are out of view are closed by the same rule as after a load, so memory doesn't grow while panning for minutes. Keep the plan's rule for everything else in sweep. Write it into notes/T-7918.md as the changed rule. 4: fix it as proposed. Then finish the proof, two game runs at most, on the typical save: (a) camera nearer the western edge of Nagoya's zone so Osaka is among the three nearby: bubbles there before the first solve is done; sample nearbyShown and the Traffic widths separately from card removal, every second from page load. (b) reopening the same save (continue=1): when do Traffic's widths come against the card going away. If they still come late, find by reading what holds them (the trafficWidths request or the placeFigures layout) and fix that if it is within this plan's files; otherwise say which and why. Report memory of the helper in both. Then typecheck, both test files, gates.

**Call made mid-build, 12-26 21:06 (orchestrator, to t7918):** The landing agent held this: while a save loads, nearby cities' gray copies are requested and opened before the viewed city's own bubbles are drawn. On the typical save at Nagoya with one solving worker: Nagoya's copy opens at 2.3 s, Shiga's is requested at 2.3 and opened at 2.9, Osaka's requested at 2.9, Nagoya's bubbles are drawn only at 3.0. On master only Nagoya is requested before its bubbles. Cause by its reading, check it: in demandClientPacks.ts the loop over drawnZones() holds a nearby zone only while a copy is opening or while nearbyWaits sees the load's packs downloading; neither looks at whether the viewed city's bubbles are drawn; fetchAux uses the same nearbyWaits. The rule that should hold: during a load, nothing of a nearby city (gray copy or full helper copy, request or open) starts before the viewed city's bubbles are up. Put it in the one shared condition, not in two places. Mind the ends: bubbles switched off (None), a viewed place that is in no city, a viewed city that fails or is not built, a pan to another city during the load: the wait must always end, and wake the queue when it does. Add the cases to cityBubbles.test.ts. Check with: TW_CORES_WANT=2 SMOKE_ONLY=bubbles node artifacts/trainworld/scratch/t7918/order-tree-typ.mjs (it prints the order; its 'real save counts' FAIL is expected). The tree is rebased with a work-in-progress commit: build on it. Report the new order list, and that Osaka's bubbles still come before any trip figures.

**Call made mid-build, 12-26 21:08 (orchestrator, answering t7918's question 1):** No probe file in checks/, please: one-off scripts don't belong there, and you don't need the run. Finish the code and the tests in cityBubbles.test.ts, typecheck and gates, then report. The landing agent wrote the order script, so it adds the first-figures event and runs it on your tree. Say in the report which moment you took as 'the viewed city's bubbles are up', so it can compare with the drawn time it prints. Question: "The supplied order-tree-typ.mjs has no trip-figure event and starts a Vite unless passed a URL. PowerShell env prefixes run sandboxed with no ledger. May I use a temporary trainworld/checks/t7918-probe.mjs that sets TW_CORES_WANT=2 and SMOKE_ONLY=bubbles, passes the hosted :6147 URL and imports the supplied scratch order script, with an added first-figures event in that script? I prefer this to a second run. Or please provide a trusted entry point with the env set and first figures logged."

**Call made mid-build, 12-26 21:27 (orchestrator, to t7918):** Neon's third look, artifacts/trainworld/review/t7918-T-7918-final-20261226212140328986-neon.md: FIX 1. With a city selected while the save loads, focusFirst stays true for the whole load, so nearby cities would wait for all of it. Read the finding, check it against the code, and fix it where the state is worked out (it suggests cityBubbles.ts focusMissing), so that the wait ends in every case where the viewed city's bubbles won't be drawn by themselves; add the selected city to cityBubbles.test.ts. The Nagoya order run passed on your fix (nothing of Osaka before Nagoya's bubbles, Osaka's bubbles 20 s before the first figures), so keep the rest as it is. Typecheck, the two test files, gates, then report in a few lines. No browser run.

**Call made mid-build, 12-26 21:29 (orchestrator, answering t7918's question 1):** You are right, I read intercityView.ts cityMode myself: zoomed in, a selected city keeps its local bubbles (T-885), and zoomed out nothing is nearby. No logic change; only add the zoomed-in selected city to the test, note the disagreement in one line in notes/T-7918.md, and report. Question: "Neon FIX 1 disagrees with intercityView.ts 346-354. For city selection cityMode returns out ? selected : null, out is zoom <= OVERVIEW_ZOOM. Above it local bubbles still draw by design T-885, below it nearbyZones is empty. Blanket exclusion risks breaking focus-first when selected. I recommend keeping zoomed-in city selection waiting and testing it, using actual cityOverview state for suppressed local bubbles only if desired (also true during mapBlank so could release too early). Should I just add the zoomed-in selected test and no logic change, or apply the blanket exemption anyway?"

Written 12-26 by reading master at fcb38e6b0. Neon's check (T-7918-check.md) is folded in. Nothing was run; times are from notes/T-7914.md, T-7914-loading.md, T-7919.md and handoff.md.
Anita, 12-26: a save that is still loading is a game in use. The card doesn't cover the map; never hold back, skip or leave broken something on the map because the card is up.

## Each row of T-7914-loading.md on today's master

Typical save, first opening, seconds from opening: first figures about 43, card gone 53, final 61. Opened again with a kept result: card gone 9, final 35.
Big save: gray bubbles 54, card gone 532, final 830 in one run. Other runs of it gave very different times (first final at 2,077 s), so read "minutes".

| Row | Still seen? | What and how long |
|---|---|---|
| 1, 3 | gone | T-7914 |
| 2 city in view without early figures | half gone | T-7919 step 1: colors at 43 s, not 63. Before that it is gray. Typical: under a minute. Big: gray from 54 s to about 556 s |
| 4 bubbles of the cities beside | half gone | A city the lines reach gets colors at the first figures (T-7919, by reading), nothing before: about 35 s typical, minutes big. A city no line reaches has nothing until the card goes, then has to open: 45 s or more, minutes big. The station tool's count there says "Calculating trips" as long |
| 5 Traffic widths | yes | Plain lines until the whole final. First opening: 18 s after the first figures. Opened again: 26 s after the card is gone, with final widths in hand all along. Big: minutes |
| 6 status tag | yes, and longer than noted | "Terrain could not load" (click to retry), "Downloading terrain…", "Loading map…" are hidden while the card is up. With the card closed the load's own line still goes before them, so a failed terrain is unseen for the whole load |
| 7 a city's loading bar | yes | Hidden for the whole hold, also with the card closed: 53 s typical, minutes big |
| 8 line edited mid-load | yes | No "calculating trips…" on it, no notice that an edit made a line inactive, for the hold |
| 9 "Updating the network" | yes | Hidden while the card is up |
| 10 blocked base map note | yes | Hidden for the hold |

No other task has rows 8 to 10. They break the same rule and are a line or a few each, so they are in here.

## The rule

**What draws asks for the best figures there are now, and is told when better ones come. It never asks whether a load is on.** Better means: nothing, then an estimate, then a final; a final is never replaced by an estimate.
**The card stands in only for the load's own news** (its stage, its bar, its time left). Everything else the tags say is said with the card up too.

Two questions stay allowed, since they are about the figures and not the card: "is this game's network in yet" (`gameLoadArmed`; before it, what is in hand can be the last numbering's) and "is this a phone" (one worker solves and draws).

## Landing 1: figures on the map (rows 4 and 5)

1. **Row 4**, `demandClientPacks.ts`. `drawnZones` lists the cities beside the view during a load too, except on a phone with no kept result on screen (`phoneLoading`, which `bubbleCopy` tests already).
   Then `bubbleCopy` gives them their gray drawing, and the first round that has them their colors, with no code in the map.
   `nearbyOpen` stays for `ensure` and `openCrossed`: cities only track crosses still wait for the load to end.
2. **The load's downloads go first.** In `openCopies`, during a load, a copy for a city beside the view waits while a pack of the load is still downloading. `postMarkets` has that test for city packs: make it one helper, with markets and `fetchingUndecided` counted here.
   **What wakes it:** `postMarkets` runs after every city or market download, so it calls `openCopies` first, before its early return. Without that the copy waits until some pack is open in every worker, much later than its download.
   The order after that is there already: the city in view first, then one at a time.
3. **Row 5**, `demandViews.ts` `heldWidths`. It takes nothing until this game's network is in (`!gameLoadArmed()`, asked once, ahead of all three; it replaces the `gameReady` test). Then it takes a set of figures when one of these holds:
   - it is final and nothing is calculating (as today);
   - nothing is in hand: whatever there is, a kept result or an estimate;
   - what is in hand is an estimate, and the new one has figures for more lines.

   So a kept result's widths come with the network. A first opening's change at most three times: the city's own lines, all lines, the final. Rounds between change nothing, and an edit in a running game changes nothing, as today.
   Put the choice in a pure function beside `ridersWidths` in `demandLayers.ts`, so the test can call it. Days with no view in them drop the widths in hand.
   **Changed 12-28 by T-7920:** `figuresKept` is gone: figures leave the page when the game's number moves and come back with their own network. `gameReady` is the likely signal here; read docs/demand-runtime.md "Whose figures they are" and settle this step again first. The old text:
   `figuresKept` joins what `rebuild` watches and compares: it is what moves when a kept result's own network comes in, and the days in hand don't change then. `gameReady` stays in both lists: `gameLoadArmed` is no signal, and with trips off `gameReady` is what moves.
   The line panels show the same estimates already, so the widths agree with them.
4. **Copies close during a load.** `sweep` does nothing during a load, so on a computer each copy would stay to its end beside the city's full one. Its first step (`redundant`: copies that a shown solve covers and no bubbles use) moves ahead of that early return, once the load's network is in. The rest of `sweep` still waits.
5. Docs: demand-runtime.md "The first drawing"; ui-demand-views.md L113-118 (when widths change) and L299-304 (nearby cities open "only after the startup load": now true of the full open only); the comments at `nearbyOpen`, `drawnZones` and `sweep`.

**Memory:** the helper worker had 33 MB with one city and 97 MB after eight (T-7552.md), about 9 MB a copy. Up to three cities beside the view: about 27 MB, 1% of Tokyo's load peak (2,675 MB).
A city the lines reach also has its full copy there during a load, as on master (`cityCells` asks for it). With step 4 its gray copy goes once its colors are drawn. Copies of cities no line reaches, and of any panned past before the first figures, stay until the load ends or a solve covers them: about 9 MB for each city the player looked at. That depends on panning, not on the save, so the big save isn't run for it.

## Landing 2: the tags (rows 6 to 10)

1. `loadingCardShown` moves from ui/LoadingScreen.tsx to game/loading.ts, since the map reads it too.
2. **Row 6**, `StatusTag`. Order: demand or a city failed (as today), then **terrain failed**, then the load's line if the card is closed, then the rest in today's order.
   With the card up, only the load's own lines are skipped: its stage, "Loading data…" for want of figures or bubbles, "Calculating trips…" here or in N cities, days behind, "after your change". What shows then: terrain, map tiles, edits held while paused, what a click waits for.
   Work out each skipped case once at the top (`!card && …`) and use it for the words, the hover and the bar: all three walk the same list, and a mismatch gives a hover about something else. The `stopped` case loses its card test too.
3. **Row 7**, `startZoneLoading`: bars hide only while the card is on screen (`loadingCardShown`). A load's cities have the card's own share, so under the card they would say the same three times.
4. **Row 8**, `startLineFigures`: the `clock.held` test goes. When `gameStamp` has moved since the last world, `prev` becomes null and `settleAll()` runs, so a load's first world is what later ones are compared with, and what changes after it is the player's.
   "loaded" sets `gameStamp` before that world comes, and the worker sends one state, then the network. A repair and a side switch move it too.
5. **Row 9**, `BusyTag`: drop the card test. A big save then also says "Drawing the network" in the moment before its lines appear.
6. **Row 10**, `basemapNoteShown`: `gameReady` becomes `!mapBlank` (still not over the start menu).
7. Docs: ui-panels.md L259-260, L1995-1996, L2019; the headers of zoneLoading.ts, BusyTag.tsx and BasemapNote.tsx.

## Row 2 is left out

- It is T-7919's step 2, planned there with its own limits and drop rule. Building it here would do it twice.
- **Typical save: step 1 is enough.** The most there is to win is under 43 s.
- **Big save: step 1 is not.** The wait from gray to colors was about 500 s, so step 2's test (a quarter of the wait and over a minute) looks met. Missing is when Cairo opened and when the whole solve was sent: a one-city estimate can only run between those two.
- **Cost:** what T-7305 took out was a second set of workers: 343 MB on Tokyo, 918 MB on Belgrade, 32 to 37% of the load's CPU. Step 2 uses the solving workers, which hold the city already, so no second copy. Its real cost was never measured; its limit is 5% of peak memory and 2% on the final.

## What goes

The `s.loading && city === BESIDE` skip in cityBubbles.test.ts, `BusyTag`'s and the `stopped` case's card tests, `zoneLoading`'s own version of "card up", the `clock.held` test in lineFigures.ts, `gameReady` in BasemapNote.tsx and in `heldWidths`' choice.

## Proof

- **cityBubbles.test.ts:** the skip above goes, so every purpose is asked for a city beside the view in "a save still loading". The copies' block gets one case: a load on and a pack downloading, no copy beside the view is fetched; the download done, they follow in turn, with no pack opened in between. One more: colors drawn during the load, the gray copy is closed. The phone case also asks for `BESIDE`.
- **demandLayers.test.ts:** nothing in hand and an estimate: taken. More lines: taken. The next round with the same lines: not. A final: taken. An estimate after a final: not. A kept final while calculating: taken once. Network not in: nothing, also for a final with nothing calculating. Days with no view: dropped.
- Commands: `npm run test:ts --prefix trainworld/app src/game/cityBubbles.test.ts`, and the same with `src/map/demandLayers.test.ts`.
- Expected results that change: only the skipped rows, which now have an answer.
- **One game run for landing 1** (typecheck first): player-typical from the start menu, 3 cores, bubbles and Traffic on, Nagoya in view with Osaka on screen (no line reaches Osaka in this save, T-7914.md). Card still up: Osaka gray, line widths at the first figures. Then open it again: widths there when the card goes. Read the helper worker's memory before the card goes and at the end.
- **Landing 2:** typecheck and one short run with terrain and map tiles blocked: "Terrain could not load" with the card up and with it closed, a click tries again; a line edited mid-load says "calculating trips…"; bars show once the card is closed. One screenshot of each card state.
- No perf_bench: row 2 is out.

## What could go wrong

- **A load's own later state read as an edit (row 8).** By reading, only one can change a line: streets that failed to download and came later, which retime their buses. In the run, no line may say "calculating trips…" on an untouched opening.
- **Widths under another game's line numbers (row 5).** Today `gameDays` guards this. T-7920 deletes it; the `gameLoadArmed` test and the drop of emptied days are what hold then.
- An estimate's widths differ from the final's: the first round sends everyone the fastest way. They are replaced at the final, as the bubble colors are.

## Left out

- An edit while a save loads starts its trips again: T-7944.
- The "Keep" table of T-7914-loading.md: the clock, score, detail levels, install and backup notes. Copied track from another tab too.
- Phones: cities beside the view wait until the load ends, or a kept result shows.

**Player text:** none new. Shown in more places, all reused: "Terrain could not load", "Downloading terrain…", "Loading map…", "Trips recalculate when you unpause", "Loading {name}…", "Calculating trips in {name}…", "Updating the network", "Drawing the network", "calculating trips…", the base map note.
**Changelog**, landing 1, two items: "nearby cities show their bubbles while a save loads", "line widths in traffic show sooner when a save opens". Landing 2: none.

T-7920 also edits demandViews.ts, cityBubbles.test.ts, demand-runtime.md and loading.ts (other functions): one after the other, any order.

## Production files

Landing 1 (Opus or Astra, about an hour with its run; a wrong condition fails without a sound):
- `trainworld/app/src/workers/demandClientPacks.ts#nearbyOpen#drawnZones#phoneLoading#openCopies#postMarkets#sweep`
- `trainworld/app/src/map/demandViews.ts#startDemandViews`, `trainworld/app/src/map/demandLayers.ts#ridersWidths` (and the new function beside it)
- `trainworld/app/src/game/cityBubbles.test.ts#*`, `trainworld/app/src/map/demandLayers.test.ts#*`
- `trainworld/docs/demand-runtime.md`, `trainworld/docs/ui-demand-views.md`, `trainworld/changelog/next.json`

Landing 2 is its own task, T-7945 (notes/T-7945-plan.md has its files); no file in common, either can go first.
