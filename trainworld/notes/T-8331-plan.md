# T-8331 plan: one loading bar that only goes forward, conversion included

Read on master on 12-29; nothing was run. The fault is in T-8323's game look (typical save, v0.4). **Worth doing, small: it mostly deletes.**
**One thing first:** the separate converting bar was Anita's design of 12-11 (T-6244: a card with "its own bar, then the normal card"). This task turns that round, so she should say yes (question below).
**The rule afterwards:** one load has one bar and one percent, from the pick until the clock starts. Converting an old save is a part of that wait, not a wait of its own.
## The cause
- The load's bar is one `Wait` (`demandProgress.ts` `job`). `convertingNow()` puts another bar over it: `jobProgress` returns early with the conversion's own place, which starts at 0 with each new count (stations, then lines).
- When the network arrives, `demandClient.ts` throws the old place away on purpose if there was a conversion (`same` needs `!convertedAt()`), and `newJob` starts the time at the conversion's end. So it is 0% again.
## Where each part's share comes from
There are no fixed shares, and this adds none. The bar is time gone / (time gone + time left), worked out ten times a second (`tickWait`).
- **Conversion:** its own pace, time so far x units left / units done (`leftOf`), as today.
- **The rest:** the estimate that exists before the network does (`packs.ahead`: `wholeLeft` + `openLeft`). The save's stations are sent before the track model opens the save, so it is there while converting.
- **A part that takes far longer than expected:** its time left goes up, the bar holds its place and then moves on more slowly over what is left (`keepPlace`). It never goes back, and `leftOf` never says less than a fifth of the time that part has taken.
- **Until the first calculation pass is in, all this is a guess, so the bar stops at half** (her rule, T-4264). A very long conversion can stand at 50% with the time left still shown.
- Before a count's first unit is done, or where no early estimate exists: no figure, the bar keeps its place.
## Steps
1. `demandProgress.ts` `jobProgress`: drop the early return. While converting, `left` = the conversion's time left + the early estimate (null if either is missing), `measured` false, the step is "convert". `tickWait(job)` does the rest.
2. `openLeft`: the time for opening counts from the conversion's end (`convertedAt()`), as it does now through `job.since`; while converting, all of it is still to come.
3. `demandClient.ts`: `newJob` starts at the pick again, and `same` no longer asks about a conversion.
4. `rememberLoad`: the remembered length still leaves the conversion out (from the later of the pick and `convertedAt()`), as the next load of that save has none. `demandClientMemory.ts` reads it.
5. `loading.ts`: `Converting` loses its bar place, `LoadProgress` loses `count`. `LoadingScreen.tsx` shows the percent always.

About +10 and -30 production lines. No sim change: the counted steps stay, they give the pace.
**Stays the same:** a save with nothing to convert (every figure), T-8323's steps and percent, T-8327's trips bar (`tripsWait.ts` isn't touched), zone bars, the title "Converting save from v0.4".
**Strings:** no new words. Removed in all languages: "{done}/{of} stations" and "{done}/{of} lines"; the percent stands there instead.
## Proof
- `node trainworld/checks/load-bar-model.mjs` already checks that a bar never goes back when its time left rises. No expected result changes.
- `npm run check --prefix trainworld/app`, `node trainworld/checks/i18n.mjs`, one game run: open player-typical (v0.4) and write down `loadProgress` (fraction, step) at each change until the clock starts. The fraction never falls, and converting starts where the bar stood. One screenshot while converting.
- Docs: `ui-panels.md` "Loading", the passage on opening a v0.4 save. No track rule row, no wiki. Changelog, a fix: "the loading bar no longer starts over while an old save is converted".
- About 40 min, Astra. Waits for her answer only.

Ask Anita: when a v0.4 save opens, the loading card now goes to 24%, then shows a second bar for converting ("5/20 stations"), then starts again at 0%. OK to make it one bar that only goes forward, with the percent all the way and no station count? The title still says "Converting save from v0.4".

## Production files
- `trainworld/app/src/workers/demandProgress.ts#DemandProgress`
- `trainworld/app/src/workers/demandClient.ts#newJob`
- `trainworld/app/src/game/loading.ts#Converting`
- `trainworld/app/src/ui/LoadingScreen.tsx#LoadingScreen`
- `trainworld/app/src/i18n/messages/en.json#loadBar.convertStations`
