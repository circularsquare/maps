# T-8482 landing 1b plan: travel times before the trips are done

Written 12-30 from diagnostics (75) and (74), the code on master and landing 1's code in tree t8482. Nothing was built or run. App only: no Rust, no WASM build. Goes after landing 1 and before landing 2, which touches the same two map files.

Anita, 12-30: "for travel time to here, on my huge asia save it really does take like >5min. for the first click. downloaded diagnostics. following clicks are super fast".

## Cause
**No travel question is sent until the trips of the newest network are final.** `travelVersion` stays undefined while `demandUpdating` is true or `finalWorld` is behind `networkWorld`, and `startTravelTime` then returns without asking.

Recorded, session ec019392 (292 lines, 3,620 stations, 259 cities, one solving worker of 1,762 MB and a helper of 33 MB). Seconds from the start:
| At | What |
|---|---|
| 64 | the network arrives |
| 109 | sent to the workers, after 45 s waiting for city data |
| 163 | first whole trip figures |
| 451-497 | 13 headway edits on line 84; the network they make is held back until the trips in hand are final |
| 582 | trips for the first network final; the edited network is sent |
| 722 | the recording ends, trips for the edited network not final |

So no click could be answered at any time in that recording. The wait had lasted nearly 11 minutes when the recording ended. With no edits it would have been 8.6.
- **Not recorded**: her clicks. Nothing in the diagnostics names this tool.
- **From the code**: the answer needs no trips. `destination` and `travel_stations` read the network, its timetable, its fares and the walks, on free flow, never crowding. Once asked, it is the fast click she sees later.
- **Ruled out as the minutes**: the 14.9 MB `market-rows.json`, a full worker queue (nothing was in it), files per worker, cells in view.
- **Guess**: the fast clicks came after a final, with no edit since.

## Model and invariant
**Travel times are asked of the newest network the workers were sent, and the helper worker answers them.** Whether its trips are final doesn't matter.
The helper already gets every network and sets it up, solves nothing, and has its own copy of the cities on and near the screen. So a question never waits for the solving worker and never slows it.

Simpler ways that fall short:
- Drop the wait but keep asking the solving worker: it takes questions only between passes, and one pass between cities can take a minute. After an edit it isn't on the new network until its local solve ends (122 s in the recording).
- Answer from the last final: helps after an edit, never on a load.

No track rule rows added or removed. No goal is made less true. Nothing saved.

## What the player will see
- On a load, travel times work once the network has been sent to the workers (about 110 s into that recording, not 582 s or more), plus the helper's set-up of it, which isn't recorded.
- After an edit the last picture stays, under "Updating travel times", until the helper has the new network. If older trips are still finishing, the new network waits for them as it does today (85 s in the recording). Hovering meanwhile answers for the network before the edit, under the same text.
- While paused after an edit: times for the last network sent, under "Trips recalculate when you unpause".
- "Calculating trips" shows only before any network has been sent. That is true then.
- In a wide view, the pin's city and the cities the helper has are colored first. Others join when the solving worker answers, and the legend says "Updating travel times" until they do.

## Steps
1. **Say which network was sent** (`demand.ts`, `demandClientSolve.ts#dispatch`). New signal `sentNetwork`: the solve's version and the world it was made from (`netWorld`). `dispatch` writes it where it sets `cur`, for a quiet refresh too. Not written by rough solves or `endWork`, which cover some cities only. `submitNetwork` moves its world on when a new network is one the solve in hand already has (it does the same for `netWorld`), or an edit that changes nothing for trips would read as updating for good. Cleared in both places that set `versionBeforeGame` (`submitNetwork`, `forgetFigures`), so an old game's network never answers for a new one, and in `settleIdle` when the newest network isn't the one sent (the last station deleted over empty space), or the tool would read as updating for good.
2. **Ask by it** (`travelState.ts`). `travelVersion` is the sent version, or -1 for a settled network without stations as now, or undefined before the first. New `travelBehind`: an edit in hand, a paused hold, or a sent world older than `networkWorld`. `travelNote` reads `travelBehind` for "Updating travel times" once there is a version. `sentNetwork` also says whether the network itself is new. `startTravelTime` resets the picture only then. A refresh of the same network just moves `current.version` in place.
3. **The helper answers** (`demandQueries.ts#travel`).
   - The pin question, and the area question for the pin's own city, always go to the helper: the cell number in the pin belongs to that copy. Wait for the copy with `whenAuxOpen`. If it says no, answer null (updating, asked again) unless the city is in `packs.broken`: "noCell" would drop the pin over a failed download. `auxOpened` wakes the tool (`demandAskTurn`) for the pin's city too.
   - Another city goes to the helper when it has the city open, else to its solving holder as now.
   - A city the sent solve covers needs the full copy, never the bare one, or a newly reached city would show walks only. Take the covered cities from that solve in `h.log`.
   - On a phone the one worker is both, so its questions go where they do now.
4. **Copies the helper keeps** (`demandClientPacks.ts#auxWanted`, `travelCity`). Add the pin's city. When the target leaves for another city or goes away, the old city's helper copy closes at once if nothing else in `auxWanted` needs it, as `releasePin` does for bare copies. Without that, the sweep keeps two spares for a minute. Leave `nearbyZones` alone: with bubbles switched off it is empty and other cities come second, but it also steers levels of detail and marks.
5. **The network the question names** (`demandWorkerQuery.ts`, `demandWorkerPlan.ts#setupAuxCity`).
   - In the helper only: a travel question waits in `waiting` while its version is pending or the helper is busy setting up, and is answered when that ends. Today's test for waiting doesn't fit: it needs a round and leaves the helper out. A solving worker never queues one. It answers null, and the city is asked again when the solve ends.
   - The helper doesn't trust `sameNet`, since `cellModes` may have set the city back to an older network. It uses the asked version's cluster only if the city holds that network now: `held` has the cluster's signature, or `setOn` has its view. Else it calls `setupAuxCity`, which now returns the cluster it builds, for `destination` and `travelArea`. Keep that cluster by city copy (a WeakMap), good only while `setOn` still has its view, so a hover doesn't rebuild it and nothing needs clearing.
6. **Never wait for a slow city** (`travelTime.ts#startTravelTime`).
   - `ask` waits only for the helper's cities, draws them and returns, so the next hover or click goes to the helper at once.
   - The other cities are asked outside `run`. An answer is added only if the picture on screen is still for the same spot, view and network. `epoch` alone can't tell: landing 1 doesn't move it when the mouse moves.
   - One question at a time per slow city. When it comes back for an older spot, ask once for the spot on screen. So hovering never piles up questions on a busy solving worker.
   - The size of the areas is chosen from the helper's cities. If a late city goes over the limit, all are drawn one level coarser.

## Cost
- **Loading, trips, edits**: the solving worker gets fewer questions than today. No new solve, download or set-up of a network. The helper is shared with the bubbles, which this tool hides.
- **Memory**: one more city copy in the helper at most, only while the spot's city is one it would not hold anyway: off screen, or not the viewed city with bubbles off (step 4). Six cities took 12 MB more in T-5382. A close asked for during a set-up waits for its end. The working memory of a question moves from the solving worker to the helper, and a worker's memory never shrinks. Its size on 3,620 stations is not measured, so the builder reports the helper's MB before and after the first pin.

## Derived state
`sentNetwork` is written by `dispatch`, moved on by `submitNetwork` and cleared as in step 1. The kept cluster in step 5 goes with the helper's copy of the city.

## Readers (grep before editing)
- `travelVersion`: travelTime.ts, travelState.ts (`travelNote`), travelState.test.ts.
- `setupAuxCity`: demandWorkerQuery.ts (`cellModes`) only; it reads the result as yes or no and must still work.
- `auxWanted`: demandClientPacks.ts only (`ensureAux`, the sweep that closes copies, and downloads).
- `finalWorld`, `demandUpdating`: other readers unchanged.

## Strings
None new or changed. "Updating travel times", "Calculating trips" and "Trips recalculate when you unpause" are landing 1's.

## Not asked for
Nothing.

## Deletes
The wait for the final in `travelVersion`. In `travel()`, the `refused` refresh case, which the sent version covers. Keep the `releveling` wait only for cities asked of a solving worker.

## Tests and done
- `travelState.test.ts`: expected results that change, approved here: with trips calculating, or an edit or pause in hand, `travelVersion` is the last sent version (was undefined), and `travelBehind` is true for the edit and the pause. Undefined before the first network stays.
- `travelQueries.test.ts`: add that a question asked while the helper sets the network up is answered after it, that a pin never goes to a busy solving worker when there is a helper, that a city set back to an older network is set up again, and that a copy closes when the target leaves for another city. The refused refresh and relevel cases there test the old route: move them to the city asked of a solving worker.
- `npm run check --prefix trainworld/app`, then `npm run test:ts --prefix trainworld/app src/map/travelState.test.ts` and the same for `src/workers/travelQueries.test.ts`.
- One game run on her save, already extracted: `node trainworld/checks/play.mjs start C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8482b/asia.save --port <your Vite>`, then `do --file <probe.js>`. Pin in a city as soon as the workers have the network, while trips calculate. In a wide view with other cities still missing, hover two more spots. Then one headway edit and a second pin. Report the times and the helper's MB.
- Done when both pins and both hovers are answered while the game still says trips are calculating.
- Docs: `docs/ui-demand-views.md` "Travel time to here" (who answers and when), `docs/demand-runtime.md` where it lists what the helper does.

Budget row: App logic (typecheck + 1 game run showing the change; no benchmarks)

Estimate: 120 min, Astra. The game run is about 5 of them.

## Settled after the check
From `T-8482-check-first-click.md`, each point confirmed in the code:
- Slow cities can't hold up a hover or click (step 6). The check's `turn === wanted` is master's code; landing 1 has `epoch`, which needs the spot compared too.
- The helper checks the network a city holds now, not `sameNet`, and only the helper queues travel questions (step 5).
- `settleIdle` clears the sent network (step 1). A missing helper copy never drops the pin (step 3). A quiet refresh keeps the picture (step 2).
- A city that failed to download still rejects the pin whether or not it will be retried, as today; the check would do so only when it won't be.
- Memory: the old copy closes at once (step 4), where the check counted up to three. The save is extracted already.

## Production files
- `trainworld/app/src/game/demand.ts#sentNetwork`
- `trainworld/app/src/workers/demandClientSolve.ts#dispatch`
- `trainworld/app/src/workers/demandClient.ts#submitNetwork#settleIdle`
- `trainworld/app/src/workers/demandClientPublish.ts#forgetFigures`
- `trainworld/app/src/workers/demandClientPacks.ts#auxWanted#travelCity#auxOpened`
- `trainworld/app/src/workers/demandQueries.ts#travel`
- `trainworld/app/src/workers/demandWorkerQuery.ts#query`
- `trainworld/app/src/workers/demandWorkerPlan.ts#setupAuxCity`
- `trainworld/app/src/workers/travelQueries.test.ts`
- `trainworld/app/src/map/travelState.ts#travelVersion#travelBehind#travelNote`
- `trainworld/app/src/map/travelState.test.ts`
- `trainworld/app/src/map/travelTime.ts#startTravelTime`
- `trainworld/docs/ui-demand-views.md`
- `trainworld/docs/demand-runtime.md`
VERDICT: simplest
