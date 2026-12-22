# T-7080 plan: a city with only an estimate gets the quick path

**Call made mid-build, 12-20 09:36 (orchestrator, to t7080):** Neon review: artifacts/trainworld/gemini/t7080-review.md, FIX 1 finding. Check it against the code first and fix it if real. Then do the in-game verification from your plan (master and tree on her North America save, focus solve of the filled zone; screenshot into your scratch folder) and report Fate: done. The Ask Anita about reversing T-4359 is settled: filed as T-7241, don't build it here. Ask before you change a test's expected result, loosen a check or change a rule.

**Call made mid-build, 12-20 10:17 (orchestrator, answering t7080's question 1):** Keep the stop rule: report Fate: left with what you saw (v1 covers all 264 cities on that save, so no zone fills) and stop the waiting master probe. The next run will name a save or way that reaches a fill. Question: "T-7080 master cold file run with four cores: v1 already covers all 264 cities, newZones false, round 3 final and no filled or second solve. The plan says stop when no zone fills, but this is full coverage, not evidence of bare copies. I recommend keeping the stop rule and reporting left. Or do you want an approved different way to reach a fill on this save for both runs? The existing master probe is waiting for a later fill until its timeout."

**Call made mid-build, 12-20 10:18 (orchestrator, answering t7080's question 2):** Leave it: don't hunt processes. Report now; the run's end stops what it started, and the probe ends at its own timeout. Question: "Get-CimInstance Win32_Process -Filter Name=node.exe was denied by the sandbox when finding the waiting t7080-probe.mjs master process to stop it as requested. Can you stop that probe and its Vite child (port 6106) from your side or suggest an allowed way? It is a non-tty exec session. No other probe running for t7080."

**Call made mid-build, 12-21 06:33 (orchestrator, to t7080):** A way to see it working, from the code: newZones is set in dispatch when a solve covers a zone no shown solve covers (demandClientSolve.ts, unshown), so it needs no special save. Load the real New York save, wait for final trips, then build a short line of two stations by the game's own controls in a city the network has not reached and construct it, so the next whole solve covers that city too; its rounds call fillNewZones for that city alone. While that solve runs, pan to that city and read what it shows and when. If New York's solve ends too soon after the edit to see an estimate, do the same on a bigger save you already have (Tokyo), once. First rebase onto master (T-7336 changed one line in demandClientSolve.ts flush, and T-7309 took out 28 speed switches; the 'estimate' switch and its line in perfFlags.ts are yours to remove). Another worker, T-6260, is changing demandClient.ts, demandClientPacks.ts and clockClient.ts: leave those. What to show: on master and on your tree, the same sequence, the time from the pan to that city's own trips, and that nothing is solved twice. One run each, no benchmark. If fillNewZones still never runs, say which condition stopped it and give your view on whether the task is worth keeping. Then the closing steps and your report.

**Call made mid-build, 12-21 07:08 (orchestrator, answering t7080's question 1):** Agreed, no further runs. My reading: on both saves the city's own trips came in 1-2 s with or without the change, because its own cluster is solved first, so an estimate never stands long enough for the mark to help a player. So the mark doesn't land. Please put back demand.ts, demandClientPublish.ts, the ownFigures part of demandClientSolve.ts and docs/demand-runtime.md to master's, and keep only the removal of the 'estimate' speed switch (perfFlags.ts and its three readers, with exact0 if nothing else sets it). Write the measured times and the reason in notes/T-7080.md, with one line on the one case not measured (a phone with one worker, roughSoon). If you know a case from the code where the estimate does stand for long, say so instead and stop. Then typecheck, gates --change delete, and report with 'Fate: done'. Question: "T-7080 NYC and Tokyo each called fillNewZones via non-barrier edit preview, since planning the two stops in Chicago had opened a bare view and newZones=false. NYC estimate gone before pan. Tokyo both panned 1ms after fill, own cluster final master 1.21s vs whole 4.27s, tree 1.97s vs whole 4.14s. Tree mark replaced by fresh cluster view at +0.951s. Exactly one solve covering Chicago per run, no focus solve. Temporary probe expected one focus solve on tree when marked at pan and failed 0 vs 1. I recommend report left under the stop rule, keep code and expectation intact, no further runs. Do you "

**Call made mid-build, 12-21 07:09 (orchestrator, answering t7080's question 2):** Good find: that is a player's first load after a data update that adds a reached city, so it is worth one look. Keep the mark for now and make that case the way checks/t328-cache-check.mjs tampers with a kept result: on the New York save (or one with a reached city outside the first cluster), take one reached city out of the stored result, so it stands in without it. One load on master and one on your tree, pan to that city as soon as its estimate shows, and record: how long the estimate stands, when the city's own trips come, when the whole final comes, and the number of solves covering the city. One attempt each. If your tree gives the city its own trips clearly sooner (several seconds and more than a third of the wait) with no second whole solve, keep the mark, finish the closing steps and report 'Fate: done'. If not, or if the case can't be made in one try, do what I said before: only the switch removal stays, and report. Question: "Your exception about a long-lived estimate: there is a specific code path, though I have no measured duration for it. On a large save after zones reached change, standsInNeed accepts a kept result missing a newly reached city. applyCache lines 228-232 sets cur.showEstimates=false and cur.newZones=true for an existing solve. checkHold cached branch sets no unsettled set. If the city is outside the ahead cluster, publish fills it from barrier round zero until the whole final, potentially three slow rounds. The edit runs cannot hit this case. Do you want the mark left for review and stop as your "

Serves goal P3 ("The city you're looking at loads without waiting for the rest of the save"). Read against master as
of 12-20 (T-6594 and T-7065 landed). App code only, no sim/, no pipeline. No track rules touched: 0 rows added, 0 removed.

**Differs from the ask, said plainly (9c):** `unsettledZone`'s body does change: its "the zone has a view" test becomes
"the zone has a view that is not an estimate". It does not come back as the refused T-6594 fix 4 (every non-final
main-pool round counts as unsettled, plus a `cityVersion` exception): edit previews, round 2 after the card and cluster
rounds keep master's meaning, because only `fillNewZones` writes the mark. A bare copy shown for a city the lines now
reach is also a stand-in, but it stays "loaded" as T-4359 decided; that is a question below, not part of this build.

## What the code does now (the cause)

`DemandClientPublish.fillNewZones` puts a round of a running whole solve into each zone no shown solve covers (a zone
just opened, one an edit newly reaches, one a kept result lacks): a city view with `final: false`. From then on
`unsettledZone` reads the zone as settled, since its test is `!cityDemandViews.has(zone)`. So `focusTarget` skips it,
the focus pool never solves it, and it waits for that whole solve's final (264 cities, minutes, on her North America
save). Worse, on a zone already in view whose focus solve is under way, the fill lets the next `retireFocus` (from
`focusSoon` or a cluster final) stop the pool mid-solve, since `focusTarget` no longer names the zone. The same "has a view" test is in `roughSoon`, the small-device quick path, which then skips the zone too.

## Simplest model and invariant

**Invariant: a city view put in by `fillNewZones` from a solve that is not rough carries `estimate: true`, and a zone
whose view is an estimate counts as having no figures of its own (`DemandClientPublish.ownFigures`). Every other writer
of a city view gives the zone figures of its own; a copy of a view (`...v`) keeps its mark.**

- The mark lives on the figures it describes (`DemandView.estimate`, the zone-level twin of `LineDemand.estimate`,
  T-324). Any later write of that zone's view (cluster round or final, focus or refine figures, the solve's final, a
  kept result, a side job) is a fresh object without it, so nothing has to clear it.
- A rough solve's fill is not marked: it is the zone solved alone through every round, the small-device stand-in for
  the focus pool, and its figures end the city's load today (T-1533). Marking it would keep "Loading data" up on small
  devices.
- Why nothing simpler works:
  - Widening `unsettledZone` to non-final figures was refused at T-6594's close (edit previews would show as loading).
  - Deriving from `solvedShown` would also count zones made unreadable by an edit's solve (`unreadable`, T-4265), so
    the focus pool would start during ordinary edits, and it would reverse T-4359 for bare copies.
  - A Set of filled zones (`Solve.filled` already exists per solve) would need clearing at each of the eight writers
    below: derived state repaired after edits, which the task rules out.

## Changes

- **app/src/game/demand.ts `DemandView`:** new optional `estimate`, one-line doc: a round put in for a zone no shown
  solve covers (`fillNewZones`); the zone counts as having no figures until a view without it replaces this one.
- **app/src/workers/demandClientPublish.ts**
  - `fillNewZones`: the view it sets also gets `estimate: true` unless `s.rough`.
  - New `ownFigures(zone)`: the shown day's view of the zone exists and is not an estimate. Its one reader of the mark.
  - `unsettledZone`: `!cityDemandViews.peek().has(zone)` becomes `!this.ownFigures(zone)`; the rest of the body
    (focus figures first, then the hold and `unsettled`) is unchanged. Its doc comment adds "or only an estimate".
- **app/src/workers/demandClientSolve.ts `roughSoon`:** `shown` reads `this.h.pub.ownFigures(id)`, so a small device
  rough-solves a zone showing an estimate as it does a zone showing nothing.
- **docs/demand-runtime.md:** two sentences, in place.
  - At "A zone of that cluster no shown solve covers ... (`fillNewZones`, T-4614; never final, so a star waits)": and
    marked as an estimate, so it still counts as having no figures and the focus pool takes it when it is in view.
  - In "The city view's zone": "a selected city that still needs figures" reads "... that has no figures, or only an
    estimate".

`dispatch` (`unshown`, demandClientSolve.ts:253-254) keeps the plain "has a view" test on purpose: it picks the solve's
kind, and counting estimates there would turn an edit made during a zone-opened solve into a barrier solve, losing the
edit's local path (P1). The estimate zones are filled again by that edit's own preview, still marked.

## Readers, from a search (owner: `DemandClientPublish`, which alone writes the mark and reads it in `ownFigures`)

| Thing | Readers (file:line) |
|---|---|
| `unsettledZone` (meaning widens to estimates) | demandAside.ts:796 `retireFocus`, :831 `focusTarget`; demandClient.ts:452 `jobNeedsSolve`; demandClientPublish.ts:533 `selectedRound`; demandProgress.ts:118 `zoneProgress` (fetching zones only); demandQueries.ts:376 `target` (barrier, non-rough solve only: an estimate zone's questions go to that solve's next round, the one the fill came from) |
| "has a view" as "has figures" | demandClientPublish.ts:523 (changes); demandClientSolve.ts:208 (changes), :253-254 (kept, above); demandClient.ts:500 `cacheDone` (hold only, kept) |
| "has a view" as "something to draw" (kept: an estimate is drawn) | game/demand.ts:440 `viewFinal`; game/guide.ts:107; ui/DemandSelector.tsx:70; demandClient.ts:350; demandClientPacks.ts:950 `bareFirst` |
| City view writers | demandClientPublish.ts:219 `daysOf` bare (fresh), :420 `fillNewZones` (writes the mark), :545 `selectedRound` (fresh; its zones are under the hold or in `unsettled`), :674 `publishCluster` carry (keeps), :677 cluster zones (fresh), :755 `addBareViews` (zones with no view only); demandAside.ts:1037 `withZone` carry (keeps), :1040 focus and refine zones (fresh); demandSteps.ts:105 `localStep` carry (keeps); demandClientCache.ts:212-216 `applyCache` (fresh from storage; the mark is never stored) |

No check or tool reads `cityDemandViews`, `unsettledZone` or a city view's `final` (searched checks/ and tools/).

## Deletes

- The bare `cityDemandViews.peek().has(...)` test in `unsettledZone` and `roughSoon` (both now `ownFigures`).

## What the player will see

On a big save, a city whose figures came from the first round of the whole save's calculation (a city your lines reach
that opened after the game loaded, one a kept result leaves out, or one an edit newly reaches) gets its own trips,
bubbles and mode split in seconds when you pan to it or open its city view, with "Calculating trips in <city>" and the
zone bar until then, as T-6594 does for a city with no figures. Before, it kept the rough figures until the whole save
was calculated. Its figures leave out trips to other cities until the whole calculation replaces them, as T-6594's
already do. No new strings, no new controls.

## Not asked for

- Ask Anita: a city your lines reach that first shows figures with no rail (its "bare" copy, opened before its full
  data) also waits for the whole save, because T-4359 counts it as loaded. Should it get the quick path too? I'd file
  it as its own task, about 30-40 min; it would reverse T-4359's call, and the run below records how often a panned
  city is in that state.

## Edit time and derived state

- **Edit time ok.** `ownFigures` is one map lookup; no scan in a loop over stops, pairs or lines; no cache skipped; no
  per-edit or per-preview whole-save work. The focus pool runs in one more case (a viewed city with an estimate), with
  T-6594's limits: one worker, at most three zones, only while a zone waits.
- **Derived state: none.** The mark is stored on the view it describes and replaced with it.

## Production files

- trainworld/app/src/game/demand.ts#DemandView
- trainworld/app/src/workers/demandClientPublish.ts#fillNewZones#ownFigures#unsettledZone
- trainworld/app/src/workers/demandClientSolve.ts#roughSoon
- trainworld/docs/demand-runtime.md ("A zone of that cluster no shown solve covers" sentence; "The city view's zone")
- Changelog: none new. T-6594's item ("a city you look at on a big save loads in seconds after the game has loaded")
  already says it; this makes it true in one more case. If the orchestrator wants one, `--note "extends T-6594"`.

## Done command, test, budget

Budget row "App logic": typecheck and one game run, no benchmark. No unit test: one mark and one predicate, checked
better by the run below.

- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix`.
- **The game run**, master and this tree, same driver, Auto cores, 4 cores held. Copy her save
  `C:\Users\anita\Downloads\trainsworld-north-america-day-856.save` to `artifacts/trainworld/scratch/t7080/`. Open it as
  a file over a new game (cold, no kept result), wait for the card to go, then wait (`?debug=1`, `twDemand.client`)
  until a non-rough solve with the barrier has a non-empty `filled` (T-6594's file shows a "zone opened" solve of 264
  cities after the load). Record, for the first filled zone with stations that is not in view, whether it showed
  nothing or a bare copy before the fill. Pan there and record seconds from the pan to (a) a `flog` entry naming that
  zone, (b) `focusZones` true for it, (c) the main solve's final.
- **Stop rule:** on the tree, (a) and (b) come before (c), and that focus `Solve` has `cities` [zone] and `markets` [].
  On master in the same run, no `flog` entry names the zone before (c). Master's (c) is the reference figure.
- If no zone is filled in the run (every reached zone opened as a bare copy first), stop and report that: it is the
  bare-copy case in "Not asked for", not this fix.
- Screenshot of the zone on the tree at (b): `artifacts/trainworld/scratch/t7080/t7080-filled.png`.

## Estimate and builder

About 45-50 min: code and docs 15, the two North America runs 30 (T-6594, same files and save, took about 67 min from
launch to landing with 133+/117- lines and one fix round; this is about 15 lines). One landing. Builder: Astra, as
T-6594 (app code only; it knows these files).

VERDICT: simplest
