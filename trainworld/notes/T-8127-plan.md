# T-8127 plan

**Call made mid-build, 12-28 07:30 (orchestrator, answering t8127's question 1):** Agreed, that split: you do the worker-only and the page loads of the big save in your tree; the typical perf_bench pair, Belgrade, the memory pairs and the figures at the landing are mine. That changes stop rules 3 and 4 into mine; rules 1 and 2 stay yours. Yes, load one small save with more than one group (one from checks or the held saves; say which) and give how long the group ahead took and when the other group's cities showed their looks. Question: "Section 7 requires a typical perf_bench baseline pair and worker-only big load plus page big load, but brief says no benchmarks and landing runs memory pairs. Can you run the typical pair and verify figures at landing, with me doing worker-only and page big loads here? I recommend that split. Also may I use a small multi-group save for group delay or leave that measurement to landing?"

**Call made mid-build, 12-28 07:52 (orchestrator, answering t8127's question 2):** Approved: find why no look was sent before any page work. Read first: list from the code every condition between a finished morning and a sent look (round -1, the group's own limits, a missing estimate, a message the page drops), then put one counter on each and run the typical save, which answers in a fraction of the time; the big save once, when typical sends looks. If typical sends them and big doesn't, the difference is the cause: say it before you fix it. The 965 passes running once each is the good half. Counters go before the report. Question: "Worker-only big load ran all 965 planned passes exactly once but sent zero looks, so cost is unknown. First probe setup timed out before load because paused bypasses menu, corrected. I recommend instrumenting worker morning entry and estimate failure then repeating worker measurement on big if needed, before page work. Is that approved?"

**Call made mid-build, 12-28 07:55 (orchestrator, answering t8127's question 3):** A fresh server for your tree runs on port 6162 with your present files: use --port 6162 for the typical and the big worker load. After your page edits ask again with one line and I start another on a new port; make all page edits first, so that one restart is enough. Question: "Typical diagnostic confirmed all three dispatches sent looks true but all three Vite responses for demandWorkerSolve.ts lacked my probe group marker and none printed it. The hosted Vite on 6178 serves stale files. Can you restart it now for my typical and big worker loads, and again later after page edits, or advise how to refresh the Vite module cache within our rules? I recommend restarting it."

**Call made mid-build, 12-28 08:08 (orchestrator, answering t8127's question 4):** Port 6163 serves your present files; leave 6162. The worker half is accepted. For the record in your note: on typical the looks took 10 and 18% of round zero's pass time; say in seconds how much later the last trips arrive there, since a small save should not load slower for this. Go on with the page half. Question: "Page edits ready, please start fresh Vite and tell me port. Big worker passes matched all 965, all 96 looks, busiest 0.34% and other 1.52%. Typical worker diagnostic matched all 40 with all three looks, 10.1% and 18.4% of round zero pass time there. Applying section 7 threshold to big as approved. Both named tests passed."

**Call made mid-build, 12-28 08:09 (orchestrator, answering t8127's question 5):** Agreed, no second run: the landing's typical pair, which is mine, judges the final delay. Keep the work added (0.9 and 1.7 s on two workers) in the note. Finish the page half, checks, report. Question: "Typical worker added 0.923 and 1.725 seconds of work on the two workers, with group barriers. I will record the typical page run through final. Can you report actual paired final delay in your landing pair, or should I run a second typical through final with looks off? I recommend landing since the check on shared cores cannot judge wall time."

**Call made mid-build, 12-28 08:25 (orchestrator, to t8127):** Review by Neon: everything holds but one finding, please check it against the code and fix it (artifacts/trainworld/review/t8127-T-8127-code-written-neon.md, section 5). A published look has round -1, and roundsHeld starts at -1, meaning no round held; so a query with a look's round can match the empty start value in demandWorkerQuery.ts (atRound, netLive near line 213, transfers near 326 and 329) while morning yields. The rule to hold: a query never counts as live for a round no unit holds. Better one place that says 'holds this round' than three guards, if that is simpler. Extend the named test for it. Then the typecheck, both named tests, held saves, one short game look on the big save (a server: your own dev-nowatch in this tree, play.mjs start now always reads the present code once you are rebased; I rebase after your report). Your picture and changelog line are good. Fate: done.

**Call made mid-build, 12-28 08:26 (orchestrator, to t8127):** Another builder stopped your game on port 6173 by mistake (same port in its brief); your Vite is still up. Start the game again with play.mjs start; it has moved to 6187.

**Call made mid-build, 12-28 08:27 (orchestrator, answering t8127's question 1):** Yes, a fresh Vite of your own through startVite in one probe script is fine, on port 6188 (nobody uses it). Leave 6173 and 6187 alone: 6187 is the other builder's. Stop what you start in the same script, and delete the probe at the end. Question: "Your message says another builder stopped my game on 6173 and it moved to 6187. Which port is mine and serving current code after my edit? I recommend a single t8127-probe.mjs using checks/lib.mjs startVite and launchChrome as the resumed brief says own dev-nowatch, since this tree still has old play.mjs and cached code on an existing Vite."

**Call made mid-build, 12-28 08:33 (orchestrator, answering t8127's question 2):** Yes, use pickFreePort at runtime. Question: "Port 6188 was already in use when the probe claimed its cores. No game opened. I recommend using checks/lib.mjs pickFreePort at runtime before startVite so the single setup retry can use a free port. OK?"

Read from master and existing logs on 12-28; I ran nothing. One landing. No track rule rows added or removed, no new text, no goal made less true. **Worth building.**

**From the check (12-28, notes/T-8127-check.md, passed with these fixes; they win over the text below):**
- **Mornings go first inside each group, not across groups** (the orchestrator's call). The group loop stays as it is: a group is set up, `agreeKeep` runs, then its mornings, looks and rounds. So nothing is set up early, `ready` isn't needed, and a small group ahead is not held up by a large one behind it. A city in a later group waits for the group ahead, which is small by design. On the big and the typical save all cities are one group. Say in the report how long the group ahead took on a save that has one.
- **A look has round -1, and there is no `first`.** Then `legsKey` changes by itself at the first round, the look's sums are dropped by `dropSums(s, 0)`, and `profitRows` and `busRows` (map/trackHover.ts, both have the guard) ask whether the round is below 0. `DemandView.first` and its file entry go.
- **`solvedShown`** (demandClientPacks.ts, about 473) takes every city of the solve as shown once the view has its version. With looks it asks whether that city has figures, or `sweep` closes bare copies too early.
- **`publishLooks`** checks that its solve is still the current one and has no round yet, before and after the wait on `daysOf`. A look of an older solve is always replaced by a newer look: after an edit in the middle of the mornings, the old figures must not stay.
- **`sendLook`** forgets the periods it estimated in a `finally`, and only those: a kept period stays. `estimate` can fail where a line doesn't run at night; that city then has no look.
- **`skip`** goes to `step` for round 0, period 0 only.
- **Memory:** sending all looks' sums is 15 to 40 MB on the big save, gone at the first round. The five periods of Belgrade are held at once for a moment, which no run has measured: the orchestrator runs Belgrade before the landing.
- `demandKept.test.ts` has no T-8033 block: the plan's line on it is void.

**What it can give, first**
- **Big save, at opening: about 20 s after the lines show, not a few seconds.** Today it is 188 s. Most of the 20 s is preparing the network (8-12 s) and Cairo's own first calculation (5.7 s).
- **Big save, after a pan: at once**, when the load's calculation has run about 27 s. Before that, at most the rest of those 27 s. Today it is 137-145 s (T-7241).
- **Belgrade can't be fast.** One period of that city is a single 54 s call, so it shows about 62 s after the calculation starts (the first round ended at 202 s).
- **Goal Performance 3 is met for the city's figures and bubbles only.** Lines, stations and the loading card still wait for the rest of the save.

**Three corrections**
- My first plan said Cairo's group goes ahead. In the logged load (`artifacts/trainworld/load-time-left/j-big.json`, 3 workers) all 96 cities are one group, so nothing goes ahead.
- `step`'s comment says one call takes "up to a second". The trips between cities are one call per period, **46-62 s** on the big save, and the worker hears nothing meanwhile. So moving a panned city to the front can't work once that call runs.
- It isn't needed either: every city's first period is solved before that call starts.

## 1. Checked against the code
| Question | Answer |
|---|---|
| Does round 0 go city by city? | Yes, inside a period: `step` runs `c.solveOrder`, cities first, the between-cities part last. Each `solve(q)` uses no loads, so a city is complete on its own. |
| Which worker has the city? | Its holder. With several holders, exactly one solves the morning. In all 17 logged loads each city's morning ran on one worker. |
| All five periods? | Only the morning is solved early. `estimate` makes the other four, about 10 ms each per population on New York (T-1538). |
| Same final figures? | Yes, by the code. `sumAll` and `figures` add over `c.pops` and the registry's order, never `solveOrder`. The estimates are dropped at once, and a cargo test already shows that a solve after an estimate equals a fresh one to the bit. |
| How does a pan reach a worker? | It doesn't need to: the page already holds every city's early figures. |
| Is `roughSoon` part of this? | No. It runs before the load's calculation is sent, as an extra solve that holds back opening city data. T-7919's step 2 would switch it on. It stays off. |

**Mornings of all cities done, seconds after sending (first round's end in brackets):** big 19.6 (127), typical 3.9 (7), Shanghai 20.3 (30), 13 zones 15.8 (41), one worker with New York 13.2 (60), Belgrade 65.9 (202).

**Big save on 2 workers, by adding up:** sent at about 38 s; preparing 8-12 s; Cairo 5.7 s; all cities' mornings together 14.6 s of worker time. So Cairo at 52-56 s and every city by about 65 s. Lines show at 34 s; Cairo shows at 222.6 s today. The sending time and the lines come from different runs.

## 2. Model
**Rule: a load solves every city's morning before anything else, and sends each city's own figures the moment its morning is solved. The load's first round replaces them.**

Nothing simpler works:
- Sending only the city in view fails on a pan, because the worker is deaf for up to a minute.
- Sending all cities together makes every city wait for the slowest (Belgrade).
- Leaving the other groups for later makes their cities wait for all four rounds of the group ahead.

## 3. Changes
**Worker**
- `demandWorkerPlan.ts` `prepareJob`: the city in view goes first in `solveOrder`, then `next`. Today it is the order the data opened in, which misses a pan made while data opens.
- `demandWorkerSolve.ts` `runBarrier`: when the solve message has `looks`, first set up every group's clusters and call `morning` (new). The group loop then skips set-up for clusters already `ready`, and passes the solved cities to `step` as its existing `skip`.
- `morning` (new): each city population this worker solves in period 0, in `solveOrder`, yielding after each. It shares `step`'s free-flow lines through one helper, so pass times and `pass` messages stay as they are. A cluster with a kept morning is left out.
- `sendLook` (new): once a city's commutes and outings both have their morning, estimate the other four periods, read the rows and bubble sums, forget the four, send `look`. No yield in between, so no question can read an estimate. The sums are sent, not kept in the worker.
- `demandWorkerTools.ts` `figures`: its per-city rows move to `cityRows` (new), used by both. Correct `step`'s comment.

**Page**
- `demandClientSolve.ts` `dispatch`: `looks` is set when `showEstimates` is. `receive`: a `look` goes to `publishLooks`, and its sums into `pushed` under their own key ending, as `:local` has.
- `demandClientPublish.ts` `publishLooks` (new): gathers looks on the solve and has one publish waiting at a time, which takes all that have come, so 96 cities don't mean 96 redraws. It calls `daysOf` with no lines.
  - Nothing shown, the game before's figures, or this solve's looks: they become the view.
  - An earlier version of this game shown: only cities without figures are added.
- `publishCluster`, `alone` branch: cities outside the cluster keep their look.
- `legsKey`: says when a city's figures are a look, so its bubbles ask again at the first round.
- `demandSums.ts` `lookResults` (new): five period results with city rows and no stops.
- `demandQueries.ts` `cellModes`: takes the look's sums for a city showing one. Every other question still asks for round 0 and waits, as today.
- `game/demand.ts` `DemandView`: optional `first`, set on a look's views.
- `map/trackHover.ts` `profitRows`: says "calculating" while the view is a look, not nothing.

**Docs:** `docs/demand-runtime.md`, "A solve with the barrier" and "The zone in view first".

## 4. Readers
| Reads | Where | With a look |
|---|---|---|
| City figures | `game/demand.ts:323`, `ui/TopBar.tsx:373`, `ui/inspector/CityDetails.tsx:45`, `ui/Cities.tsx:123` | shows it |
| "Calculating" | `game/demand.ts:441` (`viewFinal`), `ui/TopBar.tsx:370`, `ui/StatusTag.tsx:240` | still calculating |
| Bubbles | `workers/demandQueries.ts` `cellModes`, `game/cityBubbles.ts:103` | redraw when `legsKey` changes |
| Card and held clock | `workers/demandClient.ts:460` `viewHasFinal` | unchanged: it reads rounds |
| Riders on trains | `game/boarding.ts:28` | nothing sent with no lines |
| Fare income | `game/moneyRules.ts:152` | a line with no figures reads as with no view |
| Stars, points | `game/points.ts:116`, `settledDemand` | finals only |
| Time left | `game/loadLeft.ts:70` `notePiece` | by piece, any order |

Owner: the worker owns a look until it is sent, then `publishLooks`. Derived state: the looks gathered on the solve, dropped at its first round, and `first`, which goes when the view is replaced.

## Deletes
None. The separate one-city worker (`demandAside.ts`, `demandFocus.ts`) and `canEstimateZone` stay as they are.

## 5. What the player will see
- While a save loads, the city on screen gets its trip shares and bubble colors, with the existing "Calculating trips" and "(calculating trips…)". Another city shows its own straight after a pan.
- The figures move at the first round: on New York's network the estimate for the night was 29% high for commutes, midday was even. Then they move as today (Cairo's train trips fall 17% from the first round to the second).
- Trips to other cities stay out of the bubbles until the final, as today.
- **Small devices gain too:** the same loop runs with one worker. On phones that worker also draws the bubbles, so colors can wait for the call in hand; the figures don't.
- Strings: none new; reused as above. Changelog: one raw item, "While a save loads, the city you look at shows its trips much sooner."

## 6. Not asked for
- Cities in other groups get early figures too, by the same rule. No question for Anita.
- Smallest steps beyond this, neither included: prepare the viewed city's network first (up to 8 s on the big save), or T-7919's step 2 for the time before sending (an extra solve).

## 7. Cost, checks and stop rules
No worker, city data or solve is added. Extra work is four estimates, one read and one set of bubble sums per city. By older notes that is at most about 6 s on the busiest worker of the big save's 370 s, likely less. Edit time: none, since `looks` is only set while estimates show.

**Order:** build the worker half, measure, then the page half. The builder writes `load.mjs` in its own scratch folder, on its own Vite. It opens the big save from the start menu, records the workers' `pass` and `look` messages, and stops after the first round.

1. **Counted work.** Each piece runs once per round, none twice. Trips: fix it or stop.
2. **Look time**, against pass time in the same run, on the busiest worker. Over your "percent or two": send bubble sums only for cities on screen (a panned city then has figures but gray bubbles until the first round) and measure again. Still over: stop and report.
3. **Peak memory.** One `perf_bench` run on the typical save, using its own flags for `mem.tabPeak` and `mem.demandWasmSum` against master's baseline. Flagged: the same cut. Flagged again: don't land.
4. **Same figures.** In that run, `work.railTripsPerDay` equals master's baseline from the same commit; if there is none, ask the orchestrator for a pair.

**At landing, for the orchestrator:** one big-save pair and one Belgrade pair, for memory and counted work.

**Tests**
- `demandKept.test.ts`, copying `running()` from the T-7944 block: a look shows the city with no lines and the card stays up; the first round replaces it; a group ahead keeps other cities' looks; a solve after an edit takes none. The T-8033 block stays as it is.
- `game/cityBubbles.test.ts`: a look's colors, then new ones at the first round.

**Done:** `node trainworld/checks/ts-test.mjs trainworld/app/src/workers/demandKept.test.ts trainworld/app/src/game/cityBubbles.test.ts`, the typecheck, and the four checks above.

## Production files
- `trainworld/app/src/workers/demandWorkerSolve.ts#runBarrier#step#morning#sendLook` (last two new)
- `trainworld/app/src/workers/demandWorkerPlan.ts#prepareJob`
- `trainworld/app/src/workers/demandWorkerTools.ts#figures#cityRows` (last new)
- `trainworld/app/src/workers/demandProtocol.ts#ToDemand#FromDemand`
- `trainworld/app/src/workers/demandClientSolve.ts#dispatch#receive`
- `trainworld/app/src/workers/demandClientCores.ts#Solve`
- `trainworld/app/src/workers/demandClientPublish.ts#publishLooks#publishCluster#legsKey` (first new)
- `trainworld/app/src/workers/demandSums.ts#lookResults` (new)
- `trainworld/app/src/workers/demandQueries.ts#cellModes`
- `trainworld/app/src/workers/demandClientPacks.ts#solvedShown`
- `trainworld/app/src/map/trackHover.ts#profitRows#busRows`

**Estimate:** one worker run, about 85 minutes, Astra (as T-7919). If it runs long, split after the worker half: with `looks` unset it changes only the order cities are solved in.

VERDICT: simplest

### Critical Files for Implementation
- C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerSolve.ts
- C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts
- C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientSolve.ts
- C:/Users/anita/projects/maps/trainworld/app/src/workers/demandQueries.ts
- C:/Users/anita/projects/maps/trainworld/app/src/workers/demandKept.test.ts
