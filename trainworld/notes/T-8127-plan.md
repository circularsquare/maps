# T-8127 plan

By reading master, 12-28; nothing was run. One landing, no track rule rows added or removed, no new text, no goal made less true. **Worth building.** It gives Anita's 11-02 ask back ("guarantee a certain load time for the city in focus regardless of how big the save is", T-2045), which T-7305 took away on 12-21 without mentioning it.

**Two corrections to the brief**
- T-7919 is closed (12-27). Its unbuilt step 2 let the main workers estimate the city in view. That only works before the load's solve is sent, so a city panned to later still waits. This plan replaces it.
- T-7241 opened its saves over a blank game. From the start menu (T-7919, 12-27, 2 workers, one run each) the city the save opens on waits too: Tokyo from 21.5 to 47.8 s, Cairo from 34.2 to 222.6 s.

## 1. Why it was turned off, and does it hold
- **When:** e7cde1b8e (T-7305), `canEstimateZone`. The pool then solved the opening city through every round and the capacity fit, beside a load doing the same.
- **Measured reason:** Tokyo peak 3,018 to 2,675 MB, CPU 438 to 298 s (2 runs each). Belgrade 5,174 to 4,256 MB, CPU 2,584 to 1,616 s (1 run each, shared machine).
- **Written reason:** "the main load owns uncached figures behind the card". CLAUDE.md now says the opposite (12-26). Its note never mentions first figures, and `perf_bench` has no mark for them.
- **Jumping figures was not the reason.** They do move: Cairo's train trips fall 17% from the load's own first round to its second, today as well.
- **What still holds:** don't solve the city twice. So the pool does the first round only: one period solved, the other four estimated from it. That is 1 of the 20 period passes the load makes for that city, plus opening its pack.

## 2. Model
**Invariant: while a load is held, the focus pool gives the city in view (then the selected city) its first round, only until the load's own solve has a round of that city.** This is already the rule beside a kept result (T-2533). The plan widens that rule and adds no state.

Why not simpler:
- **Only removing the hold** brings back every round and T-7305's cost. It also shows other cities' lines at 0 riders, holds back the lines of the cluster solved first, and leaves bubble questions waiting for a round that never comes.
- **The main workers' estimate** can't serve a pan once the load's solve is sent.

**What an estimate needs:** the network with its lines' service (`latest()`, there once lines show) and the city's pack (kept, in flight or downloaded; the pool opens it itself). Nothing else. On the all-China save the pool showed Shanghai 1.5 s after the network came and Chengdu 0.97 s after a jump (T-2045).

## 3. Changes
**`demandAside.ts`**
- New `oneRound(id)`: a kept result covers the city, or the load is held.
- New `loadRound(id, svc)`: the round the load's solve, or its cluster solved ahead, has of the city; else -1. Lifted out of `focusTarget`.
- `focusTarget`: under `oneRound`, skip a city with `loadRound` 0 or more. One already shown by the pool is only held for questions. The `canEstimateZone` test goes; `!early` stays.
- `focusMessage`: no next round under `oneRound`.
- `focusSoon`: when its solve is already in hand and `oneRound` no longer holds, send the next round. (A kept result that lacks this city can end the hold early; T-7080's city must still get all its rounds.) Check that a repeated `go` is harmless.
- `retireFocus`: under `oneRound`, wait only for a round not in yet.
- `publishFocus`:
  - drop a round when `loadRound` is at or past it;
  - under the hold pass no lines, so no line shows one city's riders as its own (T-2793);
  - count as "alone" when `gameShown()` is false, so nothing is mixed into the last game's figures.
- `withFocus`: takes the cities a round covers. Only those are dropped, at the same round or later. Others stay.

**Other files**
- `demandClientPublish.ts`, `publishCluster`: a view that came from the focus pool counts as "alone" while the solve shows estimates, and goes through `withFocus` with the cluster's cities. Without this the opening cluster's lines wait for its final. `publish` passes `s.cities`.
- `demandClientCache.ts`, `applyCache`: passes its cities.
- `demandQueries.ts`, `target`: a city shown by the pool is asked about the shown round under `oneRound`, else the next one.
- `demandClientSolve.ts`: `flush` holds the main workers' rule itself (no hold, or a kept result shown). `dispatch` never sets `focused` under the hold, or the selected city's cluster would go first and the card would stay longer.
- `demandClient.ts`, `checkHold`: calls `focusSoon` when a kept result ends the hold.

## Deletes
- `canEstimateZone`.
- `selectedAhead`, its branch in `viewHasFinal`, and the `msg.ahead && s.focused` line in `receive`. They wait for the pool's final under the hold, which has not come since T-7305. (`viewHasFinal` is only asked under the hold; an edit refined aside is of another network.)

## 4. Readers
| Thing (owner) | Read at |
|---|---|
| `canEstimateZone` (deleted) | demandAside.ts:247, demandClientSolve.ts:123, demandKept.test.ts:488, 497, 622 |
| `selectedAhead` (deleted) | demandClient.ts:466, demandKept.test.ts:541, 547 |
| `viewHasFinal` (DemandClient) | demandClient.ts:450, demandProgress.ts:232 |
| `withFocus` (DemandAside) | demandClientPublish.ts:327, demandClientCache.ts:247, stubs cityBubbles.test.ts:159, demandKept.test.ts:128 |
| `shownFocus` (DemandAside) | demandAside.ts:173, 245, 262, demandQueries.ts:344, stub cityBubbles.test.ts:88 |
| `focusSolves` (DemandAside) | demandClientSolve.ts:317 |
| `fshown` outside DemandAside | demandClientPacks.ts:474, demandClientPublish.ts:768, 770 |
| `focusZones` | game/demand.ts:437, StatusTag.tsx:38, 61, 75, demandProgress.ts:152, demandClientPublish.ts:602, 769 |

## 5. What the player will see
**Big save, today:** lines at about 34 s and gray bubbles soon after. Cairo, or any reached city panned to, has no share in the top bar until its first round, about 190 s after the lines. The card says "Calculating trips" throughout.

**After:** the top bar's split and the city's own figures come within seconds of the lines, or of the pan. With bubbles on, their colors come then too. The load's first round replaces them, then its later rounds, as today. Lines and stations keep waiting as today.

**Typical save:** it gains too, less. Tokyo's figures came 26 s after the lines (47.8 s from opening) and should come within a few seconds of them. After the first round a pan is instant already.

**Who gains:** every first opening. A reopened save shows kept figures and changes only for a city they lack. Phones, tablets and devices of 4 GB or less get no pool, so they stay as they are.

**Text, all reused:** the card's "Calculating trips"; the top bar hover's "(calculating trips…)"; with the card closed, "Calculating trips here…".

**The lie:** the estimate leaves out trips with other places and other cities' riders, and four of five periods are scaled from one.

## 6. Cost to the load
- **The load's own work: none added.** Its solve gets the same message, packs and rounds. The estimate runs in a worker of its own.
- **Extra work, by arithmetic:** at most 1/20 of the viewed city's share of the solve, plus one pack opening. If Tokyo were 60% of the typical save that is about 3%; on the big save well under 1%. Each further city panned to before the first round adds its own.
- **Memory:** one worker (about 0.1 GB, T-2495) and at most three packs, gone at the load's first round of the city. None starts after the page has run out of memory (`ranOut`).
- **Edit time:** nothing added per edit or preview. **Derived state:** none new.

## 7. The first measurement, and the stop rule
Do this as soon as the code runs, before docs. Open the typical save from the start menu, camera on Tokyo, using `artifacts/trainworld/scratch/t7919/open.mjs`. Read from `twDemand`:
1. **The focus log (`flog`):** one solve, one round. More than one round: the limit is broken; fix it.
2. **The load's solve against master:** same zones, markets, rounds and `periodsSolved`. Any difference: stop and report.
3. **Counted extra:** Tokyo's one-period cost over the whole solve's, from the solve's own `unitMs`.
   - 2% or less: go on.
   - More: still build it, since it isn't on the load's workers, but report the number. The orchestrator can then leave out cities in the cluster solved first (`s.ahead`). That keeps T-7305's saving on small saves, but Cairo at opening would go back to about 190 s.

Then the one `perf_bench` run the loading row allows, on typical: bytes the same; peak memory reported against master's baseline; `solves` up by one, all in `focusSolves`. **For the orchestrator:** one big-save opening with a pan to Riyadh. Done when its figures come before the load's first round and the load's counts equal master's.

## 8. Tests (`demandKept.test.ts`, extending the T-8033 and T-7944 blocks)
**Expected result that changes, approved here:** "with a load's card up and no kept figures, the city in view starts no calculation of its own" goes from 0 starts to 1.

New cases, each must show:
- Under the hold the pool sends no second round; when a kept result without the city ends the hold, it does.
- With the load at round 0 of the city, no pool starts, and a late estimate is dropped.
- The estimate's view has the city and no lines.
- The cluster solved first still shows its lines at round 0, and a panned city outside it keeps its estimate.
- `dispatch` under the hold is never `focused`.
- `target` asks for round 0, not round 1.

Fixture: that file's `page()` and `running()` helpers. Done: `node trainworld/checks/ts-test.mjs trainworld/app/src/workers/demandKept.test.ts trainworld/app/src/game/cityBubbles.test.ts`, the typecheck, and section 7.

## Production files
- `trainworld/app/src/workers/demandAside.ts#oneRound#loadRound#focusTarget#focusMessage#focusSoon#retireFocus#publishFocus#withFocus` (first two new)
- `trainworld/app/src/workers/demandClient.ts#canEstimateZone#viewHasFinal#selectedAhead#checkHold`
- `trainworld/app/src/workers/demandClientSolve.ts#flush#dispatch#receive`
- `trainworld/app/src/workers/demandClientPublish.ts#publish#publishCluster`
- `trainworld/app/src/workers/demandClientCache.ts#applyCache`
- `trainworld/app/src/workers/demandQueries.ts#target`
- `trainworld/app/src/workers/demandKept.test.ts#*`
- `trainworld/docs/demand-runtime.md` ("The zone in view first", "The city view's zone next", "The focus pool", "With a cached result shown")
- `trainworld/changelog/next.json`, through `tools/changelog.py add`: "while a save loads, the city you look at shows its trips within seconds"
- `trainworld/notes/T-8127.md` (new)

## Not asked for
- **For Anita:** should lines wholly inside the city show estimated riders during the load too? My pick is no: most would jump at the first round.
- **Possible follow-up, not checked in play:** on the big save an unreached city's data opens in 1.5 s, but T-7241 logged no figures for it until the first round. They join as soon as any figures show, so after this plan one estimate brings them. A player who looks only at unreached cities still waits.

## Estimate
About 80 minutes, the pool and publish cases being most of it. That is a judgment: the landings I read list no durations. If it runs over, land all the code with the first four tests and leave the rest as a follow-up. Builder: Astra, named for the related T-7919 work.

VERDICT: simplest

### Critical Files for Implementation
- C:/Users/anita/projects/maps/trainworld/app/src/workers/demandAside.ts
- C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts
- C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientSolve.ts
- C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts
- C:/Users/anita/projects/maps/trainworld/app/src/workers/demandKept.test.ts
