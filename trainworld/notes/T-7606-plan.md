# T-7606: trips never go missing when figures are kept through edits

This is a plan from reading only. I ran nothing and did not reproduce T-7598. Plan mode has no file writing here, so the plan exists only in this reply.

## The picture, for Anita

1. No, this area doesn't need reorganizing. One spot is tangled, and nothing checks a result before it is shown and paid.
2. I found about 21 bugs since November 1 where trips, riders or money were missing, zero or wrong after an edit or a load. I sorted them by their notes, so the counts could be off by one or two.
3. Ten: half-finished figures were shown or paid before the final ones (the billions jump, new lines paid nothing).
4. Three: old figures were kept when they no longer fit. pugl's report looks like one of these.
5. Three: something was lost before calculating (trams treated as trains, a return trip's fares).
6. Two: a bad number or a crash in the middle of a calculation.
7. Three: cause never found.
8. Some of this is normal. Showing quick figures and fixing them later causes the ten, and those were separate small mistakes.
9. The "old figures kept" kind is a real weak spot. The game notes "this city's figures are fine for the new network" even when the city was only close enough and was never recalculated.
10. A later edit trusts that note, throws the city's old figures away and doesn't calculate new ones.
11. One missing city then makes the network's trip total "not a number", and every line's base fares become zero.
12. The fix has two parts, in one landing. The first is to write down what each city was really calculated on.
13. The second is to refuse any result with a hole in it. The last finished figures stay, and the trips are calculated again.
14. Edits stay as quick as now, except when a hole is caught. That edit then waits for one full calculation.

**The bugs behind the counts**

| Cause | Tasks |
|---|---|
| Half-finished figures shown or paid | T-7407, T-7419, T-7472, T-4615, T-4614, T-4307, T-3303, T-2793, T-2266 (with T-2286), T-1760 |
| Old figures kept | T-7598 (open), T-4192, T-4055 |
| Input lost | T-3903, T-6879, T-3916 |
| Bad number or crash | T-7173 (open), commit 42ea2fa74 |
| Cause unknown | T-7127, T-6287, T-4212 |

## Neon's finding, checked against the code

Neon is right about the cause. Whether pugl's save took this path is not proven.

- **The false record.** After a city edit, `endHere` stamps every population of the cluster as solved on the new network, including those it never set up (`demandWorkerSolve.ts:565-572`). The noise keep does the same (`demandWorkerPlan.ts:366-375`).
- **The stale answer.** With several workers, the periods to keep are agreed before set-up (`demandWorkerPlan.ts:352`). `localSolve` sets up first and then uses that old answer (`demandWorkerTools.ts:378-389`).
- **The drop.** Rust forgets any period whose inputs differ to the bit (`setup.rs:267-273`). Nobody solves it again.
- **The NaN.** An unsolved commute summary is an empty list (`solve.rs:266`). `addSummary` adds the outings onto `undefined`, giving NaN (`demandWorkerPacks.ts:176-178`). Base fares then go to zero through `moneyRules.ts:212`.
- **The quiet version.** Without an outings layer, the hole becomes a 0. Weekend totals also come out finite but too low, because `purposeRows` fills in 0. A finite-number check alone would miss both.
- **Already safe.** Whole solves and the one-worker local solve ask after set-up.
- **Intercity off is not a problem.** The comment at `editNote.ts:119` says "no market" gives NaN. On today's code it gives 0, so the gate needs no exception for it.

## Records of "this figure is still good"

| Record | Written by | Read by | Can disagree with | Needed? |
|---|---|---|---|---|
| `solved_mask` (Rust) | set-up, solve | every keep test | `heldQ` | Yes, it is the truth |
| `heldQ` (with `~local`) | end of solve, `endHere`, noise keep, refine | keep tests | Rust, for cities never set up: **the bug** | Yes, but only as "accepted" |
| `held` | same places | questions, "same cluster" test | `heldQ`, `solved_mask` | Yes, for the whole cluster |
| `heldOn` | whole solve, noise keep | noise keep | none found | Yes, it holds the network that noise is measured from |
| `cityOn` | real solves only | "did the edit touch this city" | none found | Yes, stays truthful |
| Agreed `kept` mask | `agreeSplit` | `localSolve`, `sendFrozen` | Rust after set-up: **the bug** | Yes, but it must be a correct forecast |
| `marketNet`, `marketFare`, `marketOn` | solves, remap | is it an intercity edit | none found | Yes |
| `trail`, `capRatio` | each round | local crowding | length checked by `fullTrail` | Yes, they are loads |
| 1%, 5% and 0.2% tolerances | constants | touched or noise tests | bit-exact Rust: **the gap the bug fell into** | Yes, they keep edits quick |
| `settled`, `days` | page publish | screen, money | none found | Yes, the last finished figures |
| Cached result | final or stand-in write | next load | may hold an old hole | Yes, checked on read |

## Design

### One owner

**Add one record, `setOn`: the period signatures a population was last set up on.** It is written on one line, in `setUpPops`. That is enough because Rust drops every period that doesn't match at set-up, so whatever is solved afterwards belongs to those signatures.

**Ask one question in one function.** `keptIn` answers whether a period can be kept:
- The period is solved, and the cluster accepted it for this signature.
- If the population is about to be set up again, `setOn` must also equal this signature.

**Workers still agree in one exchange.** Equal signatures mean equal inputs, so each worker can forecast what Rust will keep before set-up. The existing exchange of facts stays, with no second round and no new wait.

This differs slightly from "ask at the moment of use". Asking after set-up under several workers would need a second exchange. A truthful record gives the same answer without one.

### One gate

**The worker finds the hole**, in `figures`, the one place all results come from. It marks a result with `hole` when either is true:
- A population it counts lacks the period. A shared market period whose loads come from the other worker is allowed.
- Any total is not finite. One sum per array is enough, because NaN carries through.

**The page refuses it**, in `receive`, before parts are added. Every main-pool route to the screen, the money and the cache comes after that point.
- **First refusal:** resend the same network with the existing `fresh` flag. The new version stops the old solve and wakes every waiting worker, so none waits forever.
- **Second refusal of that network:** stop. The last finished figures stay, and the "calculating" state ends. `firm()` must return false for such a solve, or later edits would wait behind it forever.
- **Second refusal on a load with nothing to show:** use the existing failure notice.
- **A rough solve of one zone:** drop it, since the whole solve follows.
- **Side pools:** end the pool, as they already do on failure.
- **Each refusal** sends a words-only line to twstats through the existing `recovered` route.

**The page also checks two things itself:**
- All five periods of a complete result list the same cities. Today `daysOf` silently drops a city missing from one period (`demandClientPublish.ts:200`).
- A cached result has finite totals. Otherwise it counts as a miss.

Kinds of day need no separate check. One function makes them all from the five checked periods.

**`fresh` must mean everything.** Today it leaves "same" clusters alone (`demandWorkerPlan.ts:245` and `:385`). Both tests need it added.

### Tested alone and together

| | Stops wrong money | Fixes the cause | Cost |
|---|---|---|---|
| Record alone | Only for this cause | Yes | Almost nothing |
| Gate alone | Yes, for any hole | No | A full solve every time it strikes |
| Both | Yes | Yes | Almost nothing |

I recommend both. The gate alone would protect players, but on New York each strike means about 60-65 s instead of 12-53 s (T-2188's timings). The record is about ten lines.

**What the gate does not cover:** the ten "half-finished figures" bugs. Those had complete, finite numbers used too early. They keep their own rules and checks.

### Costs

- **Normal edit:** no extra wait. The checks are one pass over arrays the worker already builds.
- **After a city drifted within tolerance:** the next edit that touches it solves up to all five of its periods locally. The one-worker path already does this.
- **Memory:** a reference to five short strings per population.

### What gets deleted

- `keptSp`, folded into `keptIn`.
- The false "no market gives NaN" comment in `editNote.ts`, and its NaN-to-0 step.

I would not merge `held`, `heldQ` and `heldOn`. They answer different questions, and merging them would risk new bugs with no gain for players.

**On the edge:** a city missing from all five periods. I'd count it in twstats but not refuse it, because a false alarm there would freeze a player's figures.

## Landing 1, the only one

- **Protects players:** yes, gate and cause together.
- **Size:** about 150 lines plus tests, all in app/. No Rust change.
- **Agent time:** 60-80 minutes. T-7407 took 61. T-7173, a larger change in the same files, was planned at 45-60.
- **Risk:** medium. The main one is a false refusal, which would cost a full solve and then hold old figures. The New York run below must show no refusals.
- **Docs:** update "Solving clusters" in `docs/demand-runtime.md`.

**The one check that proves it** is a new unit test, `demandKept.test.ts`. It is worth keeping because T-7598 really happened and would come back quietly. The closest existing check, `t2793-figure-dips.mjs`, watches lines between an edit and its final, so it doesn't cover this. The test must show:
- A period accepted on one network but set up on another is not kept once the city is touched.
- The same period is kept when the city is untouched, or was set up on this network.
- A missing commute period marks a hole, with and without an outings layer.
- Intercity off, and a shared market period, mark none.
- One refusal resends with `fresh`. A second stops, and a later edit still goes through.

**Before landing**
- `npm run check --prefix trainworld/app`, the new test, and `node trainworld/checks/gates.mjs --change fix`.
- One game run on the real New York save with 3 cores. Add trains to a line shared by two cities, staying under 5%. Then take one afternoon train off a small line in the second city.
  - Trips must stay finite, move only slightly, and show no refusal line.
  - Try it on master first. If two tries don't reproduce the bug, the unit test stands as the proof.
- The orchestrator's usual New York figure comparison, and `edit-work.mjs`, which should show the same work.

## Production files

- trainworld/app/src/workers/demandWorkerState.ts#keptIn
- trainworld/app/src/workers/demandWorkerTools.ts#setUpPops#figures
- trainworld/app/src/workers/demandWorkerPlan.ts#agreeSplit#planJob
- trainworld/app/src/workers/demandProtocol.ts#FromDemand
- trainworld/app/src/workers/demandClientSolve.ts#receive#dispatch#firm
- trainworld/app/src/workers/demandClientCache.ts#applyCache
- trainworld/app/src/workers/demandFocus.ts#receive
- trainworld/app/src/workers/demandClientCores.ts#Solve
- trainworld/app/src/game/editNote.ts#railTrips
- Test: trainworld/app/src/workers/demandKept.test.ts (new)

## Separate, for the orchestrator

- **Another bug in the same area.** `demandView.ts:57` still divides by 3 periods and 6 times a stop, but there are now 5 and 10. The rule that ignores lines with few stops in view can look at the wrong line. It needs its own small task, since fixing it changes which cities count as touched.
- **T-7173 stays open.** The gate contains its bad numbers but doesn't fix their source.
- **T-7598 can close with this landing** only if the bug reproduces on master or pugl's save confirms it. Otherwise, mark it "likely fixed".
