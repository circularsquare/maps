# T-7173 plan: demand never fails on a crowding layout mismatch

Written 12-19 against master cb267178f, read only. Paths are under `trainworld/app/src/` unless they say otherwise. Nothing here was run.
Neon's check (notes/T-7173-check.md, PASS WITH FIXES): its three gaps, and its test-import note, are folded in below. All hold.

## What the throw means, and what reading rules out
- The page holds no crowding layout. Everything is inside one demand worker: the Rust population's period state, and the
  totals the worker hands it (`ownOfIn`, 3 blocks of the population's view's route nodes). Peers' loads come through the
  page as opaque arrays.
- `crowd_with_external` returns false in exactly three cases (sim/src/demand/api/solve.rs `crowd_in`, everyday.rs and
  intercity/exports.rs alike, kernel/stalls.rs `round_costs`):
  - **A. period not solved**: `per[q]` is None.
  - **B. layout differs**: the totals' length is neither nr nor 3 x nr of the population's graph.
  - **C. bad load**: any total is not finite, or below 0. The message calls this "layout" too, which hides it.
- In `localSolve` the throw is reached only for the fresh city populations (`orderQ`), set up by the same call on the
  same `c.views` entry that `ownOfIn` reads. Nothing writes `c.views` for them before the round, and no message
  handled in the yields sets a population on a network or forgets a period:
  - `open` and `close` wait on `inHand`.
  - `setupAuxCity` runs only on the dedicated aux worker.
  - `aside` plans and queries only read.
  - `loads`, `facts`, `whole` and `go` are data.
  - Round 0's `solve` fails only with no network, and `set_network` throws on bad input.
  - The prefix is "worker N", not "focus worker N", so it is the main pool (`runEditLocal` or `runEarly`'s refine),
    never a side job.
  - So by reading, B and A should not happen, and C is the likely case. A bad entry can come from a fresh
    population's own loads (Rust), the frozen others' trails, their ended loads with `capRatio`, the shared market's
    loads (`sh`, `shTrail`), or a peer's loads under the split (`heard`).
- **One reader skips the trail check.** `sendFrozen` reads trails raw, at demandWorkerSolve.ts:305. If a trail is
  shorter than its view, `undefined` becomes NaN. `addInto`'s `?? 0` lets NaN through, and the peer then throws this
  error. The planning agreement (`trailMask`) checks the same trails, so I found no sequence that reaches this. It is
  still a second way to read a trail.
- **Not settled by reading.** Before launch, read twstats for 12-12 to 12-19 (shonei-server tools, read only):
  - If "worker N: shared crowding layout disagrees" also shows, the bad load is the populations' own (Rust), since the
    whole solve sums only those.
  - If "worker N: TypeError: Cannot read properties of undefined" shows, `sendFrozen` hit a missing trail.
  - If neither shows, it is a local-only input. This landing's line will name which one.

## Simplest model and invariant
- **Invariant:** a refused crowding or capacity call never stops demand. It is classified once, in one place, as A, B
  or C, with the source of a C. The classification is counted as an English twstats line. The population recovers in
  that round:
  - C: the bad entries count as 0, and the call is tried again.
  - A: the period is solved free flow, then crowded.
  - B: the period is solved free flow for that round.
  - A refused capacity call keeps that population's loads uncapped.
- **One owner for a frozen population's round loads:** a single function in demandWorkerTools.ts. It reads every trail
  through `fullTrail`, and uses the ended loads when one is not full. Both `localSolve` and `sendFrozen` call it.
  Nothing else reads `trail` for loads.
- **Why nothing simpler works:**
  - Keeping the throw with a better message gives the evidence, but leaves the failure screen.
  - Recovering silently would meet "twstats shows none" without a fix. So the count stays, under its own line.
  - A whole-solve fallback is not simpler. With one worker, nothing sends `whole` after a local stage gives up, so
    the worker waits up to `WHOLE_WAIT_MS` (300 s), past the 3-minute figures-stopped notice. Under the split, peers
    wait in `heard` on loads that never come. After `endLocal`, `wholeGo` is refused. Recovering inside the round keeps
    every message as it is.
- **The real fix waits for the line.** "Own loads" goes to sim/ (Neon). "Peer worker" or "frozen trail" goes to the
  trail's writer (`keepTrail`, the view it was recorded on). "Shared market" goes to `remapKept`. Second landing, sized then.

## Places that change
- **workers/crowdRefusal.ts (new, no WASM imports, so a Node test can load it):**
  - `crowdOr(a, q, own, site, source?)` and `capOr(a, q, four, site, source?)` take a structural population type:
    `crowd_with_external` or `cap_with_external`, `solve`, `solved_mask`, `seg`.
  - They try the call. On false they classify, in this order:
    - A, from `solved_mask`;
    - B, `own.length` against 3 x `seg(q).length` (4 x for a capacity call);
    - C, the first non-finite or negative entry, and its block (segment, boardings, alightings).
  - Then they recover as in the invariant, and return the line.
  - **`solve_crowded` (the window's first call) has its own order:** C first, then B against 3 x the view's
    `nodeGlobal.length`, and never A. Before that call `sub` has solved no period, so `solved_mask` and `seg(q)` would
    misread every refusal as A or B. A refusal there recovers with `sub.solve(q)`.
  - **A follow-up call that refuses again is handled, never assumed to work.** After A's `solve(q)`, or C's zeroed
    retry, a second refusal is classified once more. If it is C, the bad entries are zeroed and the call is tried one
    last time. Otherwise the population keeps free flow for a crowding call, or uncapped loads for a capacity call.
    At most three calls; the line names the first refusal.
  - `site`: local, window or whole. `source(k)` names where entry k came from.
  - The line is words only, since `failureLine` turns numbers into N. Example: "recovered local crowding: load not a
    number from peer worker, split".
- **workers/demandWorkerTools.ts:**
  - `localSolve`'s `runRounds` and its capacity loop call `crowdOr` and `capOr`.
  - The window's `solve_crowded` and `crowd_with_external` call it too. A refused `solve_crowded` solves the window
    free flow, as the `final === null` branch does.
  - Its `source` callback looks the bad route node up, only on refusal, in the round's parts. In order: the frozen
    loads (trail or ended), `sh` and `shTrail`, each peer array from `inbox`, then the fresh populations' sums.
  - New `frozenLoads(c, pops, q, ratioSig)` returns whether all are on the trail and the loads at each round. It is the
    off-trail rule `prepQ` has now (the `capRatio` scaling included), moved, and `prepQ` adds `sh` after it.
  - Exposed through `jobTools`.
- **workers/demandWorkerSolve.ts:**
  - `step`'s two refusal sites call `crowdOr` and `capOr` (site "whole").
  - `sendFrozen` builds each round's array from `tools.frozenLoads` and takes a `ratioSig`: `e.sig` from
    `runEditLocal`, `c.sig` from `runEarly`.
  - Under `hl`, a DEV `console.assert` that it is on the trail, as T-6644's.
- **workers/demandWorkerState.ts:** `noteRecovered(line)` posts the new message, with a DEV `console.warn` carrying
  the numbers (index, value, lengths, version, period, round).
- **workers/demandProtocol.ts:** `FromDemand` gains `{ kind: "recovered"; line: string }`.
- **workers/demandClientSolve.ts `receive` and workers/demandFocus.ts `receive`:** both set the signal, before any
  other handling, and `return` at once. A "recovered" message is not a sign of life or a step: it must not reach
  `markAlive()`/`markStep()` in demandClientSolve.ts, nor `this.hooks.message(i, msg)` in demandFocus.ts.
- **game/crashCount.ts:**
  - A `demandRecovered` signal lives in this file.
  - `startCrashCount` gains an effect that reports it under kind "recovered", once per page load like the others.
  - No server change: shonei-server counts any line.

## Readers found by search, and their owner
- **The refusal sites**, all moving to `crowdOr` and `capOr` (owner: crowdRefusal.ts):
  - demandWorkerTools.ts:417, :527, :538, :582
  - demandWorkerSolve.ts:155, :195
- **`ownOfIn` callers**, unchanged (owner: demandWorkerTools.ts `ownOfIn`): demandWorkerTools.ts:417, :527, :538,
  :578, :603; demandWorkerSolve.ts:145, :155, :191.
- **`trail` readers** (owner of the loads: `frozenLoads`, through `fullTrail`):
  - demandWorkerSolve.ts:305 `sendFrozen` (moves).
  - demandWorkerState.ts:227 `fullTrail`; demandWorkerTools.ts:441 `prepQ` (moves into `frozenLoads`).
  - Whole-array saves and restores, unchanged: demandWorkerState.ts:232 `keepTrail` (writer), :245 `keepTrails`;
    demandWorkerSolve.ts:19 `setUp`; demandWorkerTools.ts:363; demandWorkerAside.ts:51 (the snapshot copy).
  - Planning checks, unchanged: demandWorkerAside.ts:196; demandWorkerPlan.ts:240.
- **Worker messages to the page:** demandClientSolve.ts:385 and demandFocus.ts:134 (`failed`); the new kind sits beside them.
- **Crash counts:** crashCount.ts:46-50 (effects); game/account.ts:704 (`startCrashCount`'s one caller).

## Deletes
- The six `throw new Error("... layout disagrees")` lines: demandWorkerTools.ts:417, :527, :538, :582;
  demandWorkerSolve.ts:155, :195.
- `sendFrozen`'s inline trail loop (`trail.get(a)!...`).
- `prepQ`'s inline `ended` and `frozenAt` trail sums, moved into `frozenLoads`.

## What the player will see
Where demand stopped with a failure screen, it carries on. The trips calculated in that edit count the one bad load as
no riders, or that one zone's period as uncrowded, until the next whole solve. A player will rarely notice. Nothing
else changes: no new text, and no changelog item (diagnostic only).

## Not asked for (out of the build)
- Should a player see a note when an edit's figures were worked out around a refused load? I'd say no.
- Once the second landing fixes the cause, should the "recovered" count stay as a standing tripwire? I'd keep it.

## Edit time
- No whole-world scan and no whole-save work per edit or preview.
- Classifying and naming the source run only on a refusal: one pass over that population's route nodes.
- `frozenLoads` does the work `prepQ` does now. `sendFrozen` adds one `fullTrail` length check per population, period and round.

## Derived state
- Nothing new.
- Trails stay derived from each round's loads. `fullTrail` becomes the only gate that reads them as loads.
- The recovered line is sent and forgotten, and the page dedupes it in `startCrashCount`.

## Production files
- trainworld/app/src/workers/crowdRefusal.ts#* (new)
- trainworld/app/src/workers/demandWorkerTools.ts#localSolve#frozenLoads#jobTools
- trainworld/app/src/workers/demandWorkerSolve.ts#step#sendFrozen#runEditLocal#runEarly
- trainworld/app/src/workers/demandWorkerState.ts#noteRecovered
- trainworld/app/src/workers/demandProtocol.ts#FromDemand
- trainworld/app/src/workers/demandClientSolve.ts#receive
- trainworld/app/src/workers/demandFocus.ts#receive
- trainworld/app/src/game/crashCount.ts#startCrashCount
- Test: trainworld/app/src/workers/crowdRefusal.test.ts (new)

## Done command, tests, fixture
- `npm run check --prefix trainworld/app`
- `npm run test:ts --prefix trainworld/app src/workers/crowdRefusal.test.ts`, with a fake population (no WASM). It must show:
  - a NaN entry makes `crowdOr` retry with that entry at 0, and the line says "load not a number";
  - a negative entry says "load below zero";
  - an unsolved period calls `solve`, then crowds, and says "period not solved";
  - a length mismatch solves free flow and says "layout differs";
  - `capOr` keeps loads uncapped on refusal;
  - a refused `solve_crowded` with a NaN in its input says "load not a number", not "period not solved";
  - a follow-up call that refuses again ends in free flow (crowding) or uncapped (capacity), with no exception;
  - every line comes through `failureLine` unchanged (no digits, no quotes, at most 120 characters).
  - crashCount.ts pulls in browser-global modules (`loading`, `playtime`, `deviceMemory`). So the test stubs those
    globals before it imports `failureLine` dynamically, as crashCount.test.ts does.
- `node trainworld/checks/gates.mjs --change fix`
- **Game run (App logic budget), one:**
  - On the builder's own Vite, with the real save `T-007-real-nyc.save`, Cores on Auto.
  - Build a short line in Manhattan with `node trainworld/checks/play.mjs`, then `wait.final()`.
  - It must show figures reaching final, no failure screen, and no "recovered" line. This is no regression; the
    recovery itself is the unit test's.
  - If the DEV log shows no "T3373 ... split" line, repeat with a picked count of 3, so `sendFrozen` runs.
  - The save is for its shape and timing. No scene from docs/test-scenes.md covers demand, and a hand-built map would
    not reach the split.
- **No benchmarks.** No figure diff: figures move only where a call used to throw.

## Estimate and builder
- **Similar work:**
  - T-6644: the neighbouring fix, same files, +34/-37. Launch to landing about 25 min (launches.jsonl:1169,
    landings.jsonl:864); worker 8.6 min.
  - T-7172: crash lines, crashCount.ts and the client, +80/-36. Launch to landing about 30 min
    (launches.jsonl:1739, landings.jsonl:1233).
- **This one:** about 150 lines across 8 files, plus the test: **45-60 min**, in one landing.
- **Builder:** Astra. The change is all in app/; sim/ is read only.
- If the line names "own loads", the second landing is Neon's.

VERDICT: simplest for a first landing that cannot yet name the cause. It recovers in place, in one helper, and
counts what it recovered. The cause's fix is the second landing, chosen from the line.
