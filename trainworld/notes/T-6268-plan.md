# T-6268 plan: second sweep of demand measurement switches

**Plan check (notes/T-6268-check.md): PASS WITH FIXES.** Its gaps list is part of this plan: apply each item (extra readers, files, deletes and done-command fixes) as if written here; where it corrects a file or function name, the check wins.

Written against master 3fab14956 from the Fable survey (artifacts/trainworld/claude-reviews/refactor-survey-2026-12-12.md #5). Paths are under `trainworld/`. Nothing here was run.

## The survey's claims, checked
- app/src/perfFlags.ts:93 declares the switches; every declared name is read somewhere in app/src (so this sweep is about switches nobody measures with, not dead names).
- Checks that name switches: cap, keepSlack (t1205), bandGap (t1799), noise (t1862), focus (t2125), bays (t2980), fareHold (t3303), split (t409), reach, chunks (t756), plus the made-up `nocache` (t328, tools/edit_bench.mjs:931): right. t2773-pending-dip.mjs and t2793-figure-dips.mjs pass `TW_PERFOFF` through; the only values on record are keepFigures and settledHold (notes/T-2793.md:18, notes/T-3874.md:16), both gone already.
- The sites listed: right, line for line. **Missed:** `farChunks` is also read at workers/demandClientSolve.ts:298, and the worker side carries it as `nearChunks` (below).
- focusSelected is read at demandAside.ts:817 and missing from perfFlags.ts's comment list: right.

## Each switch, confirmed read by no check, script or doc procedure
For every name: grep of checks/, tools/, docs/ and TASKS.md finds no check or script that sets it, and docs name it only as its own "`?perfOff=x` off" note (which goes with it). Notes only hold finished tasks' before/after runs.
- firm (demandClientSolve.ts:157 `firm`), restart (:173 `restarts`), rough (:203 `roughSoon`), focusAhead (:296 `dispatch`), farChunks (:298 `dispatch`; demandAside.ts:224 `asideRun`, :606 `devAside`)
- share (demandClientCores.ts:41 `marketsOfWorkers`, comment :34), alone (:442 `serviceFromSnapshot`)
- selected (demandClientPacks.ts:348; demandClientPublish.ts:114, :485; demandQueries.ts:375), lengths0 (demandClientPublish.ts:119; demandQueries.ts:776), viewRound (demandClientPublish.ts:502)
- cacheCard (demandClient.ts:466 `cacheDone`), focusAux (demandAside.ts:720), focusEnd (:777), focusSelected (:817)
- Kept as real baselines (named by a check, or a whole older path still worth comparing): clusters, periods, chunks, oneMarket, reach, split, noise, estimate, steps, wholeSteps, preview, localEnd, refresh, editAside, focus, close, cap, grow, keepSlack, standIn, cacheAhead, bubblesBare, splitAhead, and every drawing and loading switch.

## Simplest model and invariant
- **Invariant:** each listed name is gone from the `perfOff` union, so the typecheck finds any reader left; each site keeps its normal-path side (the side taken when the switch is not set).
- `farChunks` all the way down: `nearChunks` leaves the solve messages (workers/demandProtocol.ts:287, :337), the job context (demandWorkerTools.ts:31) and its three fills (demandWorkerAside.ts:249 `sideJob`, demandWorkerPlan.ts:48 `setupAuxCity`, :65 `prepareJob`); `p.set_far_chunks(!ctx.nearChunks)` (demandWorkerTools.ts:93 `setUpPops`) goes, since the market starts with far chunks on (sim/src/demand/intercity/pass.rs:44).

## Deletes
- 14 names from the union and from the comment list (focusSelected has no comment line).
- The 20 app conditions above, the `nearChunks` field and its 5 uses.
- Doc notes: docs/demand-runtime.md :251, :510, :547, :558, :637, :647, :653, :662, :670, :681, :695, :710; docs/demand-worldwide.md:1457; docs/regional.md:181; the comment at sim/src/demand/intercity/exports.rs:80 (comment only).
- Stale doc notes for switches already gone from perfFlags.ts: demand-runtime.md:462 (localSkip, localKeep), :553 (heldLocal), :703 (cacheFocus), :719 (refineAside).

## What the player will see
Nothing. With no `?perfOff` in the URL every removed condition already took the side that stays.

## Edit time and derived state
- Edit time ok: only conditions go.
- Derived state: none.

## Production files
- app/src/perfFlags.ts#perfOff
- app/src/workers/demandClientSolve.ts#firm#restarts#roughSoon#dispatch
- app/src/workers/demandClientCores.ts#marketsOfWorkers#serviceFromSnapshot
- app/src/workers/demandClientPacks.ts#selectedZone
- app/src/workers/demandClientPublish.ts#lengthsAhead#askTurn#unsettledZone
- app/src/workers/demandAside.ts#asideRun#devAside#startFocus#retireFocus#focusTarget
- app/src/workers/demandClient.ts#cacheDone; app/src/workers/demandQueries.ts#target#tripLengths
- app/src/workers/demandProtocol.ts (the `nearChunks` field); demandWorkerTools.ts#setUpPops (and the JobCtx field); demandWorkerAside.ts#sideJob; demandWorkerPlan.ts#setupAuxCity#prepareJob
- docs/demand-runtime.md, docs/demand-worldwide.md, docs/regional.md (the lines above); sim/src/demand/intercity/exports.rs#set_far_chunks (comment only)

## Done command and tests (budget: App logic)
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/boot-smoke.mjs --city nyc` (the one game run)
- `node trainworld/checks/gates.mjs --change delete`
- NYC figure diff at landing must show no change (the orchestrator's run, beside the landing).
- No benchmarks. Hot demand files: land in a quiet window.

## Estimate and builder
- Similar: T-3874 removed 11 switches the same way in 52.5 min (agent-tokens.jsonl). 14 here plus the `nearChunks` plumbing and doc lines: **50-55 min**.
- Builder: Neon (gemini-4-neon-medium) until 04:02, Astra after; the orchestrator picks.

VERDICT: simplest
edit time ok
derived state: none
visible: nothing
gaps: demandAside.ts:606 sits in T-4220's dev-only probe, which T-6065 may delete (trivial overlap); Rust `set_far_chunks` and the near-chunks branch of `solved_pairs` are then set only to true (bin/demand_mem.rs:126), a Rust follow-up if worth it
