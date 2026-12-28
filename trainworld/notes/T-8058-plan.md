# T-8058 plan: workers no longer stop for each other between rounds

**Closed, 12-27, not built.** The stop is T-327's: a click or hover during a load is answered at the next round because every worker stands at the same one. The check (T-8058-check.md) shows it would wait for the final again. About 3 s of 40 isn't worth that.

The count is in notes/T-8058.md (0.5.2.1, 2 workers): waiting between rounds is 17% of the slowest worker's time on the typical save and 11% on New York. The goal
says drop it when it is over 5%. The largest part is `goAllows`: a worker may not start round r before every worker has finished round r - 1 and the page has
said so. The loads a worker really needs from the others have a wait of their own (`loads(round - 1)`), so this one is a second stop.

**Change:** a worker starts its next round as soon as the loads it needs are there. The `goAllows` wait in `runBarrier` goes, and with it the `go` message, `state.go`
and their types. Trips stay the same to the bit: every sum still waits for its own inputs.

**What the stop was for (T-327), to be settled by reading before it goes:** a worker ahead keeps its last round until every worker has finished it. Something on
the page may rely on that: (1) bubbles, clicks and hovers asked during a load, which must never mix two rounds or wait much longer than today; (2) what each worker still
holds of round r - 1 when another asks for it; (3) `tellRests`, which sends a round's rests after the stop; (4) the group solved ahead (`s.ahead`), an edit that comes in
midway (`state.pending`), the rough solve, a phone's single worker; (5) memory: a fast worker one or two rounds ahead must not hold more rounds at once.
If one of these needs the stop, keep it for that case only, or stop and report; no new wait and no new message in its place.

**Checks:** typecheck; the demand worker tests; the typical save and New York opened with 2 workers, then 3, before and after: trips the same to the bit, the wait counted
the same way as in T-8058.md, highest memory before and after; a click and a hover during round 1 answered with one round's figures. Seconds aren't judged.

## Production files

- `trainworld/app/src/workers/demandWorkerSolve.ts#runBarrier`
- `trainworld/app/src/workers/demandWorkerSolve.ts#step`
- `trainworld/app/src/workers/demandWorkerSolve.ts#tellRests`
- `trainworld/app/src/workers/demandWorkerState.ts#goAllows`
- `trainworld/app/src/workers/demandClientSolve.ts#*`
- `trainworld/app/src/workers/demand.worker.ts#*`
- `trainworld/app/src/workers/demandProtocol.ts#*`
- `trainworld/docs/demand-runtime.md`
