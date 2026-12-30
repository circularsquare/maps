# T-8426 plan: leftovers of splitting one trip calculation over workers go

**Call made mid-build, 12-30 07:27 (orchestrator, answering t8426's question 1):** Your recommendation is right, with one addition. The reference is your own tree before the edit: 'git stash' is not needed, just run the page once before you change any file (or from the main folder's app on your port), then once after, two runs in all, same save, same worker count, clock paused, trips finished; compare total boardings and one city's figures to the last digit. If you have changed files already, take one run after the edit and leave the exact diff to the landing. Question: "T-8426 draft asks for master total boardings and city figures comparison on player-typical, with one game run allowed and no 8800. Is there a stored master reference I should use? I recommend one post-edit player-typical run and comparing with existing figures if available, otherwise leave the exact diff to landing."

Check every caller yourself with `git grep` before deleting; a real caller means stop and report. Nothing a player could see changes. No strings, no changelog, no new test. Update a doc line that names what goes. Proof: typecheck, app tests, gates, and one game run on player-typical where the trips finish and a click on a city's figures answers as on master; compare the total boardings with master's.

## The finds (Neon, 12-30; line numbers of that morning)

### 1. Dead T-1543 origin-splitting (`job.part` / `splitRound`) and multi-worker `FocusPool`

**What goes:**
- The `part?: [number, number]` field on `ToDemand` `solve` messages, `RunState.share`, and the entire `splitRound()` origin-splitting free-flow path in the demand worker (T-1543).
- The `if (msg.part)` part-reassembly branch and `addParts` import in `DemandAside.focusMessage`.
- Multi-worker pool machinery in `FocusPool` (`FOCUS_WORKERS = 1`, `n`, `periodsOf: number[][]`, `acks` map, `bin.slice(0)` cloning for non-last workers, `this.n > 1 ? { ...msg, part: [i, this.n] } : msg`, and multi-worker routing in `DemandQueries.ask`).

**Proof by callers (`git grep`):**
- `FOCUS_WORKERS`: only defined at demandFocus.ts (`export const FOCUS_WORKERS = 1;`, with `?focusWorkers=2` removed in T-8077) and read at demandAside.ts (`const n = Math.max(1, Math.min(this.h.computeN, FOCUS_WORKERS))`), so `n` is always `1`.
- `FocusPool`: only instantiated at demandAside.ts. All `fpool` readers across `app/src/`: demandAside.ts, demandClient.ts, demandClientPacks.ts, demandClientPublish.ts, demandClientSolve.ts, demandQueries.ts, and test mocks in cityBubbles.test.ts, demandKept.test.ts, demandKept.test.ts, and fetchLine.test.ts. None in `trainworld/checks/`.
- `job.part` / `part:` on `solve`: the only sender in the entire repo is demandFocus.ts (`this.n > 1 ? { ...msg, part: [i, this.n] } : msg`), which is permanently false because `this.n` is always `1`. The only consumer of `job.part` is demandWorkerPlan.ts (`share`), whose only consumer is `splitRound` at demandWorkerSolve.ts (called only at demandWorkerSolve.ts).
- `set_part`: only called in `splitRound` at demandWorkerSolve.ts and demandWorkerSolve.ts.
- Note: `FromDemand` `result.part` and `demandClientSolve.ts`'s `if (msg.part)` (demandClientSolve.ts) are **not** dead: they are actively used by T-3373 B split-plan solves (`spPart` / `heldPart`). Only `ToDemand` `solve.part`, `splitRound`, and `DemandAside.focusMessage`'s `if (msg.part)` (focus pool never sends `split` or `part`) are dead.

**Files with lines:**
- demandWorkerSolve.ts (`SPLIT_FROM` and `splitRound`) and demandWorkerSolve.ts, demandWorkerSolve.ts (`parted` call site and guard)
- demandAside.ts, demandAside.ts, demandAside.ts, and demandAside.ts
- demandFocus.ts
- demandWorkerPlan.ts, demandWorkerPlan.ts
- demandProtocol.ts
- demandQueries.ts

**Lines saved:** ~90 to 100 lines net (~51 in `demandWorkerSolve.ts`, ~16 in `demandAside.ts`, ~20 to 25 in `demandFocus.ts`, ~7 in `demandWorkerPlan.ts`, `demandProtocol.ts`, and `demandQueries.ts`).

**What replaces it:** `FocusPool` owns a single `Worker` (initialized with all periods `periodsOfWorker(0, 1)`), posts packs directly without `acks` or `bin.slice(0)`, and posts `solve` messages unchanged. `runBarrier` runs its existing single-worker `only` path (lines 746-800) directly without checking `splitRound` or `parted`. `DemandQueries.ask` routes focus queries straight to `[0]` on `pool.worker`.

**Risk:** Low. `FOCUS_WORKERS` is already hardcoded to `1` with no URL override, so none of the removed branches can execute today. The only minor touchpoint outside `workers/` is updating the mock shape in cityBubbles.test.ts if `FocusPool.workers` / `n` is simplified to a single `worker` property.

**How to prove nothing changed:**
- Typecheck (`npm run typecheck --prefix trainworld/app`).
- Run unit tests: `demandKept.test.ts` and `cityBubbles.test.ts`.
- One game load on a typical save where the focus pool runs during load (or panning to a coarse zone during a whole solve to trigger `refineAside`), confirming focus figures and bubbles land identically and `split`-plan main-pool solves are unaffected.

## Production files

- `trainworld/app/src/game/cityBubbles.test.ts`
- `trainworld/app/src/workers/demandAside.ts`
- `trainworld/app/src/workers/demandClient.ts`
- `trainworld/app/src/workers/demandClientPacks.ts`
- `trainworld/app/src/workers/demandClientPublish.ts`
- `trainworld/app/src/workers/demandClientSolve.ts`
- `trainworld/app/src/workers/demandFocus.ts`
- `trainworld/app/src/workers/demandKept.test.ts`
- `trainworld/app/src/workers/demandProtocol.ts`
- `trainworld/app/src/workers/demandQueries.ts`
- `trainworld/app/src/workers/demandWorkerPlan.ts`
- `trainworld/app/src/workers/demandWorkerSolve.ts`
- `trainworld/app/src/workers/fetchLine.test.ts`
