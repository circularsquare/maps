VERDICT: simplest
rule: No trips are calculated for a loading game until its own network arrives, and only a solve of the network in hand can change who holds what; exceptions: none.
- No production code is added, changed, or kept alongside an old model: both guards are already on master in [demandClientSolve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientSolve.ts#L117) (`netOnItsWay()` in `flush`) and [demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L463) (`!netOnItsWay() && s.svc === this.h.latest()` in `solveDone`), and the plan rightly rejects mid-solve work stealing.

2. edit time ok
- No production code changes ([T-7510-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7510-plan.md#L69)).

3. derived state: none
- No state, cache, or table is added; the only file edited is [T-4025.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4025.md#L70).

4. visible: as asked
- No player-visible changes; only one bench-note line and verification runs.

5. limits: ok
- Pass/stop rules in [T-7510-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7510-plan.md#L83-L85) check `counts.solves === 1` and relative worker balance (`threadsLoad`), with no fixed speed or memory threshold and no removed penalty, refusal, or track rule.

6. gaps: two minor command/allowlist omissions for the worker: (a) the plan edits [T-4025.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4025.md#L70) but omits the done command `node trainworld/checks/gates.mjs --change docs`; (b) "after building master once" does not specify that a bench worker on a tree must use `perf_bench.mjs build . --label <tree>` under `bench_hold.ps1` (not `build master`), per `bench_forms` in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L349-L359).
- Code and file claims verified on master: `Holding` ([demandPlan.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandPlan.ts#L38)), `splitPlan` ([demandClientSolve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientSolve.ts#L323)), `stationsAhead` ([demandClientPacks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPacks.ts#L229)), `s.plan` ([demandClientSolve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientSolve.ts#L315)), bad-cost coverage in [t3373-plan.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t3373-plan.mjs#L121-L136), `boblovespi-nyc-day489.save` present, and `COUNTS` / `threadsLoad` / `timeline.solves` / `runs/<label>-<save>-<n>.json` in [perf_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/perf_bench.mjs#L473-L486) and [perf_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/perf_bench.mjs#L609-L620) and [perf_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/perf_bench.mjs#L862).
- Both `perf_bench.mjs run` commands in [T-7510-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7510-plan.md#L77-L78) match `bench_forms` when wrapped in `bench_hold.ps1 -Cores 4 -Run "..."` and avoid `BENCH_DENY` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L78-L80)).
- Budget: the 6 openings exceed the 1-run "Loading, memory" row in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L189); the plan flags this explicitly, assigns it to an orchestrator-started `bench_hold.ps1` run, and offers reusing T-6260's 4 NYC runs.

## Goals

- T-7510 carries no goal tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L253)).
- goal P2 still untrue: loading and editing within 20% of 0.4.7 on players' big saves and test saves ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L37)); held by T-6260 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L81)).
- goals: none further away.

CHECK: PASS WITH FIXES
