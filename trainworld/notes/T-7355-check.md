VERDICT: simplest

This is a reading check only: I ran nothing, so allow and refuse calls come from `worker_allowlist.py`, `agent_cargo.py` and `agent-tree.mjs`.

1. Simplest: no production files change, input is the existing `--snapshot`, and all counters are scratch. The `--save` bus fix is filed as its own task.
2. edit time ok
3. derived state: none
4. visible: as asked (nothing)
5. limits: ok
6. gaps: the earlier findings are settled in substance: Berlin as the quiet case, defined shares, market included, bus sizes and stop positions, `bus_merge_m` on every population, `--net`, per-idea counts, budget approval. These fixes are needed before launch:
   - **Hash check fails by design (B2).** The plan adds the market to `--app-order`, which changes the crowding totals, then requires the loads hash to match an unedited build that never solves the market there (`demand_mem.rs:209-249`). Its own stop rule would then fire. Run both sides of that comparison with `--market ","`.
   - **Snapshot capture has no command (A3).** T-3924's `snap.js` and `fixture.js` are not in the repo or artifacts; the `snap.js` in `scratch/bplay` is a different script. Write the capture script, the bus-line edits file and the `play.mjs start`, `edits` and `do --file` lines into the plan. A worker with its own Vite port may run these, so this can move to step B.
   - **The Berlin stop rule uses wall time.** ">20% solve-time jump" is within noise: one build differs from itself by up to 62% (`CLAUDE.md:234`). Use counts: no newly run period-rounds, and searches and pairs up under 20%. "No jump" is also an answer, so continue to New York and Belgrade instead of stopping.
   - **Belgrade needs more than 20-30 min.** `T-4158.md:86-88` gives about 190 s for three passes of period 0 at 500 m. `bel-all` could take about 20 min alone, before two merge runs and three cut variants. Run the merge comparison, 500 m included, on `--period 0 --rounds 2`, and budget about an hour.
   - **Bus lines can be missed when cutting (B1).** `catch_n` is 0 at stations, so a bus stopping only at stations looks like rail. Also count a line as a bus when its `cars` is below 0.75. Drop stations no remaining line uses and renumber `stops`.
   - **"Ran" and "skipped" are per population.** Each city's commutes, everyday trips and the market skip separately. Record them that way, and call a period skipped only when all of them skip.
   - **Cap the market too.** With the market in `--app-order`, call its `cap_with_external` after the last round, or the `--lines` riders are not the game's.

**Orchestrator's steps**
- A1 `agent-tree.mjs new t7355-measure`: runs as written.
- A2 `convert_legacy_saves.mjs`: runs as written.
- A3: not runnable as written (above).

**Worker's commands**
- `cut_snap.py`: allowed only by its full path, `C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/cut_snap.py`. The relative path is refused.
- `figures ...`: allowed, and the scratch `--lines` output is writable. Write one command per file: `{0,3,10}` is refused for a Gemini worker and is not expanded in PowerShell.
- São Paulo's `--market ,`: quote it as `","`, since PowerShell can read a bare comma as a list.
- `agent-tree.mjs restore t7355-measure <files>`: allowed. Name every file instead of `...`.

Goals: the task has no goal tag. goals: none further away

CHECK: PASS WITH FIXES
