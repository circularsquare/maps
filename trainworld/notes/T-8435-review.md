No faults found. I read the diff and the code around it, and ran nothing.

1. **Missed readers: none.**
   - `set_part` has no caller left in app, checks, tools or `sim/src/bin`. Its only remaining mention in code is a history comment at `checks/agent-tree.mjs:1212`.
   - Airports and visitors go through `modes_flow` (`everyday.rs:2017`) and `selection_parts` (`selection.rs:117`). Both keep the airport flip, and read the same probabilities.
   - Bubbles for unsolved periods (`mask` given) still count trips with no rail. The kept final's readers use the same shared probability vector, and `mem_into` still counts only the uniquely held ones.
   - Long trips and the market (`demandWorkerMarket.ts:73`) use "parts" for networks. Land parts (`sz.part`) and `partsIn` are also separate, and untouched.
2. **Figures: cannot change.** The part could only be (0, 1), so every removed test had one outcome.
   - `kernel/mode.rs:381` and `:531`: same origins in the same order. `oi` stays as the walk cache's key (`:818`).
   - `mode_totals` (`everyday.rs:1129`) keeps the stop at 0. `lead`, `share` and `unr0` keep their expressions and casts.
   - `summary`: the pair count was (len + 1 - 1 - 0) / 1, which is len. Crowding was already always worked out (`api/solve.rs:247`).
3. **Saved data: no change needed.** The part was never stored or in the key. `DEMAND_KEY` (`demandCache.ts:36`) hashes the demand source, so a new build treats old results as stand-ins and solves again. `CACHE_FORMAT` stays 14, since the layout is the same.
4. **Tests: hold up.** No expected value changed. `api/tests.rs:1573` reuses `mo` and `m0`, which were made with the row limit off, so the comparison is still full against limited.
   - Minor, not a fix: the deleted test also compared transfers, `sub_sums` and `cell_modes` to the bit after a re-solve. `lod_tests.rs:234-235` compares only summaries, segments and commute boardings. The risk is low, because `solve` replaces the whole `Period`.
5. **Leftovers: none.** `forget_period` is still used by the workers (`demandWorkerSolve.ts:26`, `:143`), and `CrowdStats` by `crowd_factors`. Removing the share is also the simplest model here.

VERDICT: PASS
