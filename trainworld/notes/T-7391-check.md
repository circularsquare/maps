I read the code only and ran nothing. The allowlist answers come from reading `worker_allowlist.py`. `search.rs` means `trainworld/sim/src/demand/kernel/search.rs`.

**1. Simpler exists: no entry search is needed. Run master's own search for one wanted leaf of the branch, then derive the others from it.**
- With one entry `r_0`, `Search::run(u_a)` already gives every node outside the branch the strategy it needs for any other leaf `u_j`. `next[r_0]` is the first branch node either way, and costs outside differ by one constant, `D_0(j) - D_0(a)`.
- This drops `run_entry`, the seeded `dist`/`ride`/`alight`, the "`next[r_0]` temporarily `NONE`" step around `late_fix`, and the "2 or more wanted" switch.
- It saves the same `k - 1` searches, and one leaf per branch stays bit-identical to master.
- The cache rule becomes "same branch as the last full search: splice; otherwise run".
- Extending `leaf_join` alone would not work: it fills in origins after a search (`search.rs:2557`) and does not re-root a destination.
- No old model is left beside the new one.

**2. edit time ok.** One pass per graph and one copy per spliced leaf. Nothing is added inside a loop over stops, pairs or lines.

**3. derived state: none kept across edits.** The branch table lives with `Search`, and the one-slot cache with one `DestSearch`.

**4. visible: as asked** (nothing visible).

**5. limits: ok on speed and memory; the figure tolerances need fixing.**
- `< 1e-6` total trips and `< 0.001%` line drift are guesses, and rounding ties can break them (question 6).
- The bit-exact check being loosened guards T-2652's leaf handling. The plan rightly keeps it for searches that aren't spliced.
- No track rule rows.

**6. gaps:**

*Is one entry exact?*
- **Yes in exact arithmetic, for nodes outside the branch.** Pooled waits, boarding penalties, crowded rides and walk links all shift by one constant. Leaves have no walks (`search.rs:1901-1906`).
- **Two-entry chains are rightly left out.** A station with lines toward both ends can pool them, so taking the smaller of two searches is wrong.

*Errors in the splice*
- **Leaves short of the destination lose their inbound trains.**
  - The plan copies the snapshot only outside the branch, and walks back only from `dst` inside it.
  - `back(u_i)` for `i < j` rides out to the hub and gets its cost from there, so it is in neither part. Master settles these nodes and notes their offers (`search.rs:2517-2551`).
  - `check_plain` would fail on `next`, `offer` and `order` (`search.rs:1328-1331`).
  - On a one-way loop, leaves past the destination reach it only through the hub, so they would have no route.
  - Fix: also walk the branch from its exit node, using the shifted outside cost. Those nodes settle after the outside ones, so "`local_order` ahead of `snap.order`" is wrong for them.
- **Scratch state is missing from the snapshot.**
  - `entry_costs` reads `alight` through `merge_even` (`search.rs:2063`, `2323`).
  - `leaf_join` adds to `joined`, `st_head` and `lines_at` (`search.rs:2454-2456`), so a second splice would count the first one's lines again. Reset them for the branch.

*"Bit-exact strategies" is false*
- **Shares:** they are computed from rounded costs (`search.rs:3275-3379`), so shifted costs change their last bits. The plan's exact `share` check would fail even with no ties.
- **Change nodes:** `check_plain` also compares their `cut` and `dist` to the bit (`search.rs:1332`). The plan loosens only `dist` and `offer`.
- **Ties:** `nd < dist` (`2598`), `d < cut` (`2615`) and the queue's cost-bits order (`1506`) can resolve differently after a shift, moving a whole flow between two equal routes. Compare shares within a tolerance, allow a different `next` only at equal cost, and report the real shift. CLAUDE.md already allows small shifts, so this needs no ask.

*Is the saving worth it?*
- **Not shown.** "Roughly half" is a guess: T-7355 counts chains by kind (47 dead-end, 125 interior on `ber-10`) but never splits the 214 saved searches.
- If it is half, that is about 10% of searches on `ber-10`, 16% on `nyc-10` and 7% on `bel-all`. In calculating time that is about 8% on Berlin and 7% on New York, where searching is only 43% of the time. This is before splice costs.
- **Count first.** The snapshots exist in `artifacts/trainworld/scratch/t7355-measure/`. Count `sum(k - 1)` over single-entry branches and set a stop figure before building.
- The task's goal (20-30% fewer searches) would not be met. The plan must say what stays open.

*Claims that don't hold*
- **`IntercityApi` does not get the speedup "automatically".** Only `skims_extend` fills the cache, and the market calls `run_col_for` directly in zone read order (`pass.rs:384-398`, `logsum.rs:279`). Test (e) would see no splices. The simpler cache rule helps only when two leaves of a branch come one after the other.
- **`edit-work.mjs` cannot see this change.** It loads only the track WASM (`edit-work.mjs:17`, `edit-steps.mjs:57`). Count searches run and spliced instead.
- **The `ber-10`/`nyc-10` comparison has no command.** `set_plain_search` is called only from tests, and `demand_mem` has no flag for it.
- **One-way loops may never qualify.** `build_graph` makes route nodes for both directions of every line (`search.rs:335-366`). As worded, the entry count includes a direction with no trains. Count only nodes a train serves.

*Tests, docs and commands*
- The functions, tests and readers I looked up exist. New names are marked new.
- `common_test_net` has 4 stations (`tests.rs:17`), too few for a hub plus a `k = 4` branch. Name another fixture.
- `docs/demand-kernel.md:370-383` says every strategy is the same to the bit. It must change and is not in the file list.
- The four done commands match the allowlist patterns. There is no off-by-default option and no new track test.

**Goals:** the task has no goal tag. The plan says it serves Performance 2, so either tag the task or drop the claim.
goals: none further away

**On the edge:** even the simpler version may not be worth its lines if the count comes out near 10%.

VERDICT: FAIL - redo simpler: search one wanted leaf per single-entry branch with master's `Search::run`, shift it for the others, and re-walk only the branch, after counting what that saves

CHECK: FAIL
