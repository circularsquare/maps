VERDICT: simplest

1. Replacing per-job disjoint core pinning and T-7551's idle accounting with one start check (`KEEP_FREE_GB = 8`, measured job-core busyness, 60 s young-job weight) remains the simplest model; the new additions (8 GB RAM constant, 5-minute self-expiring `in-use` row, single-hold side-by-side pair rule, and explicit switch-over table) add no second system or permanent compatibility layer.
   - rule: A job starts when measured job-core room and free RAM (keeping 8 GB free) cover it, runs on all shared job cores at below-normal priority, and holds nothing back after 60 s; exceptions: (1) first job starts when no other job lives — keep; (2) `--alone <mask>` removes held cores from count and busy reading — keep; (3) world pool of 6 counts full numbers for a job's life — keep; (4) `in-use` row with `t` set 5 h 55 min back so old `cores.py` drops it after 5 min ([cores.py](file:///C:/Users/anita/projects/maps/cores.py#L85), [cores.py](file:///C:/Users/anita/projects/maps/cores.py#L462)) — keep until the follow-up landing deletes it.

2. edit time ok
   - Tooling, checks, and docs only; no `app/` or `sim/` code touched.

3. derived state: `cores.json.load` (per-core idle counters, refreshed on `cores.py` calls once >= 20 s old or via 2 s pre-lock read when missing/> 2 min old) and temporary `in-use` row in `cores.json` (rewritten on every save by new `cores.py`, self-dropped after 5 min by old `cores.py`'s 6-hour rule).

4. visible: as asked
   - No player-visible changes, no player text, no changelog item.

5. limits: ok
   - `KEEP_FREE_GB = 8` is a system-protection constant, not a benchmark stop rule; success is still judged against a same-day "before" sample ([T-7931-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7931-plan.md#L198-L204)). No track rules or `edit_table_tests.rs` rows touched.

6. gaps: 3 fixes needed (plus 1 small consistency note) in the new sections:
   - **A9 bypasses `landing.lock` ([T-7931-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7931-plan.md#L182)):** Between A1 (`ls trainworld/data/work/landing.lock`) and A9, another landing can acquire `landing.lock` and run `ffMerge` on master. Replace bare `git commit ... -- cores.py CLAUDE.md .gitignore` with `node trainworld/checks/agent-tree.mjs commit -m "..." -m "..." -- cores.py CLAUDE.md .gitignore` ([agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L2), [main-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/main-tree.mjs#L16-L61)), which takes `landing.lock`, verifies `master` and no unrelated staged files, and commits only those three paths. Also note for A9/B4 `Go back`: `git revert` bypasses `landing.lock` and rewrites `cores.py` in place (not atomic `mv -f`), so check `landing.lock` is free before reverting and retry (or restore `cores.py` via A4's `mv -f`) if a running job causes `Permission denied`.
   - **A8 `Go back` leaves new `cores.py` in place ([T-7931-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7931-plan.md#L181)):** A5-A7 say `as A4`, while A8 says only `git restore CLAUDE.md .gitignore`. Change A8's `Go back` to `git restore CLAUDE.md .gitignore, and as A4` (and optionally `rm -f cores.json.load`, which is untracked once `.gitignore` is restored) so it truly restores pre-A state.
   - **Side-by-side pair rule (`TW_CORES=3` under `bench_hold.ps1 -Cores 6`) hits a bug in current `cores.mjs#corePlan` ([cores.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/cores.mjs#L167-L174)):** Master computes `PLAN.n = cores.length` and `PLAN.workers = Math.max(1, cores.length - 1)` from the bit count of `TW_CORE_MASK` (`cores.length`), not from `n` (`TW_CORES` or ledger grant). Under a 6-core hold (`0xFC00`) with `TW_CORES=3` per side ([T-7931-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7931-plan.md#L70)), each side would spawn 5 demand workers (10 workers + 2 main threads on 6 cores), and on the shared 14-core mask (`0xFFFC`) a normal check would spawn 13. State explicitly under `cores.mjs` ([T-7931-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7931-plan.md#L86)) that `PLAN.n` and `PLAN.workers` (`Math.max(1, n - 1)`) come from `n`, never from `mask`'s bit count.
   - **Small consistency note (`in-use` target sum):** [T-7931-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7931-plan.md#L76) and [T-7931-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7931-plan.md#L154) say `14 minus the measured room`, whereas line 9 and line 152 forbid hardcoded `14` and test `cap 10`. Because old [cores.py](file:///C:/Users/anita/projects/maps/cores.py#L653) computes `free = max(0, cap - held - kept)`, `in-use` should make the old sum equal `cap - room` (using `len(job_cores(cap))` / `cap`).
   - **Verified ok across the rest of A1-A9, B1-B5, and pairs:**
     - *A1-A7:* `landing.lock` ([agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L1133)), `benchhold` row ([bench_hold.ps1](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/bench_hold.ps1#L25)), `cp`/`mv -f`/`cmp` in Git Bash, `claim 1 switch-test --timeout 120 "switch check"` ([cores.py](file:///C:/Users/anita/projects/maps/cores.py#L781-L789)), and old-tree `cores.py list` reading the shared ledger ([cores.py](file:///C:/Users/anita/projects/maps/cores.py#L70-L75)) all exist and behave as stated. Between A4 and B4, main-tree `rebuildq.py` calls `ledger.claimed(claims)` ([rebuildq.py](file:///C:/Users/anita/projects/maps/trainworld/tools/rebuildq.py#L536-L540)), which keeps its form and conservatively pauses new world rebuilds if raw claims exceed `cap`; no running job or old worktree is harmed.
     - *B1-B5:* `git -C .tw-trees/t7931 restore --staged --worktree cores.py .gitignore` clears `dirtyOther` so `agent-tree.mjs rebase t7931` ([agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L920-L957)) commits `trainworld/` WIP and rebases onto A9's master cleanly; `../../venv/Scripts/python.exe -m unittest trainworld/tools/ops/test_bench_hold.py` runs the two-hold contention test safely using a temp stand-in `cores.py` before `bench_hold.ps1` touches any process ([bench_hold.ps1](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/bench_hold.ps1#L113-L125)); `bench_hold.ps1` summary logs `lateNames` ([bench_hold.ps1](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/bench_hold.ps1#L185-L188)).
     - *Pairs & allowlist:* `bench_hold.ps1 -Cores 6 -Run "<scratch script>"` is already allowed for workers ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L359-L364)), `play.mjs start`/`stop` are allowed ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L295-L307)), and [lib.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib.mjs#L104) logs `chrome at close` with affinity masks.

## Goals

- T-7931 has no `{goal:...}` tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L802-L805).
- goals: none further away

CHECK: PASS WITH FIXES

## Fixes taken into the plan
All four hold up in the code.

- **Worker count: taken.** `PLAN.n` is the granted number or `TW_CORES`, and `PLAN.workers` is one less, never counted from the mask. The done check's game log must say `demandWorkers 2`.
- **A9: taken.** It commits through `agent-tree.mjs commit`. Going back uses the same command in place of `git revert`, with `cores.py` put back by A4's `mv -f`. B4's way back waits for `landing.lock` to be gone.
- **A8's way back: taken.** It also puts the old `cores.py` back.
- **`cap` in place of 14: taken** in the `in-use` row, its test, the hold and the note after step A. A 14 that describes today stays.
