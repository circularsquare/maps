VERDICT: simplest
1. Stacking 2–4 simulation trees in one detached worktree (`.tw-trees/round-bench`), testing the top once, and fast-forwarding `master` in one step is the simplest model that both reaches `<0.6` full Rust runs per sim tree and preserves T-7322's invariant (never leaving untested `sim/` on `master` or another tree's commits on a worker's branch on crash/kill). Binary search (`firstBad`) on the ~2% failing rounds is small and avoids falling back to N full suites.

2. edit time ok
Agent/landing tooling only (`checks/`, `docs/`); no game, `sim/`, or `app/` code is touched.

3. derived state: none
No derived state is kept in sync across edits. `.tw-trees/round-bench` is a scratch detached checkout rebuilt from `master` and tree tips per call; its `sim/target` and `tw-sim-tested` stamp are existing Cargo/`agent_cargo.py` caches keyed by `sim/` tree hash.

4. visible: as asked
No player-visible changes or strings.

4b. limits: ok
No fixed speed/memory stop rule (trial metrics compare against measured 12-16..12-20 baselines); no penalty, rule, or test limit removed; 0 track rule rows added or rewritten.

5. gaps: five concrete fixes needed against master as it stands after T-7322:
- **Chain `recordStands` must verify every source tree's `HEAD`, not only the bench's `HEAD`:** In [landing.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/landing.mjs#L9-L18), `recordStands` checks `git(dir, 'rev-parse', 'HEAD') !== tested.commit`. For a lone tree, `stageLanding` commits edits made during testing and moves `dir`'s `HEAD`. For a chain in `.tw-trees/round-bench`, Step 5 runs `stageLanding` on each worker tree (moving the worker tree's `HEAD` while the bench's `HEAD` stays at `tested.commit`). Store each tree's source tip at `buildChain` time and check every tree's `HEAD` in `recordStands`; otherwise an edit made to a worker tree during testing is silently dropped when Step 6 runs `checkout -B` or removes the tree.
- **Disable `order[0]` pre-testing for a sim chain:** On master now, [agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L1629) runs `if (!dry && s === order[0] && !s['goal-ok']) s.tested = treeLanding(s).testCommit();`. When a call has 2+ sim trees and 0 app trees, `order[0]` is a sim tree, so this would run a lone full Rust suite on `order[0]` before building the chain. Gate it to app trees or a lone sim tree.
- **`holders(dir)` always returns non-empty on Windows:** Plan Step 2 says "Refuse if `holders` shows a process from a killed round." On Windows, `holders(dir)` in [agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L560-L580) unconditionally appends `'(a shell sitting in the tree has no command line to find: look at your open shells too)'` at line 577. `takeBench` must filter/separate real process matches (plus `cwdInside` and failed listing) instead of checking `holders(dir).length`.
- **`firstBad` WASM freshness for `typecheck`, empty-chain conflict under lock, and Step 6 loop:**
  - If `typecheck` fails on the chain top and `firstBad` checks out an earlier commit `c_mid`, rebuild WASM when `!treeWasmFresh(benchDir)` (matching [agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L1070)) so `tsc` does not check `c_mid`'s `app/` against the top's bindings and blame the wrong tree.
  - In Step 5, if every remaining tree conflicts under the lock (chain becomes empty), release `landing.lock` cleanly without calling `ffMerge`.
  - In Step 6's remove/archive loop ([agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L1691-L1726)), line 1725 currently `break`s on error; change to per-tree failure tracking + `continue` so other landed trees still get removed and archived.
- **Readers / line numbers updated for post-T-7322 master:** `failed`/`failAt` in [agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L1603-L1734) (`:1603, :1605, :1639, :1641, :1671, :1687, :1688, :1692, :1725, :1728, :1734`); `treeBuilds` at `:877, :882, :1272`; `landingChecks` at `:60, :1065, :1616, :1838` plus [landing-checks.test.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/landing-checks.test.mjs#L8-L56) (and [brief.py](file:///C:/Users/anita/projects/maps/trainworld/tools/brief.py#L353), [test_worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_worker_allowlist.py#L621) confirmed not to want the compile row). `agent-tree.mjs` is 1,948 lines on master now, so moving `ruffOwn` to `landing-checks.mjs` will likely be needed to stay under 2,000.

6. goals: none further away
T-7324 has no `{goal:...}` tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L930-L933) and is tooling-only; no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is affected.

CHECK: PASS WITH FIXES
