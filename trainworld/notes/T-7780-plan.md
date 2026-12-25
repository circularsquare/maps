# T-7780 plan: the full track tests run right after a landing, not before it (a three-day trial)

Anita, 12-24, on running them after landing: "was there a good reason we didnt do it? if not we can try it." The records show no reason against it; what was tried
before is one run for a round of trees (T-7324, landed 12-24), which stays.

**Why.** The landing's second full run failed 5 of 312 times from 12-15 to 12-24 and 0 of the last 100, while a sim landing waits 10 to 35 minutes for it.

**Rule: nothing leaves master (an 8800 rebuild, a deploy) until its sim is tested green.**

The first plan's separate runner is dropped (its check, notes/T-7780-check.md, needed seven additions for it). `finish` only changes its order:

1. For sim trees, `finish` runs the gates, the compile check, held saves, typecheck and WASM as now, lands, and lets the landing lock go. Then the same `finish`, in the same tree
   and build folder, runs the full Rust tests it used to run before, and only then removes the tree. The tree's sim is master's at that moment, so the result is master's.
   A round (`--and`) runs them once, on its last tree, as T-7324 does. If a newer sim landing is already in by the time the run would start, it is skipped: the newer one covers it.
2. The result goes in one file beside `wasm-rebuild/built.json` under `data/work/`: the last green sim hash (`git rev-parse <commit>:trainworld/sim`), or red with the failing tests and
   the landings since the last green. Red also sends one inbox line to the main orchestrator (`tools/inbox.py`).
3. While it is red, `finish` refuses sim trees except one passed with `--fixes-master`, alone in its round.
4. `tools/ops/snap8800.py` and `tools/deploy.py preflight` refuse a commit whose sim isn't the green one, and print the command that tests it (a plain
   `agent_cargo.py test --full` that records its result, also for a `git revert` made by hand).
5. `maybeWarmSeed()` starts after the full run, not beside it. The nightly skips when master's sim is red.
6. The trial ends 12-27: count red runs, minutes master stayed red, and minutes saved. More than 2 red runs, or one red over 2 hours, and it goes back. Going back is one switch in
   `finish`, so keep the order in one place.

The builder's own full run on its tree stays. **Not in it:** the gates, the number of tests, the build setting (T-7775).

## Production files
`checks/agent-tree.mjs`, `checks/landing-checks.mjs`, `tools/agent_cargo.py`, `tools/ops/snap8800.py`, `tools/deploy.py`, `checks/park.mjs`, `checks/standing.mjs`, `docs/orchestrator/landing.md`, `docs/orchestrator/publish.md`

## Done
- The existing landing tests with new cases: the landing is on master before the full run starts; a second landing meanwhile skips the first one's run; red refuses the next sim
  landing and the 8800 rebuild; `--fixes-master` lands and green opens it again. No case takes over 20 s.
- `docs/orchestrator/landing.md` and `publish.md` say it in a line each. If the change grows past about 150 lines without tests, stop and say what is making it grow.
