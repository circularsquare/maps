# Trees waiting to land (landing agent, 12-28 18:15)

How: docs/orchestrator/landing.md. Conflicts in `changelog/next.json` settle by themselves in `agent-tree.mjs rebase`.

**Stack for a round**: `agent-tree.mjs new stackN <a commit older than master>`, `git apply --3way` each tree's own diff without `changelog/`, `agent-tree.mjs rebase stackN`
(commits it, but only when master has moved past the start), a compile and the nearest tests, then push once: `git push origin tw/stackN` (20 GitHub runs a day; all 20 used on 12-28 by 18:00).
`agent_cargo.py --tree stackN test --full` waits for it. Here: the save tests (notes/T-8064.md), WASM, edit-work big and typical, held saves. The round is at most four sim trees.
A stack must sit on a master of 12-28 18:40 UTC or later: the limit of 20 is read from the branch. A tree set aside in a round changes the tested sim/: stop the finish before it publishes.
Look at `handoff.py status` for a live run before rebasing a tree. A note's `## Deletes` list needs a `symbols:`, `files:` or `net lines:` line, or `finish` refuses the tree. It also reads the newest report's "Fate:": anything but done refuses `--task`.

## Landing now

Nothing. Everything up to T-7985 (c161b50e2) is on master.

## Next

- **t7911b (T-7911 landing 2) with t8186 (T-8186)**, then t8125 and t8046, as they report "Fate: done". All 20 GitHub runs of 12-28 are used: the full run goes on this computer, or on GitHub after midnight (New York).
- Any sim/ change costs a GitHub run at landing, also when the tree ran the full tests itself (its record leaves out the demand build): let small ones ride with a round.
- Closed until world data writes "synced" or "undone" (run started 12-28 17:18): pipeline/ except .md, countryIncome.json, pack_gate.py, pack_gate_fleet.json, t2213_packs_load.py, market_check.py, town_centres.py, and sim changes to how commutes are solved or long trip rows are made.

## After that

- **t8055 (T-8055)**: a builder rebases it, then it comes with fresh checks. T-7783, T-8147 and T-8065 wait for it.
- **T-8108** with the fix 00f4601be on origin/claude/optimistic-bohr-ukv21y: only T-8108's own diff into a new tree, name `SplitRamp` in `off_ramp`, review (Neon), held saves, edit-work.

## Later

- At the next full 8800 build: no `__LOGO__` left and the data address filled in, in the built index.html. Smoke over the landings after 4197dca0b. Looks owed there: T-8019 (Boston, line 126), T-8140 (Terminal hover in a complex).
- Riders before and after: only with the tool since T-8043 on both sides (typical 9,642,124 rail trips a day).
- Superseded trees that can go: t6187, t8135, t8141, t8146 (their work landed from t6187b and cities2).
- Never remove: t8000, t8016, t5900, t7336, round-bench. `finish` removes a tree when it closes, so landing one of these needs `--keep-tree`.
