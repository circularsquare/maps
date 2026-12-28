# Trees waiting to land (landing agent, 12-28 17:20)

How: docs/orchestrator/landing.md. Conflicts in `changelog/next.json` settle by themselves in `agent-tree.mjs rebase`.

**Stack for a round**: `agent-tree.mjs new stackN <a commit older than master>`, `git apply --3way` each tree's own diff without `changelog/`, `agent-tree.mjs rebase stackN`
(commits it, but only when master has moved past the start), a compile and the nearest tests, then push once: `git push origin tw/stackN` (20 GitHub runs a day; 18 used on 12-28 by 17:20).
`agent_cargo.py --tree stackN test --full` waits for it. Here: the save tests (notes/T-8064.md), WASM, edit-work big and typical, held saves. The round is at most four sim trees.
A stack must sit on a master of 12-28 18:40 UTC or later: the limit of 20 is read from the branch. A tree set aside in a round changes the tested sim/: stop the finish before it publishes.
Look at `handoff.py status` for a live run before rebasing a tree. A note's `## Deletes` list needs a `symbols:`, `files:` or `net lines:` line, or `finish` refuses the tree. It also reads the newest report's "Fate:": anything but done refuses `--task`.

## Landing now

Nothing. All rounds up to T-8111 and T-8197 are on master (12-28 17:33).

## Next

- t8188, t7911b, t8152, t8200, t7985, t8186, as their reports come. 2 GitHub runs left on 12-28.
- Closed until world data writes "synced" or "undone" (run started 12-28 17:18): pipeline/ except .md, countryIncome.json, pack_gate.py, pack_gate_fleet.json, t2213_packs_load.py, market_check.py, town_centres.py, and sim changes to how commutes are solved or long trip rows are made.

## After that

- **t8055 (T-8055)**: a builder rebases it, then it comes with fresh checks. T-7783, T-8147 and T-8065 wait for it.
- **T-8108** with the fix 00f4601be on origin/claude/optimistic-bohr-ukv21y: only T-8108's own diff into a new tree, name `SplitRamp` in `off_ramp`, review (Neon), held saves, edit-work.

## Later

- At the next full 8800 build: no `__LOGO__` left and the data address filled in, in the built index.html. Smoke over the landings after 4197dca0b. Looks owed there: T-8019 (Boston, line 126), T-8140 (Terminal hover in a complex).
- Riders before and after: only with the tool since T-8043 on both sides (typical 9,642,124 rail trips a day).
- Superseded trees that can go: t6187, t8135, t8141, t8146 (their work landed from t6187b and cities2).
- Never remove: t8000, t8016, t5900, t7336, round-bench. `finish` removes a tree when it closes, so landing one of these needs `--keep-tree`.
