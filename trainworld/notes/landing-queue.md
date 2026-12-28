# Trees waiting to land (landing agent, 12-28 15:15)

How: docs/orchestrator/landing.md. Conflicts in `changelog/next.json` settle by themselves in `agent-tree.mjs rebase`.

**Stack for a round**: `agent-tree.mjs new stackN <a commit older than master>`, `git apply --3way` each tree's own diff without `changelog/`, `agent-tree.mjs rebase stackN`
(commits it, but only when master has moved past the start), a compile and the nearest tests, then push once: `git push origin tw/stackN` (20 GitHub runs a day; 12 used on 12-28 by 15:15).
`agent_cargo.py --tree stackN test --full` waits for it. Here: the save tests (notes/T-8064.md), WASM, edit-work big and typical, held saves. The round is at most four sim trees.
A stack must sit on a master of 12-28 18:40 UTC or later: the limit of 20 is read from the branch. A tree set aside in a round changes the tested sim/: stop the finish before it publishes.
Look at `handoff.py status` for a live run before rebasing a tree. A note's `## Deletes` list needs a `symbols:`, `files:` or `net lines:` line, or `finish` refuses the tree.

## Landing now

- **t8166 (T-8166), t8043 (T-8043)**: stack31, GitHub green.

## Next round (on master before 20:00)

- **cities2 (T-8141 --left: Milan's line 3, end bend 13.5 m; T-8146 closes; T-8135 --left)**: `--keep-tree`; its agent builds the 40 cities from it, so write to it before `finish`.
- **t8167 (T-8167)**: closes, --change sim.
- **t8175 (T-8175)**: when the orchestrator says its test is done, by 16:30; else the round after. --rules-ok: Anita, "yeah lets drop it" (rule R70).

## After that

- **t8155** (app and docs only), **t7182** (checks/walk.mjs only), **t8133** (delete tool, app and sim): once their checks are in. **t8184** waits for the orchestrator's word.
- **t8002 (T-8002)**: its builder rebases over the cable car (cabins 12 s apart, 300 an hour); settled files in tree stack27, keep that until it is done.
- **t8055 (T-8055)**, then **T-8108** with the fix 00f4601be on origin/claude/optimistic-bohr-ukv21y: only T-8108's own diff into a new tree, name `SplitRamp` in `off_ramp`, review (Neon), held saves, edit-work.
- **t7911**: check that `checks/lib/edit-steps.mjs` still reads `.own` and ROW the way it lays them out.
- **t8111**: only after world data says its night run of 12-28 is synced or undone. **t7559**: never before world data says so; the line is empty for it from 21:45.

## Later

- At the next full 8800 build: no `__LOGO__` left and the data address filled in, in the built index.html. Smoke over the landings after 4197dca0b. Looks owed there: T-8019 (Boston, line 126), T-8140 (Terminal hover in a complex).
- Riders before and after: only with the tool since T-8043 on both sides (typical 9,642,124 rail trips a day).
- Superseded trees that can go: t6187, stack29, stack30, t8135, t8141, t8146 (the last three once cities2 is in and its agent agrees).
- Never remove: t8000, t8016, t7559, t5900, t7336, round-bench.
