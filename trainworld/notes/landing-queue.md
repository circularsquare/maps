# Trees waiting to land (landing agent, 12-29 00:31)

How: docs/orchestrator/landing.md. Conflicts in `changelog/next.json` settle by themselves in `agent-tree.mjs rebase`.

**Stack for a round**: `agent-tree.mjs new stackN <a commit older than master>`, `git apply --3way` each tree's own diff without `changelog/`, `agent-tree.mjs rebase stackN`
(commits it, but only when master has moved past the start), a compile and the nearest tests, then push once: `git push origin tw/stackN` (20 GitHub runs a day; all 20 used on 12-28 by 18:00).
`agent_cargo.py --tree stackN test --full` waits for it. Here: the save tests (notes/T-8064.md), WASM, edit-work big and typical, held saves. The round is at most four sim trees.
A stack must sit on a master of 12-28 18:40 UTC or later: the limit of 20 is read from the branch. A tree set aside in a round changes the tested sim/: stop the finish before it publishes.
Look at `handoff.py status` for a live run before rebasing a tree. A note's `## Deletes` list needs a `symbols:`, `files:` or `net lines:` line, or `finish` refuses the tree. It also reads the newest report's "Fate:": anything but done refuses `--task`.

## Landing now

- Nothing. On master since 12-28 22:00, full run green (1773): T-8046, T-8201, T-8117, T-7748, T-6450, T-8222 with T-8207, T-8193 landings 1 and 2, T-8055, T-8129 with T-8211, T-8189, T-8212, T-8085, T-8208, T-8125 (rest is T-8217), T-8182 with T-8137, T-8226, T-7697's architecture, ui-map, code-map and demand-runtime.

## Next

- **After world data's Malaysia rebuild**, which runs a second time (pipeline files can't land while it runs): t8191 (T-8191, `feature`, `--left` until Boston, Bucharest and Milan are rebuilt; script ready, rebased, tests pass).
- **t7690** (T-7690), on the orchestrator's word and with no queue job running, in two parts. Part 1 in a small tree of its own, `tooling`, `--left`: pipeline/freeze.py, tools/rebuildq.py, tools/test_rebuildq.py and the "Run commit" line of docs/world-run.md. Part 2 right after: the rest, `feature`, income table, fareBits.json and world_field.py together. Then `agent_cargo.py wasm --all` in the main tree.
- **Fourth round**, stack `stack44` (t8219 is in it and compiles): t8219 (T-8219, `feature`), t8214 (T-8214, `fix`), t8190 (T-8190, `fix`; keep its rows and t8219's in edit_table_tests.rs), t7783a (`--left` for T-7783, T-8220 closes). Freeze it when the first three are in; t7783a may miss it. Both t8219 and t7783a change map/tools.ts, map/stopMarkers.ts and wasm/lines.rs.
- **Fifth round**: t8179b.
- Riders since T-8046 charge the game's fares: typical 7,718,146 trips a day, big 48,494,339. Older baselines are void.
- A sim/ round needs one full run: record it in the stack before landing (freeze the stack first: any edit while the run waits voids the record). GitHub has 20 runs a day (New York).

## Not landing

- **T-8163** (Anita, 12-28: a waypoint goes where you click). **t8223** (mode icons: Anita wants other drawings).

## Later

- At the next full 8800 build: no `__LOGO__` left and the data address filled in, in the built index.html. Smoke over the landings after 4197dca0b. Looks owed there: T-8019 (Boston, line 126), T-8140 (Terminal hover in a complex).
- Superseded trees that can go: t6187, t8135, t8141, t8146 (their work landed from t6187b and cities2).
- Never remove: t8000, t8016, t5900, t7336, round-bench. `finish` removes a tree when it closes, so landing one of these needs `--keep-tree`.
