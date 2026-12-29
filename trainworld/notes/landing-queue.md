# Trees waiting to land (landing agent, 12-29 03:37)

How: docs/orchestrator/landing.md. Conflicts in `changelog/next.json` settle by themselves in `agent-tree.mjs rebase`.

**Stack for a round**: `agent-tree.mjs new stackN <a commit older than master>`, `git apply --3way` each tree's own diff without `changelog/`, `agent-tree.mjs rebase stackN`
(commits it, but only when master has moved past the start), a compile and the nearest tests, then push once: `git push origin tw/stackN` (20 GitHub runs a day; all 20 used on 12-28 by 18:00).
`agent_cargo.py --tree stackN test --full` waits for it. Here: the save tests (notes/T-8064.md), WASM, edit-work big and typical, held saves. The round is at most four sim trees.
A stack must sit on a master of 12-28 18:40 UTC or later: the limit of 20 is read from the branch. A tree set aside in a round changes the tested sim/: stop the finish before it publishes.
Look at `handoff.py status` for a live run before rebasing a tree. A note's `## Deletes` list needs a `symbols:`, `files:` or `net lines:` line, or `finish` refuses the tree. It also reads the newest report's "Fate:": anything but done refuses `--task`.

## Landing now

Nothing. Master is green at 7e02f6dec (sim/ 88a1469008c6). 8800 is built at 1b036923d (freeze 20261229-021047). **No WASM publish into the main tree until the orchestrator writes that world data's agent is done playing cities on it.** Building and testing stacks is fine.

- On master since 12-29 02:15: T-8191 (open until Boston, Bucharest and Milan are rebuilt), T-7690 in two parts, T-7697's country data (open: the track and service docs in seven files), T-8233, T-8170, T-8230, T-7992, T-4020, T-7125 (the long wait at three single branches is T-8234).
- A tree older than 1b036923d that still passes the stop and turn times to set_line_with_trains, set_bus_line or set_ferry_line gets a compile error at its rebase: drop the two times from the call.

## Next

- **t8179b** (T-8179 landing 1, `feature --left`): fresh stack, full run and held saves on the orchestrator's word; `finish` only after Anita's answer to a-2026-12-29-24. No changelog item yet; the orchestrator adds one with landing 2. It rewords rule R78 and adds R118 in docs/track-rules.md: R78 needs `--rules-ok <answered ask id>` on its own options.
- **t8221** with t8192 (flyovers), on the orchestrator's word; first in line. In review: t3744.
- **t8232** (T-7783 B, T-8147, T-8216, T-8232) together with T-8065's first part, after its last read, on the orchestrator's word.
- edit-work refuses a stack whose app/ is older than master's: rebase the stack first (the stamp stays valid while sim/ is the same).
- Riders since T-8046 charge the game's fares: typical 7,718,146 trips a day, big 48,494,339 on city data 20261228-221533. Older baselines are void.
- A sim/ round needs one full run: freeze the stack, push it once (`git push origin tw/stackN`, 20 GitHub runs a day, New York; about 6 minutes), and let `agent_cargo.py --tree stackN test --full` record it before landing.
- A tree of several commits is replayed one by one in a landing: put it first in the round if an older commit of it collides.

## Not landing

- **T-8163** (Anita, 12-28: a waypoint goes where you click). **t8223** (mode icons: Anita wants other drawings).

## Later

- At the next full 8800 build: no `__LOGO__` left and the data address filled in, in the built index.html. Smoke over the landings after 4197dca0b. Looks owed there: T-8019 (Boston, line 126), T-8140 (Terminal hover in a complex).
- Superseded trees that can go: t6187, t8135, t8146 (their work landed from t6187b and cities2).
- Never remove: t8000, t8016, t5900, t7336, round-bench. `finish` removes a tree when it closes, so landing one of these needs `--keep-tree`.
