# Trees waiting to land (landing agent, 12-29 06:28)

How: docs/orchestrator/landing.md. Conflicts in `changelog/next.json` settle by themselves in `agent-tree.mjs rebase`.

**Stack for a round**: `agent-tree.mjs new stackN <a commit older than master>`, `git apply --3way` each tree's own diff without `changelog/`, `agent-tree.mjs rebase stackN`
(commits it, but only when master has moved past the start), a compile and the nearest tests, then push once: `git push origin tw/stackN` (20 GitHub runs a day; all 20 used on 12-28 by 18:00).
`agent_cargo.py --tree stackN test --full` waits for it. Here: the save tests (notes/T-8064.md), WASM, edit-work big and typical, held saves. The round is at most four sim trees.
A stack must sit on a master of 12-28 18:40 UTC or later: the limit of 20 is read from the branch. A tree set aside in a round changes the tested sim/: stop the finish before it publishes.
Look at `handoff.py status` for a live run before rebasing a tree. A note's `## Deletes` list needs a `symbols:`, `files:` or `net lines:` line, or `finish` refuses the tree. It also reads the newest report's "Fate:": anything but done refuses `--task`.

## Landing now

**t8179b** (T-8179 landing 1, `feature --left`) waits for Anita's answer to a-2026-12-29-24. Whatever is ready before her yes goes first; t8179b is then rebased and run again. The tree is clean at 178fe4a99, but master's sim/ has moved since (T-3744), so its tests of stack53 no longer count. It adds rules R118 and R119 and rewords none. No update goes out with landing 1 and without landing 2 (t8179c).

Master is green at 152831401 (sim/ bdb03b73b028). **No WASM publish until the orchestrator writes that the 8800 build (aa0defd63, freeze 20261229-054833) is done.**

**t8237** (T-8237, `fix`, closes) is tested on this sim/ (stack55, sim/ 44c428c80814): full run green, held saves 0 failures, edit-work the same, networks the same as master's. Only `finish` is left, after that word. If other sim/ work lands first, it is tested again.

- On master since 12-29 02:15: T-8191 (open until Boston, Bucharest and Milan are rebuilt), T-7690 in two parts, T-7697's country data (open: the track and service docs in seven files), T-8233, T-8170, T-8230, T-7992, T-4020, T-7125 (the long wait at three single branches is T-8234), T-8238, T-8221 with T-8192, T-8242, T-3744, T-8245, T-8236, T-7968.
- A tree older than 1b036923d that still passes the stop and turn times to set_line_with_trains, set_bus_line or set_ferry_line gets a compile error at its rebase: drop the two times from the call.

## Next

- **t8065** (T-7783 B, T-8147, T-8216, T-8232, T-8065), on the orchestrator's word, which names for each task whether it closes.
- edit-work refuses a stack whose app/ is older than master's: rebase the stack first (the stamp stays valid while sim/ is the same).
- Riders: at 7b168fa03 one line of the big save differs from the T-8046 baseline, by 0.0001%, from the fares of T-7690. Baseline files of 05:15 to 05:50 (master b7d3a20cc, packs from before the change at 05:48, so void for a city that changed): the landing agent's scratch folder base-0554/. The runs read the live `data/packs`, not a freeze, so a rebuilt city in the save voids the baseline: compare with master on the same packs then. A round that only changes track is quicker to judge by packing both networks (`checks/figure-net.mjs <save> <out.json>` with master and with the stack): the same file means the same riders.
- A sim/ round needs one full run: freeze the stack, push it once (`git push origin tw/stackN`, 20 GitHub runs a day, New York; about 6 minutes), and let `agent_cargo.py --tree stackN test --full` record it before landing.
- A tree of several commits is replayed one by one in a landing: put it first in the round if an older commit of it collides.

## Not landing

- **T-8163** (Anita, 12-28: a waypoint goes where you click). **t8223** (mode icons: Anita wants other drawings).

## Later

- At the next full 8800 build: no `__LOGO__` left and the data address filled in, in the built index.html. Smoke over the landings after 4197dca0b. Looks done 12-29 04:20: T-8019, T-8140 (Terminal hover in a complex).
- Superseded trees that can go: t6187, t8135, t8146 (their work landed from t6187b and cities2).
- Never remove: t8000, t8016, t5900, t7336, round-bench. `finish` removes a tree when it closes, so landing one of these needs `--keep-tree`.
