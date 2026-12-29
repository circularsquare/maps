# Trees waiting to land (landing agent, 12-29 07:50)

How: docs/orchestrator/landing.md. Conflicts in `changelog/next.json` settle by themselves in `agent-tree.mjs rebase`.

**Stack for a round**: `agent-tree.mjs new stackN <a commit older than master>`, `git apply --3way` each tree's own diff without `changelog/`, `agent-tree.mjs rebase stackN`
(commits it, but only when master has moved past the start), a compile and the nearest tests, then push once: `git push origin tw/stackN` (20 GitHub runs a day; all 20 used on 12-28 by 18:00).
`agent_cargo.py --tree stackN test --full` waits for it. Here: the save tests (notes/T-8064.md), WASM, edit-work big and typical, held saves. The round is at most four sim trees.
A stack must sit on a master of 12-28 18:40 UTC or later: the limit of 20 is read from the branch. A tree set aside in a round changes the tested sim/: stop the finish before it publishes.
Look at `handoff.py status` for a live run before rebasing a tree. A note's `## Deletes` list needs a `symbols:`, `files:` or `net lines:` line, or `finish` refuses the tree. It also reads the newest report's "Fate:": anything but done refuses `--task`.

## Landing now

Master is green at e255df950 (sim/ b4e325e193fa). The 8800 build of that commit is done, so WASM may be published.

**t8179c waits (12-29 08:28):** a mend of a branch drawn partway beside a planned station comes from builder A, then Anita's yes; order now t8065, t8198, t8232d. As tested before that: **t8179c** (T-8179, both halves, `fix`, closes, changelog item in the tree) with **t8247** (T-8247, tests only, `refactor`, closes) are tested together on master's sim/ b4e325e193fa (stack58, sim/ e3588a57aee2, removed since): full run green, app tests pass, held saves 0 failures, riders on typical the same to the last digit and both saves' networks byte for byte, edit-work at most +9% (built-platform-sides). Only `finish` is left: the landing agent's scratch folder, `t8179c/finish.sh <ask id>`, after Anita's answer to a-2026-12-29-24 (it adds rules R118 and R119 and rewords none). No other sim/ landing goes in between, unless the orchestrator says so; then both are tested again. The branch is on GitHub as tw/t8179c (81377b084) for the cloud builders. Tree t8179b stays until the orchestrator's word; its work is in t8179c.

**The 18-city rebuild** (world data, T-8240) runs from the main folder: until it says done, nothing that changes pipeline/realauto.py, realshared.py, realcorridors.py or sim's realsave.rs lands, nor a module they load (listed with sys.modules after importing them; they load build_city but none of the enrich_ modules or tier0).

- On master since 12-29 02:15: T-8191 (open until Boston, Bucharest and Milan are rebuilt), T-7690 in two parts, T-7697's country data (open: the track and service docs in seven files), T-8233, T-8170, T-8230, T-7992, T-4020, T-7125 (the long wait at three single branches is T-8234), T-8238, T-8221 with T-8192, T-8242, T-3744, T-8245, T-8236, T-7968, T-8237, T-6852 parts 3a and 3b (open), T-8240 (open: the rebuilds), T-8249, T-8244, T-1258 and T-315 (both open until their zones are rebuilt).
- A tree older than 1b036923d that still passes the stop and turn times to set_line_with_trains, set_bus_line or set_ferry_line gets a compile error at its rebase: drop the two times from the call.

## Next

- **t8065** (T-7783 B, T-8147, T-8216, T-8232, T-8065; its builder mends a line that lost a stop on loading), on the orchestrator's word, which names for each task whether it closes.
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
