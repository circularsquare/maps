# Trees waiting to land (landing agent, 12-29 21:45)

How: docs/orchestrator/landing.md. Conflicts in `changelog/next.json` settle by themselves in `agent-tree.mjs rebase`.

**Stack for a round**: `agent-tree.mjs new stackN <a commit older than master>`, `git apply --3way` each tree's own diff without `changelog/`, `agent-tree.mjs rebase stackN`
(commits it, but only when master has moved past the start), a compile and the nearest tests, then push once: `git push origin tw/stackN` (20 GitHub runs a day; all 20 used on 12-28 by 18:00).
`agent_cargo.py --tree stackN test --full` waits for it. Here: the save tests (notes/T-8064.md), WASM, edit-work big and typical, held saves. The round is at most four sim trees.
A stack must sit on a master of 12-28 18:40 UTC or later: the limit of 20 is read from the branch. A tree set aside in a round changes the tested sim/: stop the finish before it publishes.
Look at `handoff.py status` for a live run before rebasing a tree. A note's `## Deletes` list needs a `symbols:`, `files:` or `net lines:` line, or `finish` refuses the tree. It also reads the newest report's "Fate:": anything but done refuses `--task`.

## Landing now

Master is green at 3327d1b09 (sim/ of T-8334, 1,808 Rust tests), WASM built in the main folder. World data's run writes packs, registry.json, market-rows.json, local-splits.json and start-difficulty.json in the main tree: no landing may touch those, and no freeze, until the orchestrator says it has ended.

The round of 12-29 11:00 (t8256 and t6852e) landed without edit-work: the queue for cores never reached it. It ran afterwards on master, against the build before: the same work on both saves, at most 0.004% less in one of 93 steps.

- On master since 12-29 02:15: T-8191 (open until Boston, Bucharest and Milan are rebuilt), T-7690 in two parts, T-7697's country data (open: the track and service docs in seven files), T-8233, T-8170, T-8230, T-7992, T-4020, T-7125 (the long wait at three single branches is T-8234), T-8238, T-8221 with T-8192, T-8242, T-3744, T-8245, T-8236, T-7968, T-8237, T-6852 parts 3a and 3b (open), T-8240 (open: the rebuilds), T-8249, T-8244, T-1258 and T-315 (both open until their zones are rebuilt); then T-8039, T-7783 with T-8147, T-8216 and T-8065, T-6852 parts 3 and 4 (open), T-7720, T-8254, T-8253, T-8255, T-8198 (open), T-8232, T-8247, T-8258, T-8223, T-8154, T-8263, T-8260, T-8256 (open: the rebuilds), T-6852's comments (open: the rule counter), T-8259 (open: the data runs), T-8270 and T-8264 (both open: the server deploy), T-8269, T-5520, T-8321, T-8316, T-3836 landing A (open), T-8261, T-8227, T-8252, T-8225 (open only for its last report), T-8229.
- **Changelog ids**: a tree whose own items carry c-numbers loses those master has used by then (the landing takes them for edits of master's items). After its rebase, give them ids of their own (`t8232-1`) and put master's back; `finish` prints how many it parked.
- A tree older than 1b036923d that still passes the stop and turn times to set_line_with_trains, set_bus_line or set_ferry_line gets a compile error at its rebase: drop the two times from the call.

## Next

- **T-7911 landing 6** (tree t7911l6, joint stack stack95 on top of stack94, `--rules-ok a-2026-12-28-47`, `--left`: T-8370): set aside. Its first version failed the held saves, and old saves lost trains an hour (notes/T-7911-L6-held.md). Cloud builder A mends it on claude/t-7911-m6. Then: merge, WASM, path to the track lead, held check, edit-work, a full Rust run, and before any publish the 174 player saves compared line by line. T-8386 lands after it.
- **looks2** (app only, being looked at, not rebased any more): t8348 (passed), t3377, t8337, t8363, t8364, t8357, t8359 (T-8359, T-8360), t8345, t8350, t8275, t8169m2 (`--left`), oldstrings, t8224, t8372, t8336. The finished ones land without the slowest.
- **looks3**: t8380, then what is cleared later.
- **Next sim round**: t3418b (two small fixes running), then what is cleared; t8272 has two faults left.
- **T-4248** must not land yet: tree t4248 (on T-8353 and T-8354, SHORT_WAY_LEVEL 132, items t4248-1 to 3) stays as it is.
- T-8341's big save after the change: late on 12-29, `figures` on net-stack-big; before it, the average day had 54,656,784 transit trips.
- GitHub's 20 runs of 12-29 are used: full runs are local until midnight in New York.
- Landed 12-29 from 17:48 to 21:37: T-8327, T-8356, T-7911 landings 3 to 5, T-7791, T-3836's names in two languages, T-8215 landing A, T-8361, T-8315, T-8358, T-8340, T-8251, T-8353 with T-8354, T-8341, T-8334 (open for its count).
- Landed 12-29 from 13:45 to 17:48: T-8322 to T-8325, T-8262, T-6033, T-3418 landing 1, T-791, T-8248, the T-8179 stack, T-8310 with T-8335, T-8330, T-8338, T-5266, T-8311, T-8312, T-8328, T-3836 landing B, T-8181 with T-8213, T-8326, T-8271, T-8343 with T-8344.
- edit-work refuses a stack whose app/ is older than master's: rebase the stack first (the stamp stays valid while sim/ is the same).
- Riders: at 7b168fa03 one line of the big save differs from the T-8046 baseline, by 0.0001%, from the fares of T-7690. Baseline files of 05:15 to 05:50 (master b7d3a20cc, packs from before the change at 05:48, so void for a city that changed): the landing agent's scratch folder base-0554/. The runs read the live `data/packs`, not a freeze, so a rebuilt city in the save voids the baseline: compare with master on the same packs then. A round that only changes track is quicker to judge by packing both networks (`checks/figure-net.mjs <save> <out.json>` with master and with the stack): the same file means the same riders.
- A sim/ round needs one full run: freeze the stack, push it once (`git push origin tw/stackN`, 20 GitHub runs a day, New York; about 6 minutes), and let `agent_cargo.py --tree stackN test --full` record it before landing.
- A tree of several commits is replayed one by one in a landing: put it first in the round if an older commit of it collides.

## Not landing

- **T-8163** (Anita, 12-28: a waypoint goes where you click).

## Later

- At the next full 8800 build: no `__LOGO__` left and the data address filled in, in the built index.html. Smoke over the landings after 4197dca0b. Looks done 12-29 04:20: T-8019, T-8140 (Terminal hover in a complex).
- Superseded trees that can go: t6187, t8135, t8146 (their work landed from t6187b and cities2).
- Never remove: t8000, t8016, t5900, t7336, round-bench. `finish` removes a tree when it closes, so landing one of these needs `--keep-tree`.
