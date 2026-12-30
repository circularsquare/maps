# Trees waiting to land (landing agent, 12-30 07:45)

How: docs/orchestrator/landing.md. Conflicts in `changelog/next.json` settle by themselves in `agent-tree.mjs rebase`.

**Stack for a round**: `agent-tree.mjs new stackN <a commit older than master>`, `git apply --3way` each tree's own diff without `changelog/`, `agent-tree.mjs rebase stackN`
(commits it, but only when master has moved past the start), a compile and the nearest tests, then push once: `git push origin tw/stackN` (20 GitHub runs a day; all 20 used on 12-28 by 18:00).
`agent_cargo.py --tree stackN test --full` waits for it. Here: the save tests (notes/T-8064.md), WASM, edit-work big and typical, held saves. The round is at most four sim trees.
A stack must sit on a master of 12-28 18:40 UTC or later: the limit of 20 is read from the branch. A tree set aside in a round changes the tested sim/: stop the finish before it publishes.
Look at `handoff.py status` for a live run before rebasing a tree. A note's `## Deletes` list needs a `symbols:`, `files:` or `net lines:` line, or `finish` refuses the tree. It also reads the newest report's "Fate:": anything but done refuses `--task`.

## Landing now

Master is green at 1ff998fca; its sim/ is that of c9652622f (stack125, full Rust on GitHub, all pass), WASM built in the main folder. World data's next part of the big run goes (`bigrun-2`):
sim/ and app/ land freely, but nothing touches `pipeline/*.py` outside `real*.py`, nor realauto.json, without its word. 8800 builds only from a freeze.

- **Changelog ids**: a tree whose own items carry c-numbers loses those master has used by then (the landing takes them for edits of master's items). After its rebase, give them ids of their own (`t8232-1`) and put master's back; `finish` prints how many it parked.
- A tree older than 1b036923d that still passes the stop and turn times to set_line_with_trains, set_bus_line or set_ferry_line gets a compile error at its rebase: drop the two times from the call.

## Next

- **t8291**, next: alone, as stack129 (`--change fix`, closes T-8291). Full Rust run on tw/stack129; riders on both player saves with `--market` must be the same to the byte.
- **claude/t-8370** (09e258e02), prepared only: waits for Anita's answer on R121, a-2026-12-30-1. A line that differs from build 20c7a5e4a goes to the track lead; Shanghai 19 and 20 stay stopped on opening.
- **t7193**, prepared only after that: waits for her answer on R117's new sentence (its own ask id; a-2026-12-29-11 doesn't cover it). Edit-work: any step over 1% to the orchestrator. stack104 and stack105 stay until it is in.
- **t8183b**: its fix is found (old lines and stop circles stayed on the old track). It needs its look with real clicks again before it lands.
- t8202 and t5764 (app), prepared only: each waits for her look at its pictures.
- claude/t-8414 waits for Anita's answer on R81's words. T-8403 stays open for the cut line names.
- **T-4248** must not land yet: tree t4248 (on T-8353 and T-8354, SHORT_WAY_LEVEL 132, items t4248-1 to 3) stays as it is.
- edit-work refuses a stack whose app/ is older than master's: rebase the stack first (the stamp stays valid while sim/ is the same).
- A sim/ round needs one full run: freeze the stack, push it once (`git push origin tw/stackN`, 20 GitHub runs a day, New York; about 6 minutes), and let `agent_cargo.py --tree stackN test --full` record it before landing.
- A tree of several commits is replayed one by one in a landing: put it first in the round if an older commit of it collides.
- GitHub's full runs on 12-30: 15 used (stack99, 100, 101, 103 twice, 104, 105, 110, t8352 by mistake and cancelled, 114, 117, 120, 125, 127, 129). Plan with 19 for the day, so 4 left. Commit a stack before pushing it: a branch at a commit GitHub knows starts no run.
- A new Rust test needs the doc section it checks in the comment above it, or the gates refuse the tree in the landing. Run `gates.mjs` of the stack and read its last line before landing.
- Landed 12-29 21:37 to 12-30 01:50: T-3377, T-8348, T-8359 with T-8360, T-8367, T-8345, T-8372, T-8169 (open for the map part), T-3836's rest, T-8386, T-8350, T-8272, T-8217, T-3418 (open for T-8382), T-8363, T-8364, T-8357, T-8383, T-8275, T-8391, T-8336, T-8337, T-8224, T-8390, T-8393, T-8215 landing B, T-8351, T-8388, T-8368 with T-8265, T-8394, T-8380, T-8342, T-6852, T-8339, T-8381. Up to 02:30: T-8407, T-8373, T-8396, T-8362, T-8382, T-8307. Up to 04:25: T-8412, T-8329, T-8021, T-8365, T-7911 landing 6 (not to be published without T-8370), T-8392, T-8346, T-8250, T-8402, T-8409, T-8215 part C, T-8400, T-5987, T-8398, the pointer tests of T-8336, T-8403's top bar. Up to 07:20: T-2375, T-8169, T-8352, T-8415, T-8082, T-8313, T-8333's Stations tab, T-3572, T-7248, T-8209, T-8203 part 1a, T-8411, T-8210, T-8289, T-8077, T-8416, T-8421, T-8424.

## Not landing

- **T-8290** (closed 12-30: 12 of 340 close pairs came apart, too little for its code). Its tree can go.
- **T-8163** (Anita, 12-28: a waypoint goes where you click).

## Later

- At the next full 8800 build: no `__LOGO__` left and the data address filled in, in the built index.html. Smoke over the landings after 4197dca0b. Looks done 12-29 04:20: T-8019, T-8140 (Terminal hover in a complex).
- Superseded trees that can go: t6187, t8135, t8146 (their work landed from t6187b and cities2).
- Never remove: t8000, t8016, t5900, t7336, round-bench. `finish` removes a tree when it closes, so landing one of these needs `--keep-tree`.
