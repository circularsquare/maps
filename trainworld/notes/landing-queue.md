# Trees waiting to land (landing agent, 12-30 19:50)

How: docs/orchestrator/landing.md. Conflicts in `changelog/next.json` settle by themselves in `agent-tree.mjs rebase`.

**Stack for a round**: `agent-tree.mjs new stackN <a commit older than master>`, `git apply --3way` each tree's own diff without `changelog/`, `agent-tree.mjs rebase stackN`
(commits it, but only when master has moved past the start), a compile, typecheck and gates. The full Rust run goes to cloud builder A on that exact commit (an ordinary push to `claude/round-<date>-<n>`,
a new name for each push) or to GitHub (`tw/stackN`, at most 20 runs a New York day; plan with 19). Here: WASM, app tests, edit-work big and typical, held saves (`checks/held-saves.mjs --landing`). At most four sim trees.
- edit-work refuses a stack whose app/ or sim/ base is older than master's: rebase it first (the WASM stays valid while sim/ is the same).
- Look at `handoff.py status` for a live run before rebasing a tree. A note's `## Deletes` list needs a `symbols:`, `files:` or `net lines:` line, or `finish` refuses the tree. It also reads the newest report's "Fate:": anything but done refuses `--task` (land with `--left`, never both for one task).
- `finish` can't read a cloud pass yet (task filed). A landing skips the full run when a newer sim/ is on master, so sim changes land together in one `finish`, which then makes one full run here.
- GitHub's runs on 12-30: 20 of 20 used. None more today.
- **Changelog ids**: a tree whose own items carry c-numbers loses those master has used by then. After its rebase, give them ids of their own (`t8232-1`) and put master's back; `finish` prints how many it parked. `--change fix` needs `"fix": true` on its item, feature `false`.
- A new Rust test needs the doc section it checks in the comment above it, or the gates refuse the tree. A fixed `*_LEVEL` must be the tree's own level (T-8432); master is at 135 (59 + the number of save-levels/*.level files).
- A demand change's figures go with `--market` and the save's own zones, equal to the byte unless the plan says otherwise.
- A joint tree goes with `remove` once all in it is on master: `rebase` it first, or its older base makes it look unlanded.

## Landing now

Last in: T-8395 landing 1 (dfb6dd674, left open), T-8486 (7795b2793). T-8482's first click landing (c1c85adf6, left open), round B = T-7193 a834b352d (level 135), T-8418 2ed6764f7, T-8479 25c740564; T-8491 (9a213e6ef), T-8483 (639b39920). Master's sim/ (that of 7795b2793) passed the full Rust tests. **Owed before the release:** the riders count on the big save (`figures --player big`), master before round B against after; the typical save had 7 of 50 lines over 0.1%, put down to T-7193's moved platforms.
World data's run for Indonesia and Timor-Leste goes on since about 19:50: sim/ and app/ land freely, but nothing touches `pipeline/` outside `real*.py`, nor realauto.json, until the orchestrator passes on its word. The next 8800 build goes on freeze **20261230-194418**.
**Save levels:** t4248c (136), then t8203b (137) may land before the 63 networks are rebuilt; nothing with a level lands while that rebuild runs (the orchestrator says when). The rebuild waits for T-8470, T-8473 landing 1, T-8405's sim part and T-8474.

- `--fixes-master` lands one tree alone, without `--and`. Run the whole round's sim/ in the joint tree first: the later finish then makes no run of its own.
- A `--left` text has at most 60 words. `--task` is refused while the task's newest report says "left", also when that is done since: use `--left T-n "Nothing left, close it."` and close it by hand.
- `finish` runs no app tests on an app tree: run them in a tree that equals master afterwards, or in the joint tree before.
- `finish` moves only new changelog items: a reword or hide of an item already on master is lost (c232 of t8469, done again by hand). Compare next.json after such a landing.
- A close check that ends in "no close check result" can be a brief git clash in the tree (t8466, `git add` exit 128): look at its log, then run `finish` for that tree again.
- The main tree's `app/src/wasm/.sim-tree` isn't rewritten by a landing, so an old stamp there says nothing: compare the date of the .wasm files.
- After a rebase, compare the tree's changelog with master's: t8461 brought back five items that had landed under c-numbers (taken out 12-30).
- Trees that touch line ends or turning (t6660, t8476): compare trains per hour before and after with tph.mjs all the same.

## Next, in this order

1. **Rounds C and D in one run**, stack123, full run since 19:40 (full123.log): t8470, t8481, t8484, t6660, t8468, t4248c, t8406. If one fails, it comes out and the rest gets a run of its own; t8470 and t8484 matter most. Then edit-work typical and big, held saves, trains per hour, typecheck, app tests, a game run.
2. **Next sim round**: t8460 (land with `--keep-tree`), t8473 landing 1 when its mend is back, t8476 when the track lead has answered. **t8474** after T-8470, once its four city builds are done.
   - **t8460** (T-8460, r-2f11a02d, `--rules-ok a-2026-12-30-30`, item t8460-1): goes in as it is, rebased. Opus's last point is dropped by the orchestrator, so the closing line names it as not covered: an automatic end can lose its platform list when a stopped line's waypoint lays a crossover. For the landing: full run, edit-work typical and big.
   - **t6660** (T-6660, r-ed0632fd, `--rules-ok a-2026-12-30-4`, R122, item t6660-1): ready, the last two mends read here and good. For the landing: full run, edit-work typical and big, trains per hour.
   - **t8468** (T-8468, r-35a88ffa, flat track over water, no changelog item): ready. Only drawing goes to 90 m, the check on laid track stays at 125 m; the last mends read here and good. For the landing: full run, edit-work typical and big (the same work as master apart from flat and bridge choices).
   - **t8484** (T-8484 landing 1, r-0c2c7afe, weekend headways): mended, read here and good. Rebase first. For the landing: full run, edit-work typical, held saves by name; tell the orchestrator how many saves and lines get a weekend headway repaired on opening and the largest car bill. `--left T-8484 "landings 3 and 4"`.

**App trees**
- A city name on a teal region (Nagoya) is hard to read on the region map: for whoever touches it next.
- **t8482c** (T-8482 landing 2, app only): Opus FIX 1, 2 (merged cells leave lived-in land clear), with its builder; then the same reviewer on the fill rule only, and it lands with `--task`.
- **t8474** (T-8474, pipeline, r-03d0ddbe): Neon's one point mended in the rebase onto T-8395. Rebase again after T-8470 and tell the orchestrator.

**More on the round after**
- **t8470** (T-8470, real lines' kinds, sim, r-19a64520): Opus PASS (newest t8470 file in review/). Its three cities are fine (Tokyo refuses until T-8474, as expected): rebase and land it in this round.
- **t8481** (T-8481, station buildings to 200 points, sim and app, r-a0569de2, item t8481-1): ready. Opus's point is mended, the new drawing code and the shortcut in shared_area read here and good. en.json changes, other languages stay stale on the orchestrator's word.
- **t8476** (T-8476, r-5ca8db3e, item t8476-1, Anita waits for it): **out of the round**: t5249_remove_platform_with_stopping_lines fails on it alone (a train runs past a station without a platform on its track to the end of track, 1.8 km, and back against its direction). Asked the track lead 19:42. For the landing: full run, edit-work, `held-saves.mjs --landing` and by name, trains per hour, and Anita's save C:\Users\anita\Downloads\trainsworld-mumbai-day-1 (1).save on the round's WASM: line 2 must turn back at Kalbadevi.
- **t8473** (T-8473 landing 1, r-5c0f01bd): Opus's second look FIX 1, 2, 3 (turned pairs without their mark), one mend for all three with the track lead; the orchestrator resumes the builder. For the landing: rebase, full run, edit-work typical and big, the lead's autoq, widen, single, fresh (`0 2`, `1 2`) and act bru scripts, `--left "landings 2 to 4: joining networks, cutting at region edges, picking regions in the sandbox"`.

- **t4248c** (T-4248 landing 2, ferries over 180 degrees, sim and app, r-b56607fd): in the run above. Both review points mended and read here, its held saves and game run pass. For the landing: the full run, edit-work typical and big, its level (136; T-8203 1b then gets 137), `--left T-4248 "landing 3, the schematic"`.

**Cloud branches, after both rounds** (merged with master 27a3f2ab7 and pushed; a finding that needs a builder goes to the orchestrator, the cloud session task_d7f31379 can take it):
- **claude/t-8203-1b** (ae09fe724 has Opus's fix, in tree t8203b, read here and good. **Still to mend with the merge, by a builder in t8203b, one condition:** the check above the fix in `family_ops`, `wasm/rebuild.rs`, passes over a line without a route unless a listed stop is in `seen`; it must also look at `runs::all_nodes(net.line_runs(l))`, with a case for a routeless line at a joined station's tram platform; reviewed at 7df6bca1a, T-8203 landing 1b, state in its notes/T-8203-1b.md, level 136, so it compiles only after t7193m is on master): 1,828 Rust tests pass there with a stand-in for T-7193's level file. Opus against master: FIX 1, small, in wasm/rebuild.rs:770 (a line stays Tram after its tram track is rebuilt as train track, at a joined station; review/t8203b-T-8203-1b-opus.md), for its builder. Tree t8203b holds the branch. An old train line whose path runs on tram track loads as Tram: name each one in the count. Later here: the count in the held saves,
  held saves, edit-work, typecheck, app tests, a game run.
- **claude/t-8438: its fix is in at 6df4f30d3**, tree t8438 holds it, read here and good (1,826 Rust tests pass there). Before that: (6a4b84761, T-8438, replaces T-8414): Opus looked at the mends: FIX 3, one line in wasm/gap.rs:990 (a refused stop on a stopped loop marks the old gap; review/t8438-T-8438-mend-opus.md), for its builder. Tree t8438 holds the branch.
  After t8418 the two meet in `route_faults`: keep from T-8438 `against`, the gap search over every hop and the one `one_way` answer after the loop; from T-8418 the budget wrapper, `missing_return`, `reach` before "can't turn back", `late` and reason 7; and
  `self.turnbacks_enabled()` becomes `self.w.net.turnbacks_enabled()`. Never T-8418's loop whole. Later here: the ten save tests, held saves, edit-work typical and big, a game run.

Still being built, leave alone: t4248c, t8472, t8477, t8478.

- **claude/t-8414**: don't land it. The new plan of T-8438 replaces it.
- Tree **t4248** stays until T-4248 landing 2 is on master.

## Not landing

- **T-8290** (closed 12-30: 12 of 340 close pairs came apart, too little for its code).
- **T-8163** (Anita, 12-28: a waypoint goes where you click).

## Later

- worker_allowlist.py still names convert_legacy_saves.mjs, which T-8423 deleted. Harmless.
- trainworld/CLAUDE.md: one line of T-8434 waits for Anita.
- Never remove: t5900, round-bench (the kept trees and why: notes/tree-review.md). `finish` removes a tree when it closes, so landing one of these needs `--keep-tree`.
