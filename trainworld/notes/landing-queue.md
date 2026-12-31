# Trees waiting to land (landing agent, 12-31 11:05)

How: docs/orchestrator/landing.md. Conflicts in `changelog/next.json` settle by themselves in `agent-tree.mjs rebase`.

**Stack for a round**: `agent-tree.mjs new stackN <a commit older than master>`, `git apply --3way` each tree's own diff without `changelog/`, `agent-tree.mjs rebase stackN`
(commits it, but only when master has moved past the start), a compile, typecheck and gates. The full Rust run goes to cloud builder A on that exact commit (an ordinary push to `claude/round-<date>-<n>`,
a new name for each push) or to GitHub (`tw/stackN`, at most 20 runs a New York day; plan with 19). Here: WASM, app tests, edit-work big and typical, held saves (`checks/held-saves.mjs --landing`). At most four sim trees.
- edit-work refuses a stack whose app/ or sim/ base is older than master's: rebase it first (the WASM stays valid while sim/ is the same).
- Look at `handoff.py status` for a live run before rebasing a tree. A note's `## Deletes` list needs a `symbols:`, `files:` or `net lines:` line, or `finish` refuses the tree. It also reads the newest report's "Fate:": anything but done refuses `--task` (land with `--left`, never both for one task).
- `finish` can't read a cloud pass yet (task filed). A landing skips the full run when a newer sim/ is on master, so sim changes land together in one `finish`, which then makes one full run here.
- GitHub's runs on 12-30: 20 of 20 used. None more today.
- **Changelog ids**: a tree whose own items carry c-numbers loses those master has used by then. After its rebase, give them ids of their own (`t8232-1`) and put master's back; `finish` prints how many it parked. `--change fix` needs `"fix": true` on its item, feature `false`.
- A new Rust test needs the doc section it checks in the comment above it, or the gates refuse the tree. A fixed `*_LEVEL` must be the tree's own level (T-8432); master is at 136 (59 + the number of save-levels/*.level files).
- A demand change's figures go with `--market` and the save's own zones, equal to the byte unless the plan says otherwise.
- A joint tree goes with `remove` once all in it is on master: `rebase` it first, or its older base makes it look unlanded.

## Landing now

Last in: app round T-8554, T-8555, T-8556, T-8560, T-8562, T-8567 (all closed): typecheck and 142 app test files pass. Round 138: T-8548 (aa17ca980), T-8528 (1b61b04ce), T-8533 with T-8518 (785b437d8), T-8552 (0a2ca0798), T-8515 (37aa793c6): full Rust 1,841 passed, held saves 0 failures, trains per hour, riders and edit-work equal. Before: T-8494 landing 2 (8cc1c1d8d, save level 137, stays open for landing 3, tree t8494b kept), T-8301 (dfc131ed8, closed): full Rust 1,840 passed, held saves 0 failures, trains per hour and riders equal, edit-work at most +1%. T-8498 landings 1 and 2 (213f79093, open for landing 3), T-8444 (96939a93b), T-8300 (bc4cbacf3), both closed. Before: T-8405 (dd18ede13), T-8355 (e4ed6dcca), T-8542 (f03a06f6b), T-8543's last field (2db7b87e8), all closed: full Rust 1,839 passed, t3395-saves passes, held saves 0 failures, trains per hour and riders equal, edit-work the same or a little less copied; T-8547 (493263e84, pipeline). Before: T-8278 (a3cbee6f1), T-8543 (a175b0941, left open for NetworkSnapshot.version), T-8527 (8b657a9a7), T-8492 (5aa2d64d9): full Rust 1,837 passed, held saves 0 failures, trains per hour and riders equal, edit-work the same. Before them, pipeline only: T-8508 (9a4124648), T-8511 landing 2's freeze files (c5570b058, left open), T-8503's rest (c75a039dd, left open until the 63 are rebuilt). Before: T-8399 (8eb2674fb, with T-8404) and T-8473 landing 2 (1d8055fdc, left open): full Rust 1,837 passed, all app test files, held saves 0 failures, trains per hour equal, edit-work the same; app trees T-8541 (2e0c6761d), T-8539 (73ad460d4), T-8540 (e43038bde), T-8538 (aeed2f046), T-8537 (b26548912), T-8511 landing 2 without its pipeline part (2954bcc5a, left open); before them T-8530 (7354b1418), T-8536 (a216578d3), T-8494 landing 1 (3a75b0a2f, left open), T-4248 landing 3 (c699eeadf); T-8534 (app, 02:50), T-8487 (2c2d8ad0e) and T-8511 landing 1 (6318d6d86, left open): full Rust 1,835 passed, 139 app test files, held saves 0 failures, trains per hour equal, edit-work the same; before them T-8522 (dcdd9854e), T-8490 (6ec75e9c0), T-8503's sim part (2e3169e7d, left open), T-8506 (c01b1d0fc), T-8493 (607552a09): full Rust 1,835 passed, held saves 0 failures, trains per hour equal, edit-work loop-waypoint +3 to 9%; before them T-8513 (b1810259e, Anita picks between its two gradients in the morning), T-8525 (b7bc1daac), T-8523 (d2a014d16), T-8521 (1f956c40f), T-8520 (a7751f3fa), T-8514 (e2104099e), T-8510 (97225f31f), T-8509 (c996f25a6), T-8519 (31cf884b3); before them T-8497 (705521194), T-8460 (1c8506adb), T-8484 landing 1 (3485290ce, left open), T-8489 (9bc892ccc), T-8507 (5518c663d), T-8502 (47197009d); before them T-8406 (435ab503f), T-8476 (1cc01d375), T-8499 (f5e234ff5), T-8473 landing 1 (ff69ed6dd, left open); the full Rust tests passed on master after them; T-8505 (ef7ce30f9), T-8474 (68252e8f2), T-8395 (a2a075a21), T-8410 (cec6e449a), T-8504 (29687bdf2), T-4248 landing 2 (46d2a941f, level 136, left open), T-8470 (55697c313), T-8481 (5d79e32fb), T-6660 (50591bd5c), T-8468 (d017d4b8b), T-8501 (9058d87c4), T-8500 (6d3db60df), T-8495 (87ca06e1c), T-8471 and T-8496 (5434e9a65). **Owed before the release:** the riders count on the big save (`figures --player big`), master before round B against after; the typical save had 7 of 50 lines over 0.1%, put down to T-7193's moved platforms.
**`pipeline/` and `sim/` are closed** from world data's part 1a (it starts from 37aa793c6) until the orchestrator writes "part ended". App-only rounds go on.
**Save levels:** t8203b (137) may land before the 63 networks are rebuilt; nothing with a level lands while that rebuild runs (the orchestrator says when). T-8405 is in, so the rebuild can start.

- One finish item closes several tasks with `--task T-1,T-2`; a second `--task` replaces the first.
- `--fixes-master` lands one tree alone, without `--and`. Run the whole round's sim/ in the joint tree first: the later finish then makes no run of its own.
- A `--left` text has at most 60 words. `--task` is refused while the task's newest report says "left", also when that is done since: use `--left T-n "Nothing left, close it."` and close it by hand.
- `finish` runs no app tests on an app tree: run them in a tree that equals master afterwards, or in the joint tree before.
- `finish` moves only new changelog items: a reword or hide of an item already on master is lost (c232 of t8469, done again by hand). Compare next.json after such a landing.
- A close check that ends in "no close check result" can be a brief git clash in the tree (t8466, `git add` exit 128): look at its log, then run `finish` for that tree again.
- The main tree's `app/src/wasm/.sim-tree` isn't rewritten by a landing, so an old stamp there says nothing: compare the date of the .wasm files.
- After a rebase, compare the tree's changelog with master's: t8461 brought back five items that had landed under c-numbers (taken out 12-30).
- **held-saves.mjs**: when a tree changes the width of the line rows (LINE_INFO_STRIDE), run that tree's own copy of the check. Master's copy reads the old width, calls every line stopped and saves that verdict, which the next run and `finish` reuse: take the file out of held-saves/verdicts.
- The landing's checks run inside one `cores.py claim --first`: a claim made under it is granted at once, `finish` included.
- Trees that touch line ends or turning (t6660, t8476): compare trains per hour before and after with tph.mjs all the same.

## Next, in this order

1. **When part 1a ends: t8553 and t8551 together**, ready: joint tree **stack140** passed the pipeline tests (718), ruff and the full Rust run (1,841). Both are rebased and hold exactly what stack140 holds. `real_finish.rs` is only in the network maker, so no edit-work or riders. Then the other 45 networks are rebuilt.
2. **Next app-only round: t8564** (planes orange), read, no findings. T-8558 waits for a yes from Anita.
3. **After the 45 networks, the sim round: t8484c** (T-8484 landing 3, no new level; run t1826-saves too) with **t8494c** (T-8494 landing 3), when it reports.
- A worker's `test --full` leaves out the demand tests (about 380 of 1,841): its lower count is no fault.

**App trees**
- A city name on a teal region (Nagoya) is hard to read on the region map: for whoever touches it next.

**Cloud branches, after both rounds** (merged with master 27a3f2ab7 and pushed; a finding that needs a builder goes to the orchestrator, the cloud session task_d7f31379 can take it):
- **claude/t-8203-1b** (ae09fe724 has Opus's fix, in tree t8203b, read here and good. **Still to mend with the merge, by a builder in t8203b, one condition:** the check above the fix in `family_ops`, `wasm/rebuild.rs`, passes over a line without a route unless a listed stop is in `seen`; it must also look at `runs::all_nodes(net.line_runs(l))`, with a case for a routeless line at a joined station's tram platform; reviewed at 7df6bca1a, T-8203 landing 1b, state in its notes/T-8203-1b.md, level 136, so it compiles only after t7193m is on master): 1,828 Rust tests pass there with a stand-in for T-7193's level file. Opus against master: FIX 1, small, in wasm/rebuild.rs:770 (a line stays Tram after its tram track is rebuilt as train track, at a joined station; review/t8203b-T-8203-1b-opus.md), for its builder. Tree t8203b holds the branch. An old train line whose path runs on tram track loads as Tram: name each one in the count. Later here: the count in the held saves,
  held saves, edit-work, typecheck, app tests, a game run.
- **claude/t-8438: its fix is in at 6df4f30d3**, tree t8438 holds it, read here and good (1,826 Rust tests pass there). Before that: (6a4b84761, T-8438, replaces T-8414): Opus looked at the mends: FIX 3, one line in wasm/gap.rs:990 (a refused stop on a stopped loop marks the old gap; review/t8438-T-8438-mend-opus.md), for its builder. Tree t8438 holds the branch.
  After t8418 the two meet in `route_faults`: keep from T-8438 `against`, the gap search over every hop and the one `one_way` answer after the loop; from T-8418 the budget wrapper, `missing_return`, `reach` before "can't turn back", `late` and reason 7; and
  `self.turnbacks_enabled()` becomes `self.w.net.turnbacks_enabled()`. Never T-8418's loop whole. Later here: the ten save tests, held saves, edit-work typical and big, a game run.

Still being built, leave alone: t8494c, t8498, t8473c, t8203b, t8559.

- **claude/t-8414**: don't land it. The new plan of T-8438 replaces it.
- Trees **t4248**, **stack126**, **stack133**, **stack135** to **stack139**, **bench134** to **bench138** can go.

## Not landing

- **T-8290** (closed 12-30: 12 of 340 close pairs came apart, too little for its code).
- **T-8163** (Anita, 12-28: a waypoint goes where you click).

## Later

- worker_allowlist.py still names convert_legacy_saves.mjs, which T-8423 deleted. Harmless.
- trainworld/CLAUDE.md: one line of T-8434 waits for Anita.
- Never remove: t5900, round-bench (the kept trees and why: notes/tree-review.md). `finish` removes a tree when it closes, so landing one of these needs `--keep-tree`.
