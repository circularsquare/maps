# Trees waiting to land (landing agent, 01-01 02:10)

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

Last in (01-01 and 12-31, newest first): T-7201 step 1 (1af347bd0, open for the data run), T-8576 (fdae92c47, the orchestrator closes it; ten lines pinned), T-8332 (69be371bf, root cores.py in c5797e628), T-8590 round two (fdd1b4937, open for the 0.6 changelog), T-8615 landing 2 (9b58e0ef2), T-8614 landing 1 (54fd39f6e, open for landing 2; tree kept), T-8632 (0107844c8), T-8635 (4423e24f9), T-8627 (113b3030a), T-6436 (d870d8228), T-8622 (f5e078563), T-8623 (88baadf90), T-8630 (9bb14124f and 952a7552e, open for TASKS.md), T-8597 (b5bddb452), T-8628 (4d32eb2d2), T-8589 (c44739298), T-8624 (4434a0c14), T-8615 landing 1 (de4556766, open for landing 2, the darker line; its tree t8615 stays), T-8591 (814806fb6), T-8599 with T-8600 and T-8601 (2731c5dcc), the Load to break even hover (60c62c08f), the Track window's text cuts (99c42acb4), T-8621 (cbae63a40), T-8618 with T-8619 (8e622467e), T-8606 (9dbf1e5e6), T-8617 (341574a74), T-8596 (a1391a530), T-8616 (3962b2285), T-8605 with T-8608 and T-8613 (47393f438), all closed. Still open from before: T-8590 (its last round), T-8582 (B2), T-8581 (a phone look and a timed start).
Running: the joint round of T-8626, T-8620, T-8366 and T-8637 in stack164: full Rust, WASM, app tests, held saves, trains an hour, edit work, riders on the typical and the big save. All figures must be equal to master's. Master's riders: 10,159,434.303 on the typical save's 50 lines.
**Held saves:** ten running lines that had no entry were pinned on 01-01 (T-8576). On master's WASM of 9b58e0ef2: 42 saves, 1,899 running lines, no other failure. Compare with zero.
**World data:** the real networks are at save level 138. A fix for the networks held back for too few trains may still come as its own landing.

- One finish item closes several tasks with `--task T-1,T-2`; a second `--task` replaces the first.
- `--fixes-master` lands one tree alone, without `--and`. Run the whole round's sim/ in the joint tree first: the later finish then makes no run of its own.
- A `--left` text has at most 60 words. `--task` is refused while the task's newest report says "left", also when that is done since: use `--left T-n "Nothing left, close it."` and close it by hand.
- `finish` runs no app tests on an app tree: run them in a tree that equals master afterwards, or in the joint tree before.
- `finish` refuses a file outside trainworld/ (the root cores.py): that file goes first with `agent-tree.mjs commit`, and out of the tree.
- Notes that are also untracked on master stop a landing: move master's equal copies away first.
- `finish` moves only new changelog items: a reword or hide of an item already on master is lost (c232 of t8469, done again by hand). Compare next.json after such a landing.
- A close check that ends in "no close check result" can be a brief git clash in the tree (t8466, `git add` exit 128): look at its log, then run `finish` for that tree again.
- The main tree's `app/src/wasm/.sim-tree` isn't rewritten by a landing, so an old stamp there says nothing: compare the date of the .wasm files.
- After a rebase, compare the tree's changelog with master's: t8461 brought back five items that had landed under c-numbers (taken out 12-30).
- A small change to a task that is already archived lands with `--no-task` and the task's id in the sentence: `--left` refuses an archived one.
- **held-saves.mjs**: when a tree changes the width of the line rows (LINE_INFO_STRIDE), run that tree's own copy of the check. Master's copy reads the old width, calls every line stopped and saves that verdict, which the next run and `finish` reuse: take the file out of held-saves/verdicts.
- The landing's checks run inside one `cores.py claim --first`: a claim made under it is granted at once, `finish` included.
- Trees that touch line ends or turning (t6660, t8476): compare trains per hour before and after with tph.mjs all the same.

## Next, in this order

- **T-8626, T-8620, T-8366, T-8637** (trees t8626, t8620, t8366, t8637): read, no findings. In one `finish --and` once stack164's round is clean; each task closes. T-8463 waits for T-8366, T-8294 and T-8639 for T-8637.
- **t8292, t8308, t8636**: the next sim round, each after its review. T-8308 changes four lines' trains, no trips.
- **T-8614** landing 2 (tree t8614): islands by ferry or cable car.
- **T-8595** (tree tbus): held. Anita, 12-31: all the bus changes go out together. Reviewed, no findings; keep the tree.
- T-8438 goes after 0.6.
- An app tree made before a sim/ landing fails the typecheck on missing TrackApi functions: run its own `agent_cargo.py wasm` first.
- A worker's `test --full` leaves out the demand tests (about 380 of 1,841): its lower count is no fault.

**App trees**
- A city name on a teal region (Nagoya) is hard to read on the region map: for whoever touches it next.

**Cloud branches, after both rounds** (merged with master 27a3f2ab7 and pushed; a finding that needs a builder goes to the orchestrator, the cloud session task_d7f31379 can take it):
- **claude/t-8438: its fix is in at 6df4f30d3**, tree t8438 holds it, read here and good (1,826 Rust tests pass there). Before that: (6a4b84761, T-8438, replaces T-8414): Opus looked at the mends: FIX 3, one line in wasm/gap.rs:990 (a refused stop on a stopped loop marks the old gap; review/t8438-T-8438-mend-opus.md), for its builder. Tree t8438 holds the branch.
  After t8418 the two meet in `route_faults`: keep from T-8438 `against`, the gap search over every hop and the one `one_way` answer after the loop; from T-8418 the budget wrapper, `missing_return`, `reach` before "can't turn back", `late` and reason 7; and
  `self.turnbacks_enabled()` becomes `self.w.net.turnbacks_enabled()`. Never T-8418's loop whole. Later here: the ten save tests, held saves, edit-work typical and big, a game run.

t8565 has an open builder session: remove the tree only once that has ended.

- **claude/t-8414**: don't land it. The new plan of T-8438 replaces it.
- Folder `.tw-trees/t8551` is half removed (its work is on master); `remove` refuses it.

## Not landing

- **T-8290** (closed 12-30: 12 of 340 close pairs came apart, too little for its code).
- **T-8163** (Anita, 12-28: a waypoint goes where you click).

## Later

- worker_allowlist.py still names convert_legacy_saves.mjs, which T-8423 deleted. Harmless.
- trainworld/CLAUDE.md: one line of T-8434 waits for Anita.
- Never remove: t5900, round-bench (the kept trees and why: notes/tree-review.md). `finish` removes a tree when it closes, so landing one of these needs `--keep-tree`.
