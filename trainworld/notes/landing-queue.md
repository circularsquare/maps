# Trees waiting to land (landing agent, 12-31 19:15)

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

Last in: sim round T-8584 (aebc2447b) with T-8586 (73354641a), both closed. Before: T-8582 A (36aae8d46, open for B), T-8581 part 2 (190f20d19, open for a phone look and a timed start), T-8579 A (324c4f24e, open for B in Rust); T-8558 (36a0515db), T-8587 (1964d9f50), T-8585 (b7ea6a7ff). Before: T-8581 part 1 (ffc7827b7, app only; open for part 2 after 0.6). Before: round of T-8371 landing 2 (4f559c7d7, closed; exact stops past a Terminal is T-8580) with T-8578 (395445de0); T-8577 (ce7dc6d46). Before: T-7697 (2800329ef, documents, open for the split after 0.6), T-8570 (dbbcc52b7, the region picker; pipeline suite and app tests pass). Sim round (joint tree stack147): T-8371 landing 1 (2a69179c7, stays open for the arrows), T-8408 (2372803b9), T-8544 (13c84a2f6, open for three leftover exports). Before: T-8203 landing 1b (5f01fce53, save level 138, open for landing 2) with T-8498 (e672f6ad3); app T-8557 with T-8566 (4f99a15a2), T-8569 (337de2ecb), T-8524 (98cf83c49); T-8484 landing 3 (1c6e49e9e, open for 4), T-8494 (aab09868c), T-8473 landing 3 (30b926590, the picker is T-8570); T-8559 (d2684ce48). Full Rust, small held-saves set, trains per hour, riders and edit-work passed for each sim round.
**Held saves:** the 46 differences are in the reference (12-31 14:55, notes/heldsaves-2026-12-31.md). The whole set on the WASM of sim/ 61b900cc3 (73354641a, main's of 19:06): 42 saves, 1,899 running lines, 0 failures. Compare with zero again.
**World data:** the real networks are at save level 138. A fix for the networks held back for too few trains may still come as its own landing.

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

Nothing waits here. Next sim round, on the orchestrator's word: t8583, T-8579 B, perhaps T-8580. T-8438 goes after 0.6.
- An app tree made before a sim/ landing fails the typecheck on missing TrackApi functions: run its own `agent_cargo.py wasm` first.
- A worker's `test --full` leaves out the demand tests (about 380 of 1,841): its lower count is no fault.

**App trees**
- A city name on a teal region (Nagoya) is hard to read on the region map: for whoever touches it next.

**Cloud branches, after both rounds** (merged with master 27a3f2ab7 and pushed; a finding that needs a builder goes to the orchestrator, the cloud session task_d7f31379 can take it):
- **claude/t-8438: its fix is in at 6df4f30d3**, tree t8438 holds it, read here and good (1,826 Rust tests pass there). Before that: (6a4b84761, T-8438, replaces T-8414): Opus looked at the mends: FIX 3, one line in wasm/gap.rs:990 (a refused stop on a stopped loop marks the old gap; review/t8438-T-8438-mend-opus.md), for its builder. Tree t8438 holds the branch.
  After t8418 the two meet in `route_faults`: keep from T-8438 `against`, the gap search over every hop and the one `one_way` answer after the loop; from T-8418 the budget wrapper, `missing_return`, `reach` before "can't turn back", `late` and reason 7; and
  `self.turnbacks_enabled()` becomes `self.w.net.turnbacks_enabled()`. Never T-8418's loop whole. Later here: the ten save tests, held saves, edit-work typical and big, a game run.

t8565 has an open builder session.

- **claude/t-8414**: don't land it. The new plan of T-8438 replaces it.
- Folder `.tw-trees/t8551` is half removed (its work is on master); `remove` refuses it.

## Not landing

- **T-8290** (closed 12-30: 12 of 340 close pairs came apart, too little for its code).
- **T-8163** (Anita, 12-28: a waypoint goes where you click).

## Later

- worker_allowlist.py still names convert_legacy_saves.mjs, which T-8423 deleted. Harmless.
- trainworld/CLAUDE.md: one line of T-8434 waits for Anita.
- Never remove: t5900, round-bench (the kept trees and why: notes/tree-review.md). `finish` removes a tree when it closes, so landing one of these needs `--keep-tree`.
