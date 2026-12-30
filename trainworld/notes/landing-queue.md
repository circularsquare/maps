# Trees waiting to land (landing agent, 12-30 14:43)

How: docs/orchestrator/landing.md. Conflicts in `changelog/next.json` settle by themselves in `agent-tree.mjs rebase`.

**Stack for a round**: `agent-tree.mjs new stackN <a commit older than master>`, `git apply --3way` each tree's own diff without `changelog/`, `agent-tree.mjs rebase stackN`
(commits it, but only when master has moved past the start), a compile, typecheck and gates. The full Rust run goes to cloud builder A on that exact commit (an ordinary push to `claude/round-<date>-<n>`,
a new name for each push) or to GitHub (`tw/stackN`, at most 20 runs a New York day; plan with 19). Here: WASM, app tests, edit-work big and typical, held saves (`checks/held-saves.mjs --landing`). At most four sim trees.
- edit-work refuses a stack whose app/ or sim/ base is older than master's: rebase it first (the WASM stays valid while sim/ is the same).
- Look at `handoff.py status` for a live run before rebasing a tree. A note's `## Deletes` list needs a `symbols:`, `files:` or `net lines:` line, or `finish` refuses the tree. It also reads the newest report's "Fate:": anything but done refuses `--task` (land with `--left`, never both for one task).
- `finish` can't read a cloud pass yet (task filed). A landing skips the full run when a newer sim/ is on master, so sim changes land together in one `finish`, which then makes one full run here.
- GitHub's runs on 12-30: 20 of 20 used. None more today.
- **Changelog ids**: a tree whose own items carry c-numbers loses those master has used by then. After its rebase, give them ids of their own (`t8232-1`) and put master's back; `finish` prints how many it parked. `--change fix` needs `"fix": true` on its item, feature `false`.
- A new Rust test needs the doc section it checks in the comment above it, or the gates refuse the tree. A fixed `*_LEVEL` must be the tree's own level (T-8432); master is at 134 (59 + the number of save-levels/*.level files).
- A demand change's figures go with `--market` and the save's own zones, equal to the byte unless the plan says otherwise.
- A joint tree goes with `remove` once all in it is on master: `rebase` it first, or its older base makes it look unlanded.

## Landing now

Nothing is running. Master's sim/ (26fc4c0e1) passed the full Rust tests here (1,826 passed). **It crashes on opening the held Korea save**, see T-8466 below.
World data's big run goes on (`bigrun-2`): sim/ and app/ land freely, but nothing touches `pipeline/*.py` outside `real*.py`, nor realauto.json, without its word.

- `--fixes-master` lands one tree alone, without `--and`. Run the whole round's sim/ in the joint tree first: the later finish then makes no run of its own.
- A `--left` text has at most 60 words. `--task` is refused while the task's newest report says "left", also when that is done since: use `--left T-n "Nothing left, close it."` and close it by hand.
- `finish` runs no app tests on an app tree: run them in a tree that equals master afterwards, or in the joint tree before.
- After a rebase, compare the tree's changelog with master's: t8461 brought back five items that had landed under c-numbers (taken out 12-30).

## Next, in this order

1. **t4248b** (T-4248 landing 1, app only, r-565b1f6f): rebased, gates pass. A second Opus look at the five fixes of notes/T-4248-review-map.md is running since 14:42. Then land with `--left` (landing 2: ferry crossings,
   short distances and distance fares over 180 degrees). No sim/ change, so it doesn't wait for T-8466.
2. **t8466** (T-8466, sim, the Korea crash): Astra still writes in it. Its landing runs the held saves with trainsworld-a-realistic-united-korea-gloomilktea-day-1737.save named (`--landing` doesn't open it).
3. **One round of sim/ trees after it**, each rebased on bf6f4919d or just before it, gates pass, no conflicts. After T-8466 rebase again and make the WASM then:
   - **t8461** (T-8461, r-9569f7a4): needs the full Rust run. Shares protocolEdits.ts with t4248b.
   - **t8452** (T-8452, r-3154a7b3): needs the full Rust run here. Looked at: track-rules.md changes only test names in the code column, so no `--rules-ok`. A test that loads a kept save must have `kept_save` in its name from then on.
   - **t7193m** (T-7193, `--rules-ok a-2026-12-30-13`, level 135 = 59 + 76 files, item t7193-1): needs WASM, edit-work typical and big, held saves, the full Rust run.

Still being built, leave alone: t8418, t8417, t6660, t8460.

- **claude/t-8414**: don't land it. The new plan of T-8438 replaces it.
- Tree **t4248** stays until T-4248 landing 2 is on master.

## Not landing

- **T-8290** (closed 12-30: 12 of 340 close pairs came apart, too little for its code).
- **T-8163** (Anita, 12-28: a waypoint goes where you click).

## Later

- worker_allowlist.py still names convert_legacy_saves.mjs, which T-8423 deleted. Harmless.
- trainworld/CLAUDE.md: one line of T-8434 waits for Anita.
- Never remove: t5900, round-bench (the kept trees and why: notes/tree-review.md). `finish` removes a tree when it closes, so landing one of these needs `--keep-tree`.
