# Trees waiting to land (landing agent, 12-30 15:30)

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

Nothing is running. Last in: t8469 (ba03f0a5b, 15:18); before it t8464 (39af6f79f), t4248b (6a1cddf4c, T-4248 landing 1; landing 2 stays open). Master's sim/ (26fc4c0e1) passed the full Rust tests here (1,826 passed). **It crashes on opening the held Korea save**, see T-8466 below.
World data's big run goes on (`bigrun-2`): sim/ and app/ land freely, but nothing touches `pipeline/*.py` outside `real*.py`, nor realauto.json, without its word.

- `--fixes-master` lands one tree alone, without `--and`. Run the whole round's sim/ in the joint tree first: the later finish then makes no run of its own.
- A `--left` text has at most 60 words. `--task` is refused while the task's newest report says "left", also when that is done since: use `--left T-n "Nothing left, close it."` and close it by hand.
- `finish` runs no app tests on an app tree: run them in a tree that equals master afterwards, or in the joint tree before.
- `finish` moves only new changelog items: a reword or hide of an item already on master is lost (c232 of t8469, done again by hand). Compare next.json after such a landing.
- **T-8466 before everything:** the claim `t8466-first` (2 cores, on its worker's process) lets its builds start at once. Release it when the worker reports: `python cores.py release t8466-first`. The landing's own runs for it may use `--first`.
- After a rebase, compare the tree's changelog with master's: t8461 brought back five items that had landed under c-numbers (taken out 12-30).

## Next, in this order

1. **t8466** (T-8466, sim, the Korea crash, r-4a34a31f, no changelog item): Neon said FIX 1 (a second crash: editing the stop time box of a return stop the loop does not store). Its Astra builder mends it since 15:10, then opens trainsworld-a-realistic-united-korea-gloomilktea-day-1737.save
   on its own WASM with master's rows, all its lines running. Then rebase, the full Rust run and the held saves with that save by name (`--landing` doesn't open it). It waits for nothing else.
2. **One round of sim/ trees after it**, each rebased on 6a1cddf4c, gates pass. t8461 is on ba03f0a5b, its conflict with t8469 settled, typecheck and its two app tests pass. After T-8466 rebase again and make the WASM then:
   - **t8461** (T-8461, r-9569f7a4): needs the full Rust run.
   - **t8452** (T-8452, r-3154a7b3): needs the full Rust run here. Looked at: track-rules.md changes only test names in the code column, so no `--rules-ok`. A test that loads a kept save must have `kept_save` in its name from then on.
   - **t7193m** (T-7193, `--rules-ok a-2026-12-30-13`, level 135 = 59 + 76 files, item t7193-1): needs WASM, edit-work typical and big, held saves, the full Rust run.
   At most four sim/ trees a round. Round A: t8461, t8452, t7193m and whichever of the next two is ready first. Round B: the other, with t8460.
   - **t8418** (T-8418, `--rules-ok a-2026-12-30-26`, R123's text is word for word hers, item t8418-1, r-3e1ef45d): the second Opus look said FIX 1, 2 (artifacts/trainworld/review/t8418-T-8418-final-20261230150528625487-opus.md); both to be mended, 2 on the orchestrator's word of 15:15: only the searches this task added share the 3.6 million labels; a line whose fault master names today keeps its reason and mark (regression case: enough lines without an inferred place, the last one still named). Send both to its builder when its game look ends. No check has pressed Show on an over an hour hop in the game yet (both stations framed,
     line 29 of Polska day 15922, reason 7, station 2607 to 2567): the orchestrator starts that look, `finish` doesn't cover it.
   - **t8417** (T-8417, `--rules-ok a-2026-12-30-27`, R7's text is word for word hers, item t8417-1): Neon's last review said FIX 1, 2 (`Whole::target`; artifacts/trainworld/review/t8417-T-8417-code-written-20261230145731009755-neon.md). Its Astra builder
     mends them since 15:03 and reports "ready to land"; read that small fix here, no further review. It passed the NYC run, 12 held saves and edit-work typical before that. t7193m also changes world/reroute.rs and wasm/links.rs, in other places.
   - **t8460** (T-8460, `--rules-ok a-2026-12-30-30`, r-8cf71f4a): Opus passed it. Its Astra builder does the rest since 15:07: remaining tests, gates, changelog item, edit-work typical and big.
   - **t6660** (T-6660, `--rules-ok a-2026-12-30-4`, R122, item t6660-1, r-9dc0c644): Opus said FIX 1, 2, 3 (artifacts/trainworld/review/t6660-T-6660-code-written-20261230150902849334-opus.md); all to be mended, 1 by measuring from the click (orchestrator's word 15:15; its report notes the change to the plan's text). Once an agent is off the board (8 of 8 at 15:18) resume
     its builder once, with the approved test change too: edit_table_tests.rs:101, the halfway click moves to 1 m nearer y = 0 (expects y = 0), plus the mirrored click 1 m nearer y = -9 (expects -9), no tie rule in the code, listed old and new. After that full checks, gates and one game look at Add point near a junction.

**Cloud branches, after both rounds** (merged with master 27a3f2ab7 and pushed; a finding that needs a builder goes to the orchestrator, the cloud session task_d7f31379 can take it):
- **claude/t-8203-1b** (7df6bca1a, T-8203 landing 1b, state in its notes/T-8203-1b.md, level 136, so it compiles only after t7193m is on master): 1,828 Rust tests pass there with a stand-in for T-7193's level file. Opus against master: FIX 1, small, in wasm/rebuild.rs:770 (a line stays Tram after its tram track is rebuilt as train track, at a joined station; review/t8203b-T-8203-1b-opus.md), for its builder. Tree t8203b holds the branch. An old train line whose path runs on tram track loads as Tram: name each one in the count. Later here: the count in the held saves,
  held saves, edit-work, typecheck, app tests, a game run.
- **claude/t-8438** (6a4b84761, T-8438, replaces T-8414): Opus looked at the mends: FIX 3, one line in wasm/gap.rs:990 (a refused stop on a stopped loop marks the old gap; review/t8438-T-8438-mend-opus.md), for its builder. Tree t8438 holds the branch.
  After t8418 the two meet in `route_faults`: keep from T-8438 `against`, the gap search over every hop and the one `one_way` answer after the loop; from T-8418 the budget wrapper, `missing_return`, `reach` before "can't turn back", `late` and reason 7; and
  `self.turnbacks_enabled()` becomes `self.w.net.turnbacks_enabled()`. Never T-8418's loop whole. Later here: the ten save tests, held saves, edit-work typical and big, a game run.

Still being built, leave alone: t4248c, t8468.

- **claude/t-8414**: don't land it. The new plan of T-8438 replaces it.
- Tree **t4248** stays until T-4248 landing 2 is on master.

## Not landing

- **T-8290** (closed 12-30: 12 of 340 close pairs came apart, too little for its code).
- **T-8163** (Anita, 12-28: a waypoint goes where you click).

## Later

- worker_allowlist.py still names convert_legacy_saves.mjs, which T-8423 deleted. Harmless.
- trainworld/CLAUDE.md: one line of T-8434 waits for Anita.
- Never remove: t5900, round-bench (the kept trees and why: notes/tree-review.md). `finish` removes a tree when it closes, so landing one of these needs `--keep-tree`.
