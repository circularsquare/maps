# Trees waiting to land (landing agent, 12-30 22:51)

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

Last in: T-8406 (435ab503f), T-8476 (1cc01d375), T-8499 (f5e234ff5), T-8473 landing 1 (ff69ed6dd, left open); the full Rust tests passed on master after them. Helsinki day 77's lines 16 and 17 move with T-8476: approved, but `finish` takes a pin only when save loading changed, so `--pin "trainsworld-helsinki-day-77.save:16,17"` goes with t8484's finish; T-8505 (ef7ce30f9), T-8474 (68252e8f2), T-8395 (a2a075a21), T-8410 (cec6e449a), T-8504 (29687bdf2), T-4248 landing 2 (46d2a941f, level 136, left open), T-8470 (55697c313), T-8481 (5d79e32fb), T-6660 (50591bd5c), T-8468 (d017d4b8b), T-8501 (9058d87c4), T-8500 (6d3db60df), T-8495 (87ca06e1c), T-8471 and T-8496 (5434e9a65). **Owed before the release:** the riders count on the big save (`figures --player big`), master before round B against after; the typical save had 7 of 50 lines over 0.1%, put down to T-7193's moved platforms.
World data's run for Europe goes on since about 22:20: sim/ and app/ land freely, but nothing touches `pipeline/` until the orchestrator passes on its word.
**Save levels:** t8203b (137) may land before the 63 networks are rebuilt; nothing with a level lands while that rebuild runs (the orchestrator says when). The rebuild waits for T-8503 and T-8405's sim part.

- `--fixes-master` lands one tree alone, without `--and`. Run the whole round's sim/ in the joint tree first: the later finish then makes no run of its own.
- A `--left` text has at most 60 words. `--task` is refused while the task's newest report says "left", also when that is done since: use `--left T-n "Nothing left, close it."` and close it by hand.
- `finish` runs no app tests on an app tree: run them in a tree that equals master afterwards, or in the joint tree before.
- `finish` moves only new changelog items: a reword or hide of an item already on master is lost (c232 of t8469, done again by hand). Compare next.json after such a landing.
- A close check that ends in "no close check result" can be a brief git clash in the tree (t8466, `git add` exit 128): look at its log, then run `finish` for that tree again.
- The main tree's `app/src/wasm/.sim-tree` isn't rewritten by a landing, so an old stamp there says nothing: compare the date of the .wasm files.
- After a rebase, compare the tree's changelog with master's: t8461 brought back five items that had landed under c-numbers (taken out 12-30).
- Trees that touch line ends or turning (t6660, t8476): compare trains per hour before and after with tph.mjs all the same.

## Next, in this order

1. **t8502** (T-8502, r-4fe8cc69, app only, read here and good): `--task T-8502 --change fix`. Then by hand the reword it makes of c213 ("achievements play a short, quiet sound, and you can look at them in sandbox games"), which `finish` drops.
2. **The next sim finish: t8497, t8460 and t8484**, in one joint tree: full Rust run, WASM, `held-saves.mjs --landing`, trains per hour, edit-work typical and big, typecheck, app tests, a game run.
   - **t8497** (T-8497, r-1a3376b4, Neon PASS): `--task`. T-8498 waits for it and t8460.
   - **t8460** (T-8460, r-09bb71ee): `--task`, `--rules-ok a-2026-12-30-30`, item t8460-1. The closing line names what isn't covered: an automatic end can lose its platform list when a stopped line's waypoint lays a crossover.
   - **t8484** (T-8484 landing 1, r-2d3cb7df, last Opus review passed): `--left T-8484 "landings 2 to 4: the red number, the clock button and the memory behind it"`. It moves weekend figures on old saves on purpose; weekday trains must equal master's on every held save (weekend.mjs and weekcmp.mjs in artifacts/trainworld/scratch/t8484-count/). Opened twice with a save between, six old saves (Melbourne 336 first) changed no count and bought nothing the second time.
3. **t8489** (speed limit discount), when built. **t8503** (Shanghai's extra lap, pipeline/realauto.py) after World data's Europe run.

**App trees**
- A city name on a teal region (Nagoya) is hard to read on the region map: for whoever touches it next.

**Cloud branches, after both rounds** (merged with master 27a3f2ab7 and pushed; a finding that needs a builder goes to the orchestrator, the cloud session task_d7f31379 can take it):
- **claude/t-8203-1b** (ae09fe724 has Opus's fix, in tree t8203b, read here and good. **Still to mend with the merge, by a builder in t8203b, one condition:** the check above the fix in `family_ops`, `wasm/rebuild.rs`, passes over a line without a route unless a listed stop is in `seen`; it must also look at `runs::all_nodes(net.line_runs(l))`, with a case for a routeless line at a joined station's tram platform; reviewed at 7df6bca1a, T-8203 landing 1b, state in its notes/T-8203-1b.md, level 136, so it compiles only after t7193m is on master): 1,828 Rust tests pass there with a stand-in for T-7193's level file. Opus against master: FIX 1, small, in wasm/rebuild.rs:770 (a line stays Tram after its tram track is rebuilt as train track, at a joined station; review/t8203b-T-8203-1b-opus.md), for its builder. Tree t8203b holds the branch. An old train line whose path runs on tram track loads as Tram: name each one in the count. Later here: the count in the held saves,
  held saves, edit-work, typecheck, app tests, a game run.
- **claude/t-8438: its fix is in at 6df4f30d3**, tree t8438 holds it, read here and good (1,826 Rust tests pass there). Before that: (6a4b84761, T-8438, replaces T-8414): Opus looked at the mends: FIX 3, one line in wasm/gap.rs:990 (a refused stop on a stopped loop marks the old gap; review/t8438-T-8438-mend-opus.md), for its builder. Tree t8438 holds the branch.
  After t8418 the two meet in `route_faults`: keep from T-8438 `against`, the gap search over every hop and the one `one_way` answer after the loop; from T-8418 the budget wrapper, `missing_return`, `reach` before "can't turn back", `late` and reason 7; and
  `self.turnbacks_enabled()` becomes `self.w.net.turnbacks_enabled()`. Never T-8418's loop whole. Later here: the ten save tests, held saves, edit-work typical and big, a game run.

Still being built, leave alone: t8472, t8477, t8478, t8489, t8503.

- **claude/t-8414**: don't land it. The new plan of T-8438 replaces it.
- Tree **t4248** can go: T-4248 landing 2 is on master.

## Not landing

- **T-8290** (closed 12-30: 12 of 340 close pairs came apart, too little for its code).
- **T-8163** (Anita, 12-28: a waypoint goes where you click).

## Later

- worker_allowlist.py still names convert_legacy_saves.mjs, which T-8423 deleted. Harmless.
- trainworld/CLAUDE.md: one line of T-8434 waits for Anita.
- Never remove: t5900, round-bench (the kept trees and why: notes/tree-review.md). `finish` removes a tree when it closes, so landing one of these needs `--keep-tree`.
