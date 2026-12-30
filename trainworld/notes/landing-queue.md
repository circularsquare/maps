# Trees waiting to land (landing agent, 12-30 16:26)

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

Running: round A (t8461, t8452, t8417) landing together since 16:15; the full Rust run on master's sim/ after t8466. The joint sim/ of all four passed it already (stack117, 1,826 passed). Last in: t8466 (9dcc8a68b, 16:20, the Korea crash; held saves pass, that save too); t8478 (80f770f32, the Modes window; Anita: "new modes looks good!"); t8469 (ba03f0a5b, 15:18); before it t8464 (39af6f79f), t4248b (6a1cddf4c, T-4248 landing 1; landing 2 stays open). Master's sim/ (26fc4c0e1) passed the full Rust tests here (1,826 passed).
World data's big run goes on (`bigrun-2`): sim/ and app/ land freely, but nothing touches `pipeline/*.py` outside `real*.py`, nor realauto.json, without its word.

- `--fixes-master` lands one tree alone, without `--and`. Run the whole round's sim/ in the joint tree first: the later finish then makes no run of its own.
- A `--left` text has at most 60 words. `--task` is refused while the task's newest report says "left", also when that is done since: use `--left T-n "Nothing left, close it."` and close it by hand.
- `finish` runs no app tests on an app tree: run them in a tree that equals master afterwards, or in the joint tree before.
- `finish` moves only new changelog items: a reword or hide of an item already on master is lost (c232 of t8469, done again by hand). Compare next.json after such a landing.
- A close check that ends in "no close check result" can be a brief git clash in the tree (t8466, `git add` exit 128): look at its log, then run `finish` for that tree again.
- The main tree's `app/src/wasm/.sim-tree` isn't rewritten by a landing, so an old stamp there says nothing: compare the date of the .wasm files.
- After a rebase, compare the tree's changelog with master's: t8461 brought back five items that had landed under c-numbers (taken out 12-30).

## Next, in this order

2. **One round of sim/ trees after it**, each rebased on 6a1cddf4c, gates pass. t8461 is on ba03f0a5b, its conflict with t8469 settled, typecheck and its two app tests pass. After T-8466 rebase again and make the WASM then:
   - **t8461** (T-8461, r-9569f7a4): needs the full Rust run.
   - **t8452** (T-8452, r-3154a7b3): needs the full Rust run here. Looked at: track-rules.md changes only test names in the code column, so no `--rules-ok`. A test that loads a kept save must have `kept_save` in its name from then on.
   - **t7193m** (T-7193, `--rules-ok a-2026-12-30-13`, level 135 = 59 + 76 files, item t7193-1): needs WASM, edit-work typical and big, held saves, the full Rust run.
   At most four sim/ trees a round. **Round A: t8461, t8452, t8417** go with t8466 (tree stack117). **t7193m** goes to round B, as it raises the save level and needs edit-work and held saves of its own. Round B: t7193m, t8460, t8418, t6660, then t8468 (at most four at once).
   - **t8418** (T-8418, `--rules-ok a-2026-12-30-26`, R123's text is word for word hers, item t8418-1, r-3e1ef45d): the second Opus look said FIX 1, 2 (artifacts/trainworld/review/t8418-T-8418-final-20261230150528625487-opus.md). Its Astra builder mends both since 15:47 (2 on the orchestrator's word: only the searches this task added share the 3.6 million labels), then repeats the game look on line 29 of Polska day 15922 with a fresh WASM. The first look (r-85aec2d5) was good.
   - **t8417** (T-8417, `--rules-ok a-2026-12-30-27`, R7's text is word for word hers, item t8417-1): ready, r-7cadfd78: Neon's last two points are mended and read here. It passed the NYC run, 12 held saves and edit-work typical before that. t7193m also changes world/reroute.rs and wasm/links.rs, in other places.
   - **t8460** (T-8460, `--rules-ok a-2026-12-30-30`, r-d7b39935 read, Fate done, item t8460-1): ready. Opus passed it; edit-work the same in all 93 steps on both saves. Needs the full Rust run.
   - **t6660** (T-6660, `--rules-ok a-2026-12-30-4`, R122, item t6660-1): its Astra builder mends Opus's three findings since 15:34 (Add point measures from the click, on the orchestrator's word) and the approved test change at edit_table_tests.rs:101, then WASM, typecheck, gates and one game look at Add point near a junction.
   - **t8468** (T-8468, flat track over water, r-81831edc, no changelog item): Opus said FIX 1, 2, 3 (artifacts/trainworld/review/t8468-T-8468-code-written-20261230153225103162-opus.md). Settled by the orchestrator and the track lead: only drawing goes to 90 m, the check on laid track stays at 125 m. Its Astra builder mends all three since 15:44, then full checks, edit-work typical and big, the Harlem picture.

**App trees**
- **t8472** (T-8472, Taiwan's regions, r-cee1fbe8, item t8472-1): Opus FIX 1, 2, 3 (artifacts/trainworld/review/t8472-T-8472-final-20261230154843910205-opus.md). Its Astra builder is resumed at the next free slot (my waiter runs) with those, Escape, the sandbox start, and Anita's "should be zoomable. also should show the base map water / land under the regions". It changes pipeline/realauto.json and realauto.py: **lands only after world data says China has ended.** en.json and the language files clash with t8482.
- **t8482** (T-8482 landing 1, the travel time map, the base map's buildings hidden): with its builder. Lands with `--left`, more landings are planned.

**The round after round B**
- **t8470** (T-8470, real lines' kinds, sim, r-19a64520): Opus PASS (newest t8470 file in review/). The orchestrator builds Mexico City, Taiwan and Tokyo from its tree first.
- **t8479** (T-8479, sim, small, wasm/stations.rs, r-c20046d0): Opus PASS. Its Neon builder is resumed at a free slot (waiter) for the bay ghost test, gates and its report. Can go with round B.
- **t8481** (T-8481, station buildings to 200 points, sim and app, r-7bad2f4e, item t8481-1): Opus FIX 1 (cost of the selection glow in map/buildingFloors.ts). Its Helium builder is resumed at a free slot (waiter) with that, the save test, WASM, the work count, pictures and gates.

**Later than round B**
- **t4248c** (T-4248 landing 2, ferries over 180 degrees, sim and app, r-24fe1614): Opus FIX 1, 2 (artifacts/trainworld/review, newest t4248c file: port order in game/northUp.ts; a boat over 180 drawn across the map in map/trainEval.ts, its shader and trainCull.ts). Its Astra builder is resumed at the free slot after t8472's. Then full checks and one game run. Its level number is set at the landing, after 135 and 136. Lands with `--left`, landing 3 stays open.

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
