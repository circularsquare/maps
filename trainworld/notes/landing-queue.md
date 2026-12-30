# Trees waiting to land (landing agent, 12-30 17:15)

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

Running: round B on tree stack118 (t7193m, t8460, t8418, t8479): the full Rust run, and its WASM, edit-work, trains per hour (tph.mjs in the landing scratch folder) and riders (`figures`, typical and big, master against stack118). Last in: round A at 16:34, t8461 (25977b121), t8452 (560564330) and t8417 (8d5978d2e), changelog c281 to c283; t8466 (9dcc8a68b, 16:20, the Korea crash; held saves pass, that save too); t8478 (80f770f32, the Modes window; Anita: "new modes looks good!"); t8469 (ba03f0a5b, 15:18); before it t8464 (39af6f79f), t4248b (6a1cddf4c, T-4248 landing 1; landing 2 stays open). Master's sim/ (ea7e9b1d) passed the full Rust tests here (1,826 passed).
World data's big run goes on (`bigrun-2`): sim/ and app/ land freely, but nothing touches `pipeline/*.py` outside `real*.py`, nor realauto.json, without its word.

- `--fixes-master` lands one tree alone, without `--and`. Run the whole round's sim/ in the joint tree first: the later finish then makes no run of its own.
- A `--left` text has at most 60 words. `--task` is refused while the task's newest report says "left", also when that is done since: use `--left T-n "Nothing left, close it."` and close it by hand.
- `finish` runs no app tests on an app tree: run them in a tree that equals master afterwards, or in the joint tree before.
- `finish` moves only new changelog items: a reword or hide of an item already on master is lost (c232 of t8469, done again by hand). Compare next.json after such a landing.
- A close check that ends in "no close check result" can be a brief git clash in the tree (t8466, `git add` exit 128): look at its log, then run `finish` for that tree again.
- The main tree's `app/src/wasm/.sim-tree` isn't rewritten by a landing, so an old stamp there says nothing: compare the date of the .wasm files.
- After a rebase, compare the tree's changelog with master's: t8461 brought back five items that had landed under c-numbers (taken out 12-30).
- **T-8486 goes ahead of everything when it is ready** (P1, 62 cities wait for it): realsave's lines never get their second platform listed since T-7911, which is the 28% fewer trains on real networks. Players' lines and old saves are fine.
- Trees that touch line ends or turning (t6660, t8476): compare trains per hour before and after with tph.mjs all the same.

## Next, in this order

1. **Round B**, all four ready, stacked in stack118 without a conflict, gates pass. Lands with `finish t7193m ... --and t8460 ... --and t8418 ... --and t8479 ...` once the runs above are green:
   - **t7193m** (T-7193, `--rules-ok a-2026-12-30-13`, level 135, item t7193-1): edit-work at most +2% on both saves (goal 3%), held saves pass (457 lines), trains per hour the same in total (3 of 460 lines by up to 0.12).
   - **t8460** (T-8460, `--rules-ok a-2026-12-30-30`, item t8460-1): Opus passed it; edit-work the same in all 93 steps on both saves.
   - **t8418** (T-8418, `--rules-ok a-2026-12-30-26`, item t8418-1, r-58f81ba2): Opus's last two points mended and read here; the game look on line 29 of Polska day 15922 is good.
   - **t8479** (T-8479, small, wasm/stations.rs, r-d37a8e77): Opus PASS, Fate done.
2. **Round C** (at most four): t8470, t8481 and t4248c are ready, plus t6660 or t8468, whichever reports first. **Round D:** the other one, t8476. T-8486 goes before either when it comes.
   - **t6660** (T-6660, `--rules-ok a-2026-12-30-4`, R122, item t6660-1): the second Opus look said FIX 1, 2 (newest t6660 file in review/: a single track from an end station past a joint is refused; the refusal text at a platform). With its Astra builder since 16:54. Then edit-work typical and big, trains per hour.
   - **t8468** (T-8468, flat track over water, no changelog item): its Astra builder mends Opus's three points since 15:44, only drawing goes to 90 m, the check on laid track stays at 125 m. **Edit-work typical and big are for the landing:** the same work as master apart from flat and bridge choices.

**App trees**
- **t8472** (T-8472, Taiwan's regions, r-13f96d54, item t8472-1): done, the first review's three findings mended, land and water and zoom added on Anita's words, a real Taiwan start in the game. The orchestrator likes the pictures. The short Opus look at the new parts passed: ready, waits only for world data's word that China has ended. For whoever touches it next: a city name on a teal region (Nagoya) is hard to read. It changes pipeline/realauto.json and realauto.py: **lands only after world data says China has ended.** en.json and the language files clash with t8482.
- **t8482** (T-8482 landing 1, the travel time map, the base map's buildings hidden): r-7e949075: Opus FIX 1 to 5 (artifacts/trainworld/review/t8482-T-8482-final-20261230165529759160-opus.md), all in the page code. With its Astra builder since 17:00, with a short touch run. Shares style-main.css and ui-panels.md with t8472. T-8483 waits for it. Lands with `--left`, more landings are planned.
- **t8465** (T-8465, the phone line list, r-3ea25045, no changelog item): Opus FIX 1 (the status word of lines that don't run squeezes the name), with its Helium builder since 17:08. Then `finish` on its own at once.

**More on the round after**
- **t8470** (T-8470, real lines' kinds, sim, r-19a64520): Opus PASS (newest t8470 file in review/). Its three cities are fine (Tokyo refuses until T-8474, as expected): rebase and land it in this round.
- **t8481** (T-8481, station buildings to 200 points, sim and app, r-a0569de2, item t8481-1): ready. Opus's point is mended, the new drawing code and the shortcut in shared_area read here and good. en.json changes, other languages stay stale on the orchestrator's word.
- **t8476** (T-8476, a station counts only for the tracks its platforms serve, sim, r-01995748, item t8476-1): Opus FIX 1, 2 (newest t8476 file in review/), settled: 1 (a planned platform on a built station must not end a turn) is mended here, 2 (shunts) is its own task T-8487. The track lead words it into the plan, the orchestrator resumes the builder. For the landing: full run, edit-work, `held-saves.mjs --landing` and by name, trains per hour, and Anita's save C:\Users\anita\Downloads\trainsworld-mumbai-day-1 (1).save: line 2 must turn back at Kalbadevi.

- **t4248c** (T-4248 landing 2, ferries over 180 degrees, sim and app, r-b56607fd): ready for round C. Both review points mended and read here, its held saves and game run pass. For the landing: the full run, edit-work typical and big, its level (136 once t7193m is in; T-8203 1b then gets 137), `--left T-4248 "landing 3, the schematic"`.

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
