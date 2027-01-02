# Trees waiting to land (landing agent, 01-02 10:40 UTC)

How: docs/orchestrator/landing.md. Conflicts in `changelog/next.json` settle by themselves in `agent-tree.mjs rebase`.

**Stack for a round**: `agent-tree.mjs new stackN <a commit older than master>`, `git apply --3way` each tree's own diff without `changelog/`, `agent-tree.mjs rebase stackN`
(commits it, but only when master has moved past the start), a compile, typecheck and gates. The full Rust run goes to cloud builder A on that exact commit (an ordinary push to `claude/round-<date>-<n>`,
a new name for each push) or to GitHub (`tw/stackN`, at most 20 runs a New York day; plan with 19). Here: WASM, app tests, edit-work big and typical, held saves (`checks/held-saves.mjs --landing`). At most four sim trees.
- edit-work refuses a stack whose app/ or sim/ base is older than master's: rebase it first (the WASM stays valid while sim/ is the same).
- Look at `handoff.py status` for a live run before rebasing a tree. A note's `## Deletes` list needs a `symbols:`, `files:` or `net lines:` line, or `finish` refuses the tree. It also reads the newest report's "Fate:": anything but done refuses `--task` (land with `--left`, never both for one task).
- `finish` can't read a cloud pass yet (task filed). A landing skips the full run when a newer sim/ is on master, so sim changes land together in one `finish`, which then makes one full run here.
- **Changelog ids**: a tree whose own items carry c-numbers loses those master has used by then. After its rebase, give them ids of their own (`t8232-1`) and put master's back; `finish` prints how many it parked. `--change fix` needs `"fix": true` on its item, feature `false`.
- A new Rust test needs the doc section it checks in the comment above it, or the gates refuse the tree. A fixed `*_LEVEL` must be the tree's own level (T-8432); master is at 144 (59 + the number of save-levels/*.level files).
- A demand change's figures go with `--market` and the save's own zones, equal to the byte unless the plan says otherwise.
- A joint tree goes with `remove` once all in it is on master: `rebase` it first, or its older base makes it look unlanded.

## Landing now

Last in (01-02, newest first): T-8753 landing 1 (442f7b9b1, open), T-8724 (0eaa781f2), T-8732 (eb82bf441), T-8751 (c51df7798), T-8234 (a9bb556c5), T-8741 satfix (0c2fa8ad2, open), T-8740 (22dabd0d4), T-8748 (4c7ecc14d), T-8770 (0e1dfe744), T-8655 landing 1 (0a5bf82c5, open), T-8776 (003450465), T-8726 (0b4bff8d8), T-8563 (2903fc657), the gap round (32e826925 to fe30a102b), T-8741 (7519699dd, open), T-8771 (875ca2ce2), T-8784 (e5ee10d13), T-8760 (d6f6701f4), T-3377 landing 1 (3bb319354, open), T-8757 (bd371e1f9), T-8318 (b77cebb2d, save level 144), T-8769 (04c39902d), T-8775 (06d3100dd), T-8739 (49399c225), T-8736 (e9db0573d), T-8607 (45ca527d6), T-8665 (f98380961), T-8731 (60044dfd8), T-8764 (9d7abe9c6), T-8680 (3427c9418), T-8729 (fd802ed6c, measured 01-02, no draw loss), T-8768 (5e8ffc298), T-8767 (60dd34172), T-8766 (a1ddf50c6), T-8720 (2a2fcd023), T-8765 (2ddfa2052), T-8165 (990c49b5d), T-8716 (a4013a626), T-8762 (001cc00b1), T-8752 (2acf5a18c), T-8687 landing 2 (b7d36e98b), T-8292 (40d358639), T-8438 (f2aa65466, save level 142), T-8690 (7b36873f0), T-8723 (dc798e0dc), T-8651 (4ee36a61b), T-8714 (4e2b703cd), T-8718 (0efa157cd), T-8686 (93f28593b), T-8581 (58aec6d9e, open: an iPhone), T-8575 (07e9ae133), T-8703 (ce376b520), T-8675 (7abeab589), T-8687 landing 1 (1a2fcb23f), 0.6 merged back (808945897), T-8689 with T-8708 (16eef884b), T-8659 (526eef01d), T-8650 (2cb2b830d), T-8646 (8dc3fb87e), T-3077 (3b33f1bdb, open), T-8667 (ad9e8626d), T-7722 (7e22b5b56, open for the data run), T-8707 (164e31594, the commit to cut 0.6 from, sim/ 08471b46a, full Rust recorded), T-4074 (30931962a), T-8709 (bf2e139d2), T-8683 (cd477c290, sim/ b5d7ecc17, full Rust recorded), T-8673 (7842131d3), T-8706 (399c364ff), T-8705 (42e934e35), T-8698 (aef14126b), T-8702 (419de179f), T-8701 (766861a4d, 8800 is built from it), T-8696 (e203b588e), T-8685 (97d5d7882, the rest is T-8693), T-8691 (06887879e), T-8681 (f17d7d6e2), T-8688 (78e8e6aa7), T-8674 (d8110a511), T-8669 (cac4eb52f), T-8641 (4b35af83f), T-8658 (9dca1fadf, 8800 is built from it), T-8668 (2414ac303) with T-8645 (e0eeae7a3): sim/ 43be9bb3d has the recorded full Rust pass 0.6 needs, T-8565 (c396), T-8573 (f18a7af9e), T-8663 (def061ce6), T-8656 (20bc1655f), T-8593 (29dd389d7), T-8572 (78cf319db), T-8660 (42ee99ef1), T-8642 (1b24dc606, open for the data run), T-8614 landing 2 (9e1e21a3d, open: share visits near zone borders, after 0.6), T-8571 (25e67ef9a), T-8574 (781a24491), T-8648 (5b88b018b), T-8649 (2c3eb1e91), T-8640 with T-8639 (cd27e9fc9), T-8463 (1d60ab8bd), T-8294 (249459fad), T-8308 (57c1ff865), T-8636 (efa408065), T-8292 (a8141a84d, open: part 2 after 0.6), T-8626 (46adfa2be), T-8643 (1d10ac5fe), T-8637 (472db8a87), T-8366 (26d0fca89), T-8620 (7f58b5761), T-8634 step 1 (6e5229d71, open for the data run), T-8246 with T-8228 (1aace2a80), T-8625 (420ba8fa4), T-8631 (2c2acb981), T-7201 step 1 (1af347bd0, open for the data run), T-8576 (fdae92c47), T-8614 landing 1 (54fd39f6e).
Running: tree next197 on master 442f7b9b1's sim: restsnap (T-8763, `--left`, the orchestrator closes), cabletests (T-8682), splitplat (T-8738), busstops (T-8320 landing A `--left "Landings B to F"`, closes T-8727) and whysamples (T-8785, app). Full Rust, WASM, typecheck, held saves, riders on both saves, app suite, edit-work. All four sim trees in one `finish`.
India solves twice: until world data's word (about 9:00 to 9:30 New York) nothing lands in sim/src/demand, sim/src/bin/joint_*, what those read in sim/src/shared, pipeline/, checks/pack_gate.py, checks/dev-nowatch.mjs, checks/city-browser.mjs, data/ or the data json in app/src/game. hillcars (T-8778) waits for that; it needs full Rust and identical riders on both saves. Between the two passes (about 8:00 to 9:00) rowsfollow (T-8755, T-8787's first stage, pipeline only) lands at once, with nothing else mid-landing.
nowater (T-8773 landing 1) rewords track rule R120: not before Anita's words on it come from the orchestrator.
Joint trees to remove once all in them is on master: next195, next196, next197.
**Riders bases**: T-8614's landing 2 (9e1e21a3d) counts sights up to 3 km from a zone's cells, where it was 2. Riders of `figures` from before it can't be compared with later ones. A change to which zone counts a sight shows only in the built game (`perf_bench run`, field `riders` of perfbench/runs/<label>-<save>-1.json): compare every line there. In the game at 9e1e21a3d: 7,156,304 by transit on the typical save, 50,625,723 on the big one (perfbench/dist/landing-8614).
**Memory of the trip workers' WASM** (MB a worker, `perf_bench run`, 01-01; the sizes seem to grow in steps of about 32):

| | Typical | Sum | Big | Sum |
|---|---|---|---|---|
| 0.5.2 | 161, 129, 161, 33 | 484 | 673, 801, 769, 33 | 2,276 |
| master 249459fad | 161, 129, 193, 65 | 548 | 705, 865, 801, 33 | 2,404 |
| with T-8614 landing 2 | 161, 129, 193, 65 | 548 | 705, 865, 801, 33 | 2,404 |

Settled in all: typical 1,803 in 0.5.2, 1,798 on master (two runs), 1,816 with T-8614; big 5,114, 5,083 and 5,048.
**Held saves:** ten running lines that had no entry were pinned on 01-01 (T-8576). On master's WASM of 9b58e0ef2: 42 saves, 1,899 running lines, no other failure. Compare with zero.
**World data:** the real networks are at save level 138. A fix for the networks held back for too few trains may still come as its own landing.

- A close check that refuses both tasks of one tree: `--left` takes one task, no list. Leave the other out and ask the orchestrator to close it.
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
- "Names and source data" in docs/architecture.md stands at the 150 lines the doc check allows: two trees that were fine alone went over it after a rebase (t8572, t8593, rewrapped here). The next addition there needs a subheading.
- Trees that touch line ends or turning (t6660, t8476): compare trains per hour before and after with tph.mjs all the same.

## Next, in this order

- **World data's gap (about 2:40 in New York, only on the orchestrator's word that the extra build has ended; `finish` writes each tree to master as soon as its checks pass)**: ringway (T-8653), shares (T-8614, `--left`), t8722 (T-8722), relmaps (T-8743), qlever (T-8749), gaps50 (T-8745), hillspacks (T-7723, `--left`), then in a second `finish` regionsmap (T-8563), which clashes with shares in freeze.py and docs/world-run.md (settled in round179). Right behind it newtonfit (T-8726) with drivefn (T-8776) in one `finish`. Tell the orchestrator when the last is in.
- **App round next**: linetail (T-8757) with trapped (T-8234, in review), modbox (T-3377, stays open). Then hoverkeep (T-8655). walkways' two measurements: built games of fd802ed6c and the commit before it (`perf_bench.mjs build`), not built yet.
- Run `finish` inside one `cores.py claim --first`: sometracks waited 7 minutes for cores without it.
- **t988-cloud** (account saves): one run at a time, port 8083 is fixed. Its first run on T-8765 hung after 13 steps with device A's page not answering; its second run and the one on T-8720 passed whole. If it hangs again, take a stack of that page before stopping it.
- A run that gives up on cores (exit 2 after 1,800 s) leaves the old WASM in the tree: read the build's log before counting a check that uses it.
- Smoke can't run in the main folder while world data's registry.json is uncommitted there: run it in a joint tree with the same code.
- A joint tree with two trees that add a level file fails the gate on the first one's `*_LEVEL`, until that one is on master.
- A tree that adds a docs/track-rules.md row needs `--rules-ok <ask id>`: the id is in notes/asks-log.jsonl.
- **T-8595** (tree tbus): held. Anita, 12-31: all the bus changes go out together. Reviewed, no findings; keep the tree.
- An app tree made before a sim/ landing fails the typecheck on missing TrackApi functions: run its own `agent_cargo.py wasm` first.
- A worker's `test --full` leaves out the demand tests (about 380 of 1,841): its lower count is no fault.

**App trees**
- A city name on a teal region (Nagoya) is hard to read on the region map: for whoever touches it next.

t8565 has an open builder session: remove the tree only once that has ended.

- **claude/t-8414**: don't land it. T-8438 replaced it.
- Folder `.tw-trees/t8551` is half removed (its work is on master); `remove` refuses it.

## Not landing

- **T-8290** (closed 12-30: 12 of 340 close pairs came apart, too little for its code).
- **T-8163** (Anita, 12-28: a waypoint goes where you click).

## Later

- worker_allowlist.py still names convert_legacy_saves.mjs, which T-8423 deleted. Harmless.
- trainworld/CLAUDE.md: one line of T-8434 waits for Anita.
- Never remove: t5900, round-bench (the kept trees and why: notes/tree-review.md). `finish` removes a tree when it closes, so landing one of these needs `--keep-tree`.
