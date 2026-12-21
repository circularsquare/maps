# T-6558 plan: the guard, the same edit at one, two and four New Yorks (landing 3 of 12)

**Call made mid-build, 12-20 09:49 (orchestrator, to t7239):** You've run agent_cargo.py test save_size 3 times without a pass. Don't run it again yet. Write 3-5 lines in notes/T-7239.md: what the test expects, what it gets, and the premise your next change tests. If you can't name one from the code, stop and report Fate: left with the failure output and your read.

**Call made mid-build, 12-20 10:16 (orchestrator, to t7239):** Stop now: the test cap refuses more runs. Don't edit further. Report Fate: left with the last failure output, what you changed between runs, and your read of the cause. A diagnosis on another model goes next.

**Call made mid-build, 12-20 10:44 (orchestrator, to t7239):** Opus diagnosis d7239 is in trainworld/notes/T-7239.md (your tree): read it first. Its 'What the next build run should change' list is your plan for this run, in order: 1) move copy_network to a test-only child module sim/src/track/net/copy.rs and revert all 22 field changes in net.rs; 2) a copies=1 identity check (encode_with_auto(seed) == encode_with_auto(copy_network(seed, 1))) naming the differing blocks, which catches rates_settled and any other dropped field; 3) for copies >= 2, check_line for each line against its twin before encode and after load, printing the first bad step and its node's conns and end ids beside copy 1's, then fix the cause it names; 4) the 13 count checks report every shortfall in one message; 5) copy the busway setup from t6427 and use TrackKind::Busway. Then agent_cargo.py check, agent_cargo.py test, gates.mjs --change tooling, report. Ask (question.py) before changing an expected result, loosening a check or changing a rule.

**Call made mid-build, 12-20 10:49 (orchestrator, answering t7239's question 1):** Orchestrator 10: neither (a) nor (b). This run follows a diagnosis, so I'm running save_size --ignored --nocapture once myself with the orchestrator's --force, now; its output goes to artifacts/trainworld/scratch/t7239/save_size-forced-1055.log (about 5 minutes, it claims its own cores). Read that log when it ends, add a 'Before rerun' section to notes/T-7239.md if it fails, and carry on; I'll tell you when it's done. Question: "Steps 1-5 from d7239 are implemented, and agent_cargo.py test save_size --ignored --nocapture was refused with: this would be run 7 of agent_cargo.py test save_size in a row without a pass (limit 6), carried over from the prior session. Options: (a) clear the consecutive-failure counter for save_size in this tree so I can run the diagnostic and fix, or (b) run a quick passing test filter first to reset the counter. I would pick (a) or (b) with your OK rather than working around the cap."

**Call made mid-build, 12-20 10:49 (orchestrator, to t7239):** Orchestrator 10: my forced run didn't build: your tree predates T-5802 (landed 10:30), which moved every Rust test out of sim/src/bin, and agent_cargo now refuses #[test] under src/bin (joint_gravity.rs, realsave.rs). First rebase: node trainworld/checks/agent-tree.mjs rebase t7239 (resolve any conflict, then agent-tree.mjs continue t7239). Then agent_cargo.py check. Then ask me with question.py and I run save_size --ignored --nocapture with --force once, log in artifacts/trainworld/scratch/t7239/.

**Call made mid-build, 12-20 10:56 (orchestrator, answering t7239's question 2):** Orchestrator 10: running it now; log artifacts/trainworld/scratch/t7239/save_size-forced-1108.log (about 5 minutes). Wait for it with node trainworld/checks/wait.mjs on that log, or ask again with question.py and I'll tell you when it ends. Then act on its result as the diagnosis list says. Question: "Rebased cleanly onto master (9f09df4ba) and agent_cargo.py check passed all 3 targets. Ready for your forced save_size --ignored --nocapture run."

**Call made mid-build, 12-20 11:05 (orchestrator, to t7239):** Orchestrator 10: the forced save_size run ended with test failures (exit 101); log artifacts/trainworld/scratch/t7239/save_size-forced-1108.log. Read it, write a 'Before rerun' section in notes/T-7239.md with what the per-line check printed, fix the cause it names, and ask me (question.py) for the next forced run.

**Call made mid-build, 12-20 11:06 (orchestrator, answering t7239's question 3):** Orchestrator 10: running it now; log artifacts/trainworld/scratch/t7239/save_size-forced-1118.log. I'll tell you when it ends. Question: "copies=1 encode identity check and all 13 x1 counts PASSED; check_twins panicked at steps_on_at(pk, 0) (k-1 underflow because loop started at 0 instead of 1). Fixed to 1..pk.len() and updated notes/T-7239.md. Ready for the next forced save_size --ignored --nocapture run."

**Call made mid-build, 12-20 11:08 (orchestrator, to t7239):** Orchestrator 10: the 11:18 forced run ended with failures (exit 101); log artifacts/trainworld/scratch/t7239/save_size-forced-1118.log. Read what check_twins printed, add a 'Before rerun' section, fix the cause it names, and ask for the next run.

**Call made mid-build, 12-20 11:10 (orchestrator, answering t7239's question 4):** Orchestrator 10: running it now; log artifacts/trainworld/scratch/t7239/save_size-forced-1125.log. I'll tell you when it ends. Question: "Found the root cause from check_twins: node_conns is lazily grown (len < n_nodes), so extending it shifted copy 1 conns to the wrong node index and live_conns dropped them at encode. Fixed in net/copy.rs with copy_sparse for node_conns and all lazily-grown per-node/per-line vecs, compiled cleanly, and updated notes/T-7239.md. Ready for the forced save_size --ignored --nocapture run."

**Call made mid-build, 12-20 11:17 (orchestrator, to t7239):** Orchestrator 10: the 11:25 forced save_size run PASSED (exit 0); log artifacts/trainworld/scratch/t7239/save_size-forced-1125.log. The streak is reset, so carry on with agent_cargo.py check, agent_cargo.py test, gates.mjs --change tooling, and report.

**Call made mid-build, 12-20 11:17 (orchestrator, to t7239):** Orchestrator 10: the watch says you and t6566 both change sim/src/track/net.rs. Your net.rs diff should be only the one '#[cfg(test)] mod copy;' line now that the field changes are reverted: check that with git diff, and revert anything else there. If t6566 lands first, rebase (agent-tree.mjs rebase t7239) before you report.

**Call made mid-build, 12-20 11:41 (orchestrator, to t7239):** Orchestrator 10: landing refused after rebase: 'New track tests no rule row names: wasm/tests/save_size_tests.rs copied_nyc_loads_at_x1_x2_x4'. It's a fixture test, not a rule's proof: after node trainworld/checks/agent-tree.mjs rebase t7239, check your UNKEYED entry in checks/track-rules.mjs still matches the path the gate prints (tests/save_size_tests) and fix it if master's change moved it. Run gates.mjs --change tooling and node trainworld/checks/track-rules.mjs, then report Fate: done. No other changes.

**Call made mid-build, 12-20 16:12 (orchestrator, to t6558):** Diagnosis (Neon, notes/T-6558-diagnosis.md in your tree; read it): two causes, both in the probe. (1) On Windows COFF __llvm_profile_begin_counters returns a pointer 1 mod 8, so reading it as *mut u64 is misaligned: take it as *mut u8, align up to 8, then read u64s to the end. (2) The physical counter is 12346 (rustc stores the body count as counter[1] - counter[0]), so assert 12346; for the 1x/2x/4x guard the +1 cancels in differences. Also in agent_cargo.py's llvm-cov export reader, judge by regions (r[4] > 0), not fn count, which is only the entry counter. Then continue the plan from step 0. Stop and report if the probe still fails.

**Call made mid-build, 12-20 16:22 (orchestrator, answering t6558's question 1):** I'll run those two. When the script is ready, finish everything else, then report with the exact two commands (working folder, arguments) and what each should print or write. I'll run them in your tree, put the output in artifacts/trainworld/scratch/t6558/fetched/, and resume you to check it. Question: "The approved check notes that checks_scripts freezes the worker allowlist at launch and edit-size.mjs was absent then. Is node trainworld/checks/edit-size.mjs --write and the plain form authorized outside sandbox for this session, or will you run those two when ready? I prefer the explicit allowlist entry so I can verify both."

**Call made mid-build, 12-20 16:26 (orchestrator, answering t6558's question 2):** Agreed: set the picks for both the preview and the click, the way the game does (preview then click). That is test setup, not an expected result. Carry on. Question: "The corrected step 0 probe passed including llvm-cov, and all three intentional scan/clone/search checks passed. During scene setup on agent_cargo.py save-size the x1 crossover was refused as overlap: route.rs takes test_join once and preview consumes it before the click. I would fix the fixture to set the picks for both preview and click and continue since this is not one of the named Done tests. Do you agree, or stop here?"

**Call made mid-build, 12-20 16:35 (orchestrator, answering t6558's question 3):** Agreed: keep the plan's exact two-repeat rule, no hash change now. Note the 22 windows with unstable bytes in your report; we judge after my two runs whether the list is flaky. Question: "All 65 windows ran twice at each size. The first pass marked allocated bytes unstable in 22 windows, usually alongside just two counters. The sim uses std HashMap in many places without a project-wide seed setting. If instability varies between commands, skipping unstable bytes can make the shrinking list flaky. Options: keep the exact two-repeat rule pending your two runs, or choose a deterministic hash solution first. I prefer the exact rule and inspect the results from your two runs before any change. Agreed?"

**Call made mid-build, 12-20 17:11 (orchestrator, to t6558):** I ran both from your tree. Logs: artifacts/trainworld/scratch/t6558/fetched/edit-size-1.log (--write: exit 0, 26209 growing pairs, 31 unstable windows, 3083 groups written) and edit-size-2.log (plain: exit 1, 26214 pairs, 25 unstable windows; 'New growth' lines are all 'sim allocator bytes' on hover, merge and crossover windows). So allocator bytes drift between runs and make the list flaky. Orchestrator's call: the known list and the pass/fail gate use block counters only; allocator bytes are still measured and printed ranked, but never gate (say why in the plan's Notes: HashMap seeds vary per run). Change that, then tell me the two commands again and I'll rerun them; report what the counter-only list holds.

**Call made mid-build, 12-20 17:27 (orchestrator, to t6558):** Both reruns passed (exit 0): artifacts/trainworld/scratch/t6558/fetched/edit-size-3.log (--write) and edit-size-4.log (plain: 26172 growing pairs, 42 allocation increases report only, 25 windows with unstable counters). Verify the list matches across the two, say in your report how many minutes the landing step adds to a landing that touches sim/ and to one that doesn't, then finish with Fate: done or left.

**Call made mid-build, 12-20 18:51 (orchestrator, to t6558):** Her answer to a-2026-12-20-45 (12-20 ~18:45): 'edit speed: by hand before release. or like once we start thinking about next release. i will let you know explicitly when that is.' So T-6558's guard is a command run by hand, never a landing gate: take its landing integration out of checks/agent-tree.mjs (and any gates.mjs or finish wiring), keep the guard itself as a standalone command, and say in the task's docs line when it runs (by hand, when she says the next release is being planned). Then rerun npm run check if app/ changed, the guard's own tests, gates.mjs --change tooling, and report. Ask before changing any test's expected result or loosening a check.

**Call made mid-build, 12-20 18:54 (orchestrator, answering t6558's question 1):** Run agent_cargo.py save-size alone; that is enough, since the guard is now hand-run only and nothing lands through it. No edit-size.mjs run from me. Then gates.mjs --change tooling and report. Question: "The landing wiring is removed and agent-tree.mjs matches HEAD. The worker allowlist still has no edit-size.mjs. Please run node trainworld/checks/edit-size.mjs from t6558 now and tell me the log path when ready. That reruns the guard test and verifies the existing list without writing it. Alternatively I can run agent_cargo.py save-size alone if preferred."

**Call made mid-build, 12-20 19:50 (orchestrator, to t6558):** Your landing's rebase stopped on conflicts with T-7291, which just landed (it shrank the copied NYC fixture and deleted net/copy.rs): trainworld/checks/INDEX.md and trainworld/sim/src/track/wasm/tests/save_size_tests.rs. Resolve them keeping T-7291's smaller fixture and your hand-run guard, then node trainworld/checks/agent-tree.mjs continue t6558. Run agent_cargo.py save-size and gates.mjs --change tooling, and report Fate: done. The guard's stored list is refreshed by hand only when she says the next release is planned; don't run edit-size.mjs --write.

**Call made mid-build, 12-21 09:27 (orchestrator, answering t6558c's question 1):** A: fix those four lines in save_size_tests.rs. It is a compile fix for calls that moved on master, so it is inside this task; pass None for the new copy_line arguments and change no expected value or threshold. Say in the report that the guard didn't compile on master since those landings, since nothing builds it by itself. Question: "save_size_tests.rs (cfg tw_save_size mod count, skipped by normal cargo test) fails to compile on master: c.a.svc_any moved to c.a.w.svc_any (lines 176, 236, 239) and a.copy_line now takes 6 args (None, None, None at line 249). The brief says change nothing in sim/. Options: (A) fix those 4 lines in save_size_tests.rs so node trainworld/checks/edit-size.mjs runs end-to-end and verifies the sim list (and run agent_cargo.py test), or (B) leave sim/ untouched and seed only worker into reach-known.json keeping sim entries verbatim. I would pick A because it is a 4-line compile fix in a cfg-gated t"

**Call made mid-build, 12-21 09:43 (orchestrator, answering t6558c's question 2):** B: refresh both sides. The list says what grows with the save today, so entries from 12-20 that no longer hold are no use, and nothing lands or stops on it. In the report give the counts old and new, and the ten worst new simulation pairs with the function each sits in, so I can see whether a landing since 12-20 added whole-save work. Question: "edit-size.mjs --write ran both sim and worker cleanly: 26889 sim pairs + 1053 worker pairs (133 worker groups, 38 sim allocator report-only, 61 unstable windows). Because master changed since 12-20 (T-7291/T-7286/T-7238), sim has 1513 new pairs and 796 removed pairs vs HEAD reach-known.json (which --write shrank to 2999 sim groups and exited 1 on the 1513 new sim pairs). Options for reach-known.json: (A) keep HEAD 3078 sim groups verbatim and add only the 133 worker groups (1053 pairs) with sides [sim, worker] so sim entries are untouched until pre-release refresh, or (B) refresh both sim and "

Revised 12-20 by p6558 (read-only) against master a99ec170e, after Neon's re-check (notes/T-6558-check2.md: six gaps, all
right, each fixed below). Design: notes/edit-independent-of-save-size-2026-12-14.md section 4. Sim paths are under
`trainworld/sim/src/track/`. Nothing here was run.

**Differs from the task as filed (her 12-19 rule):**
- **Three landings, not one.** About 195 minutes in all, over the 90-minute cap for one run. 3a: the copied NYC. T-6558: the simulation
  count and the list. 3c: the worker count. Titles are at the end.
- **The page count is not here, and was not in landing 8.** T-6563 landed without it and gave it to its split-off "Lines and
  Stations lists" task (T-6563-plan.md:54-61), which is not in TASKS.md yet. The orchestrator files that task, or files the
  page count as its own task after 3c.
- **What T-6558 leaves behind:** `checks/reach-known.json`, committed, which T-6567 reads (T-6567-plan.md:16, :151). Its
  header names the sides counted: "sim" after T-6558, then "sim, worker" after 3c. Also the copied saves and each run's
  list under `artifacts/trainworld/save-size/`.

## Simplest model and invariant
**The same edit, with the same surroundings, runs each block of code as often on a save four times as big.** The counts
come from the compiler (simulation) and from V8 (worker), so nobody places counters and nobody can forget one.
- **The rule that tells a scan from a search.** Each edit runs on NYC copied once, twice and four times. A loop over the save
  grows by N, then by 2N. A search in a sorted list grows by 1, then by 1 again. A block fails when its growth from two to
  four copies is over 1.5 times its growth from one to two, and over 16 runs (design section 3, Carbon's floor). No
  percentage is needed, and log-time lookups pass however often they are called.
- **Why nothing simpler:** hand-placed counts (`mod scans`, mod.rs:110-203) see only the 5 scans someone named. Timing at
  three sizes is noise on one core. A list of functions to watch is the list that gets forgotten.
- **Track rules:** no row added, none removed. The guard checks GOALS.md P1 ("The wait after an edit grows with what the
  edit touches, not with the size of the save"), which is no track rule.

## The six gaps, fixed
1. **Stale "expected on the list".** Landings 1, 2, 4-9 have landed (ARCHIVE.md:9, :377-506). The 8 track tables are read
   by piece, and `kept.rs` is incremental but for `lines_moved`. The stop rule in "Done" now names what grows on master today.
2. **Standalone command.** Neither the source gates nor the landing runner invokes the guard.
3. **Two gates refuse the old layout.** `trackWriteGate` (gates.mjs:154-162) counts `TrackRec {` even in a pattern, so the
   copier goes in `wasm/tests/util.rs`, the one test file it already lets write raw track (gates.mjs:155). `unnamedNewTests`
   (track-rules.mjs:169-171) wants a rule row for each new `#[test]` under sim/src/track, so the guard's file joins `UNKEYED`
   (track-rules.mjs:151), as world_tests and the service tests did: it proves speed, not a rule.
4. **Name clash.** `wasm/reach_tests.rs` and `wasm/tests/reach_tests.rs` exist (wasm.rs:596, tests.rs:50). The new file is
   `wasm/tests/save_size_tests.rs` and the command `save-size`. The list keeps the name `checks/reach-known.json`, which
   T-6567's plan already uses.
5. **Landing 8 and blueprint nodes.** The page count moves out (above). Landings 10 (T-6565, then T-7226 to T-7229) and 11
   (T-6566, T-7231) are open: their edits go on the first list with those owners, beside T-6567's. T-6564's `BlueprintNode`
   (tracks.rs:141-146, saved as LPN1, late.rs:691-733) holds node and track-end ids: the copier remaps `node`, `ends`,
   `node_conns`, `next_end`, `bundle_members` and `move_plan`, and takes every record holding an id apart by name, as well as
   the network struct, so a new id field fails to compile.
6. **Plumbing.** checks/INDEX.md is generated (`python trainworld/tools/checks_index.py`), never hand edited. The coverage
   build goes in `sim/target/save-size/`, which trainworld/.gitignore:2 (`sim/target/`) already ignores, so `changedFiles`
   (line-limit.mjs:86-90) never sees it. Also stale: `llvm-profdata` and `llvm-cov` are installed now (rustc 1.99's
   llvm-tools), so a failure names its file and function.

## The fixture (landing 3a)
- **A whole copy, made in Rust** (`test_util::copied_city`): from the loaded network, each copy is written through the
  network's record setters (`set_node`, `set_edge`, `set_conns`, `set_station`, `set_station_spread`,
  `put_line_with_service`, `set_pair`, `set_keep`, plus buildings and the move plan) with its ids shifted and its places
  moved, then derived once. Copies don't carry timetable state (phases, splits, paces, offsets, holds, moved trains,
  daily schedules, auto-space, saved stop picks, ranks) or a station's `legacy` redraw offer — anything constant cancels
  in the 1x/2x/4x growth rule. `TrackApi::clip` and `paste` leave out bus and ferry lines, broken lines, buildings and
  kept stops.
- **Enough of everything, laid with the player tools before copying:** NYC gets at least 20 each of broken lines, bus,
  busway and ferry lines, buildings, passages, kept stops, separated pairs, planned moves, stations with spread tracks,
  blueprint pieces, blueprint stations, and blueprint nodes on built track (a branch drawn off a built piece).
- The copies stand side by side on NYC's own land, far enough apart that no search reaches across; water and terrain are
  off in all three sizes. Each copy must load with the same running and broken lines as the first.
- **Saved and cached** with the save writer at `artifacts/trainworld/save-size/nyc-x1|x2|x4-<hash>.save`, hashed over
  T-007-real-nyc.save and util.rs; 3c loads them in Node. The guard counts how work scales, not track behaviour, so the
  converted NYC is a fine seed (her 12-14 rule is about behaviour).

## Counting (T-6558)
- **Build:** `agent_cargo.py save-size` builds the lib tests with `-C instrument-coverage --cfg tw_save_size` in
  `sim/target/save-size/` (agent builds stay warm), default features only (demand/alloc.rs:53 has its own allocator), and
  runs only `save_size_tests` on one test thread: the counters are shared by the whole process. The counting part is a
  `#[cfg(tw_save_size)] mod count` inside save_size_tests.rs, with the cfg declared in Cargo.toml `[lints.rust]`, so
  `agent_cargo.py test` never compiles it.
- **Per window, inside the test:** reset the counters, run the window, read the counter array, compare index by index
  (same binary, so the same index is the same block). Bytes allocated in the window, from a counting `#[global_allocator]`
  (pattern: demand/alloc.rs), go by the same rule: one std call that copies or searches a whole table counts once. A plain
  `contains` over a whole list is still missed.
- **Names:** for each edit with a failing block, the test writes the growth into the counter array and dumps one `.profraw`
  of it. Then `llvm-profdata merge` and `llvm-cov export` give the file, function and line of exactly the blocks that grew.
  That is one export per failing edit, not one per window.
- **The window** is the edit's `TrackApi` call, then `settle_owed_step` until nothing is owed (as clockFollowUp.ts:113
  does), then the reads the worker makes for its patch from `take_track_changes` on (stateRows.ts:349). It closes after
  those reads, not at the answer.
- **No false alarms.** One warm-up edit first. A fixed clock and no timers, so holds and sweeps run as often at each size.
  Copies are fixed. Each size runs twice; a block whose two runs differ is reported as unstable, not
  failed. Compaction (`maybe_compact`) runs only now and then: the test forces it once, counts it, lists it with its reason.
- **The edits:** track in open ground; on from a built end; a branch off the busiest running piece; a station on built track
  and one beside a built station; a crossing over built track; a crossover between two built tracks; a flyover; a tail
  merge; a planned line and a stop on it; a stop on a running line; a busway piece; a drag; a delete. Each one's hover,
  undo and redo too. Then Construct, New line, Delete line and Copy line.

## The list and the one command
- **The command:** `node trainworld/checks/edit-size.mjs` runs `agent_cargo.py save-size` and reads its exports. It prints
  what grows, worst first (largest growth from two to four copies), and compares block counters with `checks/reach-known.json`. Every
  checks/*.mjs runs for Neon already (worker_allowlist.py:291). edit-size.mjs owns the 1.5 and the 16 and passes them in
  (`TW_SIZE_RATIO`, `TW_SIZE_FLOOR`), so 3c reuses one copy.
- **The list:** each entry has a side, file, function, the edits it grows on, and its owner task.
  - It only shrinks. A new entry fails, and an entry that no longer grows fails until it is taken out.
  - `--write` creates the file when there is none. After that it only takes out entries that no longer grow; adding one is
    a hand edit the landing's diff shows.
  - Owners on the first list: T-6565 line (crossover, flyover, merge), T-6566 and T-7231 (station on built track), T-6567
    (Construct, New line, Delete line, Copy line; 12c for the owed train work after built edits, T-6567-plan.md:17-19).
    An entry with no owner says so, and the orchestrator files a task for it at landing.
  - Autosave and load are whole on purpose and aren't in the window.
- **When it runs** (Anita, a-2026-12-20-45). Run the command by hand when Anita explicitly says planning for the next
  release has begun. This applies to the simulation and the future worker count. It never runs at landing.

## Notes

Only block counters enter the known list and decide whether the guard passes. Rust HashMap seeds vary between
processes. Even when two repeats agree within a process, allocated bytes can change on the next run. Keep measuring
and ranking byte growth to reveal whole-table clones. The first two runs agreed on all 26,172 block pairs but
reported 37 and 42 allocation increases.

## What the player will see
Nothing. No new player text and no changelog item.

## Not asked for
Nothing.

## Edit time and derived state
**Edit time ok:** test and tooling only, no game path changes. **Derived state: none** in the game; reach-known.json is
checked against a live run each time, so it can't drift quietly. **Goals:** none less true; no refusal or rollback added.
It serves P1 without making it true: T-6565, T-6566, T-7231 and T-6567 hold the rest.

## Deletes
None. `mod scans` (mod.rs:110-203) and its 20 reader files stay until the list is empty; T-6567's last landing deletes them
or says why not.

## Readers, from a search
| What | Readers (file:line) | Owner |
|---|---|---|
| `UNKEYED` | track-rules.mjs:170 (`unnamedNewTests`), called at gates.mjs:188; track-rules.test.mjs:35 | track-rules.mjs |
| trackWriteGate's util.rs exception | gates.mjs:155, run at gates.mjs:230 | gates.mjs (unchanged) |
| agent_cargo.py's commands | agent_cargo.py:1505 (`main`); worker_main_refusal :474-489 lets a new command through | agent_cargo.py |
| `test_util` | wasm.rs:755; many tests, none changed | wasm/tests/util.rs |
| `checks/reach-known.json` (new) | edit-size.mjs; notes/T-6567-plan.md:16, :151 | edit-size.mjs |

## Done command and tests
- **Step 0 (opens T-6558, 15 min, right after `agent_cargo.py save-size`, since workers can't pass coverage flags to raw
  cargo):** a first `mod count` that only resets the counters, reads the array and dumps a `.profraw` that `llvm-cov export`
  names, on this machine's toolchain. If any part fails, stop and report; the copied saves still serve 3c.
- **3a:** a test in save_size_tests.rs, `#[ignore]` like the other real-save tests (mend_tests.rs:777), that the x2 and x4
  copies load with the same running and broken lines per copy as x1. `agent_cargo.py test save_size --ignored`,
  `agent_cargo.py test`, `node trainworld/checks/gates.mjs --change tooling`.
- **T-6558:**
  - A scan put in on purpose fails, then is taken out: a loop over every piece, and a clone of a whole table. A sorted
    lookup called a thousand times passes.
  - The first list is in the report, worst first. **Stop rule:** it must hold `kept::lines_moved` (kept.rs:1005, every edit),
    the crossings loop and sort in `derive_with` (derive.rs:275-305, every derive), `Frozen::capture` (impact.rs:37, edits
    through reroute.rs:172), and `line_rates_all` (history.rs:1057, built edits and Construct through `commit_recorded`
    :669-675). A missing one means the guard is blind there, unless ARCHIVE.md shows a landing since 12-20 removed it:
    stop and say so.
  - Commands: `node trainworld/checks/edit-size.mjs --write` once, then `node trainworld/checks/edit-size.mjs`;
    `agent_cargo.py test`; `python trainworld/tools/checks_index.py`; `node trainworld/checks/gates.mjs --change tooling`.
- **Budget:** "Trip figures, sim" without `--full`, no figure diff (nothing in the game changes). No benchmarks.

## Production files
- **3a:** trainworld/sim/src/track/wasm/tests/util.rs#copied_city, trainworld/sim/src/track/wasm/tests/save_size_tests.rs#*
  (new: the loading test), trainworld/sim/src/track/wasm/tests.rs (its mod line), trainworld/checks/track-rules.mjs#UNKEYED
- **T-6558:** trainworld/sim/src/track/wasm/tests/save_size_tests.rs#count (the `#[cfg(tw_save_size)]` part),
  trainworld/sim/Cargo.toml ([lints.rust] check-cfg), trainworld/tools/agent_cargo.py#main#save_size,
  trainworld/checks/edit-size.mjs#* (new), trainworld/checks/reach-known.json (new),
  trainworld/checks/INDEX.md (generated), trainworld/docs/code-map.md
- **3c:** trainworld/checks/edit-size.mjs#worker: V8 precise coverage of the worker's rows and patch code
  against the WASM model, as incremental-state-rows.mjs runs it, on the cached copies, plus the byte lengths returned and
  posted, by the same rule, and reach-known.json's worker entries

## Estimate and builder
Similar finished work (notes/agent-tokens.jsonl, landings.jsonl): T-6564 was 271 lines in 52 min, T-6562 162 lines in 56,
T-6556 307 lines in 21 (all Astra). Gemini Neon builds all three (track work).
- **3a** "The copied NYC at two and four sizes" (about 280 lines): **55 min**.
- **T-6558** (about 400 lines with step 0, new tooling): **85 min**. {after: 3a}
- **3c** "The guard counts the worker too" (about 200 lines): **55 min**. {after: T-6558}

VERDICT: simplest
