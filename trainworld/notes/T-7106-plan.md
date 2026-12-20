# T-7106 plan: spare time stands where no other line turns (the Y terminus holds)

**Call made mid-build, 12-20 06:53 (orchestrator, to t7106):** Review findings: artifacts/trainworld/review/t7106-code-review.md. Call made mid-build (orchestrator 6) on its PLAN CHANGE: the seed is final only where that unshared end can hold it, close stand plus spare within turn_places(end) x headway; where it can't, the line's share is searched as on master. So the invariant reads: a headway line with exactly one unshared end stands its spare there when that end's turning places can hold it. Finding 1: rebuild the test on the uneven t2980 scene the review describes (M a through station with a Terminal and track on to X, Br a dead end without one, T with a Terminal, trains from the round trip at 300 s as set_auto_headway does), and show it FAILS on master first (the 4-train line's split not 1.0, or more trains standing at T than turn_places(T)); also assert trains standing at the far end stay within its turn_places. If no Rust scene fails on master in 2 runs, stop and report the scene and its figures. Then the fix, the full agent_cargo.py test (trains_take_even_turns_at_a_merge must pass unchanged), wasm, the t2980 check, gates --change fix, changelog item, and report.

**Call made mid-build, 12-20 07:39 (orchestrator, answering t7106's question 1):** Option 3: stop here. A penalty in the share search changes a rule the plan doesn't name, and this would be the third change to the approach, so it goes to a design round first, not into this run. Write what you found in notes/T-7106.md under a new heading "## Where the seed can't fit (t2980)": the scene (A T-Br bumped to 4 trains, B T-M at 3, Br with turn_places 1, T with 2), close stand plus spare about 470 s against Br's 300 s, which splits fit both ends (0.25-0.375) and that 0 and 1 don't, and the check's figures (16 of 23 held, mean 40 s, pairsAtT 867, same as master). Keep the tree as it is (no new code), run nothing more, and report with Fate: left: where spare stands when no single end can hold it. Question: "t2980-terminus.mjs still fails headway 5 min identically to master (16 of 23 held, mean 40 s, pairsAtT 867) because in t2980 setHeadway runs on A (T-Br) then B (T-M): settle switching keeps B at 3 trains and bumps A to 4 trains, and Br has no Terminal (turn_places(Br)=1), so close_stand+spare (~470 s) > 1*300 s, making seed_fits false and falling back to master search which dumps spare on T. Neither split=0 (overflows T) nor split=1 (overflows Br) fits both ends; split 0.25-0.375 fits both (Br <=300 s, T <=600 s). Options: (1) add a turning-place overflow penalty in place_pass share search whe"

**Call made mid-build, 12-20 08:04 (orchestrator, to t7106):** Design round 1 is at the top of trainworld/notes/T-7106-plan.md (committed on master; rebase your tree with node trainworld/checks/agent-tree.mjs rebase t7106 first if you need it, resolving with agent-tree.mjs continue t7106). It replaces seed_fits with one rule: each end's room is its places (end_places, less one per other line's train turning there) times headway, minus turnaround, end wait and the 60 s margin, and a line's spare is split by the share nearest its preferred one among those leaving the least spare beyond those rooms. Fix the three small gaps its check lists (trainworld/notes/T-7106-check2.md). Build it on your tree, keeping what still holds (seed_share as the preference, place seeding others first, the t2980 deletions). Then the full agent_cargo.py test (trains_take_even_turns_at_a_merge must pass unchanged), wasm, node trainworld/checks/t2980-terminus.mjs, gates --change fix, and update the changelog item if its wording no longer fits. For the full run: fix your own code and test setup and carry on; ask (question.py) before you change any test's expected result, loosen or skip a check, or change a rule. Report with Fate.

**Call made mid-build, 12-20 08:12 (orchestrator, to t7106):** The watch saw three agent_cargo.py test t7106 runs in a row without a pass. Before the next run, write in notes/T-7106.md under "## Before rerun 1" which test fails, what it expected and got, and what you change. If the same test fails for the same reason after that change, stop and report it with your read of whether the test or the code is wrong; don't try further variations.

**Call made mid-build, 12-20 08:29 (orchestrator, answering t7106's question 1):** Option 1: stop now. Write the t2980 figures beside master's in notes/T-7106.md (17 of 21 held, mean 72 s, pairsAtT 1033 against 16 of 23, 40 s, 868) with the Rust scene figures, keep the tree as it is, and report with Fate: left: the t2980 headway check is worse than master under Design round 1. A diagnosis on another model takes it from there. Question: "Design round 1 + Check2 passed all 31 Rust tests (Scene A: hw=[300,300] spares=[224.5,4.9] splits=[0.733,1.0] end_places A=[1,2] B=[2,2] peak_T=2; Scene B: spare=155.2 split=0.387 peak_dead=1; trains_take_even_turns_at_a_merge unchanged), and wasm built. However t2980-terminus.mjs failed headway 5 min worse than master: 17 of 21 held, mean 72 s, pairsAtT 1033 (master: 16 of 23, mean 40 s, pairsAtT 868). Stop rule asks to rerun once with PLACE_LOG=1 and report, but PowerShell 5.1 cannot set PLACE_LOG=1 without command chaining (which is refused). Should I (1) stop now and report Fate: left with"

**Call made mid-build, 12-20 09:49 (orchestrator, to t7106):** Design round 2 is planned and checked: trainworld/notes/T-7106-plan-r2.md (on master; read it there). Rebase first (node trainworld/checks/agent-tree.mjs rebase t7106; resolve, then agent-tree.mjs continue t7106), keep round 1's code, build round 2 as the plan says, then run agent_cargo.py test --demand, agent_cargo.py wasm, one t2980 run, gates --change fix, and report Fate: done. Ask before you change a test's expected result (express_behind_local_takes_about_its_time is the likely one), loosen a check or change a rule.

**Call made mid-build, 12-20 10:16 (orchestrator, answering t7106's question 1):** (A), with one change to the express test: don't just expect 2. Keep its check that the following-loss hold is what it was before (same at and span), and add a check for the new outbound section delay as its own spread hold. Start the crawl past platform_clear + CLEAR_OUT_M as you say, since that is where the app frees the place. Then run the full demand suite, wasm, one t2980 run and gates, and report with both test changes listed (old expected -> new) and why. Question: "Design round 2 passed 68/70 tests in agent_cargo.py test --demand (including trains_take_even_turns_at_a_merge and count_lines_at_a_merge_run_in_step). Two failures per stop rules: (1) express_behind_local_takes_about_its_time (capacity/tests.rs:838) expected 1 spread hold, got 2: (163, 1207, 18837) following loss + (283, 4, 18717) outbound section delay. (2) t7106_spare_stands_where_its_ends_have_room (a) got peak_T=3 > 2 with dep0=[0.0, 0.0], dur0=[458.4, 375.6] exact: A stand_T=240.0s, clear_s=463m (plat=200, throat=263), clear_t=38.3s, held/hw=308.3s, crawl_v=9.39m/s; B stand_T=180.0s, cle"

**Call made mid-build, 12-20 10:22 (orchestrator, answering t7106's question 2):** Orchestrator 10: take option (1). t7106_spare_stands_where_its_ends_have_room is this task's own new test, and the 0.6 s is real braking before the clear point, the same slop plan-r2 line 140 already names (61.2 vs 60 s). Widen that test's touch tolerance from 1 s to 2 s with a one-line comment giving that reason. Do not add the 100 m clearance in capacity.rs: an invented distance in production code just to fit a test. Leave every older test's expected result as it is. Then carry on: demand suite, wasm, t2980, gates, report. Question: "express_behind_local_takes_about_its_time now PASSES (69/70 passed). In t7106_spare_stands_where_its_ends_have_room, A held/hw dropped from 308.3 s to 301.2 s (stand_T=240.0s, clear_s=463m, clear_t=31.2s, dep0=0, dur0 exact), missing the 1.0 s touch tolerance by 0.2 s (peak_T=3). Why: free acceleration from 0 to 463 m takes ~30.6 s (300.6 s total, which fits inside the 1.0 s touch tolerance), and braking into start=483 m adds ~0.6 s before 463 m. Options: (1) widen (a) touch tolerance from 1 s to 2 s (reflecting the 61.2 s vs 60 s TERMINUS_MARGIN_S gap noted in plan-r2 line 140); (2) add ~100 "

**Call made mid-build, 12-20 11:05 (orchestrator, to t7106):** Orchestrator 10: landing refused: the full Rust suite on your tree rebased onto master fails 1 test, track::move_train::tests::a_train_with_hours_of_slack_moves_hours (move_train/tests.rs:410, lo -3323 below base; lo_why Arrives node 0). Log: artifacts/trainworld/finish-t7106-20261220T155936.log lines 400-412. Your run only covered the demand suites. Rebase first (node trainworld/checks/agent-tree.mjs rebase t7106), then find whether your stand_at / end_room change causes it (it likely does: a train's first-stop timing moved), fix your code, run agent_cargo.py test --full, t2980-terminus.mjs, gates.mjs --change fix, and report. Ask (question.py) before changing that test's expected result.

**Call made mid-build, 12-20 11:06 (orchestrator, answering t7106's question 1):** Orchestrator 10: (1), setup only, every assert unchanged; say so in the report. Don't touch spacing.rs's split rule. The stale split a lone line keeps after its partner is deleted is a real fault that exists on master, separate from T-7106: write two lines on it in notes/T-7106.md (where split is stored, what should refresh it), and I file it as its own task. Question: "Found why a_train_with_hours_of_slack_moves_hours (move_train/tests.rs:410) fails: corridor(3) builds h (nodes 0..5) and c (nodes 1..3). Design round 2 moves c outbound section 1->2 at from entry-hb to start (+483m), shifting c meeting time with h slightly so place_pass picks split[h]=0.75 instead of <=0.625. Then the test deletes c and sets h to 0.25 tph (4h headway, ~13200s spare). Alone, h keeps its stale split=0.75 (same as master), giving 0.25*spare=3383s < 3600s at node 0, so run 1 links to run 0 instead of leaving service (lo=-3323s, lo_why=Arrives instead of Close). Options: (1) change"

**Call made before build, Orchestrator 6, 12-20:** delete t2980's kind-14 turning-dot and M-siding expectations (features
removed by T-3107/T-3053); old saves are not re-seeded on load (they pick the fix up at the line's next edit).

## Design round 1 (12-20)

Third change to the approach, so a design round (Opus, read-only). **Replaces** below: "Simplest model and invariant",
"What the player will see", "Edit time and derived state", "Production files", "Done command, fixture, budget", and in
"Changes" the spacing.rs, docs, DECISIONS and changelog items; also the 06:53 call's invariant (seed final only where the
unshared end holds close stand plus spare: `seed_fits`). **Still holds:** the diagnosis, the t2980 check edits (kind-14
and M-siding deletes, approved), `seed_share` as extracted in the tree, and check item 5 (`place` seeds the other lines
before the first pass). Advisor not called (trainworld rule: only when a brief asks). Tree t7106 is the base.

**The shape of the problem.** A headway line's spare time S (under one headway) has to stand at its ends, and where it
stands it holds a turning place. The guard holds the next arrival short of the crossover while all of an end's places are
taken (app/src/map/terminalBays.ts:406-409, trainGuard.ts:1148). Nothing in the timetable bounds that: `place_pass` picks
the share by spacing at track, platforms and junctions, and the capacity's turning resource counts only the turnaround
(capacity.rs:728). One fault, three faces:
1. a branch into a shared terminus stands S at the terminus (this task, t2980 on master);
2. the branch's own end can't hold all of S (the review's finding 2: Br without a Terminal);
3. a line alone with a Terminal at one end and a dead end without one at the other keeps split 0.5 for ever (no meetings,
   so `place_pass` skips it, spacing.rs:319 master) and queues at the dead end on short headways.

Correction to the worker's figures: with the 60 s turn margin the capacity uses (`TERMINUS_MARGIN_S`, params.rs:599), no
share fits t2980's two ends. Br (one place) has room for 300 - 180 - 60 = 60 s of spare, T (two places, one used by B)
another 60 s, and A has about 290 s. The "0.25-0.375 fits both" window left the margin out.

**Model, one rule.** Each end of a headway line has room for so much spare per train:
- `room(end) = (places - others) x headway - (turnaround + end_wait + 60 s)`, at least 0.
- `places` is `LineSvc::end_places` (service.rs:587): 2 where the turn spreads over a Terminal's platforms, else 1, the
  count the guard draws (terminalBays.ts:290-297, kinds 1 and 3). Not `turn_places`: that counts a Terminal's platform
  tracks even where the line's turn doesn't spread, and pools every approach.
- `others`: for each other running rail line turning at that station from the same end track (the guard's group, and
  `seed_share`'s own test of "shared"), ceil((its stand there + 60 s) / its headway). Whole places, so it holds whatever
  the phases are (they are picked for J, not for T).
- Share x at the last stop stands x·S there and (1 - x)·S at the first stop. hi = min(1, room(last)/S),
  lo = max(0, 1 - room(first)/S). The range [min(lo, hi), max(lo, hi)] is the shares that stand the least spare beyond
  the rooms: all shares that fit both ends when any does, else the least-overflow ones.
- **Rule: a line's share is the one in that range nearest its preferred share: all at its unshared end where
  `seed_share` gives one, else where it stands now.** A line with an unshared end keeps it (never searched); any other
  line's share is searched with the phase over the 9 grid shares inside the range, plus its own.

What that gives:
- Fits: a branch stands everything at its own end when that end has room (T-2972's even turns kept), else fills its end
  and stands the rest at the shared end, within that end's room.
- Fits nowhere: for a branch, the nearest least-overflow share fills the shared end to its places and leaves the rest at
  its own end, so only its own trains wait, as at any dead end without a Terminal (T-2986). The game does nothing more;
  a Terminal there clears it. No rule a player reasons about changes, so nothing goes to Anita.
- A line alone, or with both ends shared: within the range from where it stood (faces 3 and the both-shared lines).
- Invariant: no train waits for a place because of another line's spare; where any share fits, no end has more trains
  standing than its places. The lie (DECISIONS): another line takes a whole place for the count even if it turns rarely.

**Why nothing simpler.**
- Seed final (the first plan): overflows its own end even where the shared end has room (spare 100 s at 300 s, Br at one
  place: a 40 s queue at Br every train, where 0.6 fits both), and leaves face 3.
- `seed_fits` (built): falls back to the blind search, which put A's spare at T; t2980 identical to master.
- A turning-place term in `crowding` (the worker's option): a weight traded against `MERGE_FIRST`, so near-ties still
  overflow; more code; lines with no meetings never reach it.
- Spare counted in the capacity's turning resource: spare comes from the round trip the capacity's delays set, so it is
  circular, and fleets and figures move.
- Storing the range: it moves with neighbours' splits, end places and end waits, so it would need repair after their
  edits. Working it out at each placing is a few reads.

**trains_take_even_turns_at_a_merge and count lines: unchanged.** Every end in the merge test has a Terminal
(`terminals_at_dead_ends`, which lays its X scissors, so `end_places` 2): each branch end holds 2 x headway - 240 s (720 s
at 480 s, 600 s at 420 s), more than any spare, so hi = 1 and x = 1 as now. Count lines have no spare and are skipped as
now; paced count lines (T-2973) have about 1 s. Risk: a branch end there with `end_places` 1 would give one headway
- 240 s of room and could pull x below 1 (stop rule).

**Edit time.** Per placed line and worked slot: its two end tracks' other lines (the scan `seed_share` already makes) and
their stands. No new pass over the network. Lines with an unshared end try 1 share, the others at most 9 as now. `place`
places the same lines as now; every line turning at the same terminus already meets the edited ones there (they share
its turning resource), so it is among `others`.

**Derived state.** None new. `line_split` stays the one stored value (saved, undo history as now); rooms are worked out
at each placing from end places, stands and splits as they stand, never stored. Old saves keep their splits until a line
is next placed (12-20 call).

**What the player will see.**
- A Y like t2980 on five-minute service: no train waits outside the shared terminus for a platform. The branch's trains
  stand their spare minutes at its own end; where that is a dead end without a Terminal that can't hold them, that line's
  trains queue there, and a Terminal there clears it.
- A line on its own with a Terminal at one end only: its spare minutes move to the Terminal end, so trains stop queueing
  at the other end on short headways.
- Departures back from line ends move by up to the spare (under a headway) at a line's next edit. Rides and trip figures
  don't move (waits are by headway). No control, text, price, capacity figure, fleet or route changes.

**Changes** (on the tree as it stands):
- spacing.rs
  - new `end_room(net, svc, split, l, r, lev)` and `share_range(net, svc, split, l, lev, spare) -> (f64, f64)`, as in the
    model. `split` is the working vector `place` holds: `net.line_split` is taken out while placing (world/load.rs:559).
    End node: `runs[r].nodes.last()`, as capacity.rs:687; end track: the `path_edge` `seed_share` reads. One helper for "the
    other running rail lines on an end's track", read by `seed_share` and `end_room`.
  - `seed_split`: every headway line with spare of 1 s or more, slot not nudged or moved (as now): x = preferred share
    clamped to the range; true when a slot moved. Runs for lines without a seed too.
  - `place_pass`: `fixed_share` goes; shares = [xs] where `seed_share` is some or spare is under 1 s, else the `SPLITS`
    grid inside `share_range` plus xs.
  - `place`: as in the tree. Module header and `place` comment: spare stands within its ends' room, nearest the
    unshared end.
  - delete `seed_fits`.
- timing.rs: `slot_stand` (:537) calls a twin `stand_at(net, svc, l, r, lev, share)` that `end_room` calls with the
  working split: one formula for a stand at an end. This adds one more place that adds `end_wait` to a stand: name it in
  the report for T-7202's fold.
- docs/track-and-service.md "Where the spare time stands": rewrite the tree's sentences to this rule (rooms with the 60 s
  margin, nearest the unshared end, least overflow kept at the line's own end); the rest of the paragraph stays.
- DECISIONS.md (timetables), one line: a headway line's spare stands only where its ends have places for it, its own end
  first; what neither end holds waits at its own end, so only its trains wait. The lie: whole places per other line.
- Changelog t7106-1, reworded (`tools/changelog.py`, area and `--fix` as now): "Trains on a headway line no longer
  queue outside a terminus it shares with another line: they wait out their spare minutes where the line's ends have
  free platforms."

**Readers** (grep; master 5043fd3cd, tree t7106 where marked):
- Changed: spacing.rs (tree) `seed_share` :187, `seed_fits` :200 (deleted), `seed_split` :210 (called :138, :161),
  `place` :133-176, `place_pass` :226 (`seed` :301, `fixed_share` and `shares` :377-378), test :745-; timing.rs
  `slot_stand` :537 (callers :546, :703, timing/tests.rs:583).
- Newly read: `LineSvc::end_places` service.rs:587 (`EndTurn::places` net/turn_end.rs:109; other readers service.rs:1021,
  :1299, :1322, service/tripkey.rs:103); `LineSvc::end_wait` service.rs:240; `Network::lines_on_edge` net/store.rs:1008;
  `TERMINUS_MARGIN_S` params.rs:599 (capacity.rs:728); `LineSvc::close_stand` service.rs:564; `Service::spare`
  service/lattice.rs:478.
- `line_split`, value moves, meaning unchanged: service/lattice.rs:617, :635; timing.rs:228, :538; boarding.rs:740;
  save/blocks/early.rs:431, :459, :1176, :1266-1268; save/blocks/mid.rs:114-115, :146, :153; world/load.rs:559-562,
  :586-631; world/history.rs:97-101, :990, :1032; wasm/mend.rs:40, :47; net/service.rs:109, :112, :460, :468.
- Placing: world/load.rs:557 `place_departures` (callers load.rs:208, :612; history.rs:1597 with `direct` :1593).
- Tests reading splits: spacing.rs merge test :445, :507, :627 (master); overtake/tests.rs:433 (message only);
  timing/tests.rs:626 (set by hand); wasm/stop_edit_tests.rs:49 (equal across an edit).
- App, reading the outcome, unchanged: terminalBays.ts:364 `assignBays`; trainGuard.ts:1148 `holdForPlaces`;
  workers/clockDemand.ts:267, :269; workers/clockBays.ts:169.

**Tests.** A train counts as standing at an end from 30 s before it arrives to 30 s after it leaves (the 60 s margin),
09:00-10:00, ends touching within 1 s not counted as overlapping.
1. spacing.rs `t7106_spare_stands_where_its_ends_have_room`, replacing the tree's test.
   - Scene A, t2980 as the check lays it: T and M with a Terminal (M a through station, track on to X), Br a dead end
     without one; A = T-Br, B = T-M, each from its round trip at 300 s (`auto_trains`, as `set_auto_headway`). Printed
     precondition: both at 300 s, A's spare at least 150 s, B's under 30 s, `end_places` T 2 and Br 1. Move Br or M at
     most twice, else stop and report the figures. Must show: (a) never more of A's and B's trains standing at T than
     `end_places(T)`; (b) A's trains hold T for a whole headway within 1 s each, so the rest, S - 120 s, waits at Br
     (the least overflow, all at its own end).
   - Then a Terminal at Br by `set_station_upgrade` (the player's edit): (c) A's trains stand only their turnaround at T,
     within 1 s, and neither T nor Br has more trains standing than its places.
   - Scene B: a line alone, a Terminal at one end, a dead end without one at the other, 300 s, spare over 120 s: (d) never
     two trains standing at the dead end.
   - Run it on master's production code first and say which asserts fail. (d) must fail there (split 0.5). If (a)
     passes on master, the t2980 check is its before-and-after evidence (master: 16 of 23 held, mean 40 s).
2. `trains_take_even_turns_at_a_merge` passes unchanged.
3. Full `agent_cargo.py test`: no other test's expected result changes.
4. `agent_cargo.py wasm`, then `t2980-terminus.mjs`: headway 5 min within its held expectation at T (at most 25% of
   arrivals or mean 20 s); the count samples as before.
5. `gates.mjs --change fix`.

**Stop rules.**
- The merge test fails: stop; report `end_places` and the rooms at its T, M and Br, and the splits. Don't switch to
  `turn_places`.
- Any other test's expected result changes (overtake, timing, stop_edit): stop and ask with the test, expected and got.
- (c) fails because the upgrade edit doesn't place A again: stop and report (lines whose end places change would join
  `direct`, history.rs:1593).
- t2980 over its limit: rerun once with `PLACE_LOG=1`; report the place log and scene A's printed rooms and splits.
  Never loosen.

**Production files.**
- trainworld/sim/src/track/spacing.rs#end_room#share_range#seed_share#seed_split#place_pass#place#tests
- trainworld/sim/src/track/timing.rs#slot_stand#stand_at
- trainworld/checks/t2980-terminus.mjs (as in the tree)
- trainworld/docs/track-and-service.md
- trainworld/DECISIONS.md
- trainworld/changelog/next.json (through tools/changelog.py)
- Overlap: t7192 edits `place_pass`'s `base` closure near `shares` and gives count lines `end_wait`, which `end_room`
  reads. Land one, then rebase the other.

**Budget and estimate.** "Trip figures, sim": Rust tests without `--full` (departures move; routes and capacity don't),
one t2980 run (about 10 min). About 45-60 min, Neon resuming t7106 in its tree (its own two runs today).

**Not asked for (ideas).**
- The capacity dot at a line end counts only turnarounds, so Br reads 80% while A's trains queue there. A task only if a
  player meets it.
- A Terminal with 3 or more platforms: the capacity pools them all (`turn_places`), the guard draws 2 per approach
  (`end_places`). This rule follows the guard.

VERDICT: simplest

Revised 12-20 after Neon's check (notes/T-7106-check.md): item 5, `place` seeds the other lines before the first pass.

Written 12-20 against master 6526d3297. Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`.
Nothing was run: the diagnosis is from the code and the two saved runs of the check
(`artifacts/trainworld/t2980-terminus.json`, 11-29, old fixture; `artifacts/trainworld/scratch/t7105/t2980-terminus.json`, 12-19, T-7105's).

**Said plainly, before anything else.**
- **The cause is regulation, not placement.** END_PAD's 3 m only nudged a round trip over a whole headway (below).
- **Two of the four old T-3231 expectations are deleted, not met.** They check things the game no longer has: the
  one-platform turning dot (kind 14, never made since T-3107, her 11-10 call) and trains drawn in M's sidings (gone since
  T-3053 and T-3107; `tripAt` returns `ex: 0` always, networkEval.ts:309). The one-platform behaviour stays checked by two
  expectations in the same sample. The orchestrator approved this (call at the top).
- Goals: none made less true. No refusal, rollback or undone edit added. Track rules: 0 rows added, 0 removed (spare time
  is timetabling, docs/track-and-service.md, not track-rules.md).

## Diagnosis
- **Same scene, two services.** Count 3+3 on the player-laid Y holds 0 of 22 arrivals; five-minute headway holds 16 of 23
  (mean 40 s). Placement is identical in both samples, so END_PAD's geometry (hold point, platform end) does not by itself
  make holds.
- **Trains drawn per frame.** Headway: 23,535 / 3,364 = 7.0 now against 15,348 / 2,564 = 6.0 on 11-29; count is 6.0 both
  times. So at 300 s one line now runs 4 trains, not 3: its round trip crossed 900 s. These branches sit on that edge
  (spacing.rs test `count_lines_at_a_merge_run_in_step`: 5.1 and 6.0 km branches give 301-302 s for 3 trains). The 4-train
  line has spare time of 1,200 s minus its round trip, about 220-300 s. END_PAD and the player-laid track moved the
  round trip by seconds; that is all placement did.
- **Pairs standing at T at once:** 868 now against 333 on 11-29, with about the same arrivals. Trains stand much longer at T.
- **Why they stand at T.** A headway line stands its spare time split between its ends: `split` at its last stop, the rest
  at its first (lattice.rs:615 `off_at`; timing.rs:537 `slot_stand`). `seed_split` (spacing.rs:183) puts all of it at the end
  no other line shares, here Br and M. But `place_pass` then tries every share from 0 to 1 for every phase
  (spacing.rs:355-366) and keeps whatever spaces trains best at the shared track, platforms and junctions (`crowding`).
  The turning places at T are not one of those meetings (spacing.rs:222 lists Section, SingleTrack, Platform, Junction).
  With spare near a whole headway, share 0 and share 1 move the return departures by almost a whole headway, which
  `crowding` cannot tell apart, so the search can land spare at T. The turning resource counts only the turnaround
  (capacity.rs:728, `pooled_turn_s`). So nothing in the timetable sees that a 180 s turnaround plus about 290 s of spare
  (470 s) at 300 s keeps the line's own last train on one of T's two places when the next arrives, and the other line's
  train is held. The guard then holds arrivals short of the crossover until a place clears (trainGuard.ts `holdForPlaces`).
  That gives about 30-50 s each, the mean seen.
- **Not proven by a run:** the 4-train line's split. Step 1 below shows it in a Rust test before the fix. If the check still
  fails after the fix, the stop rule's one run with `PLACE_LOG=1` shows whose holds they are.

## Simplest model and invariant (replaced by Design round 1)
- **Invariant: a headway line with exactly one end that no other line shares stands all its spare time at that end.**
  `seed_split`'s answer is final. Only a line whose ends are both shared, or neither is, has its share searched with the phase.
- Why that is enough: with spare at both branch ends, each line stands only its turnaround at T, and the phase alone
  spaces both directions at J evenly. Inbound at J is the phase minus the trunk run and T's turnaround, the same for
  both lines. That was T-2972's own reason for the seed ("two branches into one terminus leave it in the order they come
  back"). The share search only adds near-ties that cost T a place.
- Nothing simpler: changing the check's headway hides a fault a player meets (a Y on five-minute service queueing outside
  the terminus). Counting spare in the turning resource changes capacity, fleets and figures. A terminus term in
  `crowding` is more code for the same answer here, and it is kept as an idea below.
- One owner: the "which end is unshared" test moves into one function that both the seed and the search read.

## Changes (spacing.rs, docs, DECISIONS, changelog items replaced by Design round 1)
- **spacing.rs**
  - New `seed_share(net, svc, l) -> Option<f32>`: today's `want` match in `seed_split` (1.0, 0.0, or none).
  - `seed_split` reads `seed_share` instead of its own match.
  - `place_pass`: where `seed_share` is some for the line, `shares` is the current share alone. The phase search is unchanged.
  - `place` (check item 5): find `others` and run `seed_split` on them, adding any moved line to `moved`, *before* the
    first `place_pass(lines)`. Neither depends on `phase` or `split`. Today the seed runs after that pass. With shares
    fixed, the `split_only` pass then moves nothing, so `lines` would never be placed again, and a line added beside one
    that ran alone (split 0.5) would stay placed against the old split (off at J by half its spare). The `split_only`
    pass and the re-run of `lines` after it stay as they are.
  - Doc comments: the module header and `place` ("placed with the phase", "both stand theirs at the far ends") say the
    seed is final where it applies.
  - Test `t7106_spare_stands_at_the_unshared_end`, built like `trains_take_even_turns_at_a_merge` (same file): T, J, M,
    Br as node stations, `terminals_at_dead_ends`, two `Op::AutoTrains` lines at 300 s, placed as the check places them
    (M 6 km, Br 5 km out and 1.5 km up). It must show:
    - its precondition: one line's spare at 300 s is at least half a headway (printed). If not, move Br or M at most
      twice, then stop and report the spare figures;
    - each line's split equals its `seed_share`, with the second line added after the first already runs alone (the order
      check item 5 names), and both lines' trains take even turns at J (same measure as `trains_take_even_turns_at_a_merge`);
    - from `svc.trips` over 09:00-10:00, counting each run-1 trip from its arrival at T to its train's next departure,
      no moment has more trains standing at T than `turn_places(T)`.
    Run it on master first and say whether it fails, and which assert.
- **trainworld/checks/t2980-terminus.mjs**
  - Delete the kind-14 assert (the one-platform sample) and the "no longer kind 14" assert (with a terminal). Keep printing
    the dots.
  - Delete the siding measure (`sidingFrames`, the `ex` column) and its two expects, and the M shot search (`shoot('M')`).
  - The header comment loses kind 14, the sidings and the `t2986-terminal-*` shots.
  - Every other expectation and input is unchanged.
- **trainworld/docs/track-and-service.md**, "Where the spare time stands" (around T-2972): it stands at the end the line
  does not share, and stays there. The 9 shares with each phase apply only where both ends or neither are shared.
- **trainworld/DECISIONS.md** (timetables): one line. Spare stays at the unshared end even where another share spaces
  trains a little more evenly, because a stand at a shared terminus holds its turning places, which the spacing doesn't see.
- **Changelog:** one item, area timetables, `--fix`. "Trains on a headway line that shares its first station with another
  line no longer wait outside that station for a free platform." (The Neon pass styles it.)

## Readers, from a search
- **`seed_split`** (owner: spacing.rs): spacing.rs:135, :158 (moves before :137); defined :183.
- **`shares`** (local to `place_pass`): spacing.rs:355, read :360.
- **`line_split`**: its meaning is unchanged, only which share gets chosen. Owner: `spacing::place` through
  `TrackWorld::place_departures` (world/load.rs:557).
  - lattice.rs:617, :635; timing.rs:228, :538; boarding.rs:740.
  - save/blocks/early.rs:431, :459, :1176, :1266-1268; save/blocks/mid.rs:114-115, :146.
  - world/load.rs:559-616 (weekends go through the same `place`); world/history.rs:97-101, :990, :1032; wasm/mend.rs:40, :47.
  - Tests: overtake/tests.rs:433 (both ends shared, unaffected), timing/tests.rs:626 (sets it by hand), wasm/stop_edit_tests.rs:49, spacing.rs:485-497, :683, :695.
- **`tripAt` `ex`** (owner: app/src/map/networkEval.ts): :309 (always 0), :397; t2980-terminus.mjs:113, :269 (both deleted here).
- **`sidingFrames`, `terminiAtT` kinds:** t2980-terminus.mjs only (:139, :153, :246; :175-180, :229-231).

## Deletes
- t2980-terminus.mjs: the kind-14 asserts (2), `sidingFrames` and its expects (2), the `ex` column, `shoot('M')` and its shots.
- spacing.rs: the `want` match inside `seed_split` (moved into `seed_share`).

## What the player will see (replaced by Design round 1)
On a headway line that shares its first station with another line (a branch into a shared terminus), trains stand their
spare minutes at the branch's own far end, and no longer queue outside the shared station for a platform. Departures
back from the far end can move by up to a headway. It takes effect when the line is next edited or placed; saves keep
their stored timetables until then. Count lines and lines sharing both ends or neither are unchanged.

## Not asked for
- Decided (Orchestrator 6, 12-20): old saves are not re-seeded on load; a line picks the fix up at its next edit.
- (Idea, internal.) Lines with both ends shared still have their share searched and can stand spare at a shared terminus.
  A turning-place term in `crowding` would cover them; worth a task only once a save shows it.
- (Idea, internal.) `ex: 0` in `tripAt` is dead (networkEval.ts:309, :397). Fold it into the next app task there.
- (Idea, internal.) T-7192 (tree t7192) gives count lines `end_wait`, whole headways stood at an end. That is the same kind of
  stand, and it is just as blind to T's places.

## Edit time and derived state (replaced by Design round 1)
- Edit time: better if anything. `place` runs per edit as before and tries 1 share instead of 9 for seeded lines. No new scan.
- Derived state: none new. `line_split` is stored and saved as before.

## Production files (replaced by Design round 1)
- trainworld/sim/src/track/spacing.rs#seed_share#seed_split#place_pass#place#tests
- trainworld/checks/t2980-terminus.mjs (header, `measure`, the T-2986 kind checks, the shots)
- trainworld/docs/track-and-service.md
- trainworld/DECISIONS.md
- Overlap: t7192 plans an edit in `place_pass` at spacing.rs:292 (the `base` closure), a few lines from `shares`. Land one, then rebase the other.

## Done command, fixture, budget (replaced by Design round 1)
- In order:
  1. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7106` on master code (expected to fail)
  2. the fix
  3. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
  4. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
  5. `node trainworld/checks/t2980-terminus.mjs http://localhost:<port>/`
  6. `node trainworld/checks/gates.mjs --change fix`
- **Stop rules.**
  - `trains_take_even_turns_at_a_merge` must pass unchanged; if it fails, stop and report.
  - In step 5, the headway sample must pass its held expectation (master: 16 of 23, mean 40 s). If it does not, revert
    spacing.rs, rerun once with `PLACE_LOG=1`, and report the place log and the test's printed splits. Never loosen it.
- Fixture: spacing.rs `trains_take_even_turns_at_a_merge` (same module's `node`, `edge`, `station`, `line`,
  `terminals_at_dead_ends`).
- Budget: "Trip figures, sim" (Rust tests, without `--full`: no routes or capacity move) plus the one t2980 run, about
  10 min of game checks. The orchestrator's NYC figure diff at landing per the table; departures move, rides should not
  (waits are by headway).

## Estimate and builder
- About 45-60 min, Gemini Neon (sim plus a check: docs/orchestrator.md). Similar: T-7197's Neon runs (14 and 29 min, sim
  fix and test), T-7105's check rewrite (17 min, Astra), plus a WASM build and the 10-minute check run.

VERDICT: simplest
