# T-7106 plan, design round 2: no capacity hold stands on a turning place

Written 12-20 by r7106 (read-only, Opus) against master 9616033eb and tree t7106 as Design round 1 left it.
Inputs: notes/T-7106-plan.md (Design round 1), its check notes/T-7106-check2.md, the tree's notes/T-7106.md
"Diagnosis 2" (report r-359860fc), the build report r-ea9bc0b8. Advisor not called. Revised 12-20 after Neon's check
(notes/T-7106-r2-check.md): the stretch-end guard in `holds_with`, the first-stop node and short-run guard, and the
express test to watch.

**Said plainly, before anything else.**
- **Design round 1 is not wrong and stays as built.** Its premise (a train holds an end's place for its stand there,
  `timing::stand_at`) was false only because of one other stand, the capacity hold the timetable puts at a run's first
  stop. This round removes that stand. Nothing goes to Anita before the build.
- **Trip figures move a little; Design round 1 said they wouldn't.** A hold stood at a first stop counts in no rider's
  time today (ride time from stop 0 starts at `dep[0]`, after it; waits are by headway): free minutes. Run off on the
  track, it becomes ride time, so trips from termini on near-full track get slightly slower. The orchestrator's NYC diff at
  landing shows how much (odd old number, flagged: those minutes were never counted).
- Goals: none made less true. No refusal, rollback or undone edit. Track rules: 0 rows added, 0 removed (timetabling,
  docs/track-and-service.md).

## Simplest model and invariant

**Invariant: a train holds a line end's turning place only for its stand there (turnaround, end wait, its share of
spare time: `timing::stand_at`). A capacity delay for the double track out of that end is run off as slower running
over that track, never stood on the place.**

The fault. A section's Kingman delay is a point hold at the section's start minus `hold_back`
(capacity.rs `build_sections`). Out of a line end that point is within `HOLD_NEAR_STOP_M` of the first stop, so
`profile::plan_holds` stands it there as `dep[0]` (Scene A: 216.8 s on both lines, T–J at rho 0.96). The app keeps the
place taken through it (terminalBays.ts:409); `end_room` and T's Terminus `occ` don't count it. Per 300 s each A train
then ties up a place for about 517 s and each B train 457 s: 3.3 of T's 2 places, whatever the share.

The two ways Diagnosis 2 named:
- **Count first-stop holds in the Terminus `occ`** (capacity.rs:728). T then reads about 160%: Kingman's overload term
  adds a terminus delay, stood by arriving trains outside T (the very queue this task is about, now timetabled),
  round trips and fleets grow, which feeds the section and terminus loads again (circular), and the capacity tells the
  player a Y that a timetable can run is over capacity. It reports the fault instead of removing it, changes a
  capacity figure a player reasons about (Anita's ack), and still leaves `end_room` reading a room that isn't there.
- **Run the delay off over the section** (chosen). The same delay, the same round trip, fleets and capacity figures;
  only where the train spends it changes: rolling to the junction instead of standing on the platform. This is T-2018's
  rule for a following loss (`Hold::span`, `plan_holds` already does it), applied to the one place a stand costs
  something shared. With it `stand_at` is the whole stand on the place, so Design round 1's rooms are true as built.

Why nothing simpler:
- Adding `dep[0]` to `stand_at` (repair in `end_room`): Diagnosis 2 shows room(T) goes to 0 and T still overflows on
  turnarounds plus holds. A share can only move spare, and spare is not what fills T.
- Standing the hold at the section's end (short of J): 24 trains an hour each standing 217 s on one track overlap
  there; the guard holds the next train behind (lag), and the drawn timetable is impossible.
- Spreading over the run's whole first hop (no capacity change): moves times at J by up to the hold, so spacing and the
  merge test move; the section's own stretch keeps every time from the junction on within seconds.
- Storing it once: the stretch is known only where `build_sections` makes the user (`entry`, `exit`), so it is stored
  there, on the `User`, and read by `holds_with`. Nothing is derived later or repaired after edits.

**Scope.** Directed double-track sections only (`ResKind::Section`, merges included). Single track out of a line end
keeps its stand on the platform: the train waits there for the opposing train, and crawling in would block it (idea
below). Lines that carry on round a loop (`carries_on`) have no turning place there and are unchanged.

## Changes (on tree t7106 as it stands, after the rebase)

- **capacity.rs**
  - `User`: one new field, the end of the stretch an owner's delay is run off over (path offset; 0 for a point hold).
    An f32 fits the struct's padding, so `User` stays 32 bytes (say so in its doc comment with the unit).
  - `build_sections`: a Section owner whose run starts with a turn (`!carries_on` of the run before it) and whose hold
    point `plan_holds` would stand at the run's first stop gets a stretch: from where the leaving train is clear of
    its turning place (the later of the section's start plus `hold_back`, the mirror of where an owner waits before
    it, and the first stop plus the platform clearance below) to the section's end (`exit`); its `at` becomes the
    stretch's start, as a following loss's owner has. Only for directed double track (not `single`), and only where the
    stretch is longer than 1 m (the `z1 > z0 + 1.0` test `plan_holds` uses); otherwise the user stays as today. The
    first stop's node is `ls.stop_node(r, 0)`, not `run.nodes[0]` (a stub turn or tail track starts before it).
  - New helper for the platform clearance `build_nodes` already uses twice for a turning train's arrival point
    (`max(platform length, train length) + HOLD_MARGIN_M`); `build_nodes` reads it too (one copy).
  - `holds_with`: a non-terminus owner without a platform stop whose stretch end is set (above 0) gives
    `Hold { s: at, span: stretch end - at }`; with no end set the span is 0, today's point hold. The guard is on the
    end, not on the difference: `at` is negative wherever a section starts at its run's offset 0 (`entry - hold_back`),
    and `0 - at` would turn every such point hold into a bogus spread. The Follow branch is unchanged.
  - Every other `User` literal sets the new field to 0 (13 in capacity.rs, 2 in capacity/tests.rs).
- **profile.rs**: the test `plan_holds` uses to stand a point hold at a stop (`HOLD_NEAR_STOP_M` from leaving it, or at
  the next stop) becomes one helper returning that stop's index (none with fewer than two stops, as `plan_holds`
  returns early), read by `plan_holds` and `build_sections`, so the two can't drift. `plan_holds` is otherwise unchanged: a hold with a span is run off over it, the rest too big even at
  `FOLLOW_CRAWL_MIN_V` waits at the stop before, as for a following loss.
- **spacing.rs `t7106_spare_stands_where_its_ends_have_room`**: change measure (a) and add (e); (b), (c), (d) and
  Scene B as built.
  - Precondition print, also: A's and B's run-0 `dep[0]` at T, the outbound T–J section's rho and delay at HIGH, and
    both lines' run-0 arrival at their far end.
  - (a) counts a place as the app does (assignBays, terminalBays.ts:397-411): taken from 30 s before a train arrives
    until its next trip is 200 m (`CLEAR_OUT_M`) past the farther of the platform's end and the last turnout of T's
    throat, read from that trip's profile, so any stand or slow start there counts. Never more trains on T's places
    than `end_places(T)`. The old `peak_standing` ended a stand at `next`, before the hold: that is why (a) passed.
  - (e) after the fix: A's and B's run-0 `dep[0]` at T are 0, and their arrival at Br and M is within 1 s of the
    figure step 1 printed (the delay moved, the round trip didn't).
- **docs/track-and-service.md**, "Delay and slower trains", the paragraph "Each delay is baked into the line's run-time
  profile ... a hold at the resource's entry": add the exception (out of a line end onto double track, run off as
  slower running over that section, as a following loss; a train stands on its turning place only for its stand).
  The tree's "Where the spare time stands" rewrite stays. Grep wiki/ for where a capacity wait is said to happen;
  change a page only if it says trains wait on the platform.
- **DECISIONS.md** (timetables): Design round 1's line, plus one: a delay for the track out of a line end is run off on
  that track, not stood on the turning place. The lie: a real train would wait at the platform; here the platform frees
  on time and the train is drawn slower to the junction, and the wait counts as ride time.
- **Changelog** t7106-1, reworded (`tools/changelog.py`, area and `--fix` as now): "Trains leaving a busy terminus no
  longer stand at the platform waiting for the track ahead, so arriving trains no longer queue outside it. They leave on
  time and run slower to the junction, and a branch line's spare minutes wait at its own end where there's room."

## Readers, from a search (master 9616033eb; tree t7106 where marked)

- **`User` literals** (owner: capacity.rs): capacity.rs:582 (`build_sections`), :709, :731, :760, :762 (`build_nodes`),
  :812, :818 (`build_crossings`), :1064, :1070 (`build_crossover_diamonds`), :1415, :1424, :1433, :1434 (`build_follow`);
  capacity/tests.rs:773, :774; wasm/tram_tests.rs:224 (`..user`, no change).
- **A Section owner's `at`** (moves to the stretch start for these users): capacity.rs:2084 (`holds_with`), :2035
  (`canonical` sort key; `User`'s PartialEq covers the new field); spacing.rs:301, :308 (meeting times: every line
  leaving that end moves alike, by seconds). Not these users: timing.rs:250 (`res_key`, waits and follows only),
  wasm/service.rs:393 (Terminus only), wasm/crowding.rs:94 (Follow only), capacity.rs:1481-1484 (`follow_loss`).
- **`hold_back`** capacity.rs:426 (:582, :652). **`HOLD_MARGIN_M`** params.rs:630 (capacity.rs:427, :663, :700).
  **`HOLD_NEAR_STOP_M`** params.rs:626 (profile.rs:739). **`plan_holds`** profile.rs:626, :660; service/build.rs:342, :343.
- **`Profile::dep[0]`** (0 for these runs; the phases crawl): demand ride time bin/demand_mem.rs:425-427,
  bin/realsave.rs:633, :648, :747-748; span/gaps.rs:85, :95, :100, :102; span.rs:265; gap_pass.rs:721;
  service.rs:499 (`stop_to_stop`); service/build.rs:357; boarding.rs:782, :1065-1066; boarding/hour.rs:223 (k 0 reads
  `close`); timing.rs:1050 (waits only); wasm/service.rs:233, :248, :1085 (departures shown); app terminalBays.ts:409.
- **`Hold::span`** profile.rs:44, :672-733 (spread), :735 (point holds skip it), timing.rs:238 (memo key).
- Design round 1's readers (T-7106-plan.md "Readers") are unchanged.

## Deletes
- Kept from the tree: `seed_fits`; t2980's kind-14 asserts (2), `sidingFrames` and its expects (2), the `ex` column,
  `shoot('M')` and its shots.
- New: the inline near-stop test in `plan_holds` (moved into the helper); `build_nodes`' two inline platform clearances
  (moved into the helper); the test's `peak_standing` ending at `next`.

## What the player will see
On a Y like t2980 on five-minute service, trains no longer wait outside the shared terminus for a platform. Trains
leaving a terminus onto busy double track leave on time and run slower to the junction, instead of standing at the
platform for minutes; their departure times there are earlier by that wait and their arrivals further on are the
same. Rides from those termini count the wait, so trips there may drop slightly. A branch's spare minutes stand at its
own end where it has room (Design round 1), and a line with a Terminal at one end only stands them there. No control,
text, price, capacity figure, fleet or route changes.

## Not asked for (ideas)
- Single track out of a line end still stands its wait on the platform, counted by neither `end_room` nor the Terminus.
  Worth a task only if a save shows a single-track terminus queueing.
- A hold stood at an intermediate stop is extra dwell the Platform resource doesn't count. Same kind of gap, mid-line.
- Follow owners keep their stretch end in `occ`; moving it to the new field would fold `holds_with`'s Follow branch
  into the general rule (refactor, no player change).
- The app frees a place 200 m past the throat, the sim's turning places count 60 s: one shared figure would remove the
  last seconds between them.
- From Design round 1: the capacity dot at a line end counts only turnarounds; 3+ platform Terminals pool differently.

## Edit time and derived state
- Edit time: no new scan. `build_sections` already has each user's `entry`, `exit` and run; one helper call per user
  out of a line end. A spread hold costs `plan_holds` what a following loss does (memoized). Seeded lines still try 1
  share, others at most 9.
- Derived state: none new. The stretch end is set where the user is built, with it; `line_split` stays the one stored
  value. Capacity figures and round trips don't move, so nothing else needs repair.

## Done command, fixture, budget
1. `node trainworld/checks/agent-tree.mjs rebase t7106` (resolve with `agent-tree.mjs continue t7106`).
2. Change the test's (a) and prints, then `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7106` on the tree
   before the capacity change: (a) must fail at T (Diagnosis 2's port: 24 of 24 held); report the printed figures.
3. The capacity and profile changes.
4. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand` (ride times from termini move).
5. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/t2980-terminus.mjs
   http://localhost:<port>/` on the tree's own Vite: headway 5 min within its held limit (at most 25% of arrivals or mean
   20 s; the tree now 17 of 21, 72 s; master 16 of 23, 40 s); count samples as before.
6. `node trainworld/checks/gates.mjs --change fix`.

Fixture: the tree's Scene A and Scene B (spacing.rs tests module: `node`, `edge`, `station`, `line`, `auto_trains`).
Budget row "Trip figures, sim": Rust tests with `--demand`, not `--full` (routes and capacity don't move), one t2980 run
(about 10 min). The orchestrator's NYC figure diff at landing (riders on lines out of busy termini are the ones to watch).

**Stop rules.**
- `trains_take_even_turns_at_a_merge` or `count_lines_at_a_merge_run_in_step` fails: stop; report the splits, the
  outbound sections' delays and the J gaps.
- Any other test's expected result changes (likely a test of a first-stop hold or of ride time from a terminus): stop
  and ask with the test, expected and got. The likeliest: capacity/tests.rs `express_behind_local_takes_about_its_time`
  counts exactly one spread hold on the express's run 0 (`span > 0`), assuming only a following loss makes one; if its
  outbound section from a line end has a delay of `HOLD_MIN_S` or more it now has two. Ask before changing that count.
- (a) still fails after the fix with `dep[0]` 0: stop; report each place's held seconds per headway and the crawl speed
  out of T. Don't change the share rule (that goes back to the orchestrator).
- (e) fails on the arrival (round trip moved over 1 s): stop and report both figures.
- t2980 over its limit: rerun once with `PLACE_LOG=1` if the shell can set it in one command, else report without it.
  Never loosen.

## Production files and overlap
- trainworld/sim/src/track/capacity.rs#User#build_sections#build_nodes#build_crossings#build_crossover_diamonds#build_follow#holds_with
- trainworld/sim/src/track/capacity/tests.rs (two `User` literals)
- trainworld/sim/src/track/profile.rs#plan_holds
- trainworld/sim/src/track/spacing.rs#end_room#share_range#other_lines_on_end#seed_share#seed_split#place_pass#place#tests (tree)
- trainworld/sim/src/track/timing.rs#slot_stand#stand_at (tree)
- trainworld/checks/t2980-terminus.mjs (tree)
- trainworld/docs/track-and-service.md
- trainworld/DECISIONS.md
- trainworld/changelog/next.json (through tools/changelog.py)
- Overlap: t7192 edits `place_pass` near `shares` and gives count lines `end_wait`, which `end_room` reads. Land one,
  then rebase the other.

## Estimate and builder
About 45-60 min, Gemini Neon resuming t7106 in its tree (sim work). Similar: Design round 1's Neon build (26 min, same
tree), T-7197's Neon sim fixes (14 and 29 min), plus the rebase, a `--demand` test run, a WASM build and the 10-minute check.

VERDICT: simplest
