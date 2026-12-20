# T-7106 plan: spare time stands where no other line turns (the Y terminus holds)

**Call made mid-build, 12-20 06:53 (orchestrator, to t7106):** Review findings: artifacts/trainworld/review/t7106-code-review.md. Call made mid-build (orchestrator 6) on its PLAN CHANGE: the seed is final only where that unshared end can hold it, close stand plus spare within turn_places(end) x headway; where it can't, the line's share is searched as on master. So the invariant reads: a headway line with exactly one unshared end stands its spare there when that end's turning places can hold it. Finding 1: rebuild the test on the uneven t2980 scene the review describes (M a through station with a Terminal and track on to X, Br a dead end without one, T with a Terminal, trains from the round trip at 300 s as set_auto_headway does), and show it FAILS on master first (the 4-train line's split not 1.0, or more trains standing at T than turn_places(T)); also assert trains standing at the far end stay within its turn_places. If no Rust scene fails on master in 2 runs, stop and report the scene and its figures. Then the fix, the full agent_cargo.py test (trains_take_even_turns_at_a_merge must pass unchanged), wasm, the t2980 check, gates --change fix, changelog item, and report.

**Call made mid-build, 12-20 07:39 (orchestrator, answering t7106's question 1):** Option 3: stop here. A penalty in the share search changes a rule the plan doesn't name, and this would be the third change to the approach, so it goes to a design round first, not into this run. Write what you found in notes/T-7106.md under a new heading "## Where the seed can't fit (t2980)": the scene (A T-Br bumped to 4 trains, B T-M at 3, Br with turn_places 1, T with 2), close stand plus spare about 470 s against Br's 300 s, which splits fit both ends (0.25-0.375) and that 0 and 1 don't, and the check's figures (16 of 23 held, mean 40 s, pairsAtT 867, same as master). Keep the tree as it is (no new code), run nothing more, and report with Fate: left: where spare stands when no single end can hold it. Question: "t2980-terminus.mjs still fails headway 5 min identically to master (16 of 23 held, mean 40 s, pairsAtT 867) because in t2980 setHeadway runs on A (T-Br) then B (T-M): settle switching keeps B at 3 trains and bumps A to 4 trains, and Br has no Terminal (turn_places(Br)=1), so close_stand+spare (~470 s) > 1*300 s, making seed_fits false and falling back to master search which dumps spare on T. Neither split=0 (overflows T) nor split=1 (overflows Br) fits both ends; split 0.25-0.375 fits both (Br <=300 s, T <=600 s). Options: (1) add a turning-place overflow penalty in place_pass share search whe"

**Call made before build, Orchestrator 6, 12-20:** delete t2980's kind-14 turning-dot and M-siding expectations (features
removed by T-3107/T-3053); old saves are not re-seeded on load (they pick the fix up at the line's next edit).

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

## Simplest model and invariant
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

## Changes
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

## What the player will see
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

## Edit time and derived state
- Edit time: better if anything. `place` runs per edit as before and tries 1 share instead of 9 for seeded lines. No new scan.
- Derived state: none new. `line_split` is stored and saved as before.

## Production files
- trainworld/sim/src/track/spacing.rs#seed_share#seed_split#place_pass#place#tests
- trainworld/checks/t2980-terminus.mjs (header, `measure`, the T-2986 kind checks, the shots)
- trainworld/docs/track-and-service.md
- trainworld/DECISIONS.md
- Overlap: t7192 plans an edit in `place_pass` at spacing.rs:292 (the `base` closure), a few lines from `shares`. Land one, then rebase the other.

## Done command, fixture, budget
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
