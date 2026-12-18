# T-7006 plan: placement past a fan pairs tracks like the finder (T-7000 landing 3)

Written against master 59369537e (T-7000 L1 landed as 55a93b94f) by the T-7006 planner, read only (nothing run).
Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`. Builder **Gemini Neon**. Source:
artifacts/trainworld/claude-reviews/t6973-review.md finding 1; notes/T-7000-plan.md "L3". Her words (12-18, on
T-6973's wrong A): "why do we have two methods for this that can disagree when picking the "A"?"

**Goals: none made less true** (details under "Goals"). No refusal, rollback or undone edit is added.

## The fault
Three walks step a pair of tracks across a plain joint where the track count goes up (a fan):
- **The finder** (`Network::crossover_on_side_info`, read by `throat_crossover`, `end_turn`, `terminal_alt_ends`,
  `turn_room`'s mate test and `lay_turn`'s mate test) steps with `pair_through_joint`: the neighbouring pair, (1,2)
  on a 2-to-4 fan.
- **Placement and far proposals** step with `Walk::PastJunction`, whose fan branch in `pair_past_junction` keeps the
  slots whose keys the line's whole cycle uses (`Some(line)`, near turns in `lay_candidate`), or every other slot
  (`None`: far turns in `lay_candidate` and `far_cand`), which matches nothing at a split fan and stops.
- **The room test** (`turn_walk_fits`) takes every pair (`any_steps`), an upper bound. Unchanged.

So where a line runs the outer tracks 0 and 3 of a 4-track past a 2-to-4 fan, `lay_candidate` lays the turnback
between 0 and 3, the finder walks (1,2) and never sees it: the map, station picture and `end_turn` show one
platform, and `ensure_terminal_scissors` retries the missing scissors on every re-route.

## Simplest model and invariant
- **Invariant:** across a plain joint (two ports), every pair walk that lays or finds a turnback steps the way
  `pair_through_joint` does. The line-key rule is kept only at a real junction (3+ ports), where the finder stops.
- **Model:** `pair_past_junction` becomes: at a node with fewer than 3 ports, return `pair_through_joint`; at a
  junction, today's `pair_on` then line-key (or any-other-slot) `connected_pair`. The fan branch and its `fan` local
  go. One function owns "which pair past a plain joint"; the walks differ only in how far they are allowed to go
  (Throat: no joint; PastMerge: narrowing; PastJunction: widening and junctions), which is the preference order
  `lay_turn` already tries them in.
- **Why nothing simpler:** the finder can't take the line-key rule instead, since it decides per station end
  (`end_turn` sees only the arriving and departing entries, D2 scissors belong to no line). Dropping fan steps from
  placement would lose turnbacks that fit today. Nothing is stored, so nothing is repaired after edits.
- **Why the neighbour pair is right for the line:** the fan's branches let a train on either stub track reach both
  trunk tracks on its side (`tracks_into` lists both), so (1,2) is reachable from both platforms; it is also the
  shortest crossover there (one track pitch, not three).
- **Track rules: adds 0, removes 0, rewrites 0.** R80 stays as it is ("A line's turnback crossover goes on its tracks
  within 450 m of its platform where the round trip is quickest, else at the nearest fitting spot."); its Code column
  gains `pair_walk.rs` `pair_past_junction`, its Test column the new test. Which pair past a fan is the only sane
  reading of R80 plus D2 (the finder's pair), so no row or clause is added (her 12-16).

## Places that change
- `pair_walk.rs` `placement::pair_past_junction`: as in the model. `pair_through_joint` already starts with
  `pair_past_merge`, so the plain-joint case is one call. Doc comment: one line saying plain joints step as
  `pair_through_joint` and the line keys apply at junctions only.
- `wasm/crossover_tests.rs`: new test `t7006_placement_past_a_fan_pairs_like_the_finder` (below).
- `trainworld/docs/track-rules.md` R80: Code and Test columns only.
No other caller changes: `Walk::PastJunction(Some(&all))` in `lay_candidate` and `Walk::PastJunction(None)` in
`far_cand` and `lay_candidate`'s far case keep their arguments.

## Readers, from a search (owner of each in bold)
- **`pair_past_junction` (pair_walk.rs:82), owner `pair_walk::placement`**: only `Walk::step` (pair_walk.rs:135).
- **`Walk::PastJunction`**, built at wasm/turns.rs:351 (`lay_candidate`, near `Some(&all)`, far `None`) and
  net/propose.rs:208 (`far_cand`, `None`); run by `walk_turnback_side` (shunt.rs:99, its step at :125) via `spot_on_side_ex`
  (wasm/crossovers.rs:868, :882), called from `lay_turn` (wasm/turns.rs:503). Proposer and placer both move together
  for far turns, so they still agree.
- **`pair_through_joint` (pair_walk.rs:72), owner `pair_walk::placement`, unchanged**: net/xo_room.rs:359
  (`crossover_on_side_info`), read by net/turn_end.rs:109 (`throat_crossover_info`, then :115 `throat_crossover`,
  :145-146 `end_turn`), net/xo_room.rs:436 (`turn_room` mate), wasm/turns.rs:491 (`lay_turn` mate);
  wasm/crossovers.rs:1354 (`terminal_alt_ends` Step A). New reader: pair_walk.rs `pair_past_junction`.
- **`any_steps` (pair_walk.rs:102), unchanged**: pair_walk.rs:139 (test-build assert in `Walk::step`, which also
  checks the new steps, since every `pair_through_joint` step is in `any_steps`: t6973 review), net/xo_room.rs:413.
- **Throat walks, unaffected**: net/xo_room.rs:444, wasm/crossovers.rs:752, wasm/turns.rs:837
  (`ensure_terminal_scissors` lays with `[Walk::Throat]`, but its mate test goes through the finder).

## Deletes
- `pair_past_junction`'s fan branch: the `fan` local, the `!junction && !fan` test and the comment "A fan can offer
  two tracks on the same piece for each platform track."

## What the player will see
A turnback the game lays past a place where the track widens (two tracks fanning out to four, say) now joins the
two tracks next to each other there, the ones both platforms reach. At a Terminal just before such a widening, the
station now shows and counts both platforms, and the game lays the second scissors leg beside the first, as it
does everywhere else (D2). A line whose only room to turn is past a widening can now turn there by running past
its platform and reversing, where before it found no spot. Existing crossovers stay where they are; only newly
laid ones follow the new pairing. Changelog: one item, area lines, `--fix`.

## Not asked for
- Let the finder also step past a real junction (3+ ports), so a Terminal whose turnback is laid past a junction
  shows both platforms too? Not built; today the finder stops there and the map shows one platform. Probably rare
  (a junction within 450 m of a Terminal's platform end with no room before it); a follow-up only if a save shows it.

## Edit time and derived state
- **Edit time ok.** Same walk lengths and legs. At a fan the step now compares a handful of `tracks_into` targets
  instead of scanning the line's whole cycle path once per target, so it is a little cheaper. No whole-world scan,
  no skipped cache, no whole-save work per edit or preview.
- **Derived state: none.** The pair is worked out on each walk from the stored track.

## Goals
None made less true. Serves Track 3 (trains turn back only where the track lets them) and Lines 4 (trains are
drawn on the track they run on). Track 1 and 2: no existing crossover moves; the change is only where new ones go.
Track 4 and 9 lists are about drawing track and placing stations, and this adds no refusal there. One edge, for
honesty: where a per-track obstacle (an inner-track platform within the throat) blocks the neighbour pair but not
the outer pair, that candidate no longer fits and the proposer tries the next one; a stop click can then meet the
existing "no room for crossovers" refusal (T-6932), which is not a new kind. The neighbour pair is the shortest
crossover, so this should be rarer than the cases it fixes.

## Production files
- `trainworld/sim/src/track/pair_walk.rs#pair_past_junction`
- `trainworld/sim/src/track/wasm/crossover_tests.rs#t7006_placement_past_a_fan_pairs_like_the_finder`
- `trainworld/docs/track-rules.md` (R80 Code and Test columns)

## Test, fixture, done command
- **`t7006_placement_past_a_fan_pairs_like_the_finder`** (crossover_tests.rs). Fixture: copy the fan of
  `t6973_scissors_past_a_fan_turn_on_both_platforms` (2-track stub 0..250 drawn onto by a 4-track to 1250, E on the
  stub at 140 with its platform end about 30 m from the fan, W on the trunk), without the hand-laid scissors.
  1. **Pair step:** with a line path of two `net::entry` values on the trunk keyed to its slots 0 and 3, both
     `Walk::PastJunction(Some(path)).step` and `Walk::PastJunction(None).step` from the stub across the joint equal
     `pair_through_joint` there, which is the trunk's neighbouring pair. Fails before the change on both (line keys
     give 0 and 3; `None` gives nothing at the split fan), whichever way the fan's slots are numbered.
  2. **Player path:** Terminal on at E, `set_line_with_trains` W-E, not broken. Every crossover single laid on the
     arrival side of E within the throat is one `throat_crossover` finds for E's `line_turns` need (trailing or
     facing), and if two legs were laid, `terminal_alt_ends` has an E row and `picture_line_platforms(E)` is 2.
     **Stop rule:** if the game lays no turnback past the fan in this fixture within 2 tries, keep part 1 and report
     the shape instead of varying it.
- **Expected results that may change** (ask before changing any other): placements and far-turn proposals past a
  plain-joint fan where the line-key or any-other-slot rule picked a non-neighbour pair or nothing.
  `t6973_scissors_past_a_fan_turn_on_both_platforms`, `t6313_a_line_turns_back_past_a_junction` (junction, unchanged
  rule) and `t6973_her_leeds_regent_st_on_both_tracks` must pass unchanged.
- **Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`;
  `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6973_her_leeds_regent_st_on_both_tracks --ignored --nocapture`
  (her Leeds day-2 save, artifacts/trainworld/scratch/t6904/); `node trainworld/checks/gates.mjs --change fix`. No
  game run and no WASM build: the change is inside the sim and adds no WASM call. Budget row "Trip figures, sim".
  US packs are offline, so the orchestrator's landing figure diff uses her Leeds save or Berlin, not NYC.

## Estimate
Similar: T-6973 (+15/-4 in `pair_walk.rs` with a fan test and the Leeds test) took 45 min from launch to landing;
T-7000 L1 (+209/-118) about 35 min from launch to landing. This is about 10 lines of code and one test: **40-55 min**, Neon.

VERDICT: simplest
edit time ok
derived state: none
visible: turnbacks laid past a widening join the neighbouring tracks; a Terminal there shows both platforms and gets its full scissors; far turns can now pass a widening
gaps: the finder still stops at real junctions, where placement can lay past (listed under "Not asked for")
