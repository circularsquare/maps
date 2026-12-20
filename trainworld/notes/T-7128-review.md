# T-7128 stage 1 review (tree t7128)

**Verdict: FAIL.** One thing has to change before this lands. The rule that marks branch ends when an old save loads chooses the wrong leg in the commonest layouts, and from level 17 saves keep that wrong mark forever. The rest of stage 1 checks out. I edited nothing.

## Writers of the new branch marks, and the save round trip: PASS

These are correct:
- **Save at level 17.** Bits 13 and 14 sit after the opening bits 11 and 12. The joins flag also turns on when a piece has a mark (`encode.rs:337-351`). Loading gives the right unknown-bit limit for each level and reads the marks only on single track (`decode.rs:509-510, 593-603`).
- **Older levels.** Body level 16 or below, and the TWT4-6 formats, set `unmarked_branches`. `reload_with` uses that flag once and clears it, so the later reload in `pin_station_runs` doesn't mark a second time (`load.rs:47`).
- **Pipeline reader.** `readsave.py` now accepts level 17.
- **Split** clears the mark at the cut end through `cleared_at` (`paths.rs:726-727`).
- **Reverse** swaps the two ends' marks.
- **Join** (`join.rs:181-186`) puts the outer piece's mark on the end that stays outside, flipped when the piece runs the other way. The mark at the joint in the middle drops, which is correct.
- **`built_view`, `all_built` and `released`** keep the marks.
- **Undo and redo** hold the whole piece record, so they restore marks (the test covers this).
- **Blueprint hosts** are marked, and the mark survives Construct (tested).
- **`blueprintPick.ts:330` (`oneWayPicked`):** always storing 3 matches the plan. `canMakeAuto` (`:396`) offers "Use automatic way" whenever a way is set, which matches the reworded doc. The 3 spreads through `spread_ways` the same way the old `autoWay` branch already did.

## Old-save marking: FAIL

**1. PLAN CHANGE (important): marking on load breaks ties by piece id, so it marks the main line instead of the branch.**

- **Where:** `ends.rs:290`, using `straightest` (`ends.rs:242-250`).
- **Why a tie happens:** the plan itself says a branch leaves tangent, so the branch and the main's far half have the same heading at the node. `-cos` comes out at 1.0 for both, an exact tie.
- **Who wins a tie:** `Iterator::max_by` returns the last of equal items. A node's ports are kept in ascending `edge<<1|end` order (`net.rs:101`). So the leg with the highest piece id wins. In the worker's own bypass test that was the newest leg, the bypass. This is the swap the worker hit and then hid by loosening the check.

It matters for stage 2 in three cases:
- **Siding or terminus branch off a one-way single:** the branch gets taken as the through leg and the main's far half gets marked as the branch. In stage 2 that half votes the way of the west half plus the dead-end siding. That is the same flip to two-way this task removes, and it stays saved.
- **Crossovers between singles (T-7112), saves at level 16 or below:** the crossover piece isn't excluded as a candidate. Its crossover flag is only set later (`saves.rs:271`). The newer crossover piece becomes the through leg and the single's half gets marked. Stage 2's `branch_through` would then pair the lone end with the crossover. That loses T-7112's rule for these saves, and the Berlin fixture is exactly this layout.
- **Bypasses:** each of the two junctions breaks its tie by its own piece ids. They can disagree, which leaves half a bypass.

The tests don't catch it:
- `oneway_tests.rs:613-624` only counts p.n - 2 marks per node. The worker weakened this assertion in its own new test (the project rules say to ask first).
- The fixture test (`:653`) counts as well.

**What should break the tie:**
- Never take a crossover leg as the through leg (`crossover_across`, or `is_crossover`).
- Compare the candidate legs a short way out instead of at the node: heading, or sideways offset from the lone leg's curve, at the shorter of the leg's length and about 20-30 m. The main's two halves were cut from one piece and lie on the same arc; the branch has already turned away.
- If they still tie (a symmetric Y), mark nothing there rather than guess.
- Put back the exact `marks(c) == marks(a)` check, and add an old-save case with a branch off the middle of a single that asserts the branch is the leg marked.

## Smaller points (stage 1 still writes no way)

2. **On the edge, would be a PLAN CHANGE.** Marks exist only on single track. Widening a branch to double and narrowing it back drops its mark (`tracks.rs:523`, `without`, `loops.rs:471`). Storing the bit whatever the track count would avoid this.
3. **Nit.** `end_ops` marks single ends at mixed single/double nodes (`reroute.rs:538-547`). The old-save marking only handles all-single nodes. Stage 2 should read marks only at all-single nodes, or old and new saves will differ.
4. **On the edge, would be a PLAN CHANGE.** Clearing the two existing ends at a plain joint (`reroute.rs:548-562`) swaps the roles when someone deletes the main past a junction and re-lays it from there: the old branch becomes the through leg. A simpler rule may be to leave old marks alone and mark the new stroke only when both ends already there are unmarked.
5. **Nit.** The join and reverse mark handling has no tests. The fixture test passes silently when the fixture file is missing.

**Simplicity:** storing the mark once is the simplest model here. The plain-joint clear (point 4) is on the edge: it exists only because a delete can leave a mark behind.

VERDICT: FAIL - PLAN CHANGE: old-save marking breaks tangent ties by piece id and treats crossovers as through legs; compare the legs a short way out, exclude crossovers, mark nothing on a remaining tie, and restore the exact test assertion.
