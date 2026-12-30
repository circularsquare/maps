# T-8290 plan: lines that only cross get their departures spaced for the crossing

**Call made mid-build, 12-30 06:07 (orchestrator, to t8290):** The Opus review (C:/Users/anita/projects/maps/trainworld/notes/T-8290-review.md) found two faults; mend both and nothing else. 1: a crossing weighs 1, the same as shared track, so it can pull lines off their even turns there (300/300 s becomes about 210/390). A crossing must only choose among phases that are as good for everything else: give ResKind::Crossing a small weight (1.0 / MERGE_FIRST or smaller, one named constant with its why), and add the review's case (two lines, 6 an hour each, sharing track both ways, one colliding crossing) and a merge at 6 an hour to the extended test: their gaps stay exactly as without the crossing. 2: the kept meeting depends on resource order when tu ties: break ties on the unclamped u.at, then v.at, then b, and check in the test that shuffling the resources gives the same phase. A line that passes the crossing twice in one run is spaced for its first pass only: say so in the doc in a clause. Then the full Rust tests (agent_cargo.py test --full), check and gates, and report. An expected time that changes in an old test: stop and ask. Fate: done if nothing is left; edit-work is the landing's.

**What a player sees now.** Two lines that meet only at a flat crossing often reach it together, one train drawn through the other. Departures are already set
apart for lines sharing track, a platform or a junction. A flat crossing is left out in two places (read on master, 12-30):
- `capacity.rs#push_crossing_tracks` gives the crossing line's users `at: 0.0`, so nothing knows when their trains get there.
- `spacing.rs#place_pass` skips `ResKind::Crossing` in its list of kinds.
**Rule.** Two lines that meet only at a flat crossing leave at times that keep their trains the crossing's own time apart there, as far as their headways allow.
Exceptions: none beyond today's (times set by the player or in Exact hold).
**Change.**
1. `push_crossing_tracks`: the other line's users get their own place on their run, by the formula the owners use (`seg_off + along - hold_back`). Holds and
   delays read only owners' `at` (`holds_with`), so waits don't change. Fix the doc comment of `User::at`.
2. `place_pass`: take `ResKind::Crossing` too, handled as a junction is (only users with a different `owner`, `clear` = the larger `occ`, weight 1). Count it
   only for a pair of directions that has no other meeting: `first` keeps the first place along the run, so a crossing before a merge would otherwise replace
   the merge and its weight. So: other kinds first, then crossings where the key is missing. Skip a `v` that `takes_track` refuses.
3. `beside` already lists users of every kind of resource, crossings included, so which lines are looked at doesn't change.
**Stays the same.** Fleet sizes, headways, crossing delays, trip times. Saved departures load as saved; a line is placed again only when an edit changes it, as
now. Lines that share track keep their even turns at merges.
**Edit time.** No new scan: the crossings come from `resources_of_lines`, already read. More lines have a meeting, so a neighbor with spare time may move where
it stands it, and be timed again. Step 1, before tests are written: `checks/edit-work.mjs <tree> --saves typical`, then `--saves big` before the report. If the
work rises against master, leave crossings out of the pass over the neighbors (`split_only`) and count once more.
**Proof.** One new test in `spacing.rs`: two headway lines on tracks crossing flat, no shared station, same headway. On master the times at the crossing come
together for some line lengths: pick lengths where they do, show it fails there, then assert the gap is at least the smaller of the crossing's time and what the
24 phases allow. Second case in the same test: lines that cross and later merge keep the merge's gaps from before. Then `agent_cargo.py test --full`. An
expected time that changes in an old test: stop and ask, with old and new. The figure diff is the landing's. Waits read real gaps where lines share stops, so a
small shift there is possible; report it.
**Docs, strings, changelog.** docs/track-and-service.md "Spaced from other lines" and the module comment name the crossing. Wiki scheduling, "Spacing between
lines": "Lines that share track, a platform or a flat crossing are set a little apart, so their trains don't arrive together." Changelog, scheduling: "trains of
lines that only cross each other on the level arrive at the crossing at different times when they can".

## After the check (this wins over the steps)
- No new `#[test]`: the gate counts tests without a rule name. Extend `lines_on_shared_track_leave_apart` or `trains_take_even_turns_at_a_merge`.
- Two or more flat crossings between the same two lines: take the first along the run, never the one with the lower index. So note how many meetings are there before the crossings, skip a crossing only when one of those has the pair, and keep the smallest time among the crossings.
- The edit-work count needs the tree's WASM, and the builders' command filter refuses its `--tree` option (T-8416): don't run it, the landing does. Give instead, from a native test or probe, how many lines are timed again by one edit on a network with crossings, before and after.

## Production files
- `trainworld/sim/src/track/capacity.rs#push_crossing_tracks`
- `trainworld/sim/src/track/spacing.rs`
- `trainworld/docs/track-and-service.md`
- `trainworld/wiki/scheduling.md`
- `trainworld/wiki/read/scheduling.md`
