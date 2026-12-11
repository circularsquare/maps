# T-6150 diagnosis: the tree's full suite (12-11)

Tree `.tw-trees/t6150` as left after the orchestrator's reverts, read only. `agent_cargo.py --tree t6150 test --full`:
**1819 passed, 9 failed, 23 ignored.** All t6111, t6146 and t6150 tests pass (her day-107 test is ignored, not run).

## What the 9 have in common
Every one is a different-count joint left to Auto (no stored pairs), where master's "counts differ: every end across
connects" let a line reach a track on the far side: a hidden switch, the thing R13 and her 12-11 rule remove. None of
them shows Auto's fan misbehaving at a single node. Two causes, though:

**1. A rule gap: the odd track flips sides along a piece (t4033, part of t4035).** `pair_window`'s taper branch
puts the odd extra track on the far side from the running side, judged looking out of each node (`high` from
`p.side[pw]`). Along one wider piece that is the opposite physical side at its two ends. So on an Auto 2-3-2 the middle
track meets the north double track at one end and the south one at the other: a train can change track along it with no
crossover piece, which is the hidden switch R13 forbids. Seen in: t4033 (A B B A with slot 1 loose, so 3 active
tracks against 2): at X slot 2 meets d0 and slot 3 meets d1, ways match; at Y slot 0 meets d0 and slot 2 meets d1,
ways oppose, so the westbound line has no way in (`OneWayReach`). t4035's west track (slot 1) meets d0 at X and d1 at Y,
so its return run is `NoWayBack` (the worker's rerun 6 note shows the same flip).
- **Corrected rule:** at a taper, the window's odd offset is fixed in the wider piece's own frame (toward the running
  side looking from its end a to end b, at both of its ends), so each track of the wider piece meets the same rank of
  the narrower pieces at both ends. Even extras (4-2, 6-4) are centred and unaffected.
- Test with it: one assertion in `t6150_a_wider_end_meets_a_narrower_one_in_a_fan` on a 2-3-2 drawn as chain
  segments: no track of the triple meets d0 at one end and d1 at the other. t4033 should then pass unchanged (read, not run).

**2. Fixtures that wrote paths or ways only the hidden switches allowed (test wrong, rule right).** Keep every
assert; change setup only, each with a "T-6150: fan" comment:
- `trackdraw_tests::four_tracks` (fails t4034, runrows t4814, vias `on_a_pair_...`): hand-writes each line onto quad
  slot k but leaves the double's key as routed; 4x2 fan joins quad 0,1 to d0 and 2,3 to d1. Set the double key to match.
- `trackplat_tests::triple` (t4035 x2): the `past` line runs east on the two-way slot 0, which merges into d0 only
  (westbound), even with fix 1. The worker's single-track W-X and Y-E (every triple track merges into the single) works.
- `plats_tests` t4772 and `quad_stations` (t5199 part 2): a double into a 4-track terminal at J, the spur added "so the
  double meets every one there". Turning back on the same quad track, or reaching the other half's platform, needs a
  crossover on W-J; the worker's crossover plus two-way W-J tracks is the right shape.
- `capacity/tests.rs` (already in the diff, passing): a left-hand quad against right-hand doubles; aligned. Fine.

**3. t4796 (passing tracks on a 4-track A A B B anchor): needs a call, not just a fixture.** Its debug print shows both
lines on the inner main (quad key 1, six slot 2) and j0/j1 unconverted. The 4-to-6 fan joins the outer passing tracks
only to the outer mains (six 0 and 1 to quad 0, six 4 and 5 to quad 3). The local turns back at piece-end terminals with
no crossovers, so it can't sit on quad 0 out and quad 3 back; `outer_plat_ops` asks `CycleInput::on_track` for the
moved stops, gets no cycle, and skips silently (passing.rs:416), so `edit_impact` is empty. Physically right; but a
player sees "Add passing tracks" on a 4-track piece no longer move a local that runs on an inner track. Options: lay
crossovers in the fixture's terminal throats so the claim holds, or assert no move and file a follow-up for passing
tracks to offer the crossovers. Either way it is player-visible: add it to the ack.

## Not blocking, for the record
- Must go before landing: the debug `eprintln!` in `overtake/tests.rs` t4796 (lines 564-571).
- Her words "matches their directions" hold at a bare end only: `t6150_a_double_off_a_grouped_quad...` asserts a
  mid-piece double off the W W half keeps T-6080's [W, E], so its E track meets a W track and gets R58's badge (half the
  branch unusable without a crossover). Way code was ruled out of this task; a follow-up (copy ways at a mid-piece
  branch as at a bare end) is hers to call.
- `t4914_rebuild_keeps_converted_pairs` now expects the widened branch's slot 1 to meet nothing (Auto defers to the
  stored w0 pair). A track with no mate at a junction; matches the plan's deferral, worth knowing.

## Verdict: (b), small
The model holds; one named case is wrong (odd tapers flip side per end), fixed by one condition in `pair_window`. Then
the fixture batch (mostly written once by the worker, then reverted) and the t4796 call. About 75 min of one agent:
frame fix and its assertion 20, fixtures 35, t4796 15, full suite 10.
