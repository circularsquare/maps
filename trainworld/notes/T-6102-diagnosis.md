# T-6102 diagnosis: line 36 won't close (read-only, 12-10)

Her case reproduces every time, from the code and her save (Downloads\trainsworld-helsinki-day-97.save, loaded with
play.mjs on :6187; diagnostics (17)/(18) hold nothing about line 36). Nothing in the game was changed.

**Fixture premise.** Every close test (`ring_fixture`, `uneven_double_ring`, the hexagon and 12-node rings) puts each
station at a node where two pieces meet, so no stop cuts a piece into parts.

**Her line 36 instead.** Line 36 (sim id 41), stops Kadaka 807, Rocca al Mare 808, Vaike-Oismae 805, Southwest
Vaike-Oismae 806, on an isolated built double-track ring of 8 nodes (812-804-801-809-810-802-803-811-812), with two
single-track crossover pieces (713 beside 708, 711 beside 709). Every station stands partway along a long piece, as an
anchor: Kadaka at 0.60 of piece 747 (812-804), Southwest at 0.58 of piece 715 (804-801). The closing stretch is the
plain double track 715 -> 804 -> 747, which both end stations sit on.
- `loopTiers` for the line is empty: neither end gets tier 5, so the right click shows `stopMarkers.noLoopEnd`.
- Sending the close itself (`setStops` 807 808 805 806 807) commits cleanly: running, Circle, no reversals, round trip
  866 s against 930 s open, lap `747, 708, 707, 706, 710, 709, 698, 715, 747` (app entries, both 747s the same direction).

**The rule that refuses.** `close_offer` (sim/src/track/wasm/route_search.rs) gate 3, `back_over`: for each entry of the
open run it counts entries with the same `path_edge` (piece only; part, track and direction dropped) in the closed lap,
and refuses if the lap has more. A lap starts and ends at its first stop, so with Kadaka mid-piece the lap holds piece
747 twice (Kadaka -> 812, then 804 -> Kadaka: two parts, one pass); the open run holds it once. Same at Southwest: the
open run ends on 715's part 801 -> Southwest, the lap runs that part and the next (Southwest -> 804), 2 > 1. Gates 1, 2
and 4 pass (the edit routes, runs and reverses nowhere). So both ends refuse, always, whenever an end stop sits partway
along a piece (a station dropped onto a long piece of existing track, as all four of hers are).

**Is the refusal right?** No.
- docs/track-rules.md R36: the offer is a dry run of the edit and must agree with it; here the edit succeeds as a clean
  circle while the offer says no. The tag also names the wrong cause (a reversal; none happens).
- Her 12-10 (notes/T-6073-plan.md): "it shouldn't actually require any reversals. i just have like A B C D assigned and
  it's drawing as a line that turns at A and D. and i want to close it using the plain 2 track segment between A and D".
- Her 12-10 again: "not clear to me why we would want to block closing a loop if it reverses".

**Simplest fix.** Invariant: a closed lap runs no stretch of the open run's track (piece and part) more often than the
open run does; one pass split at a stop is two parts, not two passes over one. Owner: `close_offer`'s `back_over`, counting by
`(path_edge, path_part)` instead of `path_edge`. Ignoring track and direction keeps the real case it guards (A..D,A on
straight track runs the same parts back, on any track). Not by `path_key` as T-6073-plan's S2 guessed: that would let a
true back-over on the other track of double track through. Separately, T-6073-plan's drop of gate 4 (partway count)
is still unlanded and is her second quote; not the cause here. Test that would have caught it: the existing close
tests with one end station as an anchor partway along a piece (copy her ring's shape).
