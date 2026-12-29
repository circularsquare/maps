# T-8235 plan: two tracks joined at a node meet there again after the next station edit

**Call by the track lead, 12-29, on Queens Plaza (node 1118; 200 -> 180 m is refused with "Crossing", master allows it).** From the code and the runs in `artifacts/trainworld/scratch/t8235/`; not run by me.
- **Rule: a mend stays only if the edit's own checks find nothing with it that they don't find without it.** `laid_tight` asks that about bends alone, so a mend that makes two rails cross at a bad height gets through and the edit is refused for it. Widen that one question to crossings too; no second check beside it, no retry of the whole edit.
- **Where:** in `stale_ends`, as now, since the edit (`world/ops.rs`) and Construct's layout (`spread/held.rs`) both ask there and have to agree. `find_crossings` writes as it searches: split it into a read that returns the crossings of two pieces in the layout at hand and the part that stores them, and compare the crossings of the laid pieces with and without the mend. Only for joins that were apart, so ordinary edits do none of it.
- **What a left-out mend leaves:** what master gives, here 6 m at 180 m. The join does not "keep its gap": the station's own track moves and the old bend stays. Fine for one join of seven; no third way of laying it.
- **First make sure it is the mend.** If the branch's parent refuses 180 m too, this rule doesn't help and the fault is T-8179's: stop and send me the two rails and their heights where they cross.
- **Test:** the run on the save again, 180 m allowed there and the other six still at 0. No new unit test unless a small scene for it turns up by itself.
- Node 612's 8 m in the run's lists is no join: that script pairs rails by where they end, and the stored joins (my count, `e155.txt`) have none apart there.

By the track lead, 12-29. [R] = read in tree t8179b, [M] = counted on saves, [I] = inferred. Cause: `T-8235-cause.md` (Astra). Checked (`T-8235-check.md`, pass with fixes, worked in). One landing, **after T-8179's landing 1 is on master** (it moves `meeting_pairs`' readers into `net/spread/held.rs`). Paths under `trainworld/sim/src/track/` unless whole.

## Cause [R]
A station that pushes tracks apart also has to bring the track beyond its piece along. `meeting_pairs` lists, before the edit, the joined rails whose ends lie within 1 mm; `stale_ends` then eases only those that no longer meet. A pair that is already apart is never on the list, so no later edit mends it.

Not one odd place [M, 12-29]: 7 nodes, all beside a station, in two players' games: six in New York (`artifacts/trainworld/scratch/t8190/saves/boston-3jez86gn.save`: 701, 970, 1118, 1182, 1303, 1307) and one in Italy (`na-883.save`, 10186). All are 3 m apart but one, which is 6 m. None in the other saves counted (the count stopped before the held saves, whose own check allows none). Which edit left them isn't known. **One that makes such a gap, run 12-29 on master too:** a built station beside a planned double branch is deleted: 2.97, 2.30 or 0.90 m (branch at 2110, 2150, 2190 m), and constructing the branch keeps it.

**A second gap in the same list, found 12-29 [R by me and by `T-8183-check2.md`, not run].** `meeting_pairs` looks only at a piece's two ends. A branch planned partway along built track joins at a planned node on that piece (`blueprint_nodes`), which it skips. So when a station there pushes the track, the branch's end isn't laid again, neither by the edit nor in Construct's layout. Constructing the branch later cuts the piece there and keeps the join as stored. So: a station planned on built track, a branch planned beside it, the station constructed, then the branch, and the 3 m stay. Constructing both together is fine, as the piece is cut before the pushes are laid. **That may be the edit that makes these jumps [I]; the first test below shows it.**

## Rule
**Where a station edit changes a push at a node, every stored join there between two pieces of two or more tracks meets afterwards, also one that was apart before.** `unmet_joins` already says which joins those are, and the held saves check fails on any of them. No track rule row is added, removed or reworded (R9 and R59 get truer).

## Change
1. `ends.rs#meeting_pairs`: keep a pair when it is within `MEET_M`, as now, or when both its pieces have two or more tracks and it is a stored join. Use `unmet_joins`' own test, lifted into one small function both call; no second definition.
   A single onto a double keeps its gap (that is its lead). An open pair counts only at a node where this edit changes a push: at other nodes placed rails stay, and I3 (`rails_kept`) would rightly report them.
   Also at every planned node on the piece, not only its two ends. `rail_gap_at_join` then needs the node it is asked about: it works it out from the first rail's end, which for a planned node gives the end of the whole piece.
   `MeetingPairs::follow_cut` has to know the cut at the planned node itself: when the edit cuts the piece there (a station taken away), the rail before the node keeps its piece's end and the one after it is the new piece's start. Today it would send the first to the new piece's far end.
2. `ends.rs#stale_ends` lays only real ends again, as `unmet_joins` tells them apart (`real`): at a planned node the built track runs through, and laying "its end" would move the piece's own end. And which end follows, for a pair that was open. At Queens Plaza both pieces carry the push, so both ends would be queued, and the one with more room could ease onto the other's stale ease. **The end that already has an ease follows, and that ease is replaced.** If neither or both have one, as today.
   `end_eases` and both readers (`world/ops.rs`, `net/spread/held.rs`) stay as they are, so a planned station is drawn with the mend too, as Construct will lay it.
3. `invariants.rs#push_end_breaks` (I8): after its own two looks, one more: a stored join between two pieces of two or more tracks, on a piece a station pushes, more than `LEAD_M` apart. Same function as 1.
   - `wasm/invariants.rs#check_invariants_pushes`, the one look as a save opens, leaves this third look out: nothing is mended on load, so the red banner would show there for good.
4. **No edit is refused for it.** `end_eases` shortens a ramp that has no room, and `check_edge` then refuses a rail bent tighter than its kind allows (`tight_track`). An open pair whose mend would fail that is left open, as today. Joins are never dropped (`lay_joins` drops only those added in the same edit) [R].

## Nothing on load
Placed track stays where it is until a station there is edited (goal Track 1). The gap is drawn as a 40 m diagonal and trains run over it.

## The other half: the station can't go back to 200 m
Not planned here, since the reason isn't known. **With the mend in, run once:** a copy of `boston-3jez86gn.save`, with cash, Queens Plaza (1112) to 180 m and back to 200. Print the pushes, end eases and the join's offsets on 938, 949 and 900 at each step, and the first condition that fails.
- It fits: done, say so.
- It is refused: report that condition with what it had and what it needed, and leave it. Undo brings the 200 m back. I decide then. No widening of what the solver allows.

## Tests
- **First, on the code as it is:** a built double with a station planned on it, then a double branch planned partway along where the station will push the rails, then the station constructed, then the branch. (The station first: placing one after the branch cuts the piece at once.) The same with both constructed together, with a single branch, and with the station deleted while the branch is still planned. Print the gap at the join after each step. If it is 3 m, that is where these come from: the same scenes become rows and must meet at every step, in Construct's layout too. If they meet already, say what does it, and leave the planned nodes out.
- No new track test: rows in `wasm/spread_tests.rs` `t6414_a_station_holds_to_the_parting_without_slowing` (R59), or in another of R59's five if its scene fits better. Two doubles joined, a station pushing tracks near the join, the far piece's end eased off by 3 m through the stored records. An edit that changes the station's push: the rails meet within 1 mm and the join is still stored; undo gives the 3 m back exactly. Second row: a single onto a double keeps its lead.
  Third row: both pieces pushed and one carrying the stale ease: that ease goes and the pushed rail doesn't move.
- On copies, once: each of the seven stations beside those nodes made 20 m shorter, and whether the join meets. If one stays open, say why; that is no reason to go on.
- Every test asserts I8 after each edit, so the full Rust run is the wide check. **If an existing test shows a join apart, stop and send it to me: that is the edit that makes these.** Don't loosen the check for it.

## Readers
`meeting_pairs`: `world/ops.rs` (two calls), `net/spread/held.rs`. `stale_ends`: the same two files. `unmet_joins`: `ends.rs#meet_old_joins`, `world/reroute.rs#lay_joins` (twice), `wasm/mend_tests.rs`. `push_end_breaks`: `invariants.rs`, `wasm/invariants.rs`.

## Deletes
Nothing. No stored meeting position and no record of which end follows (the cause note's proposal): they would be a second copy of what the pushes and eases give, kept in step by hand, for a fault the next edit can mend.

## What the player will see
At a few stations the track just past the platforms jumps sideways by 3 m. The next time they change that station, the tracks meet again. Today the jump stays, or grows to 6 m.

## Not asked for
Mending them as a save loads. `meet_old_joins` could do it for one more save level. I say no: seven places, and placed track stays.

## Edit time and derived state
A few more pairs per edited station, each one read of two ends. Nothing new is stored.

## Production files
- trainworld/sim/src/track/ends.rs#meeting_pairs#unmet_joins#stale_ends#rail_gap_at_join#follow_cut
- trainworld/sim/src/track/invariants.rs#push_end_breaks
- trainworld/sim/src/track/wasm/invariants.rs#check_invariants_pushes

Tests: trainworld/sim/src/track/wasm/spread_tests.rs. Docs: the sentence on joined ends in trainworld/docs/track-and-service.md, if it says a gap stays open.

Changelog: one item, area track, `--fix`: "Track that jumped sideways just past a station joins up again when you change the station."

Budget row "Trip figures, sim". `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test spread`, then `test --full`. About 100 minutes, Astra, with an Opus review. **It is a small fault: if it goes past two hours, or needs anything stored, stop and send it back to me.**

VERDICT: simplest
