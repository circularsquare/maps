# T-8179's partway mend: Opus's review (12-29, of 5ebc56181)

Line numbers are of the files at 5ebc56181 (way.rs, ends.rs, spread.rs) and of tw/t8179c for the rest.

I reviewed this by reading only and ran nothing. Way, ends and spread line numbers are in your copies of 5ebc56181; everything else is in `.tw-trees/t8179c`.

## Findings

**1. A planned branch is still not a joint to the main walk, so a click and a build differ when something lies past the branch.**

- **After Construct:** the walk ends at the fork (`track_step` finds no single partner). The rest of the track becomes one of the `branches`. `finish_branches` (`parting.rs:84-89`) then ignores a loose end on a branch and turns a station on it into a hard stop.
- **On the click:** `way_out` (`net/spread/way.rs:447-467`) adds the branch but walks the main way straight past it. The loose end or station ahead therefore reaches `seam_choice` (`parting.rs:104`) as `Stop::Loose` or `Stop::Station`.
- **Branches facing the station:** they differ the same way. The built joint ends the main way, but `arms_partway` returns nothing there and the walk carries on.

Two scenes, with lengths taken from the tests' own figures (two full curves need 294 m, so about 147 m each):

- **Loose end.** Use the test's double ending at 1110 m, with the 200 m island planned at 900 m. Draw a planned double from 1050 m, partway, heading away.
  - Click: the end is 110 m off, so the curve is cut to 90 m, or held open if the smallest radius needs more.
  - Construct: the end is ignored and the full 147 m curve is laid, still pushed at the loose end.
  - At 1060 m the rails move by roughly 1 m.
- **Two stations.** Plan two islands with 250 m between platforms and a planned double branch partway between them.
  - Click: 147 + 147 > 250, so the tracks stay wide all the way between the stations.
  - Construct: each station sees `Hard(250)` and lays its own full curve, so the tracks close almost to normal spacing in the middle. That is a jump of over 2 m.

The same model has a smaller fault. `resolve_joint_claims` takes `parent.legs.last()` as the rail an arm leaves (`parting.rs:245-246`), and `joint_distance` measures from that piece's end. For a partway arm, both can be the wrong place. I did not find a normal player drawing that reaches it.

**Fix (simpler):** end the way at a planned joint exactly as at a real one, for both facings, and queue the rest of the host and the arms as branches. The partway cases in `fork_limit` and `cut_at_merge` then go away, and so does the wrong parent rail.

**2. Deleting a station leaves a planned branch behind.**

- **Player action:** build a station, draw a planned branch partway along its curve, then delete the station.
- **What they see:** the track returns to the middle, but the branch still starts up to about 3 m aside, at the old rail.
- **Cause:** `meeting_pairs` now records the planned joint before the edit (`world/ops.rs:1289`). The same edit cuts the host there (`apply_host_edit`, `ops.rs:622-631`). `MeetingPairs::follow_cut` (`ends.rs:159-177`) assumes every recorded host end is a real piece end:
  - The half arriving at the joint is recorded as `(edge, 1)`. It should stay that way but is renamed to `(new_edge, 1)`.
  - The half leaving is `(edge, 0)`. It should become `(new_edge, 0)` but is left alone.
  - Neither matches in `stale_ends`, so the branch end is never laid again. The later capture skips both pieces because they are already in `met.pieces`.
- **Before this mend:** the branch was left behind too, but the note says planned joints now count here. If T-8235's side is taken at the merge, check it for the same fault.

**Fix:** at the cut's own node, map end 1 to `edge` and end 0 to `new_edge`.

**3. On the edge: the fork exemption covers a branch's whole piece, however far from the fork.**

- **Scene:** planned track with joints at 0 and 720 m, and an island at 800-1000 m. A planned branch leaves at 690 m toward the station, swings wide, and comes back beside the far curve, 7 m from the middle at about 1010 m.
- **Result:** the pushed rail there is about 5 m from the middle, so Construct lays rails about 2 m apart. `spread_siblings` labels the whole branch piece and every pushed piece past 720 m as arms of one fork, so `spread_clear` skips the pair. `hits_outside` looks only level with the platforms.
- **Before this mend:** this was refused, but so was every harmless branch of this shape.
- **Why I don't block on it:** R87 excludes arms of the same fork as written, and with no joint at 720 m the pair was never checked anyway. A tighter rule would excuse the arms only until they have first come 4 m apart.

**4. Small extra work.** `arms_partway` calls `node_at` for every planned joint on the rest of the piece, and `at < reach` is tested only afterwards. Test the distance first.

## Your questions

1. **Cause and model.** The cause is real: the clearance check, `way_out` and `meeting_pairs` all looked only at piece ends. The clearance and `meeting_pairs` changes state one rule. The walk does not: it adds a partway case beside the fork case. Finding 1 gives the simpler model.
2. **Other effects.**
   - **No station waiting:** drawing a planned branch moves nothing by itself.
   - **Real station edits:** `way_out` also serves these, so a built station's stored pushes can now run onto planned branches, and a station on a branch can shorten its curve. That matches a branch at a joint.
   - **All-built track:** the `moves` test also covers built arms. A station near a built branch with a second joint close by can now be accepted where it was refused, and the branch's end is eased to follow.
   - **Loading:** only the drawn layout is worked out again. Stored pushes stay.
   - **Ordinary edits:** finding 2 is the one fault I found.
3. **Wrong forgiveness.** Yes, see finding 3.
4. **Edge cases.**
   - **Several branches on one piece:** right, apart from finding 1.
   - **At the very end:** the strict comparison leaves it to the real joint. I did not trace the snapping code.
   - **Another level:** a branch sharing the joint is excused near it, as at a real joint.
   - **Deleting a planned branch, and undo:** both reach `refresh_held` through the changed host, and the branch pieces are in the group's `reads`, so the push goes back.
5. **Work.** No hover solves that didn't before. The station hover that already solves (`across.rs:153`) and each click grow with the planned joints on the pieces walked, not with all planned pieces.
6. **Tests.** They prove the reported case only. All 12 branch rows leave at 690 m, on the side with 690 m of clear track beyond, and the 13th carries on from an end. None has a loose end or a station past the branch, two branches, a deleted branch, undo, a deleted station, or the station constructed alone. Add the two scenes in finding 1 and the deletion in finding 2.

VERDICT: FIX 2 (findings 1 and 2)
