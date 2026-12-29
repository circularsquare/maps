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

# Second look (12-29 09:40, of d5dc9f9bc)

I read the code and ran nothing. Line numbers are in your copies of claude/t-8183-b, 8a38ca8df; `ops.rs`, `reroute.rs` and `corridor.rs` are in the trees.

## Findings

**1. Where a track is held wide after leaving a wider piece, a planned branch now cuts the push off dead at the joint (new, from this mend).**

- **Player action:** four tracks with a station that spreads them. A double leaves the four tracks just past the platforms, and both its tracks are pushed the same way, so it is held wide instead of curving back. Draw a planned double branch partway along that double, within about 600 m of where it leaves. Then place the station, or construct it alone.
- **What they see:** the double runs up to 3 m aside as far as the branch, then jumps back to its old line in one step.
    - The click draws this.
    - Constructing the station alone stores it on built track, because no cut is made there.
    - Constructing everything cuts first and comes out right, so the click and the build differ too.
- **Cause:**
    - `walk_legs` (`net/spread/way.rs:206-210`) now ends at the planned joint and returns `Stop::Loose(at)`. `even_profile` (`net/spread/parting.rs:152-153`) turns that into "hold to the joint, no curve".
    - The rest of the double becomes an arm with its own profile (`way.rs:287-295`).
    - `pushed_legs` (`way.rs:304`) then drops that arm, because "its first leg's push covers it". That isn't so here: the first push stops at the joint with length 0, and `push_at` gives zero beyond it (`push.rs:58-65`).
    - Before the mend, the walk ran on along the whole piece.
- **Fix:** where an arm carries on along the same piece past a planned joint, the piece's push takes that arm's hold, length and speed on that side. The last such arm wins when there are several joints. Add a row with a double off four tracks, a planned branch on it, and the station constructed alone.

**2. A second track beside the station still sees the planned joint only after Construct (older, and left by this mend).**

- **Player action:** two doubles drawn separately, about 8 m apart. Draw a planned double branch off the first, inside the station's curve. Place an island on the first, which pushes the second aside too.
- **What they see:** the click gives the second double its full curve. Construct gives it a much shorter one, or refuses with no room to spread.
- **Cause:**
    - `own_way` (`net/spread.rs:1225-1237`) lists the pieces the second double has to stay beside, and reads only `.main.legs`.
    - Before the cut, the station's own piece is on the list whole.
    - After it, the main way ends at the fork and the rest of the host is missing. `room_out` then takes the second double to be parting from the first there, and returns `Stop::Hard`.
- **Fix:** list the legs of `main` and `branches` together. This also mends real forks, so built track there can get a longer curve at its next station edit.

**3. Moving a station can be refused because of a tight planned branch (small, where T-8235 meets the cut; on the edge).**

- **Player action:** slide a station along its track toward a sharp planned branch that starts on its curve.
- **What they see:** "The curve is too tight". Making the same station longer goes through and leaves the gap.
- **Cause:** a move changes the anchor, so `apply_host_edit` cuts the host (`ops.rs:622-631`). `host` is then None, either because `follow_cut` clears it (`ends.rs:178`) or because the node is first captured after the cut. `stale_ends` reads None as "built track that met" (`ends.rs:354`), so the mend skips `laid_tight`.
- **Against its own rule:** T-8235's note says no edit is refused for a planned branch's join.
- **Fix:** decide it by whether the branch itself is still planned, not by `host`.

## Your questions

**1. Are findings 1, 2 and 4 done?**
- **Finding 1:** done in the walk itself. Both facings end at the joint, and the old partway cases in `fork_limit` and `cut_at_merge` are gone. The model isn't carried through to writing the pushes (new finding 1) or to `own_way` (new finding 2).
- **Finding 2:** done.
- **Finding 4:** done. Joints are looked at nearest first, and none past the one that ends the way.
- **One partway case is left, the short link in your note.** The 5 mm is for a 100 m link. A link of about 60 m starting near the platform end would leave roughly 1 m of push at its far end, by the curve's formula. Up to 3 m is possible if the link is held wide. The note should say so.

**2. Already built track with real joints, and loading.**
- **No planned joint on the piece:** nothing changes. `leg` gives the whole piece. `legs_ahead` finds the same partners as `joined_ends`; the two differ only for a piece with both ends at one node, which `edit.rs:396` rejects.
- **Loading:** stored pushes stay as they are. Only the drawn layout is worked out again, so finding 1 can show in the drawing of a loaded save.
- **Built track with a planned branch on it:** it can change at the next station edit, as intended apart from finding 1.

**3. `follow_cut` and the deleted station.** I traced these by reading, and the mapping of ends is right in each:
- one cut, and two cuts on one piece in either order
- a cut elsewhere on the host, before or after the joint
- a second cut of either half
- the branch deleted, with or without the station (the pair is no longer there, so nothing is laid)
- the station constructed alone, then deleted
- the branch constructed, then the station deleted
- undo, which restores the stored pushes and eases and doesn't use this code

The only fault is the lost "planned" mark in finding 3.

**4. The older row.** The proposal is right, and the count should go. It recorded how the branch met the track, and the push now does that job.
- **A kink at the start:** none that I can see. Host and branch share one curve, measured from the platform, so place and direction both match at the joint.
- **A branch not eased when the station goes:** the push goes with the station and the branch has no ease of its own, so both return to their own line.
- **What the comparison can miss:** both sides use the same solve, so a fault common to both would pass. Keep the `apart` check at each step and compare drawn rails along the whole branch, not only the pushes. Then delete the station at the end of the row, check `apart` again, and check that the branch is back on its own line.
- **Coverage of a branch easing itself:** the tight row at 2190 m still has it.

**5. New faults:** findings 1 to 3. Finding 1 is the only one this mend brought in.

VERDICT: FIX 2 (findings 1 and 2; finding 3 can go to T-8235)
