# "Single track near capacity" on track every train uses one way (her 12-10, Tallinn, day 106)

**Plain answer.** New, not a repeat (nothing in repeats.md, TASKS or ARCHIVE). The single is two-way because a track of
the double it feeds into was made two-way by her wrong-direction exact-stop click, and correcting the stop never undid
that. The capacity check then treats any two-way single as shared both ways even when every train runs one way, so it
halves what the track carries. Her rule (count a single as single track only if trains really run it both ways) is
cheap and fixes this and every case like it. The flip that stayed behind is a second, separate fault.

**What her save shows** (trainsworld-helsinki-day-106.save, loaded read-only on my own port):
- Lines 49 and 50 (Rohu to Tallinn Baltic station). Going out, both take the one-way loop (pieces 857, 858, 863). Coming
  back, both take the single 859-860-861 from the junction east of Toompuiestee (node 987) to the curve southwest of it
  (node 982). Toompuiestee sits on 860. No train runs that single the other way.
- The single is automatic (no set way), worked out as two-way. At node 987 it links to slot 0 of the double 862 (and
  865, 866 on to Baltic station). That slot is stored two-way (ways [3, 1]; a double's default is one way per track) and
  is marked set. A track that runs both ways makes the single's end vote "both" (`ways.rs` `link_vote`, R55 "singles
  follow their ends"). If slot 0 ran only towards 987, the single would be one-way automatically and there would be no alert.
- The alert matches: single-track resource at 93%, about 16.6 trains an hour, 235 s wait, every period. A second one
  at 90% (periods 0-2) is probably piece 870 beside double 868, which is stored two-way by the player and used one way.

**Why the capacity check counts it as shared.** `throat.rs` `section_directed` already gets each track's directions
from the running lines' runs (`use_dirs` in `capacity.rs` `build_sections`). It treats track used one way as one-way
only when the track is set one-way, a terminal throat, or one track of a 2+ piece (`edge_tracks >= 2`). A two-way single
used one way falls through to single track: run time + 120 s per train, both directions counted together.

**Simplest fix (one rule, owner `throat.rs` `section_directed`).** Any track that every running train uses in one
direction is held one way, whatever its stored way. Drop the `>= 2` condition. Shunts and stub legs stay single
track. The data is already there, so this costs nothing to compute. It also needs the join test in `build_sections`
(`te`/`tf`, capacity.rs:563, a second copy of "held one way", already flagged in notes/T-5414.md item 3) to call
`section_directed`. Docs: track-and-service.md "single-track section" says one-way single means set or by its joins;
it should add "or used one way by every train". It changes capacity, a rule players reason about, so it is an ack. The
orchestrator runs the NYC figure diff at landing (sim row).

**The flip that stayed.** `platforms.rs` `flex_way_ops_for` (T-5140) adds the clicked way to a double's track and marks
it set (T-6082, in her build). It only ever adds. Correcting the stop finds the right track already carrying that way,
so nothing gives the wrong one back. Cleanest: a flip made only for a stop is not a player-set way, so the track goes
back to automatic once no line uses the added direction. That conflicts with T-6080's plan line "the flipped track is
set: a picked platform is a player act", so it is Anita's call. With the capacity fix in, this leftover no longer costs
capacity here (it can still change routing).

**Covered by queued work?** No. T-6080/T-6108 (ways when laying; wide track keeps its laid way) and T-6111 (crossover
ends joined to both tracks) touch neither the capacity count nor undoing an exact-stop flip. Two new tasks or acks.
