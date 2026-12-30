# T-8401: the mark for track no train can use, at stations too

Branch `claude/t-8401`, on `origin/claude/t-8370` `09e258e02`. The count on 43 saves is in T-8401.md on master.

**Rule.** R58's new words, as Anita approved them. They are 35 words and the gate allows 30, so the track rules check refuses the
row. I left her words alone. With a short text in their place every other gate passes.

**What changed**
- `compile.rs` `unusable_ends`: the station exception is gone. At a station a track is also used where a train can turn round on it
  (`turns_on_end`): by the node's own turns, or back against the track's way over a crossover.
- `unusable_at`: where the mark stands at a station, on the marked track at the platform's end. The app asks for it only for a
  station that has the mark (`stateRowsParts.ts`), and `networkMarks.ts` draws it there.
- `stubturn.rs` `stub_stations`: a crossover can give trains a turn at a station the edit doesn't touch (two junctions between
  them). The edit now lists that station too, else its mark would stay on track a new line uses.
- The side switch's list of junctions no train can use now names stations as well. The hop search (`hop_way.rs`) still leaves
  stations out, so no line's route or message changes.

**Which stations.** A station placed today is never on a joint: it stands on a piece, and the joint past its platform had this mark
before. Only stations on a joint from older saves can get the new mark, like the two in New York. A station holds at most
two pieces, so the plan's scene (a double and two singles) can't be at a station. The test has a double and one single.

**Waypoints** don't matter. A train passes a waypoint and never turns there, and the mark reads the track, not the lines' stops.

**Work per edit.** `node_unusable` runs once for each node an edit lists, as before. For a station on a joint it is now worked out
(0.7 us here) and for any other station it returns at once. Whole reads (a load) ask it once a node. `stub_stations` runs only for
the crossovers whose turns the edit changed. Nothing goes over the network.

**Tests.** `t7227_branch_construct_keeps_auto_joins` (marked at the platform's end; turned round, not marked; a running line that
turns on the double's track takes the mark off it; the station listed on draw, undo and redo).
`t3164_one_way_pieces_no_train_can_use`: one expected result changed, by the new rule. Two singles both leading away from a
station had no mark and now have it; one way through or both ways has none.

**Checks.** Full Rust: 1,810 passed, 10 failed, all for saves this machine doesn't have. Typecheck clean on a WASM built from this
branch, and the test's save read through the app's own rows gives the mark, loses it and gets it back on undo. Not done: the
picture of the mark for Anita, as there is no city data here.
