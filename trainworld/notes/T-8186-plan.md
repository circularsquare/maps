# T-8186 plan: track crossing less than a level apart beside a junction is refused again

Track lead, 12-28. [M] = measured on Anita's save by the orchestrator's agent, [R] = read, [I] = inferred. I ran nothing.

**Hers, 12-28**, Tong Mi, Hong Kong: "it also says theres a junction when there isn't." On letting such track through because it is live: "this is dumb. we should refuse it." And: "we should never be stopping refusing by just like overriding all refusals. thats ridiculous." This replaces the version of 7a93804e0, which let it through. First check: pass with fixes (`T-8186-check1.md`), worked in: changes 2 and 4, and the join. Second check: pass with fixes (`T-8186-check.md`), worked in.

## Cause
- [M] Red (double 25) passes under yellow's single 37, 98 and 111 m north of the mouth (node 35), 5.3 and 6.0 m lower. A level is 8 m.
- [R] T-8098 (2ee934121, this morning) works out which of two track ends lies left by whether their rails cross within 200 m (`compile.rs` `rail_pairs_hit`, `order_ends`). It never looks at heights, so a pass underneath counts as the two swapping sides at the node, and `moves_cross` makes their trains wait.
- [M] Line 2's trains wait 304 s there in the high period, at 100% use. Those two pairs are the only ones at the node.
- [R] The crossing isn't in the list of flat crossings: `find_crossings` leaves a branch's crossing beside its own junction to the node (`parts_across`). So it is counted once, at the node, and nobody looks at its height. That is also why less than a full level was allowed there, against R11: the center lines cross 5.71 m apart, which is refused anywhere else.

- [R] How it came in: until T-7617 (80fbad913, 12-24; live since 0.5.2, 12-26) such a crossing was refused as less than a level apart. T-7617 leaves a branch's crossing beside its own junction to the junction, so that a flat branch isn't refused, and that test never asked for heights. An accident, not a decision.

## Rule
None changes. R11 holds beside a junction too: "Tracks on different levels never meet unless a ramp joins them, and can't cross less than a full level apart." R84 keeps its text. **An exception to a refusal says yes only to the case it was made for:** here, a branch that crosses the track it leaves on the same level.

## Change
1. `net/rail_end.rs`: `parts_across` and its height test become one question, "is this crossing the junction's own": the ends lie apart and only part (as now), and both tracks are level and at the same height there, the test `find_crossings` already has for a flat crossing. Not at the same height: it is an ordinary crossing, and is judged as one (full level apart: fine; less: `CrossKind::Bad`, refused).
   Both callers get it with that: `find_crossings` (`net/derive.rs`) and `flat_spans` (`wasm/bridges.rs`).
2. **A ramp slides clear of a crossing.** [R] A drawing that changes level gets its ramp in the middle of the leg (`heights::decide`), wherever other track crosses. On a branch that ramp often lies over the junction's own crossing, so change 1 alone would refuse ordinary branches that have room. So in `shaped` (`wasm/bridges.rs`), where the ramp as laid leaves a crossing less than a level apart: move it along the piece by the least that puts every crossing off it, on one level or a full level apart, before or after. One function in `heights.rs`: given the ramps, the piece's length and its crossings, the moved ramps or none. After the move it looks at every crossing of the whole stroke again, and at the other ramps and the ends (`heights::issues`); if anything is still at fault, the ramps stay as they were and the track is refused. It never shortens a ramp: `route_op` already tries the shorter lengths one after another (`ramp_tries`), and each try slides at its own length, so the stored length stays right. Nothing moves where the middle is fine today.
   It reads every crossing, not only the junction's own: a ramp drawn over any other track is refused today for the same reason, and has the same way out.
   **By the rails** (track lead, mid-build, 12-28): the ramp clears every rail crossing, not only where the center lines cross; at radius 300 m the near rail is 14 m further out and 0.6 m off level. And the exception of change 1 holds only where every rail crossing that belongs to it, past 25 m, is level and at one height. Crossings whose center lines cross within 25 m of the node, and crossings away from a junction, are judged as before.
3. The refusal and its text are those of any such crossing. No new string.
   **Drawn strokes only.** Changing a built piece's level (`ramp_in_at`), making its ramps longer (`lay_again`), moving an end to another level (`heights::between`) and a bridge over water that starts at the junction place their ramps by themselves and don't look at crossings. Beyond 25 m of the junction they were refused there until 0.5.2, and are again. T-8192 gives them this same function, before the update that carries this one goes out.
4. **What was there before, in `new_faults` (`world/reroute.rs`).** `faults` follows a piece back through cuts; it does the same through joins (`TrackRemap::Join`), and the pieces that went into another are asked about `before` too. So taking out a joint beside an old crossing isn't refused. Not by place: a new track crossing at the same spot would be let through with the old one. And a crossing on a piece that had no constructed track before the edit and has some after is a new fault: Construct today lets a blueprint's too-close crossing through. Widening a built piece beside an old one still passes.

**Track already built** stays, runs as now (its trains go on waiting there) and gets the red mark a too-close crossing has elsewhere. An edit beside it isn't refused for it (change 4). Blueprints with one can't be constructed until they are redrawn. Nothing is converted.

## The count, done 12-28 (`T-8186-crossings.md`), and the first step
- [M] In Anita's save and 36 held saves `parts_across` skips one crossing: Tong Mi's. The held saves are all from before T-7617, so they show only that older track gets no mark. In the 18 real games from save level 111 on: again only Tong Mi's is less than a level apart.
- By calculation: a single off the far rail of a double, curving over the near rail with a ramp that starts at the junction, is what would be refused without change 2 (radius 300 m: they cross 35 m out, 1.7 m apart; 1,000 m: 63 m out, 3.2 m). Curves under about 156 m cross within 25 m of the node and stay the junction's own; a double off a double isn't affected.
- **First step:** no saved game has that shape, so draw it: that single, one level down and one up, at radius 300 and 1,000 m, to the left and to the right, with room past the crossing. On master with change 1 alone all are refused; with change 2 all are accepted. **Stop and report** if one with room is still refused.
- Six real junctions have rails crossing 1 to 2 m apart close to the node, and must stay unmarked: Sao Paulo day 925 node 631, game day 324 nodes 2232 and 795, world sandbox day 73 node 209, Poland day 15922 nodes 1788 and 3162. **Stop and report** if one gets a mark.
- The shared Boston game (day 439, `artifacts/trainworld/scratch/t8155/3jez86gn.save`, for tests only) has 14 blueprint crossings that are the junction's own, all on one level: the case the exception is for. All 14 must still be accepted, and Construct must take them.

## Check
- A row in `wasm/edit_table_tests.rs`, and one test on R11's row (four tests now): a branch off the far rail of a double, crossing the near rail beside the junction. On one level: accepted, as today. Drawn to go a level down with room past the crossing: accepted, and the two are on one level or 8 m apart where they cross. The same over a track that isn't the junction's. With no room: refused as less than a level apart. Fails on master for the last three.
- In the same test: such a crossing laid without checks (as built in 0.5.2): it loads; an edit to a neighboring piece, and taking out the joint beside it, are accepted; as a blueprint, Construct refuses it; a new track drawn across the same spot is refused too.
- **A check that knows no exceptions**, added to the held saves' check in `wasm/mend_tests.rs` and run after each row of the edit table (no new test of its own): any two pieces whose center lines and rails cross, the center lines more than 25 m from a node they share, are on one level, a full level apart, or listed in `net.crossings`. Not at every edit in the game. It is what would have caught this on 12-24. If it finds more on master than this fault, list them and go on (T-8190).
- Played: her save, the red track at Tong Mi drawn again from the station's north mouth: accepted with the ramp elsewhere, or refused with the text. One picture. If it doesn't reproduce in 2 runs, stop and report the shape you need.
- Changelog, area track, a fix: "fixed track next to a junction being allowed to cross other track less than a level apart".

Edit time: two height reads for a crossing already found, and, only where a drawing's ramp lies over one, a second look along the same crossings. Size: about an hour and a half, Opus. Budget row: as for a change to the track sim, with one game run. After T-8185.

## Production files
trainworld/sim/src/track/net/rail_end.rs#parts_across, trainworld/sim/src/track/net/derive.rs#find_crossings, trainworld/sim/src/track/wasm/bridges.rs#*, trainworld/sim/src/track/heights.rs#*, trainworld/sim/src/track/world/reroute.rs#*, trainworld/sim/src/track/world/history.rs#new_faults_rechecked, trainworld/sim/src/track/world/ops.rs#*, trainworld/sim/src/track/net.rs#*, trainworld/sim/src/track/wasm/edit_table_tests.rs#*, trainworld/sim/src/track/wasm/mend_tests.rs#t6518_held_saves_keep_station_pushes, trainworld/docs/track-rules.md

## Verdict
VERDICT: simplest (one height test in the one exception; the ramp moves by the room rule ramps already have; no new rule)
derived state: none
visible: track that crosses less than a full level apart beside a junction is refused, as everywhere else; a ramp drawn over a crossing is laid beside it where there is room, where today it is refused
goals: a refusal comes back that goal Track 4 names (a full level from track it crosses without joining), at her word
