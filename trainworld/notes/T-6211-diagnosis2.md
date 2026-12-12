# T-6211 diagnosis 2: why the unit test never passed, and Shanghai node 1943

Read-only, from the t6211 tree's code, the worker's agy logs (`artifacts/trainworld/gemini/agents/t6211-20261211-212421/`) and the two reviews.

1. **Premise.** The runs assumed the editor can lay a scene where a single's end stays drawn apart from a wider track it reaches, so changing lay order, ids and ways would get there.

2. **What tests it.** `leads_at` (ends.rs:369) returns a lead from single S onto quad track Q only when all four of these hold:
   (a) S and Q are on opposite sides of n (`reached` keeps only across ends, ends.rs:131; `linked_ends` likewise, conns.rs:870);
   (b) S reaches Q: by a stored pair if S's end is linked (ends.rs:105), else by a compiled, way-respecting move (ends.rs:129);
   (c) the two *drawn* offsets differ by more than `LEAD_M` (ends.rs:396, `track_off_at`, which includes the E16 pull);
   (d) for the test to tell the fix apart, Q's piece is not `straightest`.
   The editor is built to break (c) for any single it lays. `end_eases` (ends.rs:199) eases a laid end onto the track it meets. A single laid into a node with a 2+ piece across takes `Join::Link` (route.rs:1926), and E16 (drawn.rs:186) then draws it on its one wide partner.
   Each run missed a different item: run 1 (c) (quad eased onto the single); run 2 (b) (ids 0, so the pair was (0,0)); runs 3-4 (b) (the chosen quad track ran away from the node, so no move; Codex review); run 5 (a) (logged `ports=([1,3,4],[0,1,1])`: quad and single on the same side). Run 6 was refused by the rerun limit.
   No assert checked (a)-(d) one by one, so every failure printed the same `[]`.
   Asahikawa's gap exists because old-save conversion laid those passing tracks (T-6179's load path), not the editor. No scene in docs/test-scenes.md has a single drawn apart from a track it reaches. `a_move_between_tracks_of_multi_track_pieces_is_drawn_once` (polylines_tests.rs:433) only works because it has no single: no `Join::Link`, no E16.

3. **Node 1943 is a different fault**, under the same invariant (every move a train takes is drawn). Codex decoded the save: 1943 has one wider piece, double 1928, and one-way singles 1933 and 1939. The old `straightest` pick already chose 1928, so T-6211 cannot change it.
   The broken rows run the double's tracks *against their way*: line 19 on the -2 track into 1939 (drawn at +2), line 20 from 1933 (drawn at -2) onto +2. That is a 4 m gap; 4.0 x sec(31.2 deg) = 4.68.
   Those are stub-turn wrong-way legs. They are stored in `stubs.moves` (stubturn.rs:208-219, built where a single's end pairs with 2+ tracks of one piece, stubturn.rs:84-97) and trains take them (`stub_move_ok`, stubturn.rs:287). `reached(.., None)` (ends.rs:129) reads only the compiled node moves, so these legs get no lead.
   Fix site: `reached` for leads should read every move trains take at the node, stub moves included. One list of moves, not two. Codex did not confirm whether each leg comes from the stub table or the shunt table: check that first. This is a new task, not T-6211 scope.

4. **Next run.** Drop `t6211_single_leads_onto_non_straightest_wider_piece`. A hand-laid scene can only show the gap by defeating the editor's own rules (an invented state), and it has cost 6 runs.
   The honest check is the real save, already done: `t6179_day324_loads_in_time` printed `I1, I2 and I5 breaks: []`. Turn its `eprintln!` of `r.breaks` (load_timing_tests.rs:64) into an assert, so it guards 2183 from now on.
   Then run `t5531_real_saves_hold_invariants -- --ignored --nocapture`, `agent_cargo.py test --full` and the gates. No other rerun of the unit test.
