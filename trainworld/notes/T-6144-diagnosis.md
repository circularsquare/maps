# T-6144 diagnosis: the resumed run that never reached its own test (12-11)

Read-only look at tree t6144 (uncommitted work), its notes/T-6144.md, the worker log
(artifacts/trainworld/gemini/agents/t6144-20261211-125520/) and one run of the fixture test.

**Premise the run assumed:** a quad-loop fixture can be hand-laid from raw nodes and via points (`world()`, `edge_with`,
`single`), adapting t4772's loop, and made to route by adjusting its geometry after each failure.

**Observation:** none of the eight reruns reached a T-6144 assertion. Every failure was in building the fixture:
`CycleInput::on_track` false (reruns 2-6), `small_ok=false` (7), then `NodeHeading` (8). Run again today, the test stops at
plats_tests.rs:638, the first `single(n1, n_north, ...)`: `NodeHeading { node: 1, edge: 0 }` and `{ node: 1, edge: 1 }`.
A raw piece must leave its node along the node's heading within 0.003 rad (net/validate.rs:247-265, `HEADING_TOL` in
params.rs). The fixture's first vias sit 21.8 degrees off it. t4772 only works because it has one piece per node side,
and its via (5000, 0) lies on the axis. Two pieces leaving one side of a node are a junction, which only the player
tools lay: scenes.rs `Build::route` with `at_node`, as teardrop's legs do (scenes.rs:387-389).

**Where the fault is:** the test fixture, not the production code. The test's expectations come straight from the plan
(reach row Ok with moves 0, one stop gained, path and earlier stops unchanged, undo restores) and are right. They have
never been evaluated. The code's add path (`passes_unstopped` true, so `move_target` gives None) is still untested,
so it is neither proven nor disproven. The Move side does hold: t4773 with its new `moves == 1` assert passes, and the
other 11 plats_tests pass. The fixture also breaks the project rule against invented maps. It sets `d.one_way` and
`d.runs` directly instead of going through the player's calls.

**Causes in the system:**
- The plan said no scene shows the case and named the day-107 save, which turned out to lack it.
- The review offered two ways forward: her circle save, which needs her, or building the circle by the player's path.
- The resume note offered "a scene in docs/test-scenes.md or the review's suggestion". The first doesn't exist and the
  second was waiting on an ask. So the run had no workable fixture source, and it reached for raw helpers that cannot
  express a junction.
- The orchestrator's stop after three failed runs (messages.jsonl, 13:36; the test is marked "hard" in
  spinning-told.json) is advisory only. Nothing refused the further runs.

**What the next run should change (production code stays as it is):**
1. Fixture source first, before any worker:
   - Check whether either new save in Downloads is her Line 51 circle (trainsworld-game-day-324.save and -day-212.save,
     12-11 13:38-13:39, not identified).
   - If neither is, add a scene to scenes.rs and docs/test-scenes.md copying the circle's shape
     (notes/quadloop-2026-12-11.md, her screenshots in artifacts/trainworld/review/her-8800-2026-12-11/). Lay it with
     `Build::route`: a 4-track straight with two by-track stations, and at each end two legs leaving the junction
     straight and apart (as in teardrop), joined into loops.
   - Set the line through player calls (`set_line_exact`, `platform_stop`), not by editing LineData.
2. Make the scene its own small step, with one check: the line routes and passes a middle station on an unstopped
   platform the same way. If the scene does not route on the first try, that is a scene question: stop and report.
   Don't reshape the geometry run after run.
3. Then run t6144 unchanged on the scene. Before anything else, check review finding 2 on it: `pass_slots` matches the
   run to the path by station only, while the settle step matches by platform.
