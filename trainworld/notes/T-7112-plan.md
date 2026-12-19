# T-7112 plan: lines turn back on a crossover between split singles (Berlin, Friesenstrasse)

**Call made mid-build, 12-19 11:18 (orchestrator, to t7112):** Review findings: artifacts/trainworld/claude-reviews/t7112-code2.md (VERDICT: PASS); fix what it lists, make t7112_arrival_turn_over_a_two_way_single pass by fixing the scene's setup (not its assert) if the setup is what's wrong, run your full tests (agent_cargo.py test --full) and report. Ask before changing any test's expected result. held-saves.mjs runs at landing.

**Call made mid-build, 12-19 11:33 (orchestrator, answering t7112's question 1):** Take A: the plan's seed is for a two-way single's plain end (split or taper), and a station node isn't one, so skip boundary seeding at station nodes; and close the stubs_use_single wrap-around check on closed laps in validate.rs. Keep both tests' expected results. In your report, note the 180 s router-vs-stored price mismatch (cycle.rs assert_price) that B would have had to fix, with the case that shows it, so it can be filed if it is real apart from the seed. Question: "Full suite (agent_cargo.py test --full) passed 1108 tests and failed 2 existing tests, both from the new boundary seed in stub_part firing at a station node: (1) t5668_ring_without_partner_return_loaded_with_none_and_stale_lap1_loads_broken (impact_tests.rs:361): in single_triangle(), two-way singles e2[1] and e2[2] meet flipped one-way single e2[0] at stations n1 and n0, seeding far-flavour at n1 and arrival-flavour at n0; path_runs checks stubs_use_single without wrapping (last, first), so the ring runs straight through one-way e2[0] wrong-way with no reversal and loads not broken. (2) unuse"

Planner p7112b, 12-19, read-only, against master and tree t7112 (all its work uncommitted). Round 2: redone simpler after
the code review FAIL (artifacts/trainworld/claude-reviews/t7112-code.md). Cause: notes/T-7112-diagnosis.md; first plan's
check: notes/T-7112-check.md. Paths are under `trainworld/sim/src/track/` unless they start otherwise.

**Differs from the task's Goal (her words: "the line turns back on her crossover, and lays one itself when it's deleted").**
On day-55 her singles run both ways, so the line does not need her crossover: it turns at the Friesenstrasse platform and
runs back against the platform track's way (about 90 m) onto the single it came in on. With her crossover deleted, the
game lays none, because none is needed. Day-56 (one-way singles) still turns over a crossover, and lays one when missing.
No track rule row is added or reworded, so nothing here has to wait for her before the build; it is an ack (it changes how
lines route).
Ask Anita: at a terminus on a one-way double fed by a single track that runs both ways, may trains turn by running back
against the double's way to the single, with no crossover (40 km/h once past 450 m)? I'd say yes: real termini work this
way, and R27 and R73 already allow it.

## Simplest model and invariant
- **Invariant:** a stub turn's W is only the stretch the train runs against its track's way, from the turn R back to
  where it meets track the train may run on that way (a crossover, a branch, or a two-way track). The priced move is the
  one onto or off W's first wrong-way leg, so it is never also an ordinary move. Laying or deleting a crossover changes
  no other track's way.
- **(1) Ways (`ways.rs`): as built in t7112.** A run carries on through a node with one crossover end and the other two
  ends across from each other (`crossover_across`, `crossover_through`, `past_crossover`). The review passed it. One gap
  added: `crossover_across` reads the track up to the next junction, so an edit there can change how a crossover reads
  without touching it. `derive_ways_ignoring` gets one extra seed pass: at each 3-end node a re-derived run ends at or
  passes through, every crossover single there (`stub_crossover`) and the pieces at both its end nodes are re-derived
  too, once, with no further spread.
- **(2) Stub turns (`stubturn.rs`): a two-way single ends W; it is never part of it.** This replaces the first plan's
  "delete `stub_track`":
  - `stub_track` stays as on master. It already says the right thing: a two-way single is not wrong-way track.
  - `stub_part`: a two-way single that is not a crossover, at an end where `stub_links` gives nothing (a plain end, a
    split or a taper), seeds a walk on each link onto a track that runs one way. Her 293 at node 332 (onto double 292)
    is the case. These seeds build walks only, no shunt legs (a plain end is no switch, R27). They stay out of
    `stub_links`, so `turn_step_clear` and the stop rule for other walks are unchanged.
  - `stub_for_walk`: drop the walk's leading pieces that run both ways and key the turn on the move between the last
    of them and the first wrong-way leg (in place of `inn`/`out`). With `stub_track` kept, only two-way pieces with 2+
    tracks can lead a walk. This removes the 0-cost double offer the review found (`moves_from` and `stub_steps` both
    offering the key move). The `slow` windows are measured from R, so they don't change.
  - `stubs_use_single` stays as on master. A boundary seed's key is (two-way single, wrong-way leg) or the reverse,
    which master's `single` and `next_single` branches already read correctly, and no two-way single is ever on W.
- **Why nothing simpler works:**
  - The review's version (delete `stub_track`, let walks run along two-way singles, seed every plain end of a two-way
    single) needs a new `stubs_use_single` branch for two-way singles inside W. It also walks from every piece end of a
    two-way single line, so walk count grows with line length.
  - Keeping "two-way singles need the crossover" would need separate W states for the two-way pieces (review).
  - Dropping (1) leaves day-56 broken: a laid crossover flips her one-way side tracks two-way (R12, goal T2).
- **Planner side:** no change. With the boundary turn on existing track, D1 lays nothing at day-55's Friesenstrasse.

## The general fault and where else it bites
The turn depended on which seed happened to sit up the track, and its price sat on a move that was also ordinary. One
rule covers these, with no case code:
- a double splitting into two-way singles at a terminus (day-55);
- a two-way single branch or taper into a one-way double's end station;
- a two-way single between a crossover and a one-way platform track;
- a crossover laid across automatic one-way singles, or from a double's track to a single (day-56): (1).
- Not covered, same as today: a two-way 2+ track meeting a one-way double turns only where a crossover or Y sits up it
  (no seed there; seeds are per single piece). Only her manual ways make a double two-way.

## Track rules (docs/track-rules.md): 0 added, 0 removed, 0 reworded
R27 lets a train turn at a stop and R73 limits wrong-way running near a turn; no row says wrong-way running needs a
crossover. So turning off a two-way single is the only reading of rows already there (her 12-16). Code and Check only:
- **R12**: Check + `wasm/mend_tests.rs` `t7112_her_day56_crossover_changes_no_way`.
- **R55**: Code + `ways.rs` `run_through`, `crossover_across`, `derive_ways_ignoring`. Check + `wasm/turns_tests.rs`
  `t7112_crossover_keeps_automatic_leg_ways`; `wasm/oneway_tests.rs` `t7112_passing_loop_keeps_its_ways`,
  `t7112_bypass_keeps_its_ways`, `t7112_ways_after_an_edit_match_a_reload`.
- **R73**: Code + `stubturn.rs` `stub_part`, `stub_for_walk`. Check + `t7112_her_day55_turns_back_at_friesenstrasse`,
  `t7112_two_way_legs_turn_at_the_end`, `t7112_arrival_turn_over_a_two_way_single`.
- **R80**: Check + `t7112_her_day56_gets_an_auto_crossover`. **D1**: Check + `t7112_her_day55_turns_without_her_crossover`.

## Why the old her-save tests missed it (unchanged from round 1)
Both old tests pinned the singles one-way before testing and were `#[ignore]`d on an artifacts/ path. Her saves move to
`trainworld/checks/fixtures/` (tracked, left out of the open-source copy), load as stored, run in the full suite.

## Goals (GOALS.md)
Serves **T2** "Laying or deleting a track only affects that track." and **T3** "Trains run only on the track you can
see, and turn back only where that track lets them." No row added (T8). No refusal or rollback added; no goal less true.

## Changes
- **ways.rs** (tree as built, plus): `derive_ways_ignoring` gets the extra seed pass from (1). `track_trace`'s comment:
  on single track it is `run_through`'s run cut at crossovers (the tree's "crossovers included" reads as if it passes them).
- **stubturn.rs**
  - `stub_track`, `stub_at`'s and `stub_walk`'s tests of it, `stubs_use_single`: back to master.
  - `stub_at` split: its walk half becomes `stub_walks_at` (the `stub_track` and `key_track` checks, `stub_walk`,
    `stub_for_walk`); `stub_at` does the shunt legs then calls it.
  - `stub_part`: the boundary seeds from (2), through `stub_walks_at`.
  - `stub_for_walk`: the leading two-way trim from (2).
  - Module doc: X is also where a two-way single meets one-way track; W starts at its first wrong-way leg.
- **wasm/tests/scenes.rs**: `legs` and `one_way_legs` as built.

## Tests (each says what it must show)
- **mend_tests.rs**, on her fixtures loaded as stored (`load_t7112_fixture` as built):
  - `t7112_her_day55_turns_back_at_friesenstrasse` (renamed from `..._turns_at_her_crossover`): auto off. The line
    Friesenstrasse then Golssener Strasse is added and not broken, wrong-way running near Friesenstrasse is only on 292,
    every way unchanged. It no longer requires 294.
  - `t7112_her_day55_turns_without_her_crossover` (renamed from `..._lays_a_crossover`): delete 294, auto on. Added,
    no new crossover between her two singles, wrong-way only on 292, ways unchanged.
  - `t7112_her_day56_gets_an_auto_crossover`, `t7112_her_day56_crossover_changes_no_way`: as built, except the way
    checks compare by position (midpoint to `piece_near`, as `t7112_crossover_keeps_automatic_leg_ways` does), so the
    halves a laid crossover splits (316) are checked too.
- **turns_tests.rs**, on `split_singles_scene` as built:
  - `t7112_crossover_keeps_automatic_leg_ways`: as built.
  - `t7112_two_way_legs_turn_at_the_end`: drop "uses xo". Keep: added, a wrong-way leg, wrong-way only on the doubles.
  - `t7112_arrival_turn_over_a_two_way_single`: no crossover drawn. One leg both ways, the other one way, so only
    arrival flavour can turn at W: the train comes in on the two-way leg onto W's arrival track, turns, and leaves W
    wrong-way on the double straight onto the same leg. `check_line` passes and `stubs_use_single` accepts both paths.
    Drop "uses xo" and the `stub_w` key check.
- **oneway_tests.rs**: the two tests as built, plus `t7112_ways_after_an_edit_match_a_reload`: the passing-loop scene
  with the lower leg in two pieces; add a siding at their joint. Every piece's way then equals the ways after a save and
  load. It fails without the extra seed pass.
- **Stop rules:**
  - A day-55 test still refused: report the refusal kind and the check that decides it. Don't widen into `turn_room`,
    `mate` or propose.rs.
  - An existing test's expected result changes (stub tests, passing loops, `group_ways`): stop and ask, per CLAUDE.md.
    The trim can move a turn priced over a two-way 2+ track; say which.
  - `held-saves.mjs` reports a line or way change: report the save, the lines and the pieces. No re-pin.

## Readers, from a search (master unless marked t7112)
- Stub turn key (`StubTurns::wrong`, owner `stub_for_walk`): `stub_w` at stubturn.rs:400, :405 (`stubs_use_single`),
  :462 (`wrong_cost`), :477 (`stub_steps`); wasm/mend_tests.rs:144; wasm/turns_tests.rs:360; wasm/wrongway_tests.rs:9.
  `stub_steps`: net/cycle.rs:758; wasm/order_table.rs:86, :180. `wrong_cost`: net/cycle.rs:1291, :1292, :1339.
  `stubs_use_single`: net/cycle.rs:949; net/validate.rs:534. Only the key's place moves, and only for walks led by
  two-way pieces.
- `stub_at` (owner stubturn.rs): stubturn.rs:126. `stub_links` (unchanged): stubturn.rs:125; pair_walk.rs:16.
- `stub_track` (kept): stubturn.rs:201, :313. `stub_part`: stubturn.rs:144 (`update_stub_turns`), :160 (test compile).
- `derive_ways` / `derive_ways_ignoring` (owner ways.rs): net/derive.rs:190; bundle_ways.rs:152, :206; ways.rs:390.
- t7112 `crossover_across`: ways.rs:159, :402, :435, :452; wasm/oneway_tests.rs:266, :267, :296.
  `crossover_through`: ways.rs:155, :421, :606. `past_crossover`: ways.rs:449.
- Derived single ways (`edge_infer`) and `StubTurns`: not stored in saves, re-derived at load, so `held-saves.mjs` is
  required.

## Deletes
- From the tree: the `stubs_use_single` rewrite, the deletion of `stub_track`, and the module doc line "any single
  included" (all back to master).
- `mend_tests.rs` `t6822_her_friesenstrasse_turns_at_her_crossover` and `t6889_her_friesenstrasse_gets_an_auto_crossover`
  (already gone in the tree): their `set_edges_oneway` rewrite, `#[ignore]`, and the artifacts/ day-48 path.
- First plan's "Not asked for" item on setting a way past a crossover: now task T-7117.

## What the player will see
On her Berlin day-55 save, a line from Friesenstrasse to Golssener Strasse is added. At Friesenstrasse the train turns at
the platform and runs back against the platform track's way, about 90 m, onto the single it came in on. Her crossover
stays where it is; this line doesn't need it. Delete it and the line still runs, with no crossover laid. Where the
singles run one way (day-56), the line turns over a crossover between them, and the game lays one (or offers it with
automatic crossovers off). Drawing or deleting a crossover no longer changes the way of the tracks it joins. Anywhere,
a terminus on a one-way double fed by a single running both ways turns without a crossover, at most 40 km/h once past
450 m. Golssener Strasse keeps its long wrong-way stretch (about 430 m): her layout, unchanged. An old save where a
crossover had flipped automatic singles two-way gets them one-way again on load. No new player text. Changelog, one raw
fix item: "Lines turn back at a terminus fed by a single track running both ways, and drawing a crossover between
single tracks no longer makes them run both ways."

## Not asked for
- Idea: the same turn where a two-way double meets a one-way double (seed per track, not per single piece). Worth a task
  only if a player meets it.
- For the orchestrator: the planner can lay a crossover the line then doesn't run over (review: 317 on day-55 without
  294). This plan removes that case at Friesenstrasse; elsewhere it is untested. I'm unsure it's worth a task.
- If she wants R55 to say it: "Track direction is player-set or automatic: singles follow their ends, and 2+ tracks keep
  their laid direction; a crossover is not an end." (23 words; one more rule for T8.)
- For the orchestrator: her two saves join checks/fixtures, which the open-source copy leaves out. Other her-save tests
  are still `#[ignore]`d on artifacts/ paths; moving the small ones is a worthwhile follow-up.

## Edit time
- No whole-world scan in a loop over stops, pairs or lines, and no cache skipped.
- (1): `crossover_across` walks one single to its next node with other than 2 ends, at nodes run walks reach. The new
  seed pass adds, per crossover at a touched run's nodes, its piece and the runs at its two ends: a few runs per edit.
- (2): smaller than round 1. Walks still skip two-way singles. New walks start only where a two-way single meets one-way
  track, for the singles an edit reaches (`update_stub_turns`), and run as far as today's walks.

## Derived state
None new. Single ways and `StubTurns` stay derived by `derive_ways` and `update_stub_turns` (equality check at
net/derive.rs for stubs). The extra seed pass exists only because a crossover is known by shape; storing the mark was
ruled out in round 1 (her drawn crossovers lack it, tail merges carry it).

## Production files
- `trainworld/sim/src/track/ways.rs#run_through#single_junction#flip_reversals#crossover_across#crossover_through#past_crossover#derive_ways#derive_ways_ignoring#track_trace`
- `trainworld/sim/src/track/stubturn.rs#stub_part#stub_at#stub_walks_at#stub_for_walk#stub_track#stub_walk#stubs_use_single`
  (the last three end equal to master)
- `trainworld/sim/src/track/wasm/tests/scenes.rs#one_way_legs#legs`
- `trainworld/sim/src/track/wasm/mend_tests.rs#load_t7112_fixture#t6822_her_friesenstrasse_turns_at_her_crossover#t6889_her_friesenstrasse_gets_an_auto_crossover#t7112_her_day55_turns_back_at_friesenstrasse#t7112_her_day55_turns_without_her_crossover#t7112_her_day56_gets_an_auto_crossover#t7112_her_day56_crossover_changes_no_way`
- `trainworld/sim/src/track/wasm/turns_tests.rs#split_singles_scene#draw_single_between#t7112_crossover_keeps_automatic_leg_ways#t7112_two_way_legs_turn_at_the_end#t7112_arrival_turn_over_a_two_way_single`
- `trainworld/sim/src/track/wasm/oneway_tests.rs#t7112_passing_loop_keeps_its_ways#t7112_bypass_keeps_its_ways#t7112_ways_after_an_edit_match_a_reload`
- `trainworld/checks/fixtures/t7112-berlin-day-55.save`, `trainworld/checks/fixtures/t7112-berlin-day-56.save` (in the tree)
- `trainworld/docs/track-rules.md` (R12, R55, R73, R80, D1 Code and Check columns), `trainworld/docs/test-scenes.md`
  (Her saves: the renamed test names)
- Read only: stubturn_tests.rs (`all_ways`, `wrong_way`, `station`), tests/scenes.rs, pair_walk.rs, shunt.rs.

## From the built tree (t7112, all uncommitted)
- **Stays as it is:** ways.rs (`crossover_across`, `crossover_through`, `past_crossover`, `run_through`,
  `single_junction`, the `flip_reversals` union, the `derive_ways` doc); scenes.rs `legs`; both fixtures; test-scenes.md
  (bar names); `load_t7112_fixture`; `split_singles_scene`, `draw_single_between`,
  `t7112_crossover_keeps_automatic_leg_ways`; `t7112_passing_loop_keeps_its_ways`, `t7112_bypass_keeps_its_ways`;
  the removal of the two old her-save tests.
- **Changes:** ways.rs `derive_ways_ignoring` (seed pass) and the `track_trace` comment; the four her-save tests and
  the two two-way-leg tests as under Tests; track-rules.md columns (test names, D1, R73 code).
- **Goes:** the stubturn.rs diff (`stub_track` deletion, `stubs_use_single` rewrite, module doc line). Revert the file
  to master (`git checkout master -- trainworld/sim/src/track/stubturn.rs` in the tree), then make (2).
- **New:** `stub_walks_at`, the `stub_part` seeds, the `stub_for_walk` trim,
  `t7112_ways_after_an_edit_match_a_reload`.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (routes move: her 12-08)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7112`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/held-saves.mjs --new <tree>/trainworld/app/src/wasm/track`
- `node trainworld/checks/gates.mjs --change fix`
- Budget: "Trip figures, sim". The orchestrator's NYC figure diff at landing (NYC is mostly doubles: a move would surprise).

## Estimate and builder
About 90 lines changed on top of the tree (stubturn.rs about 30, ways.rs about 15, tests about 45). Similar: T-6822
(+36/-18, the same stub code and her-save shape) took 93 minutes with three failed her-save runs; this starts from a
tree with the fixtures, scenes and ways half done. **About 60-80 minutes, one landing, no split.** Builder: Gemini
Neon (track work), in tree t7112.

VERDICT: simplest
