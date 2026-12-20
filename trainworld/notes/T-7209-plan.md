# T-7209 plan: hand-linked rail ends that meet are joined too (R9)

**Call made mid-build, 12-19 22:22 (orchestrator, answering t7209's question 1):** Copied her save to C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7209/fetched/t7209-warsaw-day-378.save (inside maps, so worker_copy.py can copy it into your tree as checks/fixtures/t7209-warsaw-day-378.save). Use it for the fixture, the load test and the Vite run; don't skip the fixture. Question: "The plan asks for checks/fixtures/t7209-warsaw-day-378.save as a copy of C:/Users/anita/Downloads/trainsworld-trainsworld-warsaw-day-356-day-378.save, and also a Vite game run on her save. worker_copy.py only allows copying from maps or temp (Downloads is outside). Can you copy that save into my worktree fixtures (or temp/scratch) for me, or should I skip the fixture file until landing? I would prefer you place a copy in temp or my tree fixtures so I can run t7209_her_legionowo_split_joins_on_load and the Vite check."

**Call made mid-build, 12-19 22:48 (orchestrator, to t7209):** You've run seoul_joint_marks_crossover_gap 3 times without a pass. Before the next run, write 3-5 lines in notes/T-7209.md: what the test expects, what it got, the premise your last change assumed, and what you change now. If it is an existing test whose expected result your fix moves, stop and ask (question.py) with that read instead of editing it. If the next run still fails, stop and report Fate: left with that note.

**Call made mid-build, 12-19 22:59 (orchestrator, to t7209):** Code-written review passed (artifacts/trainworld/review/t7209-review.md; read its notes, fix any small point it raises). Rebase onto master (agent-tree.mjs rebase t7209), run your full tests (agent_cargo.py test --full), the held-saves conversion check (node trainworld/checks/held-saves.mjs) since this adds a save level, and the game run on her Warsaw save; then report. A failing test: fix your code; ask before changing an expected result, loosening a check or changing a rule.

**Call made mid-build, 12-19 23:13 (orchestrator, answering t7209's question 1):** Option 1: move t6150's 4x3 setup so the 4th rail stays clear (over LEAD_M away), keeping every t6150 assert, since its claim is about merges that don't meet. The midpoint 4x3 case is now a meeting fan, and R9 says rails that meet are joined, so 4 pairs is right there: add that case to your T-7209 tests asserting the 4 pairs [(1,5),(2,6),(3,6),(4,7)], so the new behaviour is pinned rather than lost. Mid-build call in your report; rerun the full suite and report. Question: "Full Rust suite passed 1148/1149; only conns_tests::t6150_a_wider_end_meets_a_narrower_one_in_a_fan failed on (4, 3): expected 3 pairs, got 4 [(1, 5), (2, 6), (3, 6), (4, 7)]. Cause: set_route_join([2000, 0]) on 4x3 picks the midpoint between wide slots 1 and 2 and lays a meeting 4-to-3 fan with Join::Link ends (route.rs:2064). Previously meet_pairs_skip skipped the Link ends during b.paste, leaving 3 pairs; with T-7209, R9 joins the 4th meeting rail (3, 6). Options: (1) adjust t6150 setup for 4x3 (e.g. set_route_join at y=2.0 so narrow picks 3 of wide 4 tracks and the 4th stays 4 m away, > LE"

**Call made mid-build, 12-20 00:33 (orchestrator, answering t7209's question 2):** Option 2, for 4x3 only, and undo the Join::Auto setup change: test setups lay track the game's way, and the game lays these ends as Link (Auto is the old-save shape). In the game's own 4x3 layout the end eases make rails 3 and 6 meet, so R9 joins them and 4 pairs [(1,5),(2,6),(3,6),(4,7)] is the right result; say so in a one-line comment naming R9 and T-7209. Keep 3x2 and 4x2 as they are. If the midpoint 4-pair test you added earlier now checks the same thing, keep only one of them. Mid-build call in your report; rerun the full suite and report. Question: "Close check flagged my t6150 change (clearing n_edge ends to Join::Auto) because the 23:13 call asked for a geometry move on 4x3. I tried y=2.0 first and found no geometry move works for 4x3 while n_edge stays Join::Link: drop_cross_pairs reduces the full mesh to Auto fan [(1,5),(2,6),(3,6),(4,7)], settle_old_joins keeps the 1-to-1 Link pair (4,7) even when 4 m apart instead of meeting (3,7), and b.paste end_eases then eases 4 onto 7 and pushes 3 onto 6 (distance 0), where R9 joins (3,6). Symmetric for slots 1..3. Options: (1) approve clearing n_edge ends at n to Join::Auto in t6150 (either fo"

Written 12-19 against master bd4d8edfe. Paths are under `trainworld/sim/src/track/` unless they start otherwise. Nothing
was built; the cause was read from the code and confirmed on her save by decoding it and loading it into master's WASM in
Node (no Vite run was needed). Same approach as her ask, no visible extras, no refusal or rollback added.

## Cause (confirmed on her save)

Her save `Downloads\trainsworld-trainsworld-warsaw-day-356-day-378.save` (level 102), node 730:
- All three tracks of piece 836 end there as **`Join::Link`** (hand-linked), with ids 651092 (offset 0), 651094 (-4 m),
  651096 (-8 m). Piece 728's two tracks end there as `Auto` with ids 666624 (0) and 666626 (-8). Node 730 stores one
  pair only: (651094, 700539), 836's middle onto single 833. So 836's outer ends are links with no pair: "connects to
  nothing" (tracks.rs `Join::Link`).
- The rails meet exactly: in the shared frame 836 is drawn at -7.26 / -3.26 / 0.74 m at 730, 728 at -7.26 / 0.74,
  833 at -3.26 (`track_rows_of`). Distance 0, well inside `LEAD_M` (0.5 m).
- `Network::meet_pairs_skip`, R9's one owner, filters every end with `x.at.linked` out before pairing. That is the
  only filter that bites here: ids are set, both pieces have 2+ tracks, sides differ, neither end has a pair, and
  `off_track_in` has nothing to refuse (836 against 728 is a 3-to-2 taper; the two outer pairs are a plain fan, no
  crossing, no diagonal). So the edit-time step, the load heal (`pair_met_ends`), I6 and `unjoined_meets` all skip it.
- The writer that dropped the two pairs is not in the save. The same shape at node 727 (three-track 709 into 728 + 833)
  kept its outer pairs, and there 709's ends are `Auto`; at 730 they are `Link`. Whatever removed them, the fix below
  makes it harmless, as T-7118 did for loose ends.
- Her save has 5 linked, unpaired ends on 2+ track pieces, at nodes 230, 529 and 730. Only ends whose rails meet a rail
  across get paired; real stubs stay as they are.

## Simplest model and invariant

**Invariant (R9 as written): at a node, every unpaired rail end of a 2+ track piece whose rail meets a rail of
another 2+ track piece across the node within `LEAD_M` is paired, hand-linked or not.**

The pairs stay stored (no deriving). The change is to stop excluding `Join::Link` ends in the one owner. Why that is
safe and nothing simpler exists:
- Players can't make an end linked-with-no-pair on purpose: there is no tool that deletes a pair (T-7118 review, point
  2). Every writer that marks a 2+ track end `Link` pairs it with its continuing track in the same edit
  (`manual_crossover.rs` `wire_crossover_end`, `crossovers.rs` crossover split halves, `route.rs` `link_end`). So an
  unpaired link on a 2+ piece is always a lost pair, the same class as the loose ends T-7118 handled.
- Linked singles (the case the exclusion protects: a crossover end lying onto a track of a wider piece) stay out
  through the existing `edge_tracks < 2` filter.
- Patching the writer instead: it isn't known, and about 20 producers write `Op::Conns`.
- Drawing unpaired ends as gaps: map and model would agree, but she would have to redraw (goal Track 3 wants the
  joint to work).

**Rule rows: 0 added, 0 removed, 0 rewritten.** R9 already says "rails of multi-track pieces that meet there are
joined", with no exception for linked ends; the code is brought in line with it. The R9 tests column gains the new
fixture-free test name (rule text unchanged).

## Changes

- **net/conns.rs** `meet_pairs_skip`: the end filter drops `x.at.linked`. A linked end that gets a pair stays `Link`
  (its moves come from its pairs, which is now right); only `Join::Loose` ends go on `clear_loose`, as today. The doc
  comments on `meet_pairs` and `meet_pairs_skip` lose "non-linked".
- **save.rs** `MET_PAIRS_LEVEL` goes to 103, its doc comment saying hand-linked ends are included; new level file
  **sim/save-levels/T-7209.level** (no new bytes). Saves below 103, hers included, run `pair_met_ends` once on load.
- **tracks.rs** `Join::Link` doc comment: an end with no pair connects to nothing, unless its rail on a 2+ track piece
  meets one across, which R9 joins (`meet_pairs`).
- **docs/track-and-service.md**, the joins paragraph (§6.2, "At the end of `lay_joins`..."): "each end still without a
  pair, hand-linked ones included, takes...". docs/track-rules.md R9 tests column: add the join test below.
- Tests (below): one new edit-path test, one new fixture test, one test setup rewritten.

## Deletes

- The `x.at.linked` condition in `meet_pairs_skip`'s end filter (conns.rs).
- "non-linked" in the `meet_pairs` / `meet_pairs_skip` doc comments; "(a deleted connection)" in `Join::Link`'s.
- Nothing else. `store_joins`' added-end step (conns.rs, "free rail within `LEAD_M`") is a second copy that still skips
  linked ends; it only handles fresh ends, and the fold stays with the code health review (as T-7118 left it).

## Readers, from a search (owner of the rule: `Network::meet_pairs_skip`, net/conns.rs:626)

- `meet_pairs` / `meet_pairs_skip`: net/conns.rs:622 (`meet_pairs`), :714 (`pair_met_ends`, the load heal);
  world/reroute.rs:102 (`lay_joins`, every track edit); invariants.rs:537 (I6); wasm/snapshot.rs:184
  (`unjoined_meets`, read by checks/held-saves.mjs:138-141); wasm/mend_tests.rs:1422, :1445.
- `MET_PAIRS_LEVEL` (owner save.rs:473): save.rs:474 (assert), wasm/saves.rs:263 (load), wasm/mend_tests.rs:1443
  (loads the T-7118 fixture without the heal; still finds its 7 cuts at 103).
- `EndAt::linked` other readers (unchanged): net/conns.rs:331, :441, :510, :594, :823, :851, :858, :915, :921, :1026,
  :1039-1040, :1056-1057.
- Tests relying on a linked end with no pair staying cut: wasm/gap_tests.rs:289-301 (`seoul_joint_marks_crossover_gap`)
  only. Other `Join::Link` test uses (connect_tests.rs:739, :849; flyover_tests.rs:55; trackedit_tests.rs:162) assert
  that a single is linked, untouched.

## What the player will see

On her Warsaw save, once loaded in the new build, the two outer tracks at the Legionowo split (node 730) are joined to
the double toward the flyover junction, as they are drawn. Adding Legionowo east to Line 3 then makes a round trip
(southbound down 728's west track onto 836's southbound track; northbound the same way up). Lines keep their stored
routes on load; a line routes through the joint the next time it is drawn or edited. Any other joint in any save where
a hand-linked rail end lost its pair but still meets the rail across is joined the same way, on load and at the next
edit nearby. No new text, control or refusal.

Changelog (builder adds): area track, `--fix`: "Tracks drawn meeting at a junction are joined again where one side had
been connected manually; saves are fixed on load." `--note "extends unreleased T-7118"`.

## Not asked for

- Should a rail end that connects to nothing be drawn with a visible end (a short gap or end mark) on the map, so a cut
  like this one shows before a line fails there? Out of this build either way.
- T-7199's Context also asks to "mark a loose end drawn as joined (her Legionowo case)". With this invariant that state
  can't exist, so that clause can be dropped from T-7199 (orchestrator's call, no question for her).

## Goals

No goal gets less true. Track 3 gets truer. The load heal never moves a rail. One existing edge carries over: the T-7118
review's finding 1 (an end up to 0.5 m off, paired by an edit's first `lay_joins` call, can be eased by the second)
now also covers hand-linked ends. Her joint lines up exactly, so nothing moves there; that edge stays a separate
follow-up if the orchestrator files it.

## Edit time

Per edit, `meet_pairs_skip` still reads only the edit's nodes and the end nodes of touched pieces, pairwise over at
most `MAX_TRACKS` ends a side; a few more ends pass the filter. No whole-world scan, no loop over stops or lines, no
cache skipped. The load heal's one all-nodes pass now runs once for saves at 102 too.

## Derived state

None. Pairs are stored; the heal and the edit step write them through `set_conns` / `Op::Conns` (undo covers the edit
step, as today).

## Tests

- **wasm/join_tests.rs** `t7209_a_hand_linked_end_that_meets_is_joined`: from `three_to_two()` (her shape: 3 tracks
  into 2), set the wide piece's ends at the joint to `Join::Link` with their pairs kept, then run an `Op::Conns` that
  removes the outer pairs. Must show: after the edit the node's pairs equal the pairs before (as
  `t7118_an_edit_joins_rails_that_meet` does for plain ends), and the ends are still `Link`.
- **wasm/mend_tests.rs** `t7209_her_legionowo_split_joins_on_load` (fixture `checks/fixtures/t7209-warsaw-day-378.save`,
  a copy of her save; private, skipped when absent, as `load_fixture_save` does). Must show: loaded at its own level,
  `unjoined_meets` is empty and 836's two outer tracks at node 730 carry on onto 728 (`track_on`); loaded at
  `MET_PAIRS_LEVEL`, `meet_pairs` finds node 730 with both pairs; every line's path and back path are the same in both
  loads; on the healed load, adding Legionowo east (node 756) as Line 3's last stop through the same call the stop
  click uses leaves Line 3 not broken.
- **wasm/gap_tests.rs** `seoul_joint_marks_crossover_gap`: its setup's cut (a linked slot with its pair removed) now
  heals at the next edit. Rewrite only the setup so the cut is one R9 leaves open, a slot whose rails end more than
  `LEAD_M` apart at M, laid the way the game can leave one; every assert unchanged. If no such setup keeps the
  asserts, stop and report the test, what it expected and what it got (CLAUDE.md "A failing test").
- `t7118_her_warsaw_joints_heal_on_load` must still pass unchanged (its fixture loads below 103 and heals).

## Done command

- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (joins decide routes).
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/held-saves.mjs` (the
  load path changes; routes must stay as pinned and every held save loads with no unjoined meet).
- One game run on the builder's own Vite with her save: load, add Legionowo east to Line 3, Line 3 runs (no broken
  mark). Screenshot of the joint at node 730 (lon 20.94753, lat 52.39681).
- `node trainworld/checks/gates.mjs --change fix`.
- Budget row "Trip figures, sim": the orchestrator's NYC figure diff at landing (expected: no change, since the heal
  doesn't reroute).

## Production files

- trainworld/sim/src/track/net/conns.rs#meet_pairs_skip#meet_pairs
- trainworld/sim/src/track/save.rs#MET_PAIRS_LEVEL
- trainworld/sim/save-levels/T-7209.level
- trainworld/sim/src/track/tracks.rs#Join
- trainworld/sim/src/track/wasm/join_tests.rs#t7209_a_hand_linked_end_that_meets_is_joined
- trainworld/sim/src/track/wasm/mend_tests.rs#t7209_her_legionowo_split_joins_on_load
- trainworld/sim/src/track/wasm/gap_tests.rs#seoul_joint_marks_crossover_gap
- trainworld/docs/track-and-service.md
- trainworld/docs/track-rules.md
- trainworld/checks/fixtures/t7209-warsaw-day-378.save (copy of her save; private fixtures folder)

## Estimate and builder

T-7118 landing 2 was the same kind of change (one filter in `meet_pairs_skip`, a level bump, a fixture test; +27/-23
lines): launched 22:40, landed 23:43 (launches.jsonl:1760, landings.jsonl:1258), about 60 min with check and landing.
This adds one small join test and a test setup rewrite: **about 50-60 min, Gemini Neon** (track work).

VERDICT: simplest
