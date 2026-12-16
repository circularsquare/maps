# T-6685 plan: shared test scenes lay track the game's way

**Call made mid-build, 12-16 03:58 (orchestrator, to t6685):** Neon review PASS (artifacts/trainworld/gemini/t6685-review.md): F2's runrows prediction in the plan was wrong, and nothing was weakened. Now finish landing 1: the rest of its L1 tests, the full default suite once (agent_cargo.py test), agent_cargo.py check, gates, and report. A failing test: fix your own scene code; ask before you change any expected result.

**Call made mid-build, 12-16 04:13 (orchestrator, to t6685):** Diagnosis dg6685 (Neon, r-c22fcc64; notes/T-6685-diagnosis.md in your tree): all three failures are in the new scenes, not master. (1) t4035 x2: chain_with_tracks places stations w and e before triple() narrows the approaches, so set_parts_tracks splits outside them and leaves 2-track stubs under w and e. Lay the approaches at 1 track before placing the end stations (a per-piece track count in chain_with_tracks, for example [1, 3, 3, 1]) and drop that set_parts_tracks call. (2) t4034: four_tracks() runs with auto crossovers on, and laying lines with the via inserts three crossovers that split xm and my. The old scene had none, so lay this scene with auto crossovers off. Keep every expected result. Then run the three tests by name, the L1 filter, the full default suite once, agent_cargo.py check, gates, and report.

**Call made mid-build, 12-16 04:28 (orchestrator, to t6685):** From the orchestrator (spinning alert, t4035_anchor_on_three_tracks run 3 times without a pass): each rerun hit a new failure, so carry on, but no more trial setups. Before the next run, read the code for why X and Y joined the way they did (OneWayReach) and lay the fixture the way a player would in the game. If the game can't lay the shape the test needs, or a fix would change the test's expected result, stop and report it with what it expected and got.

**Call made mid-build, 12-16 04:29 (orchestrator, answering t6685's question 1):** Yes: draw W-X, X-M, Y-E, then M-Y for both wide scenes, keeping node ids and the standard double chain in its original order. A player can lay track in that order, so it is the game's way, and the expected results stay as they are. Don't change store_joins in this task. In your report, describe the asymmetry you found in two or three lines: a single drawn onto the end of a wider piece joins one track, one way (Y), while a wider piece drawn onto a placed single fans onto all its tracks (X), plus the store_joins limit on a double meeting a quad. I'll check it against T-6491 and T-6612 and file it if it is a game fault. Question: "T-6685 L1: drawing [1,3,3,1] then placing one-platform ends fixed OneTrackHere. Now line 0 gets OneWayReach. Diagnostic moves at X show all three tracks correctly fan onto the earlier single. At Y the last single is Join::Link to only key 1, only a westbound move. net/conns.rs store_joins also limits a new double onto an existing quad. May I draw W-X then X-M then Y-E then M-Y for both wide scenes so new wide rails fan onto placed approaches, keeping node IDs, with the standard double chain still in its original order? I would use that order when widths[2] > widths[3], sharing the other route "

Written 12-15 against master d7f65f4ae, read-only. Paths are under `trainworld/sim/src/track/` unless they start with
`trainworld/`. Source: notes/test-survey-2026-12-15.md (rows cited as S1, S2 ...). Nothing here was run.

## Simplest model and invariant
- **Invariant: a test scene holds only what a player's edits make, and a test reads it as the player sees it.**
  - Track, ways, joins and stations come from TrackApi edit calls: `add_route` (at the final track count),
    `add_track`, `set_tracks_way`, `set_parts_tracks`, `add_station` / `add_station_as`, `set_line_with_trains`,
    `add_line_via` (which track a line takes), `construct_all`, upgrades.
  - A hand-written record is an older save's shape or a break a rule check must catch, and goes through
    `test_util::from_old_save` with its reason. Nothing else.
  - Services are read settled, as the clock worker leaves them after every answered edit.
- **Why this removes the churn:** a rule change (fans, joins, eases, stored ends, when services update) then reaches
  the scene the way it reaches a player's network. Only a test that asserts the changed rule fails. A hand scene can't
  drift from the rules, and nothing in it is left to "tweak" to make a failure go away (S10: T-6551 rerun 20).
- **Why nothing simpler works:**
  - `lay_piece` (T-6583) only checks that kept keys keep their ends. The records are still hand-built: they lost eases
    in 10 tests in T-6551 and fought the 4x2 fan in T-6150.
  - Deleting the tests would lose the only checks of R14 and R2 (S9).
  - One settling reader would mean editing 430 `a.w.svc` reads in 69 files. New tests could still skip it.
    `run_answered` is the one choke point every owed edit passes (readers table), so the settle goes there, test
    builds only (L4).
- **Track rules:** adds 0 rows, removes 0. No test is deleted and no assert changes, so no row loses a check. R2
  (`t4024_side_and_refusals`) and R14 (`trackplat_tests.rs`) keep their tests; only the scenes under them change.

## Scope boundary
- **The world kit stays:** `tests.rs` `node`, `edge`, `single`, `edge_with`, `station`, `line` on a bare TrackWorld.
  That is 337 pieces and 171 stations in 38 files.
  - Its tests are about services and timing. Moving them onto `add_route` would turn their hard corners into curves
    and change round trips, which are expected results.
  - L2 only makes `edge_with` mark its ends laid, as the route tool does. That fixes the one way the kit differs from
    the game for joins (T-6583 tried this: only legacy_merge's eases moved).
- **Also kept:** `bench::synth` and `random_op` (S3: generators). Raw bytes, strides and `convert()` returns (S25-S27)
  are not this task's causes; they are a possible follow-up.

## Landings (each one tree, Neon, files below)
**L1, T-6685: "The chain scenes lay their tracks and lines with the toolbar's calls"** (the family behind most churn:
T-6150 x2, T-6551 x4 tables, T-6583; tests t4034, t4814, on_a_pair, t4035 x2, t6150).
- New in `wasm/tests/scenes.rs`: `chain(api, bypass_y: Option<f64>) -> Chain`.
  - Doubles W (0) - X - M - Y - E (8000), 2 km each, drawn one by one, so X, M and Y are plain joints.
  - Stations at W and E with the station tool. With `bypass_y`, a single X - Y bowed through (4000, `bypass_y`).
    addtrack and connect pass 400. trackflip passes 400 or -400 by running side, as its copy does now.
  - The api comes in already set up (auto crossovers off for trackflip and trackplat), because they turn auto
    crossovers off before the first route.
  - Handles: `nodes`, `xm`, `my`. Laid through `Build`, so the rule checks run (scene 11, plus `scene_tests::scene_chain`).
  - It must issue the same calls in the same order as the copies it replaces, so ids match.
- `wasm/trackdraw_tests.rs#four_tracks` on `chain`:
  - X - M - Y as four tracks: drawn at 4 with `add_route`, or `add_track` twice where the test needs the new tracks
    loose at the segment's ends.
  - Ways [both, both, east, west] by `set_tracks_way`.
  - Each line's track by `add_line_via(l, quad, k, mid)` on run 0. The return then takes the partner lookup's track,
    which is what the hand path wrote (`ret_k`).
  - Deletes the path rewrite and the `app_k` fan guess.
- `wasm/trackplat_tests.rs#triple#east_pair#set_line` the same way.
  - Approaches as singles by `set_parts_tracks(.., 1)`, three tracks [both, west, east], `set_station_tracks` as now.
  - `east_pair` becomes `add_line_via` on slot `key`.
  - The deliberately refused `jump` path (t4035) stays hand-written: it is a break the check must catch. It starts
    from the `stop` line's own `line_path(stop)` and `back_path(stop)` (`east_pair` is gone), with the one entry on
    `ps[1]` moved to key 0 as now.
- **Stop:** if a shape needs a record no tool lays, keep that site behind `from_old_save` with its reason, list it, and
  go on. If a test fails only on the new scene, stop and report the test, what it expected and got, and the scene step.
  Never edit an assert.

**L2: "The other chain copies and the world kit's pieces lay as the game does"**, {after:L1}.
- `wasm/trackpaths_tests.rs#chain#lay`: `chain` is deleted, and callers use `scenes::chain`.
  - `lay` becomes: `set_tracks_way` for ways; the count drawn at width, or `add_track` for new tracks loose at the
    segment's ends.
  - Its arbitrary `loose` slot lists (t4033's `[1]`, conns t4826's cases) go through `from_old_save` where no tool
    leaves that slot loose. t4826 already simulates an unconverted old joint.
- Two more scenes move onto `chain`:
  - `wasm/bundle_ways_tests.rs#quad`: `add_track` twice gives the outer two loose. The S1 note in T-5599 said this
    waited for "loose ends by the player's path".
  - `wasm/addtrack_tests.rs#scene`, `wasm/connect_tests.rs#scene` and `wasm/trackflip_tests.rs#scene` are the same
    calls: they fold onto `chain(.., Some(y))` plus their own later edits (M's station, the pinned bypass).
- `tests.rs#edge_with`: lays through `test_util::lay_piece` (ends marked laid). `legacy_merge_tests.rs` calls
  `from_old_save` itself: it is an old save's shape.
- `tests.rs#single_platform_terminus` (S2):
  - `TrackApi::of_world`, then `add_station_as(.., TEMPLATE_SINGLE, 0, ..)` on the laid end, then `into_world`, as
    `terminals_at_dead_ends` does.
  - Its callers (vias stop_twice and two_way_single_track, nudge) are unchanged.

**L3: "Four-track stations, the flat crossing and 16 tracks laid by the player's path"**, {after:L2}.
- `wasm/plats_tests.rs#quad_stations`: `set_tracks_way(q, 0..4, both)` replaces the `lay_piece` record edit. Keep the
  layout: `scenes::straight(4)` changes t5199's refusal, per its own comment.
- `wasm/plats_tests.rs` `t4772_a_loop_from_an_aa_anchor...`: the AA double by `set_tracks_way` on an `add_route` double.
- `capacity/tests.rs` `a_flat_crossing_is_held_per_track_on_a_wide_piece`:
  - Doubles s1 - a and b - s2, 4 tracks a - b drawn at 4, ways by `set_tracks_way`.
  - The crossing double by `add_route` across it, on `api_rich`, handed to the world kit with `into_world`.
  - e0 and e1 on their tracks by `add_line_via`. The `approach` closure and `wide_keys` go.
- `wasm/addtrack_tests.rs` `t4024_side_and_refusals`: 16 tracks by `add_track` up to the refusal.
  - If `add_track` refuses before 16 for room, the raw write stays behind `from_old_save` ("16 tracks no tool
    reaches").
  - docs/test-scenes.md "Not here yet" says which happened.
- Gate: `trainworld/checks/gates.mjs#rawTrackWrites` also counts `TrackRec {` literals and `Tracks::from_recs(` in sim
  test files, so the ratchet covers hand records too. `checks/gates.test.mjs` gets one case for each.

**L4 (new task, P3): "Test edits settle their services as the game does"**, {after:L1}, about 60 min.
- `wasm.rs`: a test-only TrackApi field `settle_each`, true from `TrackApi::new`.
- `wasm/edits.rs#run_answered`: when set, `settle_owed()` after the answer, as the clock worker's follow-up does.
- Opt out (`a.settle_each = false`, one line naming why) only in tests about owed work. These are the files that
  assert `settle_owed()` or `owes()`: tests/answer_tests, scan_tests, t1071, bus, runrows, stop_pass, t4116, t5466,
  invariants_tests.
- The bare `a.settle_owed();` setup lines in the rest become no-ops and are deleted. Asserted calls stay.
- `tests/scenes.rs#Build::finish`: drop its `self.a.w.settle_owed()`. It went to the world, skipping `pay_owed`'s
  trains noted and bought.
- **Stop:** list every test that fails with the switch on. One outside the owed-work list goes in the report (it
  reads a state the player never sees); don't opt it out on your own.

**L5 (new task, P3): "Expected numbers worked out from their constant"** (S6, S8, S29, S30). It needs its own short
plan pass to name the constants. The 17 fleet-cap tests are in T-6412's cause tables.
- Loop scenes (`barbell`, `teardrop_west`, `balloon_fixture`, `barbell_stem`) sized from the reversal cost.
- `merge_waits_are_at_the_join` works out rho and the Kingman mix from the lines' tph.
- Fleet counts go through the cap helper. Ramp and turnback scenes are placed from `RAMP_FLOOR` (params.rs) and the
  others.
- Proof: change each constant in the tree. On master the tied tests fail; on the tree they pass.

## How each landing proves it changed setup only
1. Before any edit (the tree equals master), run the landing's filters and record the pass count. Plant each fault
   below, run, and save the failing test names to the scratchpad. Undo the fault.
2. After the rewrite:
   - the filters and `agent_cargo.py test` pass with the same counts;
   - `#[test]` counts per file are unchanged, and no `#[ignore]` is added;
   - `git diff` changes no `assert` line outside the helper bodies.
3. Plant each fault again. The failing set must contain step 1's set. A test that failed on master and passes now has
   lost its check: stop and report it.

Faults:
- **F1** (L1-L3): `Tracks::run_ways` (tracks.rs) ignores the stored way and returns `default_way` for every slot. It
  should fail t4034, t4035, t4033, the bundle_ways and conns tests, and t5199.
- **F2** (L1): `entry_tracks` (wasm/snapshot.rs) gives every entry track 0. It should fail t4034 and runrows.
- **F3** (L2, the world kit, S13): in net/cycle.rs `(d.one_way || d.balloon())` becomes `d.one_way`.
  `a_balloon_turns_back_at_its_first_stop` must fail.
- **F4** (L3): `Crossing` resources built per piece instead of per track (where capacity keys them).
  `a_flat_crossing_is_held_per_track_on_a_wide_piece` must fail.
- **F5** (L4): `TrackWorld::settle_owed_step` skips `services_weekend`. The t1071 weekend tests must fail.

Held saves: no production code changes in L1-L3, and L4's switch is test-only, so held saves are untouched; no
held-saves run.

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `four_tracks` | wasm/trackdraw_tests.rs:20, :75; wasm/runrows_tests.rs:173; wasm/vias_tests.rs:120 | scenes.rs (`chain`) |
| `triple`, `east_pair` | wasm/trackplat_tests.rs:20, :69, :110, :126, :130, :132, :139, :155, :173, :177, :179 | scenes.rs |
| `chain`, `lay` | wasm/trackpaths_tests.rs:18, :35, :57, :62, :108, :127, :147, :160-163; wasm/conns_tests.rs:6, :53-56, :85-88, :111-114, :134-137, :152-155, :176-179, :195, :1356; wasm/gap_tests.rs:3, :172-175; wasm/platpic_tests.rs:374, :465, :484, :594, :643, :768, :976, :1012 (helpers only) | scenes.rs; `lay` stays in trackpaths_tests |
| chain copies `scene` | wasm/addtrack_tests.rs:73 (11 uses); wasm/connect_tests.rs:407 (3, plus bundle_ways_tests.rs:6, 5 uses); wasm/trackflip_tests.rs:176 (20) | scenes.rs |
| bundle_ways `quad` | wasm/bundle_ways_tests.rs:38, :76, :127, :160, :182, :206, :224, :240, :267 | scenes.rs |
| `quad_stations` | wasm/plats_tests.rs:309, :371, :409, :440, :456, :565 | plats_tests.rs |
| `edge_with` | tests.rs:80, :85, :90, :235, :286, :2510, :2531; capacity/tests.rs:73, :1005-1006; derived_route_tests.rs:327-328; derived_tests.rs:26; legacy_merge_tests.rs:308; transition_tests.rs:133; wasm/plats_tests.rs:343; wasm/stop_pass_tests.rs:319; wasm/tests/route_tests.rs:574, :645; wasm/turns_tests.rs:146-147 | tests.rs |
| `single_platform_terminus` | tests.rs:102; nudge/tests.rs:129; wasm/vias_tests.rs:280 | tests.rs |
| `wide_keys` | capacity/tests.rs:1020, :1026-1027, :1033-1034 | inline, goes |
| `run_answered` | wasm/edits.rs:157; wasm/crossovers.rs:1687; wasm/draw.rs:580; wasm/links.rs:826; wasm/platforms.rs:936, :952; wasm/stations.rs:338 | edits.rs |
| `rawTrackWrites` | trainworld/checks/gates.mjs:111, :139; trainworld/checks/gates.test.mjs:11-24 | gates.mjs |

## Deletes
- The `TrackRec` literals and path rewrites in `four_tracks`, `triple`, `east_pair`, `set_line`, trackpaths `lay`,
  bundle_ways `quad`, `quad_stations`, the flat crossing's `approach` and `wide_keys`, and `t4024`'s 16-track write
  (if a tool reaches 16).
- trackpaths `chain`, and the three copied `scene` bodies.
- The `// T-6583:` markers at trackplat_tests:38 and :47, bundle_ways_tests:63, addtrack_tests:227 and tests.rs:93.
- L4: the no-op `a.settle_owed();` setup lines, and `Build::finish`'s world settle.

## What the player will see
Nothing. Test files only, plus one test-only switch (L4) and a gate. No player text, no changelog item.

## Not asked for
None needed. Idea, not in the build: move the world kit's straight corridors onto `scenes::straight` in a later pass,
once L5 makes their numbers follow their constants.

## Edit time and derived state
Edit time unchanged: no production path changes; L4's settle runs only in test builds. Derived state: none.

## Production files
- L1: sim/src/track/wasm/tests/scenes.rs#chain#Chain#scene_tests; sim/src/track/wasm/trackdraw_tests.rs#four_tracks;
  sim/src/track/wasm/trackplat_tests.rs#triple#east_pair#set_line; trainworld/docs/test-scenes.md
- L2: sim/src/track/wasm/trackpaths_tests.rs#chain#lay; sim/src/track/wasm/conns_tests.rs#*;
  sim/src/track/wasm/gap_tests.rs; sim/src/track/wasm/bundle_ways_tests.rs#quad;
  sim/src/track/wasm/addtrack_tests.rs#scene; sim/src/track/wasm/connect_tests.rs#scene;
  sim/src/track/wasm/trackflip_tests.rs#scene; sim/src/track/tests.rs#edge_with#single_platform_terminus;
  sim/src/track/legacy_merge_tests.rs; trainworld/docs/test-scenes.md
- L3: sim/src/track/wasm/plats_tests.rs#quad_stations#t4772_a_loop_from_an_aa_anchor_closes_on_its_own_platform;
  sim/src/track/capacity/tests.rs#a_flat_crossing_is_held_per_track_on_a_wide_piece;
  sim/src/track/wasm/addtrack_tests.rs#t4024_side_and_refusals; trainworld/checks/gates.mjs#rawTrackWrites;
  trainworld/checks/gates.test.mjs; trainworld/docs/test-scenes.md
- L4: sim/src/track/wasm.rs#TrackApi#new; sim/src/track/wasm/edits.rs#run_answered;
  sim/src/track/wasm/tests/scenes.rs#Build; the owed-work test files above (opt-out lines); the files with bare
  `settle_owed()` setups (T-6460's 15)

## Done command, fixtures, budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (full default suite), plus the per-landing filters
  for the fault runs (`scene_tests trackdraw trackplat runrows vias` for L1, and so on).
- `node trainworld/checks/gates.mjs --change refactor`. For L3 also `node --test trainworld/checks/gates.test.mjs`.
- Fixture to copy: `scenes::node_station` (the same chain, laid through `Build`) and `scenes::four_track`.
- Budget: "Trip figures, sim" without `--full`. No figure diff (no service code changes), no benchmarks, no game
  checks.

## Overlap
- T-6671 (running, turnback spot) may move turnbacks that `chain` scenes lay with auto crossovers on. Take the L1
  baseline after it lands.
- T-6686 deletes `t4914_rebuild_keeps_converted_pairs` in conns_tests, which L2 edits: land T-6686 first.

## Estimate
- Similar runs: T-5590 (scene library) 61 min; T-6583 (fixture writes, +87/-27 lines, reruns) 105 min; T-6501 (spread
  test moves) 248 min across reruns.
- L1 about 90 min; L2 about 80; L3 about 90; L4 about 60; L5 about 90 once planned. Neon builds L1-L3 and L5 (track
  test work); L4 can be Neon too.

## Plan check answers (notes/T-6685-check.md)
- Bypass bow: right. trackflip's bow flips with the running side, so `chain` takes `bypass_y`, and the api comes in
  with auto crossovers already off where a copy turns them off first.
- `jump`: right. It reads `line_path(stop)` and `back_path(stop)` from the `stop` line.

## Tasks to file
- **L2: Chain copies and world kit pieces lay the game's way**
  - Context: Landing 2 of notes/T-6685-plan.md, after T-6685.
    - trackpaths `chain`/`lay` and bundle_ways `quad` move onto `scenes::chain` with `add_track` and
      `set_tracks_way`.
    - The addtrack, connect and trackflip scene copies fold into it.
    - `edge_with` marks its ends laid. `single_platform_terminus` uses the station tool.
    - Land T-6686 first. About 80 min, Neon.
  - Goal: Fewer worker runs stop on tests that broke only because these scenes were built by hand.
- **L3: Four-track stations, flat crossing and 16 tracks laid by tools**
  - Context: Landing 3 of notes/T-6685-plan.md.
    - `quad_stations`, the AA loop, the flat crossing test and t4024's 16 tracks are laid with `set_tracks_way`,
      `add_route`, `add_track` and `add_line_via` instead of hand records.
    - The raw-write gate also counts `TrackRec` literals.
    - About 90 min, Neon.
  - Goal: These tests stop breaking when a track rule they don't check changes, and new hand records are refused.
- **L4: Test edits settle their services as the game does**
  - Context: Landing 4 of notes/T-6685-plan.md.
    - In test builds, `run_answered` settles after each answered edit, as the clock worker does. Tests about owed
      work opt out.
    - The no-op `settle_owed()` setup lines go.
    - The survey counted 50 failures from reads before services settled. About 60 min, Neon.
  - Goal: The next change to when services update doesn't break tests that only check something else.
- **L5: Expected numbers worked out from their constant**
  - Context: Landing 5 of notes/T-6685-plan.md; a short plan pass names the constants first.
    - Loop sizes come from the reversal cost, and `merge_waits` from the lines' tph.
    - Fleet counts go through the cap helper (T-6412's cause tables), and ramp scenes are placed from `RAMP_FLOOR`.
    - About 46 survey failures. About 90 min, Neon.
  - Goal: Changing a default like the reversal cost or the fleet cap doesn't break tests that only rely on it.

VERDICT: simplest
