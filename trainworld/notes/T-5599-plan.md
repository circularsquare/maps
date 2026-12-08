# T-5599 plan: the rest of the track tests onto library scenes

Stage 1 landed in 330b1506f (see notes/T-5599.md). This plan covers what is left. Test files and docs only; no
production file changes.

## Simplest model and its rule

The problem: some track tests start from layouts no player can build (raw `TrackWorld` edges, raw `Op::Edge` track
records, a crossover laid through the private `plan_crossover`), and seven files each lay the same straight corridor
by hand. A test on a layout the tools never make can pass on states that never happen; T-5578's first run was lost
to exactly that (launches.jsonl 2026-12-07 05:47: "Root cause: test setup, not the fix").

Model: **one owner, `sim/src/track/wasm/tests/scenes.rs`**. Every track test's starting layout comes from a scenes.rs
builder (laid through `Build`: player tools only, rule checks I0-I4 on every step), and the test varies it only by
player edits. A builder may take parameters (`teardrop_tail_len` already does). Rule: no track test lays its start
through raw `TrackWorld` edges, `Op::Edge` with hand-made track records or `plan_crossover`, except the "Keep" list
below, each with its reason. Removing `lay_test_crossover` takes away the one helper that made the crossover back
door easy.

## Landing 1: the straight corridor, the crossover, the straight single (mechanical; Sonnet)

1. **`scenes::straight(tracks, len, stations: &[(f64, &str)]) -> Straight { a, stations }`**: a straight route 0..len
   at `tracks`, stations by the station tool (120 m, side for 1-2 tracks, island across 4), not built, no line,
   `finish(&[])`. It replaces these hand-made copies. The tests add their own lines, `construct_all` and
   `set_auto_crossovers(false)`, all player edits.
   - runs_tests.rs `corridor(tracks, xs)` (line 16) and its 13 calls (37, 61, 93, 119, 157, 174, 184, 214, 236,
     263, 292, 324, 345); `end_line` (385) and its calls runs_tests.rs 424, 439, 449 and polylines_tests.rs:305;
   - turns_tests.rs `double(auto)` (18) and `double_line(auto, l)` (35); calls 36, 82, 162, 178, 198, 272, 285, 321,
     369;
   - copy_tests.rs `anchored_corridor` (123); calls 149, 193. It uses `TrackApi::new(-73.985, 40.758)` (an NYC frame),
     not `api_rich`. Fold it only if both tests pass unchanged; otherwise keep it, with the reason;
   - stubturn_tests.rs `double(len, two_way)` (23): **keep its name and signature** and replace only the body
     (`straight(2, len, &[])`, then `set_tracks_way` when `two_way`). That leaves its 9 calls and wrongway_tests.rs's 3
     (23, 103, 123) untouched, and t5800's hunks in that file (242-290 and a test added at the end) don't conflict;
   - trackedit_tests.rs `double_end(right_hand)` (42); calls 54, 68, 89. The scene is right-hand. Left-hand needs
     `api_rich_side(false)` before laying, so `straight` takes the api to lay on, or this one stays, with the reason;
   - invariants_tests.rs `i1_quiet_on_crossover_turnbacks` (line 250), which lays its own 3-station corridor.
2. **Crossovers the player's way.** Move stubturn_tests.rs `draw_xo` (the route tool with `set_route_join`, the
   player's crossover) to `tests/util.rs` and re-export it from stubturn_tests (it has 41 uses in cycle_tests,
   stubturn, turns and wrongway; their imports stay as they are). Replace `lay_test_crossover` at runs_tests.rs:398
   (`end_line`) and invariants_tests.rs:262, then delete `lay_test_crossover` (double_tests.rs:490). If a drawn
   crossover runs differently from the planned one (joins, which slot is 0), report it. Don't adjust it until the
   asserts pass.
3. **The straight single at a double (T-5578 case 1, notes/T-5578.md:41).** Turn `single_curve()` into
   `single_off_double(curve: Option<f64>)`, with `single_curve()` = `Some(150.0)`. `None` lays the single straight
   on from the joint. Run `t5578_curve_loop` on both, the station 40/50/60/80 m from the joint, loop laid and loop
   lengthened. Add a `scene_tests` case and a row in docs/test-scenes.md.
4. Update notes/T-5599.md's "Left" table. Its line about `t5578_loop_lengthened_...` being ignored is stale: the test
   is no longer `#[ignore]` (offset_tests.rs:2315; T-5596 and T-5724 fixed lengthening).

## Landing 2: the raw-world teardrop and the raw-edit quad (Opus: asserts may need re-deriving, and a wrong call stays quiet)

1. **turn_tests.rs `teardrop(west)` / `teardrop_loop(west, tracks)`** (line 16; raw `edge`/`edge_with`,
   `terminals_at_dead_ends`). Move them onto `teardrop_tail`, which already carries tier tests (T-5682, and T-5794 in
   its tree: "teardrop_tail offers tier 7 at Mid"). Calls: turn_tests.rs 54, 93, 115, 157; route_tests.rs:361
   (`teardrop(true)`); runrows_tests.rs:98 (`teardrop_loop(false, 1)`). Mapping: a0 -> `first`, m -> `mid`, k -> `k`,
   j -> `junction`; B is placed on the stem by the station tool. Needs a loop track count parameter (1 for runrows)
   and, for `west` (both_ends_turn, route_tests:361), a second loop off the west end: add it as a builder parameter,
   since two tests need it.
2. **loop_way_tests.rs `teardrop()`** (170; route tool already; a double out to a single one-way loop, call at 203)
   becomes the 1-track-loop `teardrop_tail` case if its premise `line_one_way` holds there. If it doesn't, the scene
   gets this shape as its own builder (it is her Tallinn line's shape, T-4810).
3. **turn_tests.rs `a_long_loop_is_not_offered`** (raw world, a 40 km loop): use a loop-size parameter if the builder
   takes one cheaply; otherwise keep it, with the reason.
4. **plats_tests.rs `quad_stations(mids)`** (276; raw `Op::Edge` sets four two-way tracks). Use `four_track` (or
   `straight(4, ..)`) plus `set_tracks_way`, the player's edit. Draw the double approach and the spur at J with the
   route tool only if a test needs them. Calls 309, 338, 354, 462. **Leave the `use` line (8) alone**: t5671 edits
   it.

## Keep (reasons, unchanged from notes/T-5599.md)

Old two-pair quads (across, stand_in, spread, tests/stroke, double_tests `quad_run`): old saves' layout.
bundle_ways `quad`: loose joins, which no player tool lays yet. tests.rs, transition_tests.rs, hours_tests.rs
`corridor`: sim-level, no `TrackApi`. mend_tests.rs `double_at`: old-save fixtures. The private-money and Merc-frame
apis (branch, diamond, bus, ferry, ...). The 16-track piece.

## Readers of what changes

All in test files. Production readers: none (`plan_crossover` stays private to `wasm` and keeps its production
callers). Call sites are listed per item above, from `rg` on master 2805a6ca4.

## Production files

None. Docs: docs/test-scenes.md (the Scenes table, "Not here yet"), notes/T-5599.md.

## Check (budget row: "Trip figures, sim", Rust tests only)

`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` before and after each landing: the same pass count,
plus the tests added, and nothing newly `#[ignore]`d. A moved test keeps asserting the same claim. Each assert that
has to change gets a line in the report saying why (the old layout or a real bug), and a real bug becomes a new task,
not a fix here. No figure diff: no production change.

## Player text

None.

## Estimate (one agent)

Landing 1: about 75 min. Stage 1 (29 folds, a scene, 2 tests) went from launch 07:18 to landing 08:47 on 12-07
(launches.jsonl, landings.jsonl); its main agent has no agent-tokens record, only a 9 min Sonnet rebase helper.
Landing 2: about 60-90 min. It has fewer calls, but each teardrop assert has to be re-read against a different
geometry.

## What each landing leaves guessed or patched

Landing 1: nothing guessed. It leaves the raw teardrop and the raw quad, plus `anchored_corridor` or `double_end` if
their frame or hand blocks the fold. Landing 2: the Keep list. Loose joins and the 16-track piece wait for player
tools that don't exist yet.

## Beside the open trees

Both landings touch test files only, none of t5671's or t5800's production files.
- t5800: stubturn_tests.rs. Landing 1 changes only the body of `double()` at line 23, outside its hunks.
- t5671: plats_tests.rs (the `use` line, line 554) and route_tests.rs:314. Landing 2's hunks are elsewhere (276-470,
  361).
- t5794 (open, not track rework): adds a test at the end of turn_tests.rs.

Landing 1 can start now. Landing 2 can run beside t5671, but start it after t5794 lands: it rewrites the top of
turn_tests.rs and uses the same scene.
