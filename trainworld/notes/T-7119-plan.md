# T-7119 plan: express trains keep the through track at passing stations

**Call made mid-build, 12-19 18:28 (orchestrator, to t7119):** review findings: artifacts/trainworld/claude-reviews/t7119-code-written.md (Opus, VERDICT: PASS on the code). One finding to fix: t7119_express_keeps_the_through_track passes on master in all four cases, so it doesn't prove the fix. Add a case (or change the scene's setup, keeping every assert) where the passing route wins master's old tie, using the shape the review names; show it fails on master (stash nothing: check by temporarily setting BEND_TIE_S to 0 in your tree, run that one test, then restore it) and passes with the fix. Then run your full tests (agent_cargo.py test --full), fix your own code if anything fails; stop and ask only before you change a test's expected result, loosen or skip a check, or change a rule. Then the gates, and report.

Written 12-19 against master 44ce0832b. Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`.
Nothing was reproduced: the code shows the cause. Reports read: 1797462276-36e775ca (express passes on the siding side),
1797362072-7436f09f (passing tracks do nothing), 1797480134-7e02593f (no overtake in one direction), 1797694413-8d136827
(12-19: the train stepping aside goes onto the track the other train uses), 1797445548-bfb39145 (one-way single track).

## Cause
- **The router has no reason to prefer the through track.** A piece has one running time (`edge_time`), shared by its
  tracks and split among parts in proportion (`net/paths.rs` `piece_time`). The through track and a passing track
  between the same two points cost the same seconds, give or take float rounding.
- **So the pick is arbitrary.** `Pass::search` (net/cycle.rs) pops equal costs by `Heap(f, app_order, ..)`, and
  `app_order` is piece, direction, part and key. The through route is one long entry, the passing route three shorter
  ones (`windows_ahead`), so float rounding of the part times, then entry ids, decide. That gives "sometimes" and
  "only one direction".
- **The T-4858 fix doesn't do what its comment says.** `build_node_tracks` sorts moves straightest-first, but that
  only changes push order, the heap's last tie-break, after `app_order`. Its test (`t4858_reverse_drawn_express_uses_inner_through_track`)
  asserts only that express and local use different tracks, so an express on the passing track passes it.
- **What follows on the map.** A local with no platform picked aims at the running-side platform (`aimed_platform`),
  which is the passing track (`passing_sides` lays it on that edge). An express routed onto the passing track then shares
  it with the local. The timetable still plans the overtake, because `overtake::passing_at` reads only that another track
  exists. The local stands waiting for the express while the express queues behind it. That is the "slows down",
  "ignores the passing track" and 12-19 "timetable collapses" reports.

## Simplest model and invariant
- **Invariant: where two routes cost the same, a line takes the one with fewer branch sides.** A move is a branch side
  when another move from the same arriving track end leaves straighter (smaller change of position across the node in
  the compiled table). Each one costs the router `BEND_TIE_S` = 1e-8 s.
- This is R21's "quickest" read with the core principle (physical reality): a train through a turnout's side is
  slower. The game prices it as a tie, since a piece has one running time. No new rule: **rows added 0, removed 0.**
- Why nothing simpler works: the heap's tie-break can't be trusted with costs equal only up to rounding. Fixing the
  pick by entry ids or move order is the same mistake again.
- Why not a running time per track (turnout speeds, as NIMBY Rails has): it would move the figures on every curved
  double. That is "Not asked for" 3.
- **The tie stays in `Found::cost`, as `AUTO_MOVE_TIE_S` and `STAND_IN_TIE_S` do.** The search's objective and the
  price it returns stay one number, so every bound fed back from a price works as before: `via_slot`'s `ub`,
  `with_cands`' limit and a loop's lap 1 `rem`. Taking a bend count back out of the price would break those bounds:
  the search would prune on a figure the price no longer carries.
- Why 1e-8 s holds against the code:
  - It is above the rounding that makes the routes tie. Part times are proportional shares of one piece time
    (`piece_time`), so a three-part route differs from the through route by a few ulps, about 1e-11 s on costs of
    thousands of seconds.
  - It is far below every existing tie: `STAND_IN_TIE_S` 0.01, `AUTO_MOVE_TIE_S` 0.05, `UNAIMED_S` 1.5. So Auto stops
    aim, lean and keep their platforms as now.
  - The 1 ms windows see nothing until 100,000 bends: `quicker`'s `QUICKER_TIE_S`, the reorder check in runs.rs
    (`- 0.001`) and `best_closed` in wasm/turns.rs (`- 1e-3`). So fewer reversals still break a tie inside the window.
  - The tests that check `cost_s` against `cycle_cost` within 1e-6 hold up to 99 bent moves on a cycle:
    her_cases_tests.rs:231, :243, :403; wasm/balloon_tests.rs:216, :241, :265, :315; runs_tests.rs:535;
    net/cycle_tests.rs:155. `assert_price` allows up to `slot_ties`, at least 3.1 s.

## Split: three landings
1. **T-7119 (this plan): express trains keep the through track at passing stations.** About 60-75 min, Gemini Neon.
2. **T-7185, `{after:T-7119}`, "Overtakes read the trains' own tracks".** Context: `overtake::passing_at` and the
   platform hold in `capacity.rs` (the `!overtake::passing_at` clause) still assume a train that doesn't stop takes the
   free track (the 0.4 rule). So where both lines really run on one track (a platform the player picked, or an express
   that stops there drawn before the local), the timetable plans an overtake the map can't show. Goal: a local waits
   for an express only where the express's route runs beside it on another track, and a train passing a platform track
   holds it. That means deleting `passing_at`: a passing point is a stop inside a detour or at its rejoin node
   (`overtake::plan`). The docs clause "a train that does not stop takes the free track and holds none"
   (track-and-service.md, platform track) goes too. Its size is the test helper: `set_passing` (43 uses) lays passing
   tracks with `w.apply`, so lines keep their old shared track. It must lay them the game's way (`apply_rerouted`, with
   `Op::Outer`), and timing tests that pin seconds may then need her answer. About 75-90 min, Neon.
3. **T-7186, waiting on her ask a-2026-12-19-60, "Passing tracks at one-way single-track stations"** (3 asks, 1797445548-bfb39145).
   Today the station on one-way single track is a one-track station (`d.one`). `passing_candidate` and the app's
   `oneTrackAny` refuse it, and docs/track-and-service.md says "A one-track station has no terminal and no passing tracks".
   The button would add a track beside it with a second platform, so the station becomes a two-track station (R82 then
   counts it as passing). That changes what track can be laid, so it is an ack, and a player's ask waits for her word.
   Not planned until she says yes.

## What the player will see
At a station with passing tracks, an express that doesn't stop runs through on the straight middle track in both
directions, and the local stopping there steps aside onto the passing track and waits for it. This holds for lines
drawn before or after the passing tracks were bought, with trains on either side of the road. An existing line keeps
its current tracks until it is next edited (R32: an edit leaves untouched lines' routes alone). No new control, text or
setting. One changelog item, area trains, `--fix`: "Express trains keep to the through track at stations with
passing tracks, so the local waits on the passing track."

## Not asked for
1. Re-route every line through a passing station once at load, so existing saves get the through track without an
   edit? It changes routes of lines nobody touched, and the held-saves check would pin it with its reason.
2. An express that stops at a passing station, drawn before the local, takes the passing track. An Auto stop aims at the
   platform fewest other lines use, then the running side, and the local later gets the through track. It still
   overtakes, from the side track. Idea: slower lines aim at the passing track and the fastest at the through track.
   Worth a task?
3. A running time per track, with a turnout speed on the branch side, as NIMBY Rails does? It is physically true and
   would replace the tie, but it moves trip figures on every curved double. Worth looking into later?

## Changes
- **compile.rs**
  - New `Network::moves_from_bent(p)`, beside `moves_from`. The same moves as `moves_from`, each with whether it is a
    branch side: another move from p's arriving end at that node has a smaller |pos change| (`TrackEnd::pos` in
    `node_compiled`). Every window `windows_ahead` gives for one move shares its flag. `cut_from` moves are never bent.
  - `build_node_tracks`: the T-4858 sort stays, since the app's node rows and table tests read its order
    (readers below). Its comment drops the claim that it keeps through trains on the inner track.
- **net/cycle.rs**
  - `BEND_TIE_S` = 1e-8 beside `AUTO_MOVE_TIE_S`, with a one-line why (a turnout's side is slower; the piece has one
    time).
  - `Pass::next`: the moves cache is built from `moves_from_bent`, and a bent move's step carries `BEND_TIE_S` in its
    extra cost (the field the stop ties use). Turns, stubs, shunts and candidates are unchanged. `Pass::search`,
    `Label` and `Found` are unchanged.
- **overtake/tests.rs** `t4858_reverse_drawn_express_uses_inner_through_track`: its doc comment names the router's
  tie, not move ordering. No change to its asserts.
- **wasm/passloop_tests.rs**, new `t7119_express_keeps_the_through_track`. Scene:
  `straight_on(api_rich_side(rh), 2, 8000.0, A 500, B 4000, C 7500)`, constructed. Lines Local (A, B, C) and Express
  (A, C) are drawn with the line tool. B's passing tracks are bought with `set_station_upgrade(&[b], upgrades::PASSING, true)`.
  On constructed track that puts them in the blueprint, so `construct_all()` follows before anything is checked. Its
  `Op::Outer` step (wasm/links.rs) moves the local out when the express passes through.
  Four cases: right- and left-hand running, with lines drawn before and after buying. In each it must show:
  - in both runs, the express passes B with no bent move (`moves_from_bent` along its route);
  - the local stops at B on a passing track (a key the passing edit added);
  - the local has a hold at B (`stop_holds` > 0).
  Run it on the tree before the fix first and record which cases fail. It lands either way.
- **trainworld/docs/track-and-service.md**, Passing tracks bullet: replace "Straightest-first move ordering within
  each port keeps through trains on the inner track in both directions" with the tie. A move onto a branch's side
  costs the router 1e-8 s, so where routes tie, trains keep the straight track.
- **trainworld/docs/track-rules.md** R21: the Check column gains `wasm/passloop_tests.rs`
  `t7119_express_keeps_the_through_track` (2 tests now, 3 after). Its wording is unchanged.

## Readers, from a search
- `moves_from` (unchanged; the new function shares `table_from`): compile.rs:1243, :1258, :1274; net/cycle.rs:792,
  :987; net/paths.rs:496; wasm/order_table.rs:176; tests net/cycle_tests.rs:152, wasm/connect_tests.rs:462,
  wasm/conns_tests.rs:95, :97. Owner: compile.rs.
- `table_from`: compile.rs:1051, :1174 (turns); net/paths.rs:507, :513. Owner: compile.rs.
- The moves cache written at net/cycle.rs:792 is read only by `Pass::search`, net/cycle.rs:938-942.
- Tie constants: net/cycle.rs:408-410, read in `Pass::stops` (:855-859); `XO_TIE_S` params.rs:609, read at
  net/cycle.rs:983. `BEND_TIE_S` sits below all of them.
- `Cycle::cost_s`, which now carries up to bends x 1e-8 s: `quicker` net/cycle.rs:401-404; `slot_ties` :413-416, read by
  `assert_price` :428-433 and `route_with` :254, :268; runs.rs:660; wasm/turns.rs:572. Bounds fed back from it:
  wasm/vias.rs:214, :217, :277 (`via_slot`); net/propose.rs:288-289 (`with_cands`); net/cycle.rs:1213 (lap 1 `rem`).
  Owner: `Pass::search`.
- Move order from the kept sort: net/derive.rs:679 (node rows to the app), wasm/lines.rs:1344, wasm/conns_tests.rs:15,
  :129, :450, wasm/crossover_tests.rs:41, wasm/trackpaths_tests.rs:55, wasm/lane_preview_tests.rs:474.
- Left for task 2: `overtake::passing_at` at capacity.rs:682, overtake.rs:158, :247, :269, overtake/tests.rs:850.
  `passes_beside` stays at capacity.rs:505, :513, :518 and passing.rs:149.

## Deletes
- The comment's route claim on the T-4858 sort in `build_node_tracks`, and the matching sentence in track-and-service.md.
- Nothing else. `passing_at` goes in task 2.

## Edit time and derived state
- Edit time ok. `moves_from_bent` reads one node's compiled table per arriving entry, once per search, since
  `Successors` caches it. No whole-world scan, no skipped cache, no per-edit save work.
- Derived state: none. The flag is read from the compiled node table each time.

## Production files
- trainworld/sim/src/track/compile.rs#moves_from_bent#build_node_tracks
- trainworld/sim/src/track/net/cycle.rs#BEND_TIE_S#Pass::next
- trainworld/sim/src/track/overtake/tests.rs#t4858_reverse_drawn_express_uses_inner_through_track
- trainworld/sim/src/track/wasm/passloop_tests.rs#t7119_express_keeps_the_through_track
- trainworld/docs/track-and-service.md
- trainworld/docs/track-rules.md

## Done command, tests, stop rules
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7119 -- --nocapture`, before and after the fix.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`: routes move.
- `node trainworld/checks/gates.mjs --change fix`. Sim only: no WASM build, no typecheck, no game run.
- Budget row "Trip figures, sim". The orchestrator's NYC figure diff at landing should show the same total, since
  stored routes are not searched again at load. A shift there is worth a line in the report.
- **Stop and report** where `moves_from_bent` can't tell the through track at B's branch nodes (equal |pos change|).
  Report that node's ends and positions.
- **Stop and ask** before changing any test whose expected track or route flips because a tie now goes straight
  (test, expected, got; CLAUDE.md "A failing test").
- **Stop and report** if a `cost_s` vs `cycle_cost` test fails. The tie can't explain it below 99 bends, so the cause is
  elsewhere. Never widen the tolerance.

## Estimate
- About 60 lines of code, a 70-line test and the docs.
- Similar: t7117 (+37/-21) took 32 min from launch to landing; t7155 (+90/-70) took about 130 min
  (launches.jsonl, landings.jsonl:1234, :1236).
- **60-75 min, Gemini Neon** (track work), with the full suite.

VERDICT: simplest
