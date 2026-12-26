# T-7863: exact stops on a loop

Written 2026-12-25 by the track lead. One landing; the second moved to T-7864. Landing 1: plan check PASS WITH FIXES (12-25, all in below), can start when its files are free. Checked against master 2867ce9a0 (T-7764 in): the plan holds, with the two new readers below added. Landing 1: Claude Opus, budget row "Trip figures, sim".

## Her case

Her save `trainsworld-1-poland-day-15923.save` and `trainsworld-diagnostics (54).json` (Downloads, live build my3o4pls), line 70 "Line 1" in Krakow, exact stops on. Double track with a one-way single balloon at the north-east end. From the south-west: Działkowców 4125 (both ways), Pszczyńska 4123 (platform toward the south-west only) and Lipowa 4122 (platform toward the north-east only), 48 m apart and shown together as Lipowa, Klonowa 4121 (both ways), then the loop.

Short names: D-s, L-sw, L-ne, K-sw, K-ne (station, then the way trains leave). Replayed on master's WASM of 12-25 19:49; scripts in `artifacts/trainworld/scratch/loopstop/` (`seq.mjs`, `brk.mjs`, `hyp.mjs`, `ord2.mjs`, `mid.mjs`).

| Line | Clicked | Result |
|---|---|---|
| K-sw > L-sw, back L-sw > L-ne > K-sw | D-s | D-s > K-ne > L-sw, back L-sw > L-ne > K-sw > D-s. K-ne was not clicked; the loop is run twice |
| that line | K-ne off | broken: "No route between these stops" |
| the broken line | waypoint on the loop, any hop tried | refused, `OneTrackStop` |
| D-s > L-sw only | | broken; with a waypoint on the loop `OneTrackStop` |
| L-ne > K-sw only | | broken; with a waypoint on the loop `OneTrackStop` |
| D-s > K-sw, D-s > L-ne, L-ne > L-sw | | run |
| nothing | K-sw, D-s, L-sw, L-ne, K-ne in that order | K-sw > L-sw > D-s, back D-s > L-ne > K-ne > K-sw. Runs, loop once: the order she asked for |

## Landing 1: a stop is where the train can stop, not where it first goes past

**Cause.** `match_stops` (`net.rs`) finds each stop on a run's path. With no turn back in the run it takes the first time the path reaches the station's node, whatever track the train is on. D-s > L-sw goes past L-sw on the other track, round the loop, and stops on the way back. The first pass is taken, `missed_stops` finds no platform there, and `check_route_with` returns `OneTrackStop`. The broken lines above are exactly those where a run goes past a one-way station on the wrong track before it stops there.

The app sent the right hop for her waypoint (run 1, after L-ne). The refusal came from the line's other run, D-s > L-sw. That is why the text made no sense to her.

Without a waypoint the same refusal happens out of sight: the search finds the route, `check_route_with` refuses it, and `finish_line_edit` (`wasm/platforms.rs`) stores the line without a route, which `line_issue` then calls `LinePath` (plan check, by reading).

**Two answers to one question.** The route search already places stops rightly: `serve_walk` (`runs.rs`), which asks `stand_at` (R24: the track has a platform that way, and it is the player's pick) and puts the last stop at the end of the path. The check afterwards places them a second time with `match_rows` (`perdir.rs`), which knows only the station's node.

**Rule (R24, no new wording):** a stop is where the train can stand at the platform its run asks for. Every reader of a line's stops on its path gets that place from `serve_walk`.

**The change.** `match_rows` takes the run's stops as stands (`RunStop::stand`) in place of `own: &[u32]`, the node list every caller derives from the same runs today.

1. The run's own stops are placed by `serve_walk`, with the run's waypoints as the search has them (`cycle_vias`, `shunt_m`).
2. Rows only the other run makes are placed between their neighbours as now (`place_passed`), or stopped at as now where `match_kept` keeps them.
3. If `serve_walk` leaves one of the run's own stops unserved, or a place in `must` is no stop, today's match stands. So a line whose stop has no platform that way still gets `OneTrackStop` naming it, and lines that lend a turnaround (`match_lent`) don't change.

The signature change makes the compiler list every caller of `match_rows`: `net/validate.rs` `check_run`, `net/paths.rs` (3 places), `perdir.rs` (2), `vias.rs:277`, `wasm/detour.rs`, `wasm/lines.rs` (4: `passed_stations` twice, `pass_slots` twice), `wasm/route_search.rs` (4). They all change in this landing, so the timetable, the distances and the check agree. `match_run` (`runs.rs`, `perdir.rs`, `platgoal.rs`, `vias.rs:103`, `save/migrate_runs.rs`) works on stop lists that have no runs yet, and stays. T-7764 added two readers that match a line's own run on its stored path with `match_run`, and so take the first pass too: `loop_lap_insert` (`wasm/stop_places.rs`) and `run_seg_times` (`wasm/order_table.rs`). They have the run's stops, so they move to `match_rows` with the stands. So stay the three direct uses of `match_stops` in `net/edit.rs`, `wasm/lines.rs` and `wasm/route_search.rs`: closed loops whose stops are a node list.

**Edit time.** `serve_walk` is one pass over the run's path, no table. It skips every node that is no stop. `match_stops` is one pass too where a run doesn't turn back, and a table of stops times nodes where it does; where `serve_walk` serves every stop, neither is run. Nothing is added to a loop over lines or stations, and nothing is stored. Count: `edit-work.mjs <tree> --saves typical`, then `--saves big` before the report.

**What the change has to keep right** (from the plan check, `notes/T-7863-check.md`):

- A two-way loop can have an empty `runs[1]`; its stops back are `runs[0]` reversed (`stop_nodes_of`). Build the stands with `stand_list(&own[r], &runs[r])`, never from `runs[1]` alone.
- `check_route_with` (`net/validate.rs:679`) and `stop_platforms_built` (`net/paths.rs:247`) pass the rules without `.for_run(1)` for the way back. They must, or the way out's waypoints are read. Leave `shunt_m` and `cycle_vias` out where a line has no waypoints.
- `pass_slots` (`wasm/lines.rs:1657`) adds the tried station at the end of `own`, which was only a set. Now the order counts: its stand goes in at its place in the run (`RunStop::auto(station)` from `stopped_at`, `stop.stand()` from `platform_passes`). Since T-7764 `stopped_at` also tries the way back (`own[1]`), so the same holds there.
- `apply_end_once` still runs on the result: `serve_walk` always counts the first stop as served.

**First step, before the change:** a test with the broken line D-s > L-sw on the scene below that shows the refusal. If the search itself finds no route there, stop and report.

**Tests** in `wasm/exact_tests.rs`, one test for R24 that takes the place of `t6013_circle_on_ring` as a case if the count of tests must not rise. Scene: `teardrop` with `loop_tracks: 1`, with two stations with a platform on one track each on the stem and one station with both nearer the loop, as in her case. If it doesn't show the fault in 2 runs, stop and report the shape needed.

- D-s > L-sw and L-ne > K-sw run round the loop.
- D-s > K-sw > L-sw runs, and its K stop is on the pass after the loop (today refused, `mid.mjs`).
- On each, a waypoint on the loop goes in.
- `runs_tests.rs:61` keeps its `OneTrackStop`.

Then her save: the waypoint goes in on the 4-stop line. Copy `lib.mjs`, `st.mjs`, `brk.mjs` and `hyp.mjs` to your own scratch folder and point `lib.mjs` at the tree's WASM (the allowlist doesn't let you run them where they are). Rust tests with `--full`. The landing's figure diff covers the held saves. Two kinds of line may change: those broken for this reason, and running ones whose trains go past a stop's station earlier at a platform that isn't the one they stop at (D-s > K-sw). Those had wrong distances and times between stops. List them, old and new.

**Stops and waypoints:** waypoints are matched by track already, so only stops change.

**Changelog:** one item, area as `docs/changelog-style.md` has it: a line can stop at a one-way platform after going past it round a loop.

## Production files

- trainworld/sim/src/track/perdir.rs#match_rows#stop_ways#run_heading
- trainworld/sim/src/track/vias.rs#rows_at#rehop_vias#vias_to_passing_run#vias_now
- trainworld/sim/src/track/net/cycle.rs#line_run_stops
- trainworld/sim/src/track/net/paths.rs#stop_platforms_built#stop_places
- trainworld/sim/src/track/net/validate.rs#check_run#check_route_with
- trainworld/sim/src/track/wasm/detour.rs#split_run_hops#snapshot_line_hops
- trainworld/sim/src/track/wasm/lines.rs#passed_stations#pass_slots#passed_slots#stopped_at
- trainworld/sim/src/track/wasm/order_table.rs#run_seg_times
- trainworld/sim/src/track/wasm/platforms.rs#platform_passes
- trainworld/sim/src/track/wasm/route_search.rs#turn_offers#unturn_at#stop_spread
- trainworld/sim/src/track/wasm/stop_places.rs#loop_lap_insert
- trainworld/sim/src/track/wasm/exact_tests.rs#t6013_circle_on_ring
- trainworld/docs/track-rules.md (the test named in the R24 row)

## Landing 2: moved

The extra stop is in `notes/T-7864-plan.md`, landing 1. T-7863 is done when landing 1 above is in.
