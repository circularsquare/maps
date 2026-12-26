# T-7863: exact stops on a loop

Written 2026-12-25 by the track lead. Two landings. The first needs no answer from Anita. The second changes R48's wording and has her yes (12-25: "yeah that rule chagne is fine."). Landing 1: plan check PASS WITH FIXES (12-25, all in below), can start when its files are free. Landing 1: Claude Opus, budget row "Trip figures, sim".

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

The signature change makes the compiler list every caller of `match_rows`: `net/validate.rs` `check_run`, `net/paths.rs` (3 places), `perdir.rs` (2), `vias.rs:277`, `wasm/detour.rs`, `wasm/lines.rs` (3), `wasm/route_search.rs` (4). They all change in this landing, so the timetable, the distances and the check agree. `match_run` (`runs.rs`, `perdir.rs`, `platgoal.rs`, `vias.rs:103`, `save/migrate_runs.rs`) works on stop lists that have no runs yet, and stays. So do the three direct uses of `match_stops` in `net/edit.rs`, `wasm/lines.rs` and `wasm/route_search.rs`: closed loops whose stops are a node list.

**Edit time.** `serve_walk` is one pass over the run's path, no table. It skips every node that is no stop. `match_stops` is one pass too where a run doesn't turn back, and a table of stops times nodes where it does; where `serve_walk` serves every stop, neither is run. Nothing is added to a loop over lines or stations, and nothing is stored. Count: `edit-work.mjs <tree> --saves typical`, then `--saves big` before the report.

**What the change has to keep right** (from the plan check, `notes/T-7863-check.md`):

- A two-way loop can have an empty `runs[1]`; its stops back are `runs[0]` reversed (`stop_nodes_of`). Build the stands with `stand_list(&own[r], &runs[r])`, never from `runs[1]` alone.
- `check_route_with` (`net/validate.rs:679`) and `stop_platforms_built` (`net/paths.rs:247`) pass the rules without `.for_run(1)` for the way back. They must, or the way out's waypoints are read. Leave `shunt_m` and `cycle_vias` out where a line has no waypoints.
- `pass_slots` (`wasm/lines.rs:1653`) adds the tried station at the end of `own`, which was only a set. Now the order counts: its stand goes in at its place in the run (`RunStop::auto(station)` from `stopped_at`, `stop.stand()` from `platform_passes`).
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

## Landing 2: to be rewritten (2026-12-25 evening, after Anita's question)

**What stands below is partly wrong.** It says the end extension was the only place left for D-s. It isn't. Put in by hand after L-sw (`add_exact_stop_after`, run 1, after 0) the line is K-sw > L-sw, back L-sw > D-s > L-ne > K-sw: it runs, goes round the loop once, adds nothing, and then takes K-ne, which is her own order (`artifacts/trainworld/scratch/loopstop/ring.mjs`, `ring2.mjs`). `plan_click` seems to offer that place too (`run_inserts(1)`), yet the click picks the extension, with automatic crossovers on or off (`ring3.mjs`). Why is not known; `price_slots` is where to look. Find that first.

**Direction (Anita 12-25: "i dont really understand the concept of "end". this isn't really something that ahs an intuitive meaning here right? is this something that we can fix generally?"):** an exact line is one ring of stops. A click puts the stop in the gap between two stops in a row where the round trip is quickest, and changes no other stop. No end extension, no shared end. Where the ring is cut into out and back is storage only, and an "end" is worked out only for names and the diagram (T-7864). Plan the two together.

## Landing 2, first version: a click adds only the stop that was clicked

**Cause.** `plan_click` (`wasm/platforms.rs`), "Terminus-extension candidates": a platform clicked past an end keeps the old end's stop in both directions. Klonowa was the end, so its other platform became a stop. The other end could not be offered: extending at Lipowa keeps L-sw on the way back too, where it has no platform. So the only extension left was the one that runs the loop twice.

`docs/ui-building.md` already says exact lines add no opposite-direction stop when extending past a terminus. T-5971 and T-6019 (12-09) chose "both ways" on purpose. It goes against her 2026-11-30 decision for exact stops ("every stop requires a manual click (no implicit additions)"), and her words on 12-25: "for some reason it also adds a 5th stop at klonowa which i didnt click".

**Change.** On an exact line, an end extension keeps the old end's stop on the platform and in the direction the player has it, and drops the unpinned leaving copy. If trains still turn at the old end it stays an end as now. An end open to any platform stays served both ways, since the player asked for every platform. Then both extensions are priced and the cheaper goes in: her click gives K-sw > L-sw > D-s, back D-s > L-ne > K-sw, and Klonowa's other platform goes in when she clicks it. Lines without exact stops don't change.

**What a player notices:** on an ordinary exact line A - B, clicking C past B leaves B served only toward C until its other platform is clicked.

**Changed expected result:** `t5971_platform_click_past_end_keeps_old_end_both_ways`, both cases. `docs/track-and-service.md` "Exact stops": the sentence on extending past a shared end.

**R48**, old: "Running an exact line pins all stops except ends open to any platform, and every stop edit keeps the pick of each stop it keeps."
New: "Running an exact line pins all stops except ends open to any platform, and every stop edit keeps the pick of each stop it keeps and adds only the stop the player clicked."

## Not in this

The two directions of a line are still hidden from the player. T-7782 makes a waypoint follow a stop in its own run, which is the place for that.
