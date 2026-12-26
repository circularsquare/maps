# T-7863: exact stops on a loop

Written 2026-12-25 by the track lead. Two landings. The first needs no answer from Anita. The second changes R48's wording and waits for her yes. After 0.5.2 unless she says otherwise. Plan check still owed.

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

Read, not proven: that the same check is why the line has no route without a waypoint (`line_issue` says `LinePath`). The builder confirms this first. If the search drops the route for a reason of its own, the same rule goes there, and the report says so.

**Rule (R24, no new wording):** a stop is matched only at a pass where the train's track has a platform for it, in the direction it runs, and at the platform the player picked where one is picked. The last stop is matched at the end of the path. If no pass fits, today's match stands, so the issue still names the stop.

**Where.** In the matching itself, used by every caller: `perdir.rs` `match_kept`, `net/edit.rs:439`, `wasm/lines.rs:1502`, `wasm/route_search.rs:272` (which already guards the last stop by hand; that guard goes). Ask `run_passes_as` / `stop_point_as` whether a pass has a platform, never a second version of that test. Work per check stays one pass over the path times the stops; count `edit-work.mjs --saves typical` once.

**Tests**, on a scene with one-way stations before a one-way balloon (`docs/test-scenes.md`, `teardrop` with `loop_tracks: 1`): D-s > L-sw runs round the loop; L-ne > K-sw runs; D-s > K-sw > L-sw runs and its Klonowa stop is on the pass after the loop (today refused, `mid.mjs`); a waypoint on the loop goes in on each; a line whose stop really has no platform that way still gets `OneTrackStop`. All held saves: no line's route or stop distances change, except lines broken for this reason.

**Stops and waypoints:** waypoints are matched by track already, so only stops change.

## Landing 2: a click adds only the stop that was clicked

**Cause.** `plan_click` (`wasm/platforms.rs`), "Terminus-extension candidates": a platform clicked past an end keeps the old end's stop in both directions. Klonowa was the end, so its other platform became a stop. The other end could not be offered: extending at Lipowa keeps L-sw on the way back too, where it has no platform. So the only extension left was the one that runs the loop twice.

T-5971 and T-6019 (12-09) chose "both ways" on purpose. It goes against her 2026-11-30 decision for exact stops ("every stop requires a manual click (no implicit additions)"), and her words on 12-25: "for some reason it also adds a 5th stop at klonowa which i didnt click".

**Change.** On an exact line, an end extension keeps the old end's stop on the platform and in the direction the player has it, and drops the unpinned leaving copy. If trains still turn at the old end it stays an end as now. An end open to any platform stays served both ways, since the player asked for every platform. Then both extensions are priced and the cheaper goes in: her click gives K-sw > L-sw > D-s, back D-s > L-ne > K-sw, and Klonowa's other platform goes in when she clicks it. Lines without exact stops don't change.

**What a player notices:** on an ordinary exact line A - B, clicking C past B leaves B served only toward C until its other platform is clicked.

**Changed expected result:** `t5971_platform_click_past_end_keeps_old_end_both_ways`, both cases. `docs/track-and-service.md` "Exact stops": the sentence on extending past a shared end.

**R48**, old: "Running an exact line pins all stops except ends open to any platform, and every stop edit keeps the pick of each stop it keeps."
New: "Running an exact line pins all stops except ends open to any platform, and every stop edit keeps the pick of each stop it keeps and adds only the stop the player clicked."

## Not in this

The two directions of a line are still hidden from the player. T-7782 makes a waypoint follow a stop in its own run, which is the place for that.
