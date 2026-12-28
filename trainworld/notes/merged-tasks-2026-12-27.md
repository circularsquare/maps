# What merged tasks said beyond their new home (12-27)

Ten tasks are folded into others on Anita's word (12-27: "prob fine to merge all the merges yeah, make sure not to drop meaningful
components"). The table and reasons: artifacts/trainworld/review/fix-study-2026-12-27/decisions.md. Quoted here is the old text that is in neither
the table nor the target's new text; the whole old texts are in git, TASKS.md before this note's commit.

T-7311 (into T-7231) and T-7244 (into T-7229) wait: Anita is still deciding whether those two stay. Their new texts are drafted in
artifacts/trainworld/scratch/orchestrator/orch15/merge-texts.md.

## Parts of merged tasks' old text in neither the table nor the new target text

- **T-3821** ([TASKS.md]):
  - `"Pack idle games' backups as differences"`
  - `"You, 11-20: pack rather than drop, once closer to the limit."`
  - `"The games store has since moved to its own 50 GB volume (T-4159)"`
  - `"A backup stored as a difference is 6-16% of its size."`
  - `"Held 12-25, deletion first (T-7596)."`
  - `"Packing deployed before the games store reaches its 32 GiB alert"`
  - `"notes/T-3821.md, notes/T-3243.md \"Games\""`

- **T-7556** ([TASKS.md]):
  - `"On a broken line the hover can't tell what's reachable; with Shift, 'Unreachable stop' shows above the one way hint (T-7793). Platform circles warn since landing 1."`
  - `"stopMarkers.ts station hover, its default case; click_path (T-5875). Built with T-7548 (en.json)"`

- **T-7962** ([TASKS.md]):
  - `"The game drops a crossover when one piece of track, or the space beside a platform, is a little short"`
  - `"Drawn by hand over several pieces it works. Seen on 4 saved lines with long detours."`
  - `"net/propose.rs build_joins, net/xo_room.rs; T-7558's two fixes were never built"`

- **T-7682** ([TASKS.md]):
  - `"Three Hong Kong light rail lines take long detours"`
  - `"Found counting detours (T-7558): in our real network, lines 751, 751P and 761P go 5 to 11 km between stops about 1 km apart"`
  - `"Probably a missing join in the track."`

- **T-6521** ([TASKS.md]):
  - `"12-14: a test build of sim/ took 10 to 15 minutes while rustc used about one core of the three claimed; the tests run in minutes. Every fix, rerun and landing waits for one. Measure where the time goes first, then the smallest fix, for example the 72,000 lines of tests in their own crate."`
  - `"of master's time in the same run, with the same tests passing."`
  - `"T-5738, T-5463; sim/Cargo.toml profile.agent; the copied build cache is thrown away for the test crate (from T-6698, notes/T-6687-plan.md L3)"`

- **T-6608** ([TASKS.md]):
  - `"12-15, T-6519: a plan's Deletes block reading 'symbols: none' made gates.mjs --deletes search for the word none (3,417 hits), and deletes.mjs also refuses an empty list, so the worker had to skip the plan's done command. The planner brief asks every plan for a Deletes block. About 15 min."`

- **T-7410** ([TASKS.md]):
  - `"From T-7370's builder, 12-21, not confirmed: places_nyc_px_steps_and_single_owner (T-7379) reads TW_REAL_SAVE, but --save sets T6179_SAVE, so it always opens the default New York save. It may also skip converting the save to the map's plane, so its zooms could be at the wrong scale."`
  - `"sim/src/track/wasm/places_tests.rs; after T-7370 lands"`

- **T-7424** ([TASKS.md]):
  - `"Several demand tests that only run on request read data/work/realnet/nyc_real_track.json, which is gone, so they stop at once. The only known copy is artifacts/trainworld/t3233-realnet, not committed either; sim/src/bin/realsave.rs rebuilds it from the real save. Found by T-5991."`
  - `"rebuilt real network files go to data/built/realnet (from T-5791; the one copy found is artifacts/trainworld/t3233-realnet)"`

- **T-7311** ([TASKS.md]):
  - `"so those lines aren't edited. Nothing a player sees."`
  - `"Placing a station edits no passing line's record"`

- **T-7244** ([TASKS.md]):
  - `"a-2026-12-20-13"`
  - `"stops cutting the built piece and reworking trains until Construct, the way T-6565's chain does for blueprint crossovers and merges. Needs a plan after T-7229."`

- **T-4336** ([TASKS.md]):
  - `"{after:T-4335}"`
  - `"Your pad, 11-25: Mi Teleferico style. Straight spans only (waypoints allowed), very cheap to build, at or above grade, no slope limit, very short headways, small low-capacity cars drawn as little squircles. No terrain yet, so it will look a bit odd. Design answered 11-27; after monorail. Stages C1 to C8 are in notes/T-4334.md section 4."`
  - `"straight spans between stations, cabins of 10 as often as every 12 s"`
  - `"notes/T-4334.md"`

- **T-7676** ([TASKS.md]):
  - `"Found reviewing T-7544: while redrawing a bus route held to a station, the preview highlights the nearest station and draws the dashed link to it, even when the stop belongs to another. The route saves right; only the picture while drawing is wrong. No player report."`
