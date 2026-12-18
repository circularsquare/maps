# T-6574 plan: passing loops run straight along their whole platform

**Call made mid-build, 12-18 18:04 (orchestrator, to t6574):** Review findings: C:\Users\anita\projects\maps\artifacts\trainworld\claude-reviews\t6574-code.md (PASS WITH FIXES). Mid-build call on its PLAN CHANGE (finding 2), orchestrator 17: take the fix. station_windows gets a separate push-margin argument; loop callers (passing_keep, loop_plans) pass loop_run_out, and legacy_windows keeps RUN_OUT_M. That keeps one run-out rule for every loop, which is what her 'early dropoff ... kinda hacky / inconsistent' asked for. Finding 3: no fix; write it in your notes, and run the held saves check (node trainworld/checks/held-saves.mjs) so any station that newly reads as a loop shows. Fix the rest, run your full tests (agent_cargo.py test --full) and report. As always: ask before you change a test's expected result, loosen a check or change a rule; fix everything else and carry on.

**Call made mid-build, 12-18 18:12 (orchestrator, answering t6574's question 1):** Answer from the orchestrator: A. Both asserts hard-coded the old 20 m run-out, and the plan changes that rule on purpose (T-6574's Goal, her 12-14 words). Make each assert read loop_run_out(TrackKind::Regular) instead of a number, so the next change can't leave a stale literal, keep their other checks as they are, and carry on with the full suite and held-saves. Question: "Full test run (1063 passed, 2 failed) failed two asserts in rebuild_tests.rs that hardcoded the old 20 m run_out on Regular rail (now loop_run_out(Regular) = 25 m): (1) rebuilds_between_rail_and_tram:710 expected 880.0 (900 - 20) and got 875.0 (900 - 25) when changing the part west of a 200 m rail station at x=1000 to tram via rebuild::windows; (2) t4518_parts_between_stations_go_single_and_up_in_one_undo:780 (whose doc says cut loops::run_out short of both platforms) expected 3000 - 2*120 = 2760 and got 2750 (3000 - 2*125). Options: A) update both asserts to read loop_run_out(Regular) (875 an"

Written 12-18 against master 626b70e34. Paths are under `trainworld/sim/src/track/` unless they start otherwise. Nothing
here was run. Her 12-14: "i dont really liek the early dropoff it feels kinda hacky / inconsistent".

No goal gets less true (see "Goals"), so nothing here needs her before it is built.

## Simplest model and invariant
- **Today:** every loop's double track runs `RUN_OUT_M` (20 m, loops.rs) past each platform end. A loop's old track stays
  put and the new one moves a full 4 m, and a smoothstep that moves 4 m at the kind's least radius needs
  `lateral.rs#min_ramp_len(4, r_min)` = tram 20.8 m, rail 24.5 m, high speed 34.6 m (T-6571 review finding 2).
  `ends.rs#end_eases` keeps the radius, so the bend runs back onto the platform: the tracks are 3.98 m (tram),
  3.64 m (rail) and about 2.5 m (high speed) apart at the platform's end.
- **Invariant (I):** a loop's double track runs past each platform end the shortest stretch, in whole metres, in which
  its kind's track moves one track spacing at its least radius. That is tram 21 m, rail 25 m, high speed 35 m. So the
  bend stays off the platform, and the tracks are 4 m apart along all of it.
- **One owner:** a new `loops.rs#loop_run_out(kind)` = `ceil(min_ramp_len(TRACK_PITCH_M, kind.spec().min_radius))`.
  - Every place that lays a loop or recognises one reads it in place of `RUN_OUT_M`.
  - `run_out` uses it too, as its base where one side is single, so the rebuild tool's loops follow the same rule.
  - A loop's pitch is always `TRACK_PITCH_M`: `Tracks::pitch_m` of a single, and `laid_beside` lays the new track at it.
    So the kind alone decides.
- **Why nothing simpler works:**
  - One bigger constant (35 m) lengthens tram and rail loops for nothing. Her goal is "as far past the platform as its
    own track needs".
  - Fixing only the bend side (`ends.rs`) can't work. With 20 m of room the bend must either reach the platform or
    curve tighter than the least radius.
  - A per-kind field in `TRACK_SPECS` would be a second copy of `min_radius`.
- **Every reader is "at least as long as today".** `loop_run_out` is 21 m or more for every kind a loop can be on
  (`wants_loop` rules out busway). Recognition reads it as an upper bound: `loop_cap`, the node branch of `on_loop`,
  `passing_loop_end`'s snap and capacity's `near`. So loops already laid at 20 m still read as loops.
- **`RUN_OUT_M` stays for two readers that are not a loop's length,** with its doc narrowed to them:
  - the margin past a station's spread push in `station_windows`. It feeds `passing.rs#legacy_windows`, the old-save
    passing stretch, which must not move.
  - Add a track's partial-stretch floor (`addtrack.rs#station_stretch`). Raising it would refuse passing tracks that
    master lays.

## Track rules
- **Rows enforced:**
  - R89 (new track never bends beside a platform). Loops now meet it without its "unless the least radius needs more"
    clause. The clause stays, because Add a track between two close stations still needs it.
  - R74 (`run_out`'s 2+ branch, unchanged: turn room is always longer).
  - R3 (laid loops don't move).
- **Adds 0, removes 0, rewrites 0.** A loop that leaves its platform straight is the only sane reading of R89, so it is
  not a new row. No row names the 20 m. R89's test cell keeps `t6571_passing_loop_keeps_spacing_along_platform`, which
  is widened rather than renamed. No word counts are needed.

## Places that change
- **loops.rs**
  - New `loop_run_out(kind)` beside `RUN_OUT_M`. Narrow `RUN_OUT_M`'s doc and the module doc to match.
  - `run_out`: the else branch returns `loop_run_out(kind)`, and the 2+ branch is `loop_run_out(kind).max(turn_run_out(..))`.
  - `loop_cap(stations, run)` takes the run-out. In `on_loop`:
    - the anchor branch passes `loop_run_out` of the anchor piece's kind;
    - the node branch checks each piece against `LOOP_PLATFORM_M + loop_run_out(its kind) + CUT_ROOM_M`.
  - `passing_loop_end`: the snap uses `loop_run_out` of the piece's kind.
  - `loop_stations` and `loop_plans`: `anchors_reaching` / `station_windows` get `loop_run_out(net.edge_kind[e])`.
    `lay_old_loops` goes through `loop_plans`, so a 0.4 save's drawn loops are laid at the new length too.
- **wasm/stations.rs `extend_loop_op`:** `want_a`, `want_b` and the node `want` use `loop_run_out` of the station's
  piece kind. Fix the `resize_op` doc line to match.
- **wasm/rebuild.rs `passing_keep`:** `station_windows(net, e, loop_run_out(kind of e), ..)`. `windows` (the margin
  and kept lines) needs no edit: it reads `run_out`.
- **capacity.rs `loop_reach`:** `near` gets the entry's piece (`net.d_piece(run.segs[i].edge())`) and uses
  `loop_run_out` of its kind in place of `RUN_OUT_M`.
- **wasm/passloop_tests.rs**
  - `the_station_tool_lays_the_loop`: the expected length is `200 + 2 * loop_run_out(Regular)` (250 m). The import
    drops `RUN_OUT_M`.
  - `t6571_passing_loop_keeps_spacing_along_platform`:
    - add a high-speed row (60 and 200 m platforms);
    - every kind's gap along the platform, through and terminus, must be within 0.01 m of 4 m (was 3.6 rail, 3.95 tram);
    - the length bound reads `loop_run_out(kind)`;
    - also assert each stored ease's radius (`len^2 / (6 d)`) is at least the kind's `min_radius`;
    - the `eprintln` stays. Update the doc comment.
- **docs/track-and-service.md**
  - "Stations": the loop paragraph says the platform and `loop_run_out` past each end, the whole-metre stretch in which
    the kind's track parts one spacing at its least radius (tram 21 m, rail 25, high speed 35). The lengthening
    sentence says the same.
  - "Resources and utilisation": the `loop_reach` clause.
  - "Blueprint, trains and running costs": the single-track rebuild sentence, which has "20 m" written twice.
- **wiki/tracks.md** "Stations on single track": the marker becomes three, one per kind, e.g.
  `{{sim/src/track/params.rs:sqrt(6 * TRACK_PITCH_M * MIN_RADIUS) + 0.5|0}}`. The `+ 0.5|0` is the ceil, and
  `wiki_build.py` supports `sqrt`. "In the code" names `loop_run_out`. Then run `wiki_build.py`, which writes read/.

## Readers, from a search (owner in bold)
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `RUN_OUT_M` (loops.rs:17) | loops.rs:22, :24 `run_out`; :39 `loop_cap`; :123 `on_loop`; :150 `passing_loop_end`; :245-246, :255-256 `station_windows` (push margin, stays); :287 `loop_stations`; :316 `loop_plans`; capacity.rs:396 `loop_reach`; addtrack.rs:400 `station_stretch` (stays); wasm/rebuild.rs:634 `passing_keep`; wasm/stations.rs:1662, :1681, :1699 `extend_loop_op`; passloop_tests.rs:6, :86, :297, :299, :343; docs/track-and-service.md:848, :861, :1055 (passing tracks, stays), :1341, :2538; wiki/tracks.md:19, :24 | **loops.rs#loop_run_out** (loop length); RUN_OUT_M for the two that stay |
| `run_out` (loops.rs:20) | addtrack.rs:160 `station_run` (then :182 and passing.rs:65); wasm/rebuild.rs:1408, :1409 `windows`; spread_tests.rs:2316, :2599, :2616 and turns_tests.rs:290, :302 (all `4, 2`, the unchanged branch) | **loops.rs#run_out** |
| `station_windows` (loops.rs:235) | loops.rs:316; wasm/rebuild.rs:634; addtrack.rs:374; passing.rs:65 | loops.rs |
| `on_loop` (loops.rs:76) | loops.rs:139, :151; net/stations.rs:802; net/store.rs:752; passing.rs:40; wasm/stations.rs:1627; overtake/tests.rs:375; addtrack_tests.rs:52, :56 | loops.rs |
| `passing_loop_end` (loops.rs:129) | stubturn.rs:108 | loops.rs |
| `loop_cap` (loops.rs:37) | loops.rs:111, :118 | loops.rs |
| `min_ramp_len` (lateral.rs:107) | ends.rs:496; wasm/offset_tests.rs:913; new: loops.rs#loop_run_out | lateral.rs |

## Deletes
- The `RUN_OUT_M` reads listed above (all but the two that stay).
- The "without lengthening the loop" claim and the 3.6 m / 3.95 m floors in the T-6571 loop test.
- No switches, probes or scripts.

## What the player will see
New passing loops run past each end of the platform as far as their track needs to curve away: 21 m for tram, 25 m
for rail, 35 m for high speed (20 m for all of them before). The two tracks stay a full 4 m apart along the whole
platform, and the curve starts after it ends. This covers placing a station with a platform each way on two-way
single track, lengthening a platform on a loop, and rebuilding track single or double past a station. Each loop costs
the price of the few extra metres of second track. Loops already laid stay as they are until their platform is
lengthened. A 0.4 save's stations with drawn loops get them at the new length when it loads. No new text.
Changelog: one item (area track, `--fix`, note "follows T-6571").

## Not asked for (out of the build until she says yes)
- Should loops already on her saves be lengthened to the new run-out the next time their station is edited in any way,
  not only when the platform gets longer? I'd leave them: R3 says a station edit may move its own tracks, but nothing
  asked for it.
- An idea, not for this task: Add a track's passing tracks still accept a stretch ending 20 m past the platform at an
  uncrossable joint (`RUN_OUT_M`, addtrack.rs). That is the same early drop for rail and high speed. Using
  `loop_run_out` there would refuse some passing tracks that are laid today (Goal Track 9 wants a refusal named), so it
  needs her call first. Settled by orchestrator 17 from her 12-16 (a-2026-12-16-24): "i think these faetures we hve for
  passing tracks are helpful and desirable. lets keep them." Add a track keeps today's 20 m; not asked again.

## Edit time
- `loop_run_out` is a sqrt per call, with no scans.
- `near` in `loop_reach` adds one `d_piece` lookup per run entry it already checks.
- No new loop over stops, pairs or lines, no skipped cache, no whole-save work per edit or preview.
- `lay_old_loops` does the work it does today.

## Derived state
None. The run-out is laid into the geometry once, as the loop's split points. Recognition reads the same function, and
its bound can only grow, so it agrees with old and new loops alike. Nothing needs to be kept in sync.

## Production files
- `trainworld/sim/src/track/loops.rs#RUN_OUT_M#loop_run_out#run_out#loop_cap#on_loop#passing_loop_end#loop_stations#loop_plans`
- `trainworld/sim/src/track/capacity.rs#loop_reach`
- `trainworld/sim/src/track/wasm/rebuild.rs#passing_keep`
- `trainworld/sim/src/track/wasm/stations.rs#extend_loop_op#resize_op`
- `trainworld/sim/src/track/wasm/passloop_tests.rs#the_station_tool_lays_the_loop#t6571_passing_loop_keeps_spacing_along_platform`
- `trainworld/docs/track-and-service.md`, `trainworld/wiki/tracks.md`, `trainworld/wiki/read/tracks.md` (written by wiki_build)
- Read only: ends.rs (`end_room`, `end_eases`), lateral.rs, addtrack.rs, passing.rs, throat.rs.

## Done command, tests, fixture
- **Fixture:** the T-6571 loop test's own scene: a 4 km straight single route per kind, a station at 2 km, and a
  terminus at the loose end. Plus `single_run` in passloop_tests.rs. No new scene.
- **Commands:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6571_passing_loop_keeps_spacing_along_platform -- --nocapture`
    (report the printed len / min_gap / ease_speed per kind)
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (capacity sections move)
  - `venv/Scripts/python.exe trainworld/tools/wiki_build.py`, then `wiki_build.py --check`
  - `node trainworld/checks/gates.mjs --change fix`
- **Load path:** `lay_old_loops` changes, so `node trainworld/checks/held-saves.mjs` runs at landing. The builder runs
  it after `agent_cargo.py wasm` if its allowlist has it, otherwise the orchestrator does.
- **Budget:** "Trip figures, sim". US packs are offline, so the landing figure diff runs on her Leeds save or Berlin,
  not NYC. No game run is needed.
- **Stop rules:**
  - Any test other than the two named above, or one reading a loop's length, changes its expected result: stop and
    report the test, what it expected and what it got.
  - On the straight fixture, a platform-end gap under 3.99 m for any kind means the bend isn't taking the room: stop
    and report, and don't touch ends.rs.
  - held-saves reports a moved route: report it, never re-pin.
- **Known limit, not fixed:** on curved track, `split_plan` can snap a cut up to 2 m onto a curve boundary. That leaves
  at most about 0.1 m short at the platform's end (tram, worked out from the smoothstep). This is the same snap as
  every other cut.

## Overlap with the track queue
- Shares no function with T-7007 (net/xo_room.rs, net/turn_end.rs, wasm/crossovers.rs `alt_ends_in`,
  wasm/runrows.rs, terminalBays.ts, clockBays.ts) or with T-7005 (capacity.rs `turn_spreads`, `turn_places`,
  `turn_at`, `build_nodes`). So it can run beside both.
- It shares files: passloop_tests.rs (T-7007 adds `t7007_...`) and capacity.rs (T-7005, a different function).
  Whoever lands second rebases, which is textual only, and reruns passloop_tests. T-7007's loops get longer by 5 m of
  rail. That changes no turning place, but its asserts must be rerun.
- No open tree touches these files: tw/t7007 has no diff yet, and the others have none in these files.

## Goals
- No refusal is added. A longer cut that can't be split leaves the loop drawn, as today. `extend_loop_op` extends as
  far as the single track allows, or the edit goes ahead without it (`resize_op` falls through).
- No placed rail moves (Track 1), and no track rule row is added (Track 8). No goal gets less true.

## Estimate
- **Similar work:** T-6571 (+61/-8 in `ends.rs`, landed with four test reruns), T-6752 (16 min), T-6762 (43 min, +123/-52).
- **This task:** about 35 production lines, one widened test, and docs and wiki. **About 45 min with Gemini Neon**,
  60 min with the full suite and held-saves.

VERDICT: simplest
