# T-7185 plan: overtakes read the trains' own tracks

**Call made mid-build, 12-19 20:43 (orchestrator, to t7185):** review findings: artifacts/trainworld/review/t7185-review.md. Settled as a mid-build call at the top of notes/T-7185-plan.md on master: in t7185_no_overtake_on_one_track the local's stop hold at C equals the shared platform's queue delay (cap.delay[local_plat][lev] on worked levels), not 0.0. Make that change and fix any other findings, then run your full tests (agent_cargo.py test --full) and report. A failing test: fix your own code and keep going; ask (question.py) only before changing any other expected result, loosening or skipping a check, or changing a rule.

**Call made mid-build, 12-19 22:11 (orchestrator, to t7185):** Your tree is mid-rebase onto master (the landing stopped): a conflict in trainworld/wiki/station-upgrades.md, because t7186 (passing tracks at one-way single-track stations) just landed changes to the same page. Keep both changes' text (one-way single stations can take passing tracks, and overtakes read the trains' own tracks), run node trainworld/checks/agent-tree.mjs continue t7185, rebuild the wiki copy if the page has one, rerun agent_cargo.py check, and report Fate: done.

**Mid-build call (orch 20, 12-19 21:25, from the Opus code-written review artifacts/trainworld/review/t7185-review.md):**
in `t7185_no_overtake_on_one_track`, the local's stop hold at C is expected to equal the shared platform's queue delay
(`cap.delay[local_plat][lev]` on worked levels), not 0.0: the plan's expectation was wrong, no rule changes. Then rerun
so the `express_on_plat` assert runs.

Written 12-19 against master b9575f3db (T-7119 landed as 885a191a7). Paths are under `trainworld/sim/src/track/` unless they
start with `trainworld/`. Nothing was run.

**Orchestrator, 12-19 (after the Neon check, notes/T-7185-check.md):** `passing_tracks_free_the_platform`'s expected
result changing from 2 platform resources at B to 4 is approved (the local's two hold only the local, the express's two
only the express at `PASSING_S`). The capacity change is acked to Anita as a-2026-12-19-62.

**This differs from the brief in one place: no test-helper groundwork.** T-7119's plan says `set_passing` lays passing
tracks with `w.apply`, "so lines keep their old shared track". The code says otherwise. `set_passing` (overtake/tests.rs)
applies `passing_batch`'s ops, which are `passing_ops(n, free = true)`, and with `free` `built_planned` is false
(addtrack.rs `station_add_ops`), so each station's ops end in `Op::Outer { through: false }` (passing.rs `passing_ops`).
`w.apply` is a forward edit: `commit` -> `commit_with(forward)` -> `apply_checked_core` -> `apply_rerouted_inner(op,
rerouted = true)`, which reads `Op::Outer` (`reroute::marked`) and runs `outer_plat_ops`. That is the passing edit as a
v0.4 save's load lays it (`lay_old_passing`, same ops, same rerouted edit). Two passing tests on master already show the
lines apart: `t4858_shared_stop_at_passing_station_separates_local_to_outer` and `passing_tracks_free_the_platform`.
So the 39 `set_passing` calls stay; only its doc comment gains why it is the game's way. One landing.

## Cause
- `overtake::passing_at(net, n, x)` asks whether the *stopping* train's track has another track beside it
  (`passes_beside`), and assumes the faster train takes that one (the 0.4 rule, T-3972). `overtake::plan` marks a
  slower run's stop as a passing point from it at three places: a stop on a shared entry, at the node where the runs
  part, and at the node where they rejoin.
- On a shared entry and at the parting node both trains arrive on the same track, so the faster one can't pass. Where
  the player picked one platform track for both lines, or an express routed onto the passing track before T-7119
  shares it with the local, the timetable plans a wait the map can't show.
- `capacity::build_nodes` skips the platform hold of a train that doesn't stop where `passing_at` holds, on the same
  assumption: an express on the local's platform track holds nothing there.

## Simplest model and invariant
- **Invariant: an overtake point is a slower train's stop where it arrives on a different track from the faster
  train, and every train holds the platform track it arrives on.** The runs already store their tracks
  (`Run::segs`); `capacity::stretches` already finds where they part and rejoin (`Detour`). Nothing is derived or repaired.
- So in `plan`: a stop on a shared entry, or at the parting node, is never a passing point; a stop inside a detour (as
  now) or at its rejoin node (arriving on the detour track) is. In `build_nodes` a passing train holds its own
  platform track, 40 s (`PASSING_S`), as at every other station.
- Why nothing simpler: keeping `passing_at` and checking the faster train's track would read per stop what the
  detour already says. Deleting it removes a rule.
- **Track rules: rows added 0, removed 0.** No row in docs/track-rules.md names overtakes or the free track. The clause
  that goes lives in docs/track-and-service.md (below).
- Goals: none made less true; no refusal or rollback added.

## What the player will see
Where a local and an express use one platform track at a station with passing tracks (a platform the player picked
for both, or lines drawn before T-7119 that share it), the local no longer stands there waiting for an express that
can't get by; the express follows the local, as on track with no passing tracks. Where they use different tracks,
nothing changes. An express running through a passing station now takes its own platform track's 40 s per train, as
it does at every station without passing tracks, so trip figures on saves with passing tracks may move a little. No
new control or text. One changelog item, area trains, `--fix`: "A local only waits for an express at a passing
station where the two run on different tracks there." This changes a capacity rule a player reasons about, so the
orchestrator files the ack (CLAUDE.md "Decided, then acknowledged").

## Not asked for
1. When the player picks one platform track for a local and an express at a passing station, the line panel could
   say there is no overtake there (a line in the stop's row, or a tag on the pick). Want it?

## Changes
- **overtake.rs**
  - Delete `passing_at` and its doc comment; drop `active_node_tracks` from the `capacity` import (no other use here).
  - `plan`: the parting-node point and the shared-entry point get `passing: false`; the rejoin-node point gets
    `passing: ss.is_some()`. The detour interior is unchanged. The parting-node comment says why (same arriving track).
- **capacity.rs `build_nodes`**: the `if stop >= 0 || end_back.is_some() || !passing_at(..)` guard goes; every train
  with a stop point (`stop_point_as` on its arriving track) is pushed. The T-3972 comment becomes one line: a train
  holds the platform track it arrives on, for its stop or for `PASSING_S` passing. The same `plat` list feeds the
  turning resources below it (`here`, read for `CROSS_TURN_S`): a train turning on a platform track that another line
  now passes through gets `CROSS_TURN_S`, as it already does where that line stops there. Intended (the track really is
  shared); no code change there.
- **overtake/tests.rs**
  - `set_passing` doc comment: laid in one forward edit, so stopping lines move out (`Op::Outer`), as a v0.4 save's are.
  - `t4858_passing_station_with_branch_at_joint_still_passes`: its last assert calls `net.passes_beside` on the
    same entry, the claim its message names. Same expected result.
  - `passing_tracks_free_the_platform`: **expected result changes, needs the orchestrator's yes.** Master: 2 platform
    resources at B, all the local's. After: 4. The local's two hold only the local (occ 30 + `PLATFORM_MARGIN_S`), the
    express's two hold only the express (occ `PASSING_S`, stop -1). Its doc comment's "holds none" becomes "holds its
    own track's platform". My read: the new figure is right; the old one is the 0.4 assumption.
  - New `t7185_no_overtake_on_one_track`. Scene: `shinkansen()`, `set_passing(&[n[2]])` (C; the express doesn't stop
    there). First, as a control: a plan has a passing point at C (`plans_of`, `points` with `passing && node == C`)
    and the local's `stop_holds` at C are above 0. Then `TrackApi::of_world`, and the local's stop at C picked back onto
    the inner platform on both sides with `platform_stop`, the way `construct_preserves_lone_stopping_line_and_existing_picks`
    finds `inner_place` (`side_places`). It must show, both runs: the local and the express arrive at C on the same
    track; no plan has a passing point at C; no kind-13 wait at C and the local's `stop_holds` at C are 0; the express
    is a user (stop -1, occ `PASSING_S`) of the platform resource the local stops at. Run it on master first and record
    which asserts fail (expected: the last three).
- **trainworld/docs/track-and-service.md**
  - Passing tracks bullet: "Nothing is marked: overtakes read the tracks (`Network::passes_beside`,
    `overtake::passing_at`: another constructed track ... branch/crossover joints;" becomes "Nothing is marked:
    overtakes read the tracks the lines take. A slower train's stop is a passing point only where it arrives on
    another track from the faster train (`capacity::stretches`, `overtake::plan`, T-7185): where the runs part onto
    tracks of one piece, or" and the existing "hand-drawn separate passing sidings ... (T-4858)" text carries on.
    `passes_beside` (another track the same way, parting before and meeting after, up to 4 nodes each way) stays named
    where it is still read: which platform `outer_plat_ops` moves a line to.
  - Platform track bullet: delete the sentence "Where another constructed track runs the same way beside a station ...
    a train that does not stop takes the free track and holds none." The first sentence becomes "platform track: each
    train holds the platform track it arrives on, dwell + 60 s per stopping train, 40 s per passing one, ...".
- **trainworld/wiki/station-upgrades.md**: "waits for faster ones to pass on the free track" becomes "waits on its own
  track for faster ones to pass". **wiki/slower-trains.md**, Passing tracks paragraph, one sentence after the first:
  "Fast trains pass only where they run on a different track from the slow train there." Rebuild read/ (wiki/RULES.md).

## Readers, from a search
- `passing_at` (owner overtake.rs, deleted): overtake.rs:43 (def), :158, :247, :269; capacity.rs:682 (comment :673);
  overtake/tests.rs:850; docs track-and-service.md:1065, :1358. No app or WASM reader.
- `Point::passing` (owner `overtake::plan`): overtake.rs:276, :281, :350 (`key_into`), :550, :557, :566 (`sweep`);
  capacity.rs:1436; timing.rs:1123, :1139, :1373. They read the field only; their meaning is unchanged.
- `overtake::plan`: capacity.rs:1372 (`stretches`), its only caller. `Detour`: capacity.rs:1172, :1272.
- `plat` inside `build_nodes` (owner `build_nodes`): pushed at capacity.rs:683, grouped into platform resources at
  :709-716, and read again by the turning resources at :725 (`here`) and :733 (`CROSS_TURN_S` where another line uses
  the turning train's platform track).
- Platform users (owner `build_nodes`): read by spacing.rs:222 and the
  tests that count platform resources: overtake/tests.rs:231; capacity/tests.rs:109, :128, :141, :338, :652, :704,
  :1138, :1161; tests.rs:1490, :1615, :2160, :2243, :2301; wasm/balloon_tests.rs:47; wasm/onetrack_tests.rs:49;
  wasm/passloop_tests.rs:140, :164; wasm/trackplat_tests.rs:47.
- `active_node_tracks` (owner capacity.rs:612; stays): stops.rs:11, :63, :117, :121; capacity/tests.rs:387; the
  overtake.rs:12 import goes.
- `passes_beside` (unchanged): capacity.rs:505, :513, :518 (sections joining); passing.rs:149 (`outer_plat_ops`).
- `set_passing` (39 calls, unchanged): overtake/tests.rs 12, timing/tests.rs 18, world_tests.rs 7,
  move_train/tests.rs:373, nudge/tests.rs:224; `passing_on`/`passing_off` direct: world_tests.rs:398, :399, :524.
- **Shared with T-7186 (building):** no function. Both edit the Passing tracks bullet in track-and-service.md
  (T-7186 its first sentence and "refused on single track", this one the `passing_at` clause) and
  wiki/station-upgrades.md (T-7186 the "Works at any station" sentence, this one the "free track" sentence). T-7186's
  test asserts the local's hold at B, which this keeps (the lines part there). A rebase picks text.

## Deletes
- `overtake::passing_at` and its doc comment; `active_node_tracks` from overtake.rs's import.
- The `!passing_at` guard in `build_nodes` and its three-line T-3972 comment.
- The platform track sentence "a train that does not stop takes the free track and holds none" and the
  `overtake::passing_at` clause in the Passing tracks bullet (track-and-service.md); "on the free track" in the wiki.

## Edit time and derived state
- Edit time: lighter. `passes_beside` (a walk of up to 4 nodes each way) was called per passing train per station in
  `build_nodes` and per slower stop in `plan`; both go. No scan, no skipped cache, no per-edit save work.
- Derived state: none. The tracks are the runs' own `segs`.

## Production files
- trainworld/sim/src/track/overtake.rs#passing_at#plan
- trainworld/sim/src/track/capacity.rs#build_nodes
- trainworld/sim/src/track/overtake/tests.rs#set_passing#passing_tracks_free_the_platform#t4858_passing_station_with_branch_at_joint_still_passes#t7185_no_overtake_on_one_track
- trainworld/docs/track-and-service.md
- trainworld/wiki/station-upgrades.md
- trainworld/wiki/slower-trains.md

## Done command, tests, stop rules
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7185 -- --nocapture`, on the tree before the change, then after.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`: capacity moves.
- `node trainworld/checks/gates.mjs --change fix`. Sim only: no WASM build, no typecheck, no game run.
- Budget row "Trip figures, sim". The orchestrator's NYC figure diff at landing may show small moves on lines through
  passing stations (the express's new platform holds); worth a line in the report.
- Fixture: `shinkansen()` and `set_passing` (overtake/tests.rs); the platform pick as in
  `construct_preserves_lone_stopping_line_and_existing_picks`.
- **Stop and ask** before applying `passing_tracks_free_the_platform`'s new expected result unless the launch brief
  already carries the orchestrator's yes, and before changing any other test's expected result (test, expected, got).
- **Stop and report** if a shinkansen timing test's passes change (`every_local_waits_for_its_express`,
  `counted_expresses_never_run_through_locals`, `headway_pairs_wait_both_ways_at_every_phase`, and the others reading
  `bad_passes`): the lines already part at every passing station there, so the plans should not move. Name the station
  and both runs' arriving tracks there. At risk from the express's new platform holds, read before asking:
  world_tests.rs `a_local_circling_at_its_passing_waits_settles_where_its_fleet_falls_short` (settle rounds, swing
  band) and overtake/tests.rs `a_rare_local_behind_a_frequent_express_settles`.
- **Stop and report** if the new test's control (a passing point at C before the pick) fails on the tree.

## Estimate
- About 15 lines of code changed or deleted, a 50-line test, two tests edited, docs and wiki.
- Similar: t7117 (+37/-21) 32 min launch to landing (landings.jsonl:1236); t7119 (+32/-7) about 100 min with its
  mid-build test fix (launches.jsonl:1764, landings.jsonl:1260).
- **50-65 min, Gemini Neon** (track work), with the full suite. One landing.

VERDICT: simplest
