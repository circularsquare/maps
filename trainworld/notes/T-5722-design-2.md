# T-5722 design round 2: one owner for "which pieces a platform covers"

**Anita 12-07 ~20:08 (binding for L3-L5):** a station clicked near a joint stays exactly where it was clicked; no 5 m nudge or any snap away from the cursor ("people (and i) definitely notice in gameplay when a station snaps away from where our cursor is"). Today it snaps further than 5 m near joints: the switch landing must remove that, and its brief names the check (click 1 m from a joint, the station's middle is under the cursor).

Inputs: review artifacts/trainworld/claude-reviews/t5722-l2-review.md (FAIL, redo simpler), the run-2 diff in
.tw-trees/platform-seams-2 (uncommitted, against 7df7713a3), Fable's review of this design
(artifacts/trainworld/review/t5722-design2-fable-2026-12-07.md, GO WITH CHANGES, folded in here), master's code.
Rules: docs/track-rules.md R14, R36, R37, R41, E8; notes/T-5481-design.md (one station model).

## 1. Premise and observation

Premise both runs assumed: a platform's reach can be worked out where each reader needs it, so each reader is taught to
follow the joints on its own, and the gluing step is the only thing to remove.

Observation: after two runs "does the platform continue across this joint" has seven answers that disagree:
`anchor_continues_across` (the walk), `passing_joint` and `loop_joint` (run 1), placement's `plain_same` (ignores
built/blueprint, kind and line-up: review finding 2, a station clicked on a built|blueprint joint is now refused),
`anchor_clear_of`'s chain (finding 9), the app's `extendWay` (straightest piece: finding 5, draws the platform on the
wrong track at a track-count change), and spread.rs `way_out`/`track_step`, which decides which pieces a platform's
pushes run onto. Readers nobody taught still read one piece: validation re-checks only `anchors_on(edited piece)`
(finding 3: a turnout, ramp or delete on the far piece is accepted), plus about 27 planners reading `anchors_on(e)`
and `mid +- half`. Master has all of this at joints that can't be joined (speed limit or track-count changes).

## 2. The model

**One sim function owns coverage: `Network::platform_walk_from(piece, s, keys, reach)`, with
`anchor_continues_across` as its only joint test.** Its start is general (a point on a piece and a reach each way) so
T-5481's on-piece stations with an end position can use it unchanged.
- `platform_walk(n)`: an existing anchor (its piece, middle and keys from its records), as now.
- `platform_cover(n)`: per piece, the stretch (from, to) and keys the platform stands on (`anchor_stretch(n, half)`).
- `platforms_on(e)`: the inverse: each anchor standing on piece e, with its middle in e's own chainage (may lie off
  the piece) and its keys on e, so a planner keeps its `mid +- c` arithmetic and changes only what it loops over.
- Placement and previews call `platform_walk_from` with the station they are about to make (R36: preview = edit).
- The app gets the walk from the sim and decides nothing (R37).
`passing_joint` and `loop_joint` stay as filters on the walk's joints (`anchor_stretch`'s `across`): they answer
"can new track be laid on across this joint", a different question.

The joint test is one per-track test built on `track_step` (net/corridor.rs, the step spread.rs already uses): each
platform track steps to its next track, in line, same kind and built/planned state. Finding 7 (the non-inline branch
has no jog or built check) goes with it. All of a platform's tracks must still land on one piece, as on master; the
row says so.

**Derived, not stored.** Whether a platform runs on across a joint changes without touching the station (the far
piece's kind or state, a turnout added there), so a stored list would be re-walked after every nearby edit: a second
copy, which is what `platform_join` and the pre-join price plumbing were. A cache beside `dedges.cuts` would be stale
mid-batch (`anchors_reaching` reads by records because a batch has not derived its cuts). The stored fact stays the
anchor (piece, middle, keys); the walk is a pure function of records, bounded by distance (run 2's `pieces_near`,
NEAR_REACH_M = PLATFORM_MAX/2 + 200 m, passed review; use a binary heap).

## 3. Readers and how each moves

Already on the walk (keep): `check_anchor`; `anchor_stretch` in passing.rs and loops.rs (`station_pieces`,
`anchors_reaching` -> `station_windows`, `loop_stations`, rebuild.rs `passing_keep`).

Scope (which stations an edit re-checks or re-prices) -> `anchors_near(edited pieces + pieces at der.nodes)`:
net/validate.rs:28 (finding 3), world/history.rs:314 `trial_cost_scope` and :888 `cand_stations`, world/impact.rs:122,
wasm/kept.rs:555 (kept.rs:220 already does). wasm/touched.rs `take_touched` adds the same set, so a station's row is
re-sent when a piece its platform stands on changes.

"Does a platform stand on this stretch" -> `platforms_on(e)`: wasm/crossovers.rs 264/302/353/652/1350/1638,
wasm/draw.rs:1172, wasm/edits.rs:781 `slid_inner`, wasm/stations.rs 400 `station_beside`/1118 `anchor_joined`/1142/1474,
wasm/platpic.rs:392, wasm/crossings.rs:391, wasm/wedge.rs:590, wasm/rebuild.rs:467 `fewer_gone`, net/store.rs:739
(anchor piece -> `station_pieces`), ways.rs:176, loops.rs:66 (stations sharing a loop). net/spread.rs: 1045/1450
(others' platforms in the way) move as above; 397/450/668/1878 (stations sharing a spread) take "a station whose
platform stands on a lane's piece shares it"; `way_out` runs the platform's own stretch on `platform_cover`, so pushes
and platform never disagree, and `track_step` beyond it. Validation backs these up: until they move, a wrong plan is
refused, not built.

"Where is the piece cut" (stay): derived.rs, net/derive.rs, world/join.rs part numbering, legacy.rs,
wasm/stations.rs:921, route_search.rs, world/reroute.rs `anchor_follow_ops`, move_plan.rs, links.rs:213, world/ops.rs.
`anchors_on` is renamed `stops_cut_on` so a new reader can't pick it by habit for coverage.

Placement (wasm/stations.rs): within SPLIT_ROOM (5 m, no cut nearer a piece's end) of a joint, call
`platform_walk_from` with the prospective keys. Continues: an anchor 5 m onto the clicked piece (the other piece only
when the clicked one is under 10 m), keeping the pick (finding 8). Doesn't: the node-on-joint path (T-1964).
`anchor_clear_of` walks back with `platform_walk_from`. Stations at a track end or on a joint keep their one pre-join
in `lengthen_op`; T-5481 deletes it (its landing moves them onto pieces).

App: one sim call `platform_way(piece, s, platform, keys)` (wasm/polylines.rs, beside `rail_polylines`), per platform
track, stitched and cut to the platform. Page code can't reach the sim, so the way rides on answers the clock worker
already sends: the node row's platform `line` (workers/platformLines.ts) and the station pick answer (the tool's
ghost). networkStations.ts and stationTool.ts read those; `waysThrough` drops its piece polyline. Left on the anchor
piece, named in the task: the move plan preview (movePlan.ts) and the station-ahead guess (stationAhead.ts), and the
boxes over tracks across a track-count change (`stationSpans`; the per-track answer makes that fix app-only).

From the run-2 tree, **kept** (passed review): price plumbing deleted (`Price` one post-edit closure,
`priced_around`/`read_around_join`/`read_before_join`/`pre_join` gone, `rebuild_parts_quote` read inside
`trial_light`), `platform_join`/`cut_nodes` and the reroute.rs join loop deleted, load.rs not joining, the walk's cycle
guard, distance-bounded `pieces_near`, PLATFORM_HOPS and `PlatformStop::covered` gone. **Dropped**: `plain_same` and its
nudge, `anchor_clear_of`'s chain, `lengthen_op` returning the station unchanged, its loops.rs change, all its app code.

## 4. Landings (each one 90-minute worker run)

Order: L1; then L2 (app) beside L3 then L4; L5 (switch) last. Readers first, so joints under platforms never become
common while something can't see them. L3 runs before L4 because L4's rename touches loops.rs.

- **L1, one walk and the edit scope, about 65 min.** Brief below.
- **L2, the app reads the walk, about 70 min** (after L1, beside L3/L4: no shared file). Files: sim/src/track/wasm/polylines.rs,
  wasm/touched.rs; app/src/workers/platformLines.ts, clock.worker.ts, protocolState.ts; app/src/map/stationGeometry.ts,
  networkStations.ts, stationTool.ts, lineAhead.ts.
- **L3, loop price, about 30 min** (after L1). Finding 6: `station_pieces` walks the loop's own pieces (`loop_joint`) out
  to the loop length cap `on_loop` has, and kept.rs invalidates with that reach, so a loop split by a joint past its
  platform is priced as one. loops.rs:66 onto `platforms_on`. Files: sim/src/track/loops.rs, wasm/kept.rs,
  wasm/lanes_tests.rs.
- **L4, planners onto `platforms_on`, about 85 min** (after L3). The census above, the spread walk, the rename.
  Files: wasm/crossovers.rs (2,822 lines: no net growth), wasm/draw.rs, wasm/edits.rs, wasm/stations.rs,
  wasm/platpic.rs, wasm/crossings.rs, wasm/wedge.rs, wasm/rebuild.rs, net/spread.rs, net/corridor.rs, net/store.rs,
  ways.rs, derived.rs and every `anchors_on` caller for the rename, new wasm/platform_cover_tests.rs.
- **L5, the switch, about 75 min plus a likely 40-min fix run** (after L2 and L4; shares wasm/stations.rs and draw.rs
  with L4). Drop the joinable-joint refusal; run-2's kept deletions (they can't split: the plumbing exists because
  joins kill priced ids); placement and `anchor_clear_of` on the walk; the six tests of review finding 1 rewritten;
  R41 and E8 become the two rows below. Files: sim/src/track/net/stations.rs, world/join.rs, world.rs, world/load.rs,
  world/reroute.rs, world/history.rs, wasm/rebuild.rs, wasm/stations.rs, wasm/draw.rs, wasm/lanes_tests.rs,
  wasm/tests/drag_tests.rs, wasm/branch_tests.rs, wasm/tests/reach_tests.rs, wasm/tests/stroke_tests.rs,
  wasm/tests/platform_tests.rs, wasm/station_sweep_tests.rs, docs/track-rules.md. T-5722 closes here; add a line to
  T-5481 that its landing deletes `lengthen_op`'s last pre-join.

325 min, about 365 with the fix run; nearer 4 h of wall clock with L2 beside the sim landings. Each landing's review
round is extra.

Rows for L5 (Part B shape, one condition each):
- R41: "A platform runs on across a joint where all its tracks continue in line onto one piece of the same kind and
  building state."
- R42: "A station is refused where its platform would reach a joint it cannot run on across."
Code and Check columns must resolve after `platform_join`, `cut_nodes` and the t5603 test go.

## 5. For Anita: told, no question

She said yes at 15:55 ("yes platforms across seams"). Changes she would notice after L5: a point can be added under a
platform and dragged; a station clicked within 5 m of a plain joint lands up to 5 m from the click, onto the piece
beside the joint (master already does this next to joints it can't glue); track under stations stays split after
placing one and on loading old saves (looks the same). After L3: a passing loop split by a joint just past its platform
is priced as a loop, the same as unsplit; give her the price change on one example station when it lands.
Stations at the end of a track are left as they are (T-5481 changes them).

## 6. L1 build brief

Kind: fix. Row: "Trip figures, sim" (Rust tests). Rules enforced: R14, R36, and today's R41 walk.

Invariant: whether a platform stands on a stretch of track has one answer, `platform_walk_from`, and every edit
re-checks every station whose platform could reach what it touched; a station the edit did not set is refused only
for a problem the edit made.

Files (production): sim/src/track/net/stations.rs (`platform_walk_from`, `platform_walk` through it,
`platform_cover`, `platforms_on`, the one per-track test in `anchor_continues_across` on `track_step`, heap
`pieces_near` with NEAR_REACH_M, PLATFORM_HOPS gone), net/corridor.rs (only if `track_step` needs a variant),
net/validate.rs, world/reroute.rs (`check`'s scope and the before/after rule), world/history.rs (314, 888),
world/impact.rs (122), wasm/kept.rs (555). Test: wasm/lanes_tests.rs.

Do:
1. Scope: `validate` re-checks `anchors_near(edited pieces + pieces at der.nodes)`; the other scope sites use the same.
2. Before/after: `check` refuses on any issue in scope (reroute.rs:334), so with the wider scope an old station
   already over a turnout on its far piece would block every edit within 400 m. Before applying, validate the
   anchors near the pieces the op names (impact.rs's op walk lists them); after, drop each (station, issue kind)
   already there, for stations the edit did not set (`t.stations`).
3. Tests (one each): a speed-limit joint under a platform, turnout added on the far piece, refused (fails on master);
   the same scene with the turnout already there in the loaded net, an unrelated edit 100 m away accepted.

What a player sees with a save that already has a station the stricter check refuses (over a turnout or ramp on its
far piece, or across a sideways jog at a track-count change): nothing on load; the station keeps running and looks the
same; edits near it go through; an edit that adds a new problem to it is refused with that problem's message, as
today ("A station cannot be on a junction.", "The platform would be on a ramp.").

Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` passes, then
`node trainworld/checks/gates.mjs --change fix`. No app change, no WASM build.

Report asks the orchestrator for one `edit_bench` NYC run on the tree (every validate now searches up to 400 m, and
the before/after pass adds one scoped validate per edit):
`powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/edit_bench.mjs --save nyc"`.
