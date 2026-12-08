# T-5773 check: platforms across joinable joints, stations stay where clicked (read-only, 2026-12-08)
Master 26116bef5, against notes/T-5722-design-2.md section 4 (L5), docs/track-rules.md R41/E8 and her 12-07 20:08 rule. Nothing run.
**Verdict: L5's switch still right; her rule is bigger: the >5 m snap she saw is the app's room slide. Switch after T-5777; no-snap part beside it.**
## 1. Simplest model
A station clicked on track is an anchor at the click (clicked piece, the click's chainage, keys). Nothing moves its middle, joins pieces for it, or puts it on a joint node. Coverage is the walk; its only joint test is `anchor_continues_across` with the
`|| self.joint_joinable(..).is_some()` clause (net/stations.rs:1410) dropped. A click whose walk stops within half a platform is
refused with today's `PlatformJoint` (check_anchor). Stored: the anchor. Nothing is joined, so `platform_join` and the pre-join
price reads have nothing left to do. Stations at a bare track end stay as they are (T-3412, T-860; T-5481 moves them).
## 2. Every reader of placement (rg on master)
| Site | Near a joint today | After |
|---|---|---|
| app/map/stationTool.ts:1038-1043 -> stationSnap.ts:201 `roomNear` | sim refuses for room, the app slides the station up to half a platform + 2 m, or onto the joint node: **the snap she saw** | no slide for joints (see 3) |
| stationSnap.ts:144 `layoutIssues`, `joinThrough`, :288 `alikeAcross` | the app's own copy of check_station and unjoin_near, used to order guesses | stays for now; after the switch it guesses refusals the sim no longer makes (file a task) |
| wasm/stations.rs:342 station_at -> :582 station_ops_with (also across.rs:315, :341; :564 free_station) | click and dry preview, one path (R36) | unchanged entry |
| stations.rs:719 `joint_at` (:1076) | within 5 m of a joint that stays: station on the joint node (a snap up to 5 m) | delete for track clicks (bare end stays) |
| stations.rs:681, :720 `anchor_clear_of` (:897), its 2-port branch (:913-919, :941-943) | track-count change: anchor half a platform + 3 m away | delete the branch; the dead-end branch stays |
| stations.rs:973 anchor_plan -> net/paths.rs:1383 `split_plan` | refuses within 5 m (SPLIT_ROOM) of a piece end; snaps up to 2 m to a geometry boundary | anchor point from the geometry at s: no snap, no SPLIT_ROOM (an anchor is a cut, not a split) |
| stations.rs:716-717, :1419 (lengthen_op), :1649 (extend_loop_op) `unjoin_near_after`; draw.rs:163 | join pieces under a platform | anchor cases go; bare-end and loop-doubling joins stay |
| stations.rs:1165 anchor_joined, :1181 beside_level, :417 planned_mid | merge with or level beside a station | stay (a station, not a joint) |
| world/reroute.rs:92, :138, :140; world/join.rs:314 platform_join, :396 cut_nodes, :344-390 read_*_join; world.rs:31, :416-417; world/load.rs:17; world/history.rs:123-137, :270, :1047; wasm/rebuild.rs:1946 | join after edits and the price read around it | delete; one post-edit read (run 2's kept part: `git -C .tw-trees/platform-seams-2 diff`). `unjoin_near` stays (links.rs:778, crossovers.rs:1799) |
## 3. Open for her
(a) The app also slides a click off a junction, another station and a ramp (`levelNear`, up to 400 m); Ctrl stops slides. Proposal: drop every
slide; a click is placed where it is or refused with its reason. (b) No slide means refusal where today it lands moved: a built|blueprint
boundary (common: blueprint extension meets built track), tram|rail, a track-count change where a platform track ends. Crossing built|blueprint is an R41 change, hers.
## 4. Two landings, files, minutes
- **T-5773a, stations stay where clicked, about 45 min** (can run now): wasm/stations.rs (joint_at, anchor_clear_of branch, anchor_plan),
  app/src/map/stationSnap.ts, app/src/map/stationTool.ts, checks/t671-station-snap-check.mjs; tests in wasm/tests/platform_tests.rs.
  Needs nothing from the switch: joinable joints are still joined at the click spot (no move), speed-limit joints the walk crosses already.
- **T-5773b, the switch, about 60 min plus a likely 40-min fix run** (after T-5777): net/stations.rs, world/join.rs, world.rs, world/load.rs,
  world/reroute.rs, world/history.rs, wasm/rebuild.rs, wasm/stations.rs (lengthen_op), wasm/draw.rs, docs/track-rules.md (R41 and new R42
  as design section 4 words them; E8 goes). Tests: lanes_tests.rs t5603 :1040, t5610 :1068, t5602 :1269, t5418 :1420; drag_tests, branch_tests,
  reach_tests, stroke_tests, platform_tests, station_sweep_tests; **plus rebuild_tests.rs :993, :1033 and move_plan_tests.rs :526 (t5603 money
  tests, missing from the design's list)**.
Total about 105 + 40, against the design's 75 + 40.
## 5. Money, routes, figures
- Placement is priced by the trial of the same ops (stations.rs:311, R36); T-5773a changes no price path. T-5773b: `priced_around`/`read_around_join` (history.rs:123-137, rebuild.rs:1946 `full_price`) become one read after the edit; quote and
  charge both still go through the trial. No joined piece, so no rebuild of a joined piece is charged: name one station near a joint, old
  price -> new, at landing. The three t5603 tests change meaning: assert the price equals the post-edit read.
- Routes: old saves stop being joined on load (t5602); split track is the same track (T-5410). F (NYC figure diff) expects zero; a diff means a
  reader still sees one piece. New stations' middles move up to 2 m (no split_plan snap); saved ones keep theirs.
## 6. Tests
Her check (T-5773a): click 1 m from a joinable joint, a speed-limit joint, and a track-count joint, and mid-piece: the middle is within
0.05 m of the click, or (track-count, platform track ending) refused, never moved; the app check asserts no moved candidate. Risk to test: an
anchor 1 m from its piece end (removal planner's CUT_MARGIN_M 7 m, links.rs:716; a crossover beside it).
## 7. Beside T-5777? Overlap
- T-5773b must follow T-5777: readers first (spread reads the anchor piece until T-5777); shares net/stations.rs, world/join.rs, world/reroute.rs, wasm/stations.rs.
- T-5773a can run beside T-5777: only wasm/stations.rs is shared, one renamed call in anchor_plan (:985), a one-line rebase. Neither needs the other.
- t5664: T-5773b shares wasm/lanes_tests.rs (t5664 edits :367-403, this :1040-1430). T-5773a none. her-cases: no shared file; any of
  her cases about stations near joints switched off naming T-5773 is turned on at landing.
