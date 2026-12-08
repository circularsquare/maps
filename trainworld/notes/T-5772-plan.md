# T-5772 plan: track planners read platforms through the platform walk (T-5722 landing 4)

Read-only plan, 12-07, from notes/T-5722-design-2.md sections 2-4 and master after 02bb4e936 (L1); L3 (T-5771) landing now.
## 1. The model
Rule after this landing: **which pieces a platform stands on is answered only by the platform walk**
(`platform_walk_from`, read through `platform_cover(n)` for a station's own stretch and `platforms_on(e)` for the
stations standing on a piece). `anchors_on` becomes `stops_cut_on` and answers only "where is this piece cut".
Stored vs derived: derived, as the design settled. Whether a platform runs on across a joint changes with the far
piece (kind, built state, a turnout) without touching the station, so a stored list is a second copy to repair after
every nearby edit (what `platform_join` was). Stored stays the anchor (piece, middle, keys). Cost: one bounded walk per
nearby anchor per query (see 3, speed).

## 2. Census by search (rg over sim/src, tests excluded)
`anchors_on`: 45 production calls. `mid +- half` arithmetic: 17 lines. `anchor_of`: 151 lines, 43 read the middle; the
coverage readers among them are below, the rest name the stop's piece (scope, ids, part numbers) and stay.
Spread walk: `way_out` 4 callers, `track_step` 2. Plus a helper every crossover reader goes through:
`slot_has_platform` (crossovers.rs:216, 9 callers incl. draw.rs:1164, turns.rs:318/371) compares the stored
`PlatformAt::On.piece == e`, so it only ever sees the anchor piece.

| Site (file:line fn) | Decides | Moves onto | Here |
|---|---|---|---|
| wasm/crossovers.rs:264 split_blocked_by_other_platform, :302 busy_spans, :353 busy_spans_aggressive, :652 anchor_obstacle_ex, :1350 spot_on_piece_ex | where a crossover/split may sit clear of platforms | platforms_on(e, margin); slot test on PlatformOn keys | A |
| wasm/crossovers.rs:216 slot_has_platform, :239 slots_hit_station | does station m have a platform on slot of e | PlatformOn keys (key on e) | A |
| wasm/crossovers.rs:557 arrival_side, :2159-2165 terminal_alt_ends | own platform end on the arriving piece | platform_cover(station) | A |
| wasm/crossovers.rs:1638 reconstruct_turnback_record | piece has any station on it | platforms_on(e) non-empty | A |
| wasm/draw.rs:1173 branch_end, :1197 same fn | branch turnout moved past a platform | platforms_on(e, PLAT_TURNOUT_CLEAR); end of platform_cover + clear | A |
| wasm/edits.rs:817 slid_inner | others' platforms an edit slides past | platforms_on | A |
| wasm/stations.rs:400 station_beside, :1118 anchor_joined, :1142 beside_level, :1474 extend_loop_op | station beside / merge / level / loop end | platforms_on | A |
| wasm/platpic.rs:392 level_set | level shared with platforms on f | platforms_on | A |
| wasm/crossings.rs:391 station_clear_off | crossing clear of platforms | platforms_on | A |
| wasm/wedge.rs:590 facing_island_partner | island partner across the gap | platforms_on (face via own keys) | A |
| wasm/rebuild.rs:467 fewer_gone, :165-169 ramp_in_at, :1456/1500 windows | track count drop / ramp / rebuild cut kept off platforms | platforms_on(e) | A |
| wasm/links.rs:1376 anchor_station_span | removal trim keeps platform track (not in design list) | platforms_on(e) | A |
| net/store.rs:743 beside_planned | unbuilt station on a loop piece | platforms_on | A |
| ways.rs:176 station_on_piece | a station on or at piece e | platforms_on non-empty | A |
| net/spread.rs:397, :450 stored_spread_group, :668 expand_cluster, :1878 legacy_cluster_around_spans | stations sharing a spread | "platform stands on a lane's piece": platforms_on | B |
| net/spread.rs:1045 spread_group, :1450 room_out | others' platforms in a push's way | platforms_on | B |
| net/spread.rs:619 station_plats (14 callers), :338 spread_covers_member, :413 | a station's own platform stretches | platform_cover per node | B |
| net/spread.rs:1058 spread_group corridor_span | push span across inline nodes | platform_cover stretch, way_out beyond | B |
| net/spread.rs:572, 1071, 1091, 1381 way_out; :1399-1400 track_step | pushes run on past the platform | starts at the cover's last piece and end, track_step beyond | B |
| loops.rs:66 on_loop | stations sharing a loop | platforms_on (already in the T-5771 tree) | L3 |
| wasm/across.rs:455 station_pick_with, wasm/wedge.rs:746 station_pick_wedge | ghost box ends clamped to anchor piece | the pick answer's platform_way | L2 (files not in L2's list) |
| derived.rs:160 recut, net/derive.rs:127/130, world/join.rs:210/219/255, legacy.rs:389/397/440/448, wasm/stations.rs:921 anchor_plan, route_search.rs:910, world/reroute.rs:244, world/ops.rs:308/1209, links.rs:213, net/move_plan.rs:71, wasm/move_plan.rs:84/301/304/354/520, net/stations.rs:1300 anchors_near | where a piece is cut, part ids, legacy load, move plan | stay; renamed stops_cut_on | B (rename) |
| net/stations.rs:1175, 1258, 1274, 1356 (walk internals), wasm/layout.rs:48 layout_of, wasm/demand.rs:102/122 | walk itself; layout template; demand islands | stay | - |

## 3. What is still guessed or patched afterwards
- Clearance past a platform's end: readers add 1-20 m (PLAT_TURNOUT_CLEAR 5, AGGRESSIVE_PLAT_CLEAR 1.5, SPREAD_CLEAR_M 20)
  but `platforms_on` keeps only hops with covered < half. End state: `platforms_on(e, margin)` walks with reach
  half + margin and returns stations whose platform comes within margin of e. One parameter, not a second query.
- Faces: hop keys are index-aligned with the sorted anchor keys; `PlatformOn` gains `own: Vec<u8>` so wedge,
  crossings and stations.rs:1175 look up the face by the anchor key. No stored copy.
- Speed: `platforms_on` runs `pieces_near` at NEAR_REACH_M (PLATFORM_MAX/2 + 200 m) plus a walk per anchor found;
  planners call it per candidate piece. Give `pieces_near` a reach and use PLATFORM_MAX/2 + margin here.
- Left after this landing, named: `lanes_around`/`corridor_span` (walk_inline crosses any inline node with no kind,
  built or line-up test: an eighth joint answer the design's list missed, used for "which tracks run beside"); the
  move plan (design keeps it on the anchor piece); the ghost geometry (L2). Validation (L1) refuses what these get wrong.
- End state is not much bigger than the design's list (about 8 more sites, one helper), so plan the end state.

## 4. Files and size
Stage A (about 65 min, lands alone): sim/src/track/net/stations.rs (PlatformOn.own, margin, pieces_near reach),
wasm/crossovers.rs (no net growth: the slot helpers take a PlatformOn), wasm/draw.rs, wasm/edits.rs, wasm/stations.rs,
wasm/platpic.rs, wasm/crossings.rs, wasm/wedge.rs, wasm/rebuild.rs, wasm/links.rs, net/store.rs, ways.rs,
wasm/mod.rs (test module), new wasm/platform_cover_tests.rs, wasm/lanes_tests.rs (see 6).
Stage B (about 55 min, after A): net/spread.rs, net/corridor.rs (only if way_out needs a start mid-cover), the rename
over derived.rs and every remaining caller (about 20 files incl. 3 test files), drop `#[allow(dead_code)]` on platform_cover.
Total about 120 min against the design's 85 (extra: slot helper, own-stretch readers, margin); over 90, so two stages.
Median finished "Trip figures, sim" run is 45 min (agent_tokens stats); L1 was planned at 65.

## 5. Money
- Planner output is charged by the trial on the edited world: draw.rs:373, stations.rs:317, rebuild.rs:1212/1650
  (`trial_light`). A planner choosing another spot changes the price only through the trial, which runs the same ops
  as the commit (R36). Nothing to change.
- Spread price: `spread_price`/`edge_add_price` (spread.rs:1705/1712, shown by platpic.rs:636) read `station_plats`.
  Stage B moves station_plats and the build's spread onto platform_cover together, so price and build read one stretch.
  Prices change only for stations already across an unjoinable joint (rare before L5); name one example at landing.
- Rebuild quote: `rebuild_parts_quote` (rebuild.rs:1942) and the rebuild ops both go through `windows` (rebuild.rs:1432),
  so the platform clamp moving there keeps quote and charge equal. `full_price` charged stations (rebuild.rs:1811) stay by record:
  a rebuild that changes a far piece's kind stops the walk, and validation refuses it.
- Untouched: pre-join plumbing (`priced_around` history.rs:135, `read_before_join` join.rs:347; L5 deletes it, add no reader), loop price (L3), kept.rs rows.

## 6. Tests
Existing: lanes_tests.rs t5722_* (1095, 1117, 1136) and t5610 (1066); branch, anchor, trackplat, passloop, offset (spread), quad_piece, stop_pass tests.
**t5722_turnout_on_far_piece_under_platform_refused (lanes_tests.rs:1117) likely flips**: its route branches at 1570 and
branch_end will move the turnout past Mid's platform. Keep the refusal with an edit the planner can't move (e.g. a ramp on the far piece).
New, wasm/platform_cover_tests.rs, one test on the same `double_line` scene (speed-limit joint at 1540, Mid 1400..1600):
a branch drawn from 1570 is accepted, its turnout at 1600 + PLAT_TURNOUT_CLEAR or beyond (fails on master: refused).
Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, then `node trainworld/checks/gates.mjs --change fix`.
Ask for one edit_bench NYC run per stage (platforms_on is new work inside planner loops).
