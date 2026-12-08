# T-5777 check: is stage B of notes/T-5772-plan.md still right? (read-only, 2026-12-08)
Master 26116bef5 (stage A = 9a05ea077). Nothing built or run. Lines are master's.
**Verdict: still right, with the changes in 3. About 60 min, one landing, needs nothing else first.**
## 1. The model (unchanged)
Which pieces a platform stands on is answered only by the walk: `platform_cover(n)` for a station's own stretch, `platforms_on(e, margin)`
for the stations on a piece; `anchors_on` becomes `stops_cut_on`. Derived, as settled. Cheapest form: **`station_plats` (spread.rs:619)
emits one tuple per (platform, covered piece)**, middle in that piece's chainage, face flipped where the piece is flipped, so its 13 callers
(330, 406, 499, 517, 598, 614, 676, 752, 858, 883, 893, 1717, 1740) and the `mid +- half` tests at 338 and 413 keep their code.
## 2. Census by rg on master (production)
| Site | Decides | Moves onto |
|---|---|---|
| net/spread.rs:619 station_plats | a station's own stretches | platform_cover per node (above) |
| spread.rs:397 stored_spread_group, :450, :668 expand_cluster, :1878 legacy_cluster_around_spans | stations sharing a spread | platforms_on(p, 0.0) nodes |
| spread.rs:1045-1051 (T-5089 span widen), :1450-1455 room_out | others' platforms in a push's way (stored `PlatformAt::On piece == p`) | platforms_on(p, 0.0): its `mid`, key mapped through `own`/`keys` |
| spread.rs:572, 1071, 1091, 1381 way_out; :1399-1400 track_step | pushes past the platform | stay: way_out starts past a piece end already (`over`, :1402-1406); no corridor.rs change |
| spread.rs:220, 232, 1058 corridor_span; corridor.rs:226 walk_inline, :285 corridor_run; cycle.rs:499 | lanes beside, a pushed track's window, a cycle's room | stay (3, last item) |
| derived.rs:195 (def); legacy.rs:397, 440, 448; world/join.rs:210, 219, 255; world/ops.rs:298, 1176; world/reroute.rs:244; net/derive.rs:127, 130; net/move_plan.rs:71; net/stations.rs:1300, 1332; ways.rs:176; wasm/kept.rs:221, 226; wasm/links.rs:213; wasm/move_plan.rs:84, 301, 354, 520; wasm/route_search.rs:910; wasm/stations.rs:985 | where a piece is cut, part ids, move plan, scope seeds | rename to stops_cut_on (30 calls) |
| tests: move_plan_tests 12, anchor_tests 3; legacy_merge_tests, derived_tests, offset_tests, passloop_tests, trackplat_tests, tests/blueprint_tests 1 each | | rename (21 calls in 8 files; the plan said 3 files) |
## 3. What stage A changed that B must account for
- `platforms_on` takes a margin; spread's readers pass 0.0 (room_out subtracts SPREAD_CLEAR_M itself).
- `PlatformOn` has `own` and `flip`, `PlatformHop` has `flip`, `PlatformCover` has none: add `flip` in `cover_from` (stations.rs:1174) for
  station_plats' faces, and one `PlatformOn::key_on(anchor_key)` for 1045 and 1450.
- ways.rs:176 `station_on_piece` stays on cuts on purpose (T-5772 review finding 5: the walk only crosses joints inside one run, and it
  loops the whole world). Rename only. store.rs:740 and loops.rs:104 are done. New cut readers stations.rs:1300, 1332 join the
  rename; `#[allow(dead_code)]` on platform_cover (stations.rs:1257) is stale (6 callers): drop it.
- Review finding 10: the slot-to-key test has three copies (crossovers.rs:253 `slots_hit_keys`, draw.rs:1171-1183, links.rs:970-972).
  `key_on` asks the same: fold them onto it (+10 min) or leave them to the code health review.
- **walk_inline, settled: a lanes question, leave it.** `inline_other` asks "do all tracks carry on slot to slot as one bundle". Its callers
  want the tracks beside a stretch, a pushed neighbour track's window and a cycle's run room; none asks whether a platform continues. The one
  place it stood in for coverage (lanes_around asked from the anchor piece only) goes when station_plats yields every covered piece, so lanes
  past a node the walk crosses but the corridor doesn't (a branch on other tracks) are read from that piece. One DECISIONS line.
## 4. Files and minutes
net/spread.rs, net/stations.rs, derived.rs, the rename files in 2 (12 production, 8 test), wasm/platform_cover_tests.rs.
About 60 min (55 planned, +5 for flip and key_on; +10 if finding 10 is folded).
## 5. Routes, figures, money
- Only faced stations whose platform crosses a joint get other pushes; before T-5773 those exist only at speed-limit joints. The rename is no
  behaviour. Check S (`t5531_real_saves_hold_invariants`, NYC and Tallinn) and one F (NYC figure diff, expect zero).
- `spread_price` (spread.rs:1705) and `edge_add_price` (:1712, shown by platpic.rs) read station_plats, as the build's spread does, so quote and
  charge move together. Prices change only for faced stations already across a joint: name one at landing.
## 6. Tests
New in platform_cover_tests.rs on `double_line` (speed-limit joint 1540, Mid 1400..1600): (a) a faced station reaching the far piece and a faced
neighbour standing only on the far piece are one spread group; (b) a push on the far piece stops short of that platform (room_out). Each should
fail on master; one that doesn't stays as a guard, said so. Done: `agent_cargo.py test`, `gates.mjs --change refactor`; one edit_bench NYC.
## 7. Overlap with running trees
- t5664 (T-5664, notes/T-5663-plan.md): shares world/ops.rs (its comments near 89 and 934; ours 298, 1176) and legacy_merge_tests.rs (one
  rename). Different hunks, no shared logic; the second to land rebases.
- her-cases (T-5785, test-only: scenes.rs, track/mod.rs, untracked her_cases_tests.rs): no shared file; if her_cases_tests.rs calls
  `anchors_on`, the rename covers it (check at landing).
