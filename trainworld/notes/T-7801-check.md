1.
VERDICT: simplest
- Moving end-join selection into one pre-fit function (`end_join` in `wasm/end_join.rs`) eliminates the aim-vs-join-vs-rings split (`end_target_offs`, `route_end_asides`, `selection_view`, `link_ends`, and the dead one-way singles branch in [route.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7801/trainworld/sim/src/track/wasm/route.rs#L1486-L1589) and [route.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7801/trainworld/sim/src/track/wasm/route.rs#L1963-L2030)) without keeping an old path beside the new one (`drawn_tail_merge` is named for landing 3 in [T-7801-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7801-plan.md#L115)). Keeping non-trial (`bundle_ends`) and trial (`pair_route_ends`) writers avoids adding a `sketch` trial to normal node joins.
- rule: When you draw track from or to existing track, it aims at, rings, and joins the tracks you picked, or else the nearest tracks across one to one (fanning extra tracks onto the outermost); exceptions:
  - Carrying on from a wider end without a pick keeps that track count and narrows at the far end (R105) — keep (player loses automatic widening/continuation off wider stubs).
  - A single picked onto a loose or linked track links only to that track, unless the stroke's other end splits that piece — keep (player loses linking a single onto a specific track end).
  - Multiple pieces across whose tracks sum to the drawn count pair one to one as one bundle only when the count is 3+ or their rails lie apart by at least half a track gap (`TRACK_PITCH_M / 2.0`, [compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L748)), while two singles sharing a point still each take both tracks of a double (`t6817`) — keep (fixes zoomed-out double off a split without breaking `t6817`).
  - Old-style two-pair quads still lay two doubles aimed at the node with no rings — keep for now (scheduled for removal in T-7745-a item 3).

2. edit time ok
- `end_join` runs once per end at the end's own node (no whole-world scan, no skipped cache). `meet_ends` reads the already-compiled `NodeTracks` at that node ([conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L1369-L1386)).
- Folding `split_picks` ([route.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7801/trainworld/sim/src/track/wasm/route.rs#L2032-L2075)) into `pair_route_ends` reduces two `join_on_trial` (`sketch`/`unsketch`) calls to one when both ends need a trial.

3. derived state: none
- The `EndJoin` answer is computed per `route_op_as` call, consumed by `rail_end`, rings, and the two writers, and discarded when the route op returns.

4. visible: as asked
- Both visible changes (consistent rings on a double partway along a wider piece, and zoomed-out double off a split aiming at the middle and joining one to one) are the exact two shapes described in T-7801's Context and Goal ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L583-L586)). No new UI or in-game strings; [toolMarks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolMarks.ts#L187-L209) already suppresses app end rings when `pv.dots` supplies them.

5. limits: ok
- No fixed speed or memory stop rules; no refusal removed or loosened; no new or reworded rows in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L54-L55) (only the Code column of R66 and R105 changes).

6. gaps: none
- **Readers:** `git grep` across `trainworld/sim/src/track/` matches the plan's Readers table ([T-7801-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7801-plan.md#L91-L110)) for every moved, shared, or deleted symbol (`route_end_asides`, `end_target_offs`, `selection_view`, `single_track_pick`, `carry_on`, `link_pick`, `end_pick`, `end_widen`, `pick_window`, `leaving`, `link_ends`, `link_end`, `bundle_ends`, `pair_route_ends`, `nearest_pairs`, `meet_ends`, `shifted_orig`, `preview_dots`).
- **Master claims, commands, and budget:** All cited tests (`t6476_separate_pieces` in [clicked_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/clicked_tests.rs#L57), `t6188_t6189_branch_joins_picked_pair_and_copies_its_ways` in [conns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/conns_tests.rs#L384), `t6081_a_quad_into_a_junction_pairs_one_to_one` in [lane_preview_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lane_preview_tests.rs#L437), `t6817_a_double_onto_a_single_where_a_branch_meets` in [conns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/conns_tests.rs#L253)), doc sections ([track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L1176-L1195)), and `build_node_tracks` per-side placement ([compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L746-L781)) exist as claimed. All done commands (`agent_cargo.py test --full`, `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change fix`, `node trainworld/checks/play.mjs`, `changelog.py add`) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L274-L310) and match the sim + 1 game run budget in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L114-L120).
- **Tests, reproduction, pricing:** No new track tests are added; both extended tests are named in R66 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L54)). The 2-run reproduction stop rule is present ([T-7801-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7801-plan.md#L133)). No standing game check is run; no post-edit step is added that would affect pricing.

## Goals
- T-7801 has no `{goal:...}` head tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L583).
- goals: none further away (checked all sections of [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L55); no new refusal, rollback, or rule row is introduced, and Track 5 moves closer).

CHECK: PASS
