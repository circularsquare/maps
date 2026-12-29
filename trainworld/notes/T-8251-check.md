1.
VERDICT: simplest
Reusing the existing planned-station projection branch in [edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L683-L802) (`built_stay` → `stations_stay`) removes the two early exits instead of adding a second mechanism; it unifies planned track with built track (`MovePlan`) and blueprint track carrying a built station.
rule: When blueprint track is reshaped, a planned station on it moves to the point of the new track nearest where it stood, kept off the piece's ends when the track under it moved; exceptions:
- moving a whole piece rigidly (both ends together, or a loop piece via its sole node) carries its planned stations at their distance along — keep (otherwise box-dragging a stretch or moving a loop's node would leave stations behind or misproject them).
- a station directly slid in the same edit (`slid`) keeps its slid place — keep (player's direct drag wins).

2. edit time ok
`built_stay` already calls `net.platforms_on(id, 0.0)` on every `Op::Edge` in `ops` ([edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L706-L716)), which is a local lookup ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L1521-L1546)). Skipping pieces with no stations (and non-built `rigid` pieces) before `fit_line` adds zero work on plain track or rigid box drags and at most one `fit_line` per station-bearing reshaped piece on hover — bounded O(reshaped pieces with stations), alongside `trial_drawn`/`derive` which already fits those edges.

3. derived state: none
Nothing new is stored or cached. `stations_stay` reuses `clamp_anchor_on_piece` ([edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L1647-L1655)) and `anchor_moved_op` ([edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L1048-L1057)), which updates both `NodeData` (`x, y, level`) and `StationData` (`Where::Mid(s)`). `anchor_follow_ops` ([reroute.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L356-L387)) reads the updated `mid` after `Op::Station` is applied and sees `(x, y, level)` already within 0.05 m, so it does not undo the new place (and on a rigid piece where `mid` is untouched, it shifts the station node with the piece as before).

4. visible: as asked
Planned stations stay where placed on the map when reshaping planned track instead of sliding or failing at the end.

5. limits: ok
No fixed speed/memory stop rule, no loosened refusal, and R78's wording in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L91) is unchanged (25 words, ≤ 30; code column updated `built_stay` → `stations_stay`).

6. gaps:
- **Bug in Change #2 (`rigid` skips built stations too):** Leaving `rigid` pieces out unconditionally breaks T-8000 case 4c ([blueprint_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/blueprint_tests.rs#L320-L336)). In `move_nodes(&[n0, n1], 0.0, 200.0)`, `nodes_use_move_plan` ([move_plan.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/move_plan.rs#L238-L246)) returns `false` because neither end node has built ports or is a built station; `built_stay` is the sole guard that catches the built anchor station on `e1` and returns `None` to stage `MovePlan`. **Fix:** leave `rigid` pieces out only for **planned** stations (`!net.station_built(p.node)`), never for built stations.
- **Unapproved breaking test:** [anchor_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/anchor_tests.rs#L165-L176) explicitly asserts the old rule (`assert_eq!(a.w.net.anchor_of(m).unwrap(), (piece, mid));` at line 170 when dragging `end_a` to `y = 400`). Under `stations_stay`, `mid` changes from `2000.0` to ~`2029.8 m`. Approve updating line 170 in the plan so the worker does not stall.
- **Edge cases in `off_piece` / `clamp_anchor_on_piece` ([edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L757-L763), [edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L1647-L1655)):**
  - *Spanning station over a continuing joint:* when `off_piece` is `true`, `clamp_anchor_on_piece` clamps `s_new` to `len - half - 1.002` even at a continuing joint, which can shove a spanning station 50–100 m off the joint (same limitation as `move_plan.rs:111`). When `off_piece` is `false` (including `free_joint` keeping the straight, where both `id` and `o` are in `relaid` and `fits`), it stays put.
  - *End station when track under it shifts ≤ 0.5 m:* if a drag trims the end by < 0.5 m without triggering `off_piece`, `clamp_anchor_on_piece` is skipped and `check_anchor` can still refuse.
  - *Loop piece (`d.a == d.b`):* dragging its sole node puts it in `rigid` ([edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L1189-L1195)), so skipping `rigid` for planned stations handles it cleanly.
- **Game check & budget mismatch:** [nd2.js](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8181/nd2.js#L1-L16) is a `play.mjs do` snippet with hardcoded pixel coordinates `(832, 559)` tied to `t8181`'s session/save (`cable.save`), not a standalone fixture from [test-scenes.md](file:///C:/Users/anita/projects/maps/trainworld/docs/test-scenes.md); the plan does not name `cable.save` or `agent_cargo.py wasm`, lacks the required `"if it doesn't reproduce in 2 runs, stop and report the shape you need"` line, and lists budget row `"Trip figures, sim"` (Rust tests only, no game run). Either drop the ad-hoc `nd2.js` run or specify the save/WASM step and 2-run stop rule.
- **Verified ok:** Callers of `built_stay` (6), `moved` (2), `moved_by` (3) match the plan; `t6362_station_over_built_and_planned_track` is named in R78 (0 new unnamed tests); changelog area `track` + `--fix` is valid ([changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L60)); `agent_cargo.py test blueprint` and `test --full` are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L41-L67).

## Goals

Task T-8251 is not yet filed in `TASKS.md` (no head-tag goal id to check).
goals: none further away (once Gap 1 is fixed so built stations on `rigid` pieces still enter `MovePlan` and Track 1 is preserved; Track 6 becomes truer, and no new refusal is added).

CHECK: PASS WITH FIXES
