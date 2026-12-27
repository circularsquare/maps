# T-7959: track stores where its ramps are

Track lead, 12-26; the track lead's idea, which Anita liked: "yeah maybe we should store where the ramp is? that does seem potentially more honest to me." The code was read by a helper and me; nothing is built. Function names are as on master a93eff1c5, paths under `sim/src/track/`.

## 1. The fault

A piece of track stores its corners, each with a level. Where a ramp lies is worked out from them on every fit (`geom.rs` `vertical`: centred between two corners of different levels). So whatever adds, drops or moves a corner moves the ramp. Counted by T-7950's scan: cuts near ramps on curves move the ramp over 1 m in 473 of 1,989 cases (typical save) and 7,295 of 34,659 (big). Patching the corners leaves 461 and 6,263. Joins refuse instead (`world/join.rs` `heights_kept`), and drawn bridges cut curves into arcs only to have corners in the right places (`bridge.rs` `build`, `slice`).

Sideways spacing had the same fault and got the honest version (R4, R7): stored per track, cut by a split, put end to end by a join. This does the same for heights.

## 2. The model

- **`EdgeData.pis` holds corners without a level** (x, y, radius), and **`EdgeData.ramps` holds the ramps**: start and end in metres from the a end, on `lateral.rs`' fixed grid (0.1 mm, `q64`), and the level after. The first ramp starts from node a's level; the last one's level is node b's.
- **`Pi` with a level stays the drawing's own type.** Strokes, routes and bridges work in it as now. The compiler then names every place that reads a level off laid track, which is why the type changes rather than a field being added beside it. One truth from the first landing on.
- **Three operations make a laid piece's ramps**, all in one new file, `heights.rs`:
  - `decide`: today's rule in `vertical`, once, when track is drawn or its level, kind or target speed is changed. New track looks as it does now.
  - `slice`, `flip`, `concat`, for cuts and joins, exact.
  - `keep_on_ground`, for a reshape: each ramp's middle goes to the nearest point of the new line and it keeps its length; it slides or shortens only where the flat track either side is too short; under the kind's floor it is `RampTooShort`, as today.
- `edge_vert` keeps its form and its readers. `derive_with` builds it from the stored ramps instead of the fit. `fit` works out no heights for laid track.
- `edge_ramp` (metres per level) stays: it is the aim for the next `decide`, and 0 still means old track without a ramp speed limit.

**An invariant joins I3's check** (`invariants.rs`): ramps in order, inside the piece, starting at node a's level and ending at node b's. An op that changes a node's level writes its pieces' ramps in the same batch.

## 3. Every writer, and what it does

| Where | Does |
|---|---|
| `wasm/draw#push_pieces`, `wasm/route#route_op_as`, `wasm#set_edge`, `Op::lay` in `wasm/flyover` | decide |
| `Op::Split`, `net/paths#split_plan_in`, `#cut_vertices`, `net/move_plan#cut_moving` | slice |
| `net/paths#stretch_plan` | slice; returns ramps with the corners |
| `wasm/draw#end_station_cut` | slice, then concat with a flat stretch |
| `world/join#join_within`, `legacy#station_merge_within` | flip, concat; metres mapped to the offset line by `beside_s`, as `heights_kept` does now |
| `wasm/route#drawn_tail_merge`, `wasm/manual_crossover#lay_along`, `wasm/move_plan#crossover_on_host` | slice, flip, concat; `ramp` from the first segment, as now |
| `wasm/edits#reshaped_inner` (the piece and the neighbours in `others`), `#moved_by_inner` (reshaped part), `wasm/move_plan#add_point_move_plan` | keep_on_ground |
| `wasm/edits#moved_by_inner` (moved whole), `save/frame#convert_frame` (pieces and `move_plan.edges`) | ramps scaled by new length / old length |
| `wasm/rebuild#whole_at` (a piece whole on one level) | no ramps |
| `wasm/edits#set_node` (`TrackApi`, tests only) | goes; `addtrack_tests.rs` 683 lays its level with `set_edge_level` or a drawn route |
| `wasm/edits#set_edge_level`, `wasm/rebuild#edge_ops` (level, kind, speed), `#ramp_in_at`, `#try_ramps`, `wasm/bridges#raise_end` | decide |
| kind only (`edge_ops`) | decide about each ramp's own middle, since the new kind may need a longer one |
| `wasm/move_draw#laid_ops`, `#bent_back` | copy where the end levels match the host's, else decide; `bent_back` sketches its nodes first, so where a level differs the pieces' ramps go in that same `placed` batch |
| `net/move_plan#move_plan_ops`, `wasm/move_plan#merge_op_into_plan` | `MovePlan.edges` holds ramps beside the corners |
| tracks added beside, loops, links, limits, directions, copy and paste, `wasm/draw#cut_at` | copy with the piece's data |

`wasm/rebuild#ramp_in` recognises a ramp an earlier station change laid by laying it again and comparing: it compares ramps, within 1 mm, where it compared corners.

**Comparisons that look at `pis` alone** must look at `ramps` too, or a height-only change is lost: `ends#gained`, `wasm/move_draw` (two), `wasm/move_plan`, `net/move_plan#same_place`, `wasm/rebuild` (`pis` and `ramp`), `wasm/edits` (the no-op test in `reshaped_inner`).

**Readers of shapes not derived yet** take the projected ramps: `net/move_plan#planned_fit`, `#planned_at`, `wasm/edits#anchors_slid`, `#preview_moved`, `wasm/rebuild#rebuild_plan`, `legacy` (price before a merge), `wasm/edits#edge_pis` (its ramp limits and speeds). `RampTooShort` in `net/validate#check_edge` and `world/join#can_be_laid` becomes a test on the stored ramps' lengths.

## 4. Saves

A new body level: corners without a level, then the ramps. For a save from before, `read_body` and `read_lmp1` keep the corner levels in `DecodeCtx`, and `decide` runs once per piece and per planned move **right after the `BLOCKS` loop** in `save/decode.rs`, before `fold_ltw`, `prune_moves` and the old links. Not sooner: a piece's `edge_ramp` (`LRA1`), kind (`LEK1`) and end shift (`LES1`) arrive in blocks after the body, and the ramps depend on all three. That gives the heights the old build showed, to the grid. Extra corners in old saves stay; they no longer do anything.

`BODY_LEVEL`'s next number, one file in `sim/save-levels/`, the `LMP1` block, and `pipeline/readsave.py` (`_pis` reads a level per corner, and a test holds its `MAX_BODY_LEVEL` to `BODY_LEVEL`). An older game already refuses a newer body level with its own message.

## 5. This task and the next

**This task is one landing (Opus, about 5 h).** The type, the store, every writer and the save format can't be parted without two models side by side. It takes away `bridge.rs` `hold_ramps` whole, with what T-7950 added to it (`place_ramps`, `join_arcs`, `end_in_legs`, the second search; its Edinburgh scene stays as a test), the ramp steps in `cut_vertices` and `ramp_spans`, `heights_kept` with `RAMP_KEPT_M`, and joint corners kept for their level.

**T-7958, the placed-track check watching height, is its last step.** If the context is getting long, leave it: T-7958 stays open and follows on its own.

**T-7964 comes after** (`T-7964-plan.md`): drawn bridges stop adding corners, and the app stops sending a level per corner. Until then `edge_pis` fills that column from the piece's heights, and `set_edge_pis` and `preview_edge` ignore it, so no app file changes here. **Drawing is the same in between:** a stroke, its preview and `bridge.rs` work in `Pi` with levels from the app's click to the laid piece, extra corners included, and `decide` turns those levels into ramps as the piece is laid, by the rule that places them today.

## 6. What the player sees

- Adding a station, crossover, branch or point never moves a ramp, on a straight or a curve, however often it is done.
- Some places near ramps that refuse a station or crossover for lack of room take it, since the pieces there can join.
- **Reshaping track leaves the ramp where it is on the ground.** Today it moves to the middle between its two corners: drag the end of a straight 1 km piece out by 500 m and its ramp slides 250 m.
- New track looks as today. Old saves open with every ramp exactly where it is; one that slid earlier stays where it slid.

## 7. Rules (Anita 12-26: "yes rules good")

- **R7**, old: "Splits store fitted radii at each arc's midpoint scale on the 1 mm grid and cut offset profiles, while joins put profiles end to end." New: "Splits store fitted radii at each arc's midpoint scale on the 1 mm grid and cut offset and height profiles, while joins put profiles end to end."
- **New row, R114**: "A ramp stays where it is on the ground until its track's level, kind or target speed is changed, unless reshaped track leaves it no room."

`docs/track-and-service.md`: "a ramp is centred between two vertices of different levels" becomes true only of drawing (two places). `docs/architecture.md`: the body level. Wiki `levels-and-tunnels.md`: one sentence.

## 8. Tests and done

1. **T-7950's scan, 0 moved** over 1 cm on both saves, every cut (the test `t7950_scan` in `notes/T-7950-t4112_tests-with-scan.rs`; `notes/T-7950.md`, "To count again", says how. Only its "after" count is needed: drop `T7950_OFF` and `T7950_WHY` from the test, and leave `notes/T-7950-bridge-with-scan.rs` alone, whose code this task deletes), run once, not kept. Its named test, `t6145_a_point_on_a_ramped_curve_moves_no_rail`, is kept with every cut in it, 600 m included.
2. **Her save**: `scratch/t7950/line8.mjs` says PASS 3 of 3.
3. **Loading changes nothing**: on every held save each piece's `edge_vert` is within 1 mm of master's, and its price and time differ by no more than that rounding (0.1 mm). `held-saves.mjs --landing`, plus a one-off comparison in scratch.
4. Cut and join are inverses, both ways round and flipped: into `lateral.rs`' `t5418_split_flip_concat_keep_the_profile`. `keep_on_ground`: one new test on R114's row (R7 already has five): a drag that leaves room, one that shortens the ramp, one refused.
5. Save, load, save: the same bytes.
6. `agent_cargo.py test --full`; `edit-work.mjs` on both saves, no step over 5% more (derive does less, so less is expected); one `perf_bench` for memory.

Copy `line8.mjs` (`artifacts/trainworld/scratch/t7950/`) into this task's own scratch folder first (`worker_copy.py`); another task's folder is refused. Master passes `held-saves.mjs --landing`.

Tests that count corners after a cut will change. List each with old and new; any other changed result: stop and report.

**Order:** after T-7950 is decided and T-7935 landing 1 is in (`derive_with`). Before T-7951, T-7760 and T-7783, which cut and join track and would otherwise be written twice. It shares no function listed with T-7782 or T-7778.

## Production files

- `trainworld/sim/src/track/heights.rs` (new)
- `trainworld/sim/src/track/geom.rs#vertical#fit_capped#Pi`
- `trainworld/sim/src/track/bridge.rs#hold_ramps#place_ramps#join_arcs#end_in_legs`
- `trainworld/sim/src/track/lateral.rs#t5418_split_flip_concat_keep_the_profile`
- `trainworld/sim/src/track/net.rs#EdgeData`
- `trainworld/sim/src/track/net/store.rs#edge_vertices#fit_edge`
- `trainworld/sim/src/track/net/derive.rs#derive_with`
- `trainworld/sim/src/track/net/edit.rs#set_edge`
- `trainworld/sim/src/track/net/paths.rs#split_plan_in#stretch_plan#cut_vertices#ramp_spans#cut_spot`
- `trainworld/sim/src/track/net/validate.rs#check_edge`
- `trainworld/sim/src/track/net/move_plan.rs#MovePlan#cut_moving#move_plan_ops#planned_points#planned_fit#planned_at#same_place`
- `trainworld/sim/src/track/world/join.rs#join_within#concat_part_pis#heights_kept#can_be_laid`
- `trainworld/sim/src/track/ends.rs#gained`
- `trainworld/sim/src/track/world/ops.rs#preview`
- `trainworld/sim/src/track/world/reroute.rs#anchor_follow_ops`
- `trainworld/sim/src/track/invariants.rs#EditProbe`
- `trainworld/sim/src/track/legacy.rs#station_merge_within`
- `trainworld/sim/src/track/save.rs#BODY_LEVEL`
- `trainworld/sim/src/track/save/encode.rs#put_pis`
- `trainworld/sim/src/track/save/decode.rs#read_body#decode_at`
- `trainworld/sim/src/track/save/blocks/mid.rs#read_lmp1`
- `trainworld/sim/src/track/save/frame.rs#convert_frame`
- `trainworld/sim/src/track/wasm/draw.rs#push_pieces#cut_at#end_station_cut`
- `trainworld/sim/src/track/wasm/route.rs#route_op_as#drawn_tail_merge`
- `trainworld/sim/src/track/wasm/edits.rs#set_node#set_edge_pis#preview_edge#reshaped_inner#moved_by_inner#edge_pis#set_edge_level#anchors_slid#preview_moved`
- `trainworld/sim/src/track/wasm/rebuild.rs#edge_ops#ramp_in#ramp_in_at#try_ramps#whole_at#rebuild_plan`
- `trainworld/sim/src/track/wasm/bridges.rs#raise_end`
- `trainworld/sim/src/track/wasm/flyover.rs#build_flyover`
- `trainworld/sim/src/track/wasm/move_plan.rs#set_edge_pis_plan#preview_edge_plan#merge_op_into_plan#add_point_move_plan#crossover_on_host`
- `trainworld/sim/src/track/wasm/move_draw.rs#laid_ops#bent_back`
- `trainworld/sim/src/track/wasm/manual_crossover.rs#lay_along`
- `trainworld/sim/src/track/wasm/t4112_tests.rs#t6145_a_point_on_a_ramped_curve_moves_no_rail`
- `trainworld/sim/src/track/wasm/addtrack_tests.rs`
- `trainworld/sim/save-levels/T-7959.level` (new), `trainworld/pipeline/readsave.py`
- `trainworld/docs/track-rules.md`, `trainworld/docs/track-and-service.md`, `trainworld/docs/architecture.md`, `trainworld/wiki/levels-and-tunnels.md`, `trainworld/changelog/next.json`
