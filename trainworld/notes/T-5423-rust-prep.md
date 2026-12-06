## Deletes
symbols: spot_on_piece, spot_on_piece_budget, near_track
net lines: <= -15

# T-5423 Rust Batches 2–3 Prep (post-T-5476, `master` `329515d69`)

Read-only audit of `sim/src/track/` dead-code/unused warnings and test-trim scope after `T-5476` (`7bea119fc`), de-duplicated against `T-5472`, `T-5484`, `T-5486`, `T-5490`, and `T-5501`.
Gate for Batch 2: `node trainworld/checks/deletes.mjs trainworld/notes/T-5423-rust-prep.md`.

## Batch split (`T-5423` Rust remaining)
- **Batch 1 (done, `notes/T-5423-b1.md`)**: `-596` lines in `sim/src/track/wasm/` tests.
- **Batch 2 (this note)**: delete/gate non-overlapping dead code & unused warnings in `sim/src/track/` (`~-23` non-test lines, `-7` test lines; clears all non-`T-5472` `cargo` warnings).
- **Batch 3 (`T-5490`, `notes/T-5490-plan.md`, `{after:T-5414}`)**: consolidate ~152 duplicated test helpers (`api`, `free`, `ends`, `node_near`, `at_node`, `edge_at`, etc.) into `wasm/tests/util.rs`, delete `whole_line_count_edit_timing` (`track/tests.rs:1105` post-T-5414), and clean `set_auto_crossovers(false)` opt-outs only where a test passes unchanged without one (87 calls in 58 files post-T-5414; `~-1,250` test lines).

## Audit of current `cargo` dead-code / unused warnings on `329515d69`

| Symbol / Warning | Location | Status on `329515d69` | Owner / Action |
|---|---|---|---|
| `world::last_line_mut` (unused re-export) | `world.rs:27`, `world/ops.rs:18` | Present. Used internally by `ops.rs:103` (`lines_renamed`); external callers are test-only (`wasm/lanes_tests.rs:1131`, `wasm/plats_tests.rs:102,156`) and only `.clone()`. | **Batch 2**: switch those 3 test calls to `world::last_line`, drop `last_line_mut` from `world.rs:27`, make `ops.rs:18` private `fn`. |
| `nodes_of` (unused fn) | `wasm/route_search.rs:257` | Present. Non-test unused; single test caller `wasm/stop_pass_tests.rs:222`. | **Batch 2**: delete from `route_search.rs:256-259`, inline at `stop_pass_tests.rs:222`. (Not in `symbols:` — collides with unrelated `crossover_tests.rs:81` `fn nodes_of`.) |
| `plan_crossover` (unused method) | `wasm/crossovers.rs:774` | Present. 4-line wrapper over `plan_crossover_ex(..., false)`; all 13 callers are `#[cfg(test)]` (`crossovers.rs:2833`, `crossover_tests.rs:1323`, `double_tests.rs:502`, `exact_tests.rs:1116,1178,1195,2334`, `oneleg_tests.rs:105`, `impact_tests.rs:179,194,200,248,604`). | **Batch 2**: add `#[cfg(test)]` on `plan_crossover` (`crossovers.rs:774`). Keeps 0 diff in `T-5490` test files. |
| `spot_on_piece` (`#[allow(dead_code)]`) & `spot_on_piece_budget` | `wasm/crossovers.rs:1220-1236` | Present. `spot_on_piece_budget` is only called by `spot_on_piece`, which is only called by `wasm/crossover_tests.rs:338-339`. | **Batch 2** (`symbols:`): delete both wrappers (~-20L), make `spot_on_piece_ex` (`:1241`) `pub(super)`, update `crossover_tests.rs:338-339` and comments (`crossovers.rs:5`, `crossover_tests.rs:316,333`). |
| `near_track` (unused test fn) | `wasm/lanes_tests.rs:254` | Present (0 callers; noted in `notes/T-5423-b1.md:28-29`). | **Batch 2** (`symbols:`): delete `lanes_tests.rs:253-259`. |
| `HopVal.1` (unread field) | `wasm/route_search.rs:9` | Present (written `:138`, never read). | **Excluded — `T-5472` S3** (`HopVal` in `notes/T-5472-s3.md` `## Deletes`). |
| `PendingLineEdit::Line` fields `pick`, `req_side`, `force` (unread fields) | `wasm/crossovers.rs:2284-2286` | Present (constructed in `lines.rs:100,1035,1089`, `platforms.rs:648`; ignored via `..` in `build_pending_line` `:2396`). | **Excluded — `T-5472` S1** (`req_side` & `build_pending_line` in `notes/T-5472-s1.md` `## Deletes`; S1 rewrites `PendingLineEdit` pipeline). |
| `CycleInput::route_edit` (unused assoc fn) | `wasm/turns.rs:85` | Present (only called by `wasm/oneleg_tests.rs:1096`). | **Excluded — `T-5472` S1** (`route_edit` in `notes/T-5472-s1.md` `## Deletes`). |

### Post-T-5414 locations (2026-12-06; checked in the live `strict-cycle-option-a` tree, re-grep at launch)
- `last_line_mut`: `world.rs:27`, `world/ops.rs:18` unchanged. Test callers are now `lanes_tests.rs:1137` and `plats_tests.rs:102,161`.
- `nodes_of`: `route_search.rs:257` unchanged. Its single test caller is now `stop_pass_tests.rs:231`.
- `plan_crossover`: now at `crossovers.rs:779`. It has **14** test callers: `crossovers.rs:2824`, `crossover_tests.rs:1325`, `double_tests.rs:511`, `exact_tests.rs:1135,1201,1218,2371`, `oneleg_tests.rs:105`, `world/impact_tests.rs:187,202,208,256,614`, and the new `wasm/tests/stroke_tests.rs:596`. All are still `#[cfg(test)]`, so Batch 2's `#[cfg(test)]` gate still holds.
- `spot_on_piece` / `spot_on_piece_budget`: now at `crossovers.rs:1226` / `:1231`. `spot_on_piece_ex` moves to `:1246` and is also called at `:1427`. Test callers are `crossover_tests.rs:340-341`. Comments to update: `crossovers.rs:5,1230,1243` and `crossover_tests.rs:318,335`. T-5414 edits `spot_on_piece_ex`'s body (`PROJECT_EPS` at `:177`, a new `floor` on the shortest try), not the wrappers.
- `near_track`: `lanes_tests.rs:254` unchanged.
- `HopVal`: `route_search.rs:9` unchanged. `PendingLineEdit::Line` `pick`/`req_side`/`force` are now at `crossovers.rs:2272-2274`, and `build_pending_line` at `:2382`. T-5414 adds a strict-cycle branch inside `build_pending_line` (`CycleInput::on_track`), which T-5472 S1 must carry over.
- `route_edit`: **moved** to `net/cycle.rs:108` (`CycleInput`, re-exported via `wasm/turns.rs:11`). Its only caller is `oneleg_tests.rs:1130` (`super::crossovers::CycleInput::route_edit`). `notes/T-5472-s1.md` lists only symbols, so its gate does not care about the move. But that `## Deletes` list also names `runs_join`, and T-5414 adds a second, live `Network::runs_join` (`net/validate.rs:439`, the strict cycle check) beside `wasm/turns.rs:341`'s. Under the current list, S1's 0-hit gate would demand deleting the new check.
- Batch 2 files that T-5414 also edits: `wasm/crossovers.rs`, `crossover_tests.rs`, `lanes_tests.rs`, `plats_tests.rs`, `stop_pass_tests.rs`. Batch 2 starts after T-5414 lands.

## Already gone / owned elsewhere (do NOT touch in Batch 2)
- **Already deleted before/by `T-5476`**: `shares.rs`, `wasm/shares.rs`, `wasm/twin_tests.rs` (`T-5476` `7bea119fc`); `HopMemo::for_station_reach` / `next_station_row`, `street_bus_kmh`, `REVERSAL_SEARCH_S` (0 hits on `329515d69`).
- **Owned by `T-5472` (S1–S3)**: `HopVal`, `PendingLineEdit` (`req_side`, `pick`, `force`, `build_pending_line`), `route_edit`, `search_hop*`, `route_exact_hops`, `route_runs`, derived-return helpers (`notes/T-5472.md`).
- **Owned by `T-5484` (Stage 4)**: `sync_views`, `smart_picks`, `way_stops`, `line_picks`/`line_ones`/`line_plats` (`notes/T-5484.md`).
- **Owned by `T-5486`**: auto-crossover proposer move out of `net/cycle.rs` (`notes/T-5486.md`).
- **Owned by `T-5501`**: `wasm/purpose.rs`, `wasm/purpose_tests.rs`, `TrackRec::only` / `set_tracks_purpose` / `track_purposes` (keeping `PURPOSE_BODY_LEVEL` save decode).

## Batch 2 execution checklist
1. Edit only: `world.rs`, `world/ops.rs`, `wasm/crossovers.rs`, `wasm/route_search.rs`, `wasm/crossover_tests.rs`, `wasm/lanes_tests.rs`, `wasm/plats_tests.rs`, `wasm/stop_pass_tests.rs`.
2. Verify `git grep -n -w nodes_of -- trainworld/sim/src/track/wasm/route_search.rs` and `git grep -n -w last_line_mut -- trainworld/sim/src/track/world.rs` print nothing.
3. Run `node trainworld/checks/deletes.mjs trainworld/notes/T-5423-rust-prep.md` and `python trainworld/tools/agent_cargo.py test`.
