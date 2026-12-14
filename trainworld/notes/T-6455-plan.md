# T-6455 plan: one owner for whole reads in boarding and kept checks (Finding 2)

Written against master `13489b6d8`. Paths are under `trainworld/sim/src/track/` unless they start with `app/`. Nothing here was run.

## Simplest model and invariant
- **One owner per read:** every incremental read's "whole" check runs the same implementation with nothing kept, never a hand-copied pre-cache duplicate.
  - **Boarding hour:** `Boarding::hour_whole` runs the same per-line build (`line_hour`), trip-load fill, and `assemble` in `boarding/hour.rs` that `hour_blocks` already uses, with no cache lookup and `&self` (preserving `TrackApi::boarding_hour_whole(&self)`). Same one-owner trade as below: `hour_whole` no longer independently checks `assemble`'s offset re-indexing (`boarding/tests.rs` still reads the assembled layout directly).
  - **Kept money and guard reads:** `TrackApi::kept_check` compares incremental `self.kept` bit-for-bit against `Kept::from_whole` (plus `flags_differ` and `take_unnamed`), keeps one tolerance check (`1e-9`) of `kept.costs` against `Network::total_and_built_cost` (both are live production code: HUD reads `kept.costs`, edits charge from `total_and_built_cost`), and drops the third column everywhere else along with the seven hand-copied `*_whole` mirrors. Judgement call: the remaining rows lose their check that per-unit splits add up to an independent whole sum; T-4299 has agreed for two weeks and the part sums keep their own unit tests.
- **Invariant:** `boarding_hour_kept(h)` equals `boarding_hour_whole(h)` bit-for-bit, and every read in `self.kept` equals `Kept::from_whole` bit-for-bit with no unnamed mutations.
- **Why nothing simpler works:** `boarding_hour_whole` and `kept_check` are live `?patch=check` and test entry points, so they stay; only their duplicated pre-cache bodies go. Calling `hour_blocks(.., None)` directly from `hour_whole` would require `&mut self` on `hour_whole` and `boarding_hour_whole` (changing the WASM binding); extracting the pure `&self` trip-load fill keeps `&self` intact with zero extra complexity.

## Places that change
- **`boarding/hour.rs`**
  - Extract a `&self` helper `fill_trip_loads` from `hour_blocks` for populating each freshly built `LineHour`'s `tr` and `loads` from `trips`.
  - `hour_blocks`: call `fill_trip_loads` when any line was rebuilt.
  - Move `Boarding::hour_whole(&self, ...)` here: build every line `0..nb` with `line_hour`, call `fill_trip_loads`, and return `Self::assemble(trips, &fresh)`. Update the module doc comment to reflect that `hour_whole` shares `line_hour` and `assemble`.
- **`boarding.rs`**
  - Delete the duplicated 137-line `Boarding::hour_whole` implementation (now owned by `boarding/hour.rs`).
- **`wasm/money.rs`**
  - `kept_check`: drop the third column from `pairs` and the calls to `crossings_whole`, `profile_meta_whole`, `guard_conflicts_whole`, `guard_platforms_whole`, `self_whole_upkeep`, `shares_whole`, `upgrade_upkeep_whole`; compare `kept` against `whole` (`Kept::from_whole`) bit-for-bit, keep one `1e-9` tolerance check of `k.costs(h)` against `h.net.total_and_built_cost()`, and keep `flags_differ` and `take_unnamed`. Update its doc comment.
  - Delete `self_whole_upkeep`, `shares_whole`, and `upgrade_upkeep_whole`. Keep `upkeep_shares_of`, `cars_needed`, `running_cost_with`, and the per-item upkeep helpers (all have live callers).
- **`wasm/kept_tests.rs`**
  - Update the module doc comment (no longer checks every row against independent whole sums).
- **`wasm/service.rs`**
  - Delete `profile_meta_whole`, `guard_conflicts_whole`, and `guard_platforms_whole` (and any imports only they used).
- **`wasm/snapshot.rs`**
  - Delete `crossings_whole` (and any imports only it used).

## Readers, from a search
- **`Boarding::hour_whole` / `TrackApi::boarding_hour_whole`** (owner: `boarding/hour.rs` `Boarding::hour_whole`):
  - `trainworld/sim/src/track/wasm/boarding.rs:91-92` (`TrackApi::boarding_hour_whole`)
  - `trainworld/sim/src/track/wasm/trip_memo.rs:215` (`kept_boarding_hours_are_the_whole_walks_through_edits`)
  - `trainworld/app/src/workers/clockDemand.ts:298` (`?patch=check`)
- **`TrackApi::kept_check`** (owner: `wasm/money.rs` `TrackApi::kept_check`):
  - `trainworld/app/src/workers/clockMain.ts:692` (`?patch=check`)
  - `trainworld/sim/src/track/wasm/kept_tests.rs:10, 135, 149`
  - `trainworld/sim/src/track/wasm/diamond_tests.rs:67`
  - `trainworld/sim/src/track/wasm/lanes_tests.rs:1208, 1220, 1233, 1239, 1268, 1281, 1288`
  - `trainworld/sim/src/track/wasm/spread_tests.rs:592`
  - `trainworld/sim/src/track/wasm/station_join_tests.rs:207, 229, 253, 259, 370, 376`
  - `trainworld/sim/src/track/wasm/tests/line_tests.rs:221, 232, 240, 246, 281, 285`
- **The seven `*_whole` copies** (owner: none — deleted; only caller was `wasm/money.rs:234-242` `kept_check`):
  - `self_whole_upkeep`: `wasm/money.rs:237, 270`
  - `shares_whole`: `wasm/money.rs:241, 297`
  - `upgrade_upkeep_whole`: `wasm/money.rs:242, 309`
  - `crossings_whole`: `wasm/money.rs:234`, `wasm/snapshot.rs:220`
  - `profile_meta_whole`: `wasm/money.rs:234`, `wasm/service.rs:128`
  - `guard_conflicts_whole`: `wasm/money.rs:234`, `wasm/service.rs:614`
  - `guard_platforms_whole`: `wasm/money.rs:234`, `wasm/service.rs:663`
- **Live helpers previously called by the third column** (kept; other callers exist):
  - `Network::total_and_built_cost` (`world/history.rs:290, 303, 1031, 1045`, `passloop_tests.rs:389` tests `costs()` against it)
  - `cars_needed` (`wasm/edits.rs:134, 366`, `wasm/money.rs:47-135`, `fleet_tests.rs`)
  - `running_cost_with` (`wasm/kept.rs:915`, `wasm/money.rs:342`, `kept_tests.rs:114`)
  - `Network::upgrade_upkeep_by_node` (`wasm/money.rs:410`)
  - `upkeep_shares_of` (`wasm/money.rs:346`)

## Deletes
- `boarding.rs`: duplicated `Boarding::hour_whole` body (137 lines; replaced by ~12-line `&self` method in `boarding/hour.rs`).
- `wasm/money.rs`: `self_whole_upkeep`, `shares_whole`, `upgrade_upkeep_whole`, and the third column in `kept_check` (keeping the single `total_and_built_cost` check on `costs`).
- `wasm/service.rs`: `profile_meta_whole`, `guard_conflicts_whole`, `guard_platforms_whole`.
- `wasm/snapshot.rs`: `crossings_whole`.
- Net production delta: about -260 lines.

## What the player will see
Nothing. This is a pure internal tidy of `?patch=check` and test comparison paths; live gameplay reads (`hour_blocks`, `Kept`), WASM signatures, and app code are unchanged. No new player text and no changelog item.

## Edit time and derived state
- **Edit time:** unchanged (live edit and read paths are untouched; `kept_check` gets faster when `?patch=check` is enabled because it drops the redundant third walk).
- **Derived state:** none added or changed.

## Production files and overlap
- `trainworld/sim/src/track/boarding.rs#hour_whole`
- `trainworld/sim/src/track/boarding/hour.rs#hour_blocks#hour_whole#fill_trip_loads`
- `trainworld/sim/src/track/wasm/money.rs#kept_check#self_whole_upkeep#shares_whole#upgrade_upkeep_whole`
- `trainworld/sim/src/track/wasm/kept_tests.rs` (doc comment)
- `trainworld/sim/src/track/wasm/service.rs#profile_meta_whole#guard_conflicts_whole#guard_platforms_whole`
- `trainworld/sim/src/track/wasm/snapshot.rs#crossings_whole`
- **Overlap with open tasks:** none. T-6441 (`links.rs`, `oneway.rs`, delete paths), T-6447 (`net/spread.rs`, `tracks.rs`, `params.rs`), and T-6451 (`bin/realsave.rs`, `wasm/mend.rs`) touch none of these files.

## Done command, fixture, budget
- **Done commands:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (runs `boarding`, `trip_memo`, `kept_tests`, `diamond_tests`, `lanes_tests`, `spread_tests`, `station_join_tests`, `line_tests` — all existing fixtures, no new fixture needed).
  - `node trainworld/checks/gates.mjs --change refactor`
- **Stop rule:** every existing test in the affected modules passes with zero warnings; no behaviour change, no WASM signature change, so no app typecheck or game run is required.
- **Budget:** "Trip figures, sim" without `--full` or NYC figure diff (live service/boarding/demand paths are untouched).

## Estimate
- **Similar work:** `landings.jsonl` pure Rust refactors (e.g. T-5505, T-4442 post-audit) and `agent_tokens.py` sim median (28 min); Finding 2 is mechanical deletions plus one ~12-line helper extraction across 5 files.
- **Estimate:** **30-40 min**, builder: **Gemini Neon**.

VERDICT: simplest
