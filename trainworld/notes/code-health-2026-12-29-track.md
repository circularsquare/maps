### Simplicity-first check (Anita 12-07)

The core track model (`Network` plain arrays + `Op` with inverses + `HeldSpreads` for planned layout) is sound, and the 12-13 review's biggest multi-copy rules (kept `*_whole` copies, `timing.rs` follow passes, crossover recognition, save encode/decode, tight/normal crossover `Fit`, `SpreadAsk`, `wasm/edits.rs` / `world/history.rs` commit wrappers) have already been collapsed.

Two places still carry unnecessary wrapper/entry-point proliferation where a single model already exists right beside them:
1. **`wasm/bus.rs` manual bus-stop placement**: `016787072` (T-8198) added the unified `(exact, station, toward)` form (`shift_bus_stop` + `hand_at`) while leaving the three older `set_bus_stop` / `set_bus_stop_exact` / `set_bus_stop_at` + `bus_stop_edit` entry points and adding a second hover entry point (`bus_stop_shift_try`) that re-runs the entire route/station projection pipeline a second time per pointer move.
2. **`world/reroute.rs` apply wrappers**: `wasm/edits.rs` and `world/history.rs` already moved to structured `EditMode` / `Apply` / `Pricing`, leaving only `world/reroute.rs` with 9 positional-bool `apply_*` wrappers.

The near-2,000-line hot files (`net/spread.rs` at 1,992, `net/cycle.rs` at 1,979, `world/history.rs` at 1,922, `net.rs` at 1,916) are **on the edge**: pure file splits add no line savings and were declined for quiet files (`T-6455` finding 8, `T-8037`), so only the ones actively mixing unrelated subsystems right against the 2,000-line hard gate (`checks/line-limit.mjs`) are listed below, ranked after real deletions and deduplications.

---

### Status of [code-health-2026-12-13-track.md](file:///C:/Users/anita/projects/maps/trainworld/notes/code-health-2026-12-13-track.md)

| 12-13 Finding | Status on master (`c81784d46`) |
|---|---|
| **1. ~25 edit commit wrappers** | **Mostly fixed; 1/3 still open.** `wasm/edits.rs` and `world/history.rs` now use `EditMode` / `Apply` / `Pricing` + `commit_edit` (`T-7458` removed 5 more wrappers). **Still open (16 days):** `world/reroute.rs` still has 9 `apply_*` wrappers (`apply_and_derive`, `apply_plan`, `apply_and_derive_trial`, `apply_and_derive_raw`, `apply_and_derive_with`, `apply_and_derive_inner`, `apply_rerouted`, `apply_rerouted_except`, `apply_rerouted_inner`). |
| **2. Kept reads vs `*_whole` copies** | **Fixed** (`T-6455`). `guard_conflicts_whole`, `self_whole_upkeep`, etc. are gone; `hour_whole` shares `boarding/hour.rs`. |
| **3. Three `timing.rs` follow passes** | **Fixed** (`T-6455`). `lead_in`, `following`, and `tail_follow` now share `fit_one`, `note_follow`, `FollowRetry`, `fit_variant`, `cluster_follow`. |
| **4. Crossover single in 5 places** | **Fixed** (`T-6467`). |
| **5. Save `decode_read_at` / `encode_as`** | **Fixed** (`T-6464`). |
| **6. `aggressive: bool` in `crossovers.rs`** | **Fixed** (`T-7396`). |
| **7. Station spread 12 entry points** | **Fixed** (`SpreadAsk` + `T-7458`). |
| **8. `drawn_crossover` / `drawn_tail_merge` in `wasm/route.rs`** | **Declined** in `T-6455` ("only moves code, so it isn't done"); still at [route.rs:322,709](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L322). Not re-proposed. |
| **9. Small twins** | **Partially fixed; 1/3 still open.** `MovePlan::subset`/`without_roots` and island pairs fixed (`T-7457`); `apply_spread_updates` `process_full`/`process_s_only` gone. **Still open (16 days):** `StationData` ([net.rs:291](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L291)) and `Station` ([net.rs:521](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L521)) still duplicate 10 fields copied field-by-field in `station_data` / `set_station`. |

*(Also checked and excluded: `T-7054`, `T-7056`, `T-7058` from `code-health-sweep-2026-12-18.md` are done; `T-7992` unused line-setter times is done; `T-7911` platforms/Terminals/crossover rule D1, `T-7791` single-track timetable passing, `T-4248` 180th meridian, `T-8021` stored vs search route price, and `T-8183` part 2 planned moves' drawing are skipped.)*

---

### What today's four commits made redundant

1. **`c7e4d5d49` (planned track drawn once — T-8179, T-8183, T-8235)**:
   - `Network::station_spread_as` ([net/spread.rs:632-637](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L632-L637)) now has **zero production callers** (only one test at [wasm/spread_tests.rs:120](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/spread_tests.rs#L120)), and a stale doc reference in [net.rs:499](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L499).
   - `planned_spreads(..., planned: bool)` ([wasm/move_plan.rs:784-818](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/move_plan.rs#L784-L818)) is called only once ([wasm/move_plan.rs:651](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/move_plan.rs#L651)) with `planned = false`, leaving its `if planned { net.planned_spread(n) }` branch dead. (`move_plan_rows` itself stays until `T-8183` part 2.)
2. **`016787072` (one-way bus stops — T-8198)**:
   - `shift_bus_stop` ([wasm/bus.rs:274](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bus.rs#L274)) introduced the unified `(exact, station, toward)` entry via `hand_at`, making the three older add entry points (`set_bus_stop` with `on = true`, `set_bus_stop_exact`, `set_bus_stop_at`) and the `bus_stop_edit` dispatch wrapper ([wasm/bus.rs:256-270,449-452](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bus.rs#L256-L270)) redundant.
   - `bus_stop_try` and `bus_stop_shift_try` ([wasm/bus.rs:296-304](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bus.rs#L296-L304)) are called back-to-back on every bus-stop hover ([clockQueries.ts:123-124](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockQueries.ts#L123-L124)), rebuilding `Poly::new`, `served_stations`, `HandRoute::new`, and `hand_stops` twice from scratch.
3. **`0cf626f1b` (cables — T-8181, T-8213, T-8219)**:
   - `TrackApi::cable_towers` ([wasm/snapshot.rs:288](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L288)) calls `turns_of(&n.fit_shape(&n.edge_vertices(e)))` on every cable edge on every snapshot, even though `turns_of` ([wasm/snapshot.rs:893-906](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L893-L906)) reads only `&fit.pieces` and `n.edge_pieces(e)` already holds the fitted pieces (and is read right below at line 315).
4. **`7b168fa03` (flyover ramps — T-8221, T-8192)**:
   - Cleanly factored onto `heights::clear_places` / `moved_clear` and `TrackApi::clear_ramps`; no large dead predecessor was left behind. Minor leftover: `route_op` ([wasm/route.rs:88-119](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L88-L119)) runs `route_op_long` at every shorter length before discarding the last attempt, re-running `route_op_long` at `first` for `bridges_cleared`, and if that fails re-running `route_op_long` at the last length a third time.

---

### Findings (ordered by value for next features and code removed)

#### 1. Manual bus-stop placement and hover duplicate entry points and route setup
- **Where**: [sim/src/track/wasm/bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bus.rs#L256-L311) (`set_bus_stop`, `set_bus_stop_exact`, `set_bus_stop_at`, `shift_bus_stop`, `bus_stop_try`, `bus_stop_shift_try`, `bus_stop_edit`, `try_put_bus_stop`), plus callers [app/src/workers/clockEdits.ts:399-402](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockEdits.ts#L399-L402) and [app/src/workers/clockQueries.ts:123-124](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockQueries.ts#L123-L124).
- **Cost**: Every new bus-stop mode has bolted on another WASM method (`set_bus_stop_exact` T-4069, `set_bus_stop_at` T-6490, `shift_bus_stop` + `bus_stop_shift_try` `016787072` / T-8198, 2026-12-29), and every bus-stop hover runs `Poly::new` + `served_stations` + `HandRoute::new` + `hand_stops` twice. The upcoming post-0.6 bus-stop UI work (`T-8320`) would otherwise have to thread through all six entry points.
- **Fix**: Collapse the four add entry points into one `put_bus_stop(id, x, y, exact, station, toward)` (`toward = NaN` for both ways) alongside `remove_bus_stop(id, x, y)`, and have one `bus_stop_try(id, x, y, exact, station, toward)` build `Poly`/`HandRoute` once and return both the click and shift verdicts. Keep `set_bus_stop` only as a `#[cfg(test)]` helper if updating test call sites isn't worth the diff.
- **Production lines**: ~155 → ~115 (about -40 lines, plus half the work per bus-stop hover).
- **Behaviour change**: No.
- **Minutes**: 35 min.
- **Files**: `sim/src/track/wasm/bus.rs`, `app/src/workers/clockEdits.ts`, `app/src/workers/clockQueries.ts`.
- **Open tasks/trees touching same files**: `T-8317`..`T-8320` (all held for post-0.6), `T-8203`/`T-8205` (waiting); no active tree in `wasm/bus.rs`.

#### 2. `world/reroute.rs` still carries 9 positional-bool `apply_*` wrappers (12-13 finding 1, 16 days open)
- **Where**: [sim/src/track/world/reroute.rs:6-65,170](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L6-L65) (`apply_and_derive`, `apply_plan`, `apply_and_derive_trial`, `apply_and_derive_raw`, `apply_and_derive_with`, `apply_and_derive_inner`, `apply_rerouted`, `apply_rerouted_except`, `apply_rerouted_inner`).
- **Cost**: `world/reroute.rs` is the last holdout from the 12-13 wrapper cleanup; `apply_rerouted_inner` still takes 4 positional bools/options (`rerouted`, `trial`, `allow_mend`, `pre_info`), and callers in `world/history.rs`, `world/ops.rs`, `loops.rs`, `passing.rs` pick between 6 `apply_and_derive*` rungs that differ only in `(LineChecks, note, split_hosts)`. Recent commits like `9702efdc6` (T-8256, 2026-12-29) and `c7e4d5d49` (2026-12-29) had to audit which rung splits hosts and notes lines.
- **Fix**: Introduce `struct Derive { checks: LineChecks, note: bool, split_hosts: bool }` and `struct Reroute<'a> { rerouted: bool, trial: bool, drawn_xos: &'a [u32], allow_mend: bool, pre_info: Option<impact::OpInfo> }` with named constructors (`Derive::watch()`, `Derive::plan(split_hosts)`, `Derive::trial()`), replacing the 9 wrappers with `apply_and_derive(op, Derive)` and `apply_rerouted(op, Reroute)`.
- **Production lines**: ~90 → ~45 (about -45 lines).
- **Behaviour change**: No.
- **Minutes**: 40 min.
- **Files**: `sim/src/track/world/reroute.rs`, `sim/src/track/world/history.rs`, `sim/src/track/world/ops.rs`, `sim/src/track/world/put_back.rs`, `sim/src/track/loops.rs`, `sim/src/track/passing.rs`, `sim/src/track/addtrack.rs`, `sim/src/track/wasm/links.rs`, `sim/src/track/wasm/mend.rs`, `sim/src/track/wasm/move_draw.rs`.
- **Open tasks/trees touching same files**: `T-7911` (cloud builder A, taking), `T-8272` (agent `t8272`, taking), `T-7229` (waits on `T-7911`). Land after `T-7911` / `T-8272`.

#### 3. Dead planned-spread paths left by `c7e4d5d49` and redundant cable re-fitting in `0cf626f1b`
- **Where**:
  - [sim/src/track/net/spread.rs:632-637](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L632-L637) (`Network::station_spread_as`) + stale doc in [sim/src/track/net.rs:499](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L499) + 1 test in [sim/src/track/wasm/spread_tests.rs:120](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/spread_tests.rs#L120).
  - [sim/src/track/wasm/move_plan.rs:651,784-818](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/move_plan.rs#L784-L818) (`planned_spreads` `planned: bool` parameter, always `false`).
  - [sim/src/track/wasm/snapshot.rs:288,893-906](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L288) (`TrackApi::cable_towers` calling `n.fit_shape(&n.edge_vertices(e))` instead of `n.edge_pieces(e)`).
- **Cost**: `c7e4d5d49` (2026-12-29) moved planned-station drawing onto `HeldSpreads` (`held_rails_rows`), leaving `station_spread_as` and `planned_spreads(..., true)` as misleading dead paths right in `net/spread.rs` (currently 1,992 lines — 8 lines from the 2,000-line gate!). `cable_towers` (`0cf626f1b`, 2026-12-29) re-runs `fit_shape` on every cable edge on every snapshot when `edge_pieces(e)` is already stored.
- **Fix**: Delete `station_spread_as` (point its lone test to `planned_spread(m).1`), drop the always-false `planned: bool` parameter and dead branch from `planned_spreads`, and change `turns_of` to take `&[geom::Piece]` so `cable_towers` passes `n.edge_pieces(e)`.
- **Production lines**: ~55 → ~35 (about -20 lines, and gives `net/spread.rs` breathing room below 2,000).
- **Behaviour change**: No.
- **Minutes**: 20 min.
- **Files**: `sim/src/track/net/spread.rs`, `sim/src/track/net.rs`, `sim/src/track/wasm/move_plan.rs`, `sim/src/track/wasm/snapshot.rs`, `sim/src/track/wasm/spread_tests.rs`.
- **Open tasks/trees touching same files**: `T-8183` part 2 (waits behind `T-7911` and `T-8272`), `T-8218`, `T-8251`.

#### 4. `StationData` and `Station` duplicate 10 fields and copy them by hand (12-13 finding 9, 16 days open)
- **Where**: [sim/src/track/net.rs:291-328](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L291-L328) (`StationData`), [sim/src/track/net.rs:521-540](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L521-L540) (`Station`), and [sim/src/track/net/stations.rs:270,897](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L270) (`station_data`, `set_station`).
- **Cost**: `net.rs` is the #1 most-changed file in `track` (130 commits, 59 fixes since 12-13, 1,916 lines — 84 lines from the 2,000-line gate). Every station attribute added or changed (`own`, `fare`, `road`, `berth`, `upgrades`, `named`, `built`, `off`, `day`) must be declared twice and copied field-by-field in both `station_data` and `set_station`.
- **Fix**: Embed a shared `StationInfo` struct (with `Deref`/`DerefMut` on `Station` and `StationData` so existing field reads don't churn callers) holding the 9 shared fields (`name`, `named`, `built`, `off`, `upgrades`, `berth`, `day`, `fare`, `own`, `road` — 10 fields total), so `station_data` and `set_station` copy it in one assignment.
- **Production lines**: ~90 → ~55 (about -35 lines).
- **Behaviour change**: No.
- **Minutes**: 35 min.
- **Files**: `sim/src/track/net.rs`, `sim/src/track/net/stations.rs`.
- **Open tasks/trees touching same files**: `T-7911` (taking), `T-8203` (waits), `T-4248` (waits). Land after `T-7911`.

#### 5. `world/history.rs` (1,922 lines) packs five unrelated `TrackWorld` subsystems into one 1,757-line impl block
- **Where**: [sim/src/track/world/history.rs:98-1855](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L98-L1855) (`impl TrackWorld` — #3 most-changed file in `track`: 81 commits, 36 fixes since 12-13; 78 lines from the 2,000-line hard gate).
- **Cost**: One file holds undo/redo + commits (`commit_edit`, `step`, `step_paid`), trials & sketches (`trial*`, `sketch*`, ~290 lines), deferred owed-settle (`settle_owed_step*`, `owed_worked`, ~180 lines), move-plan & held-spread pricing (`held_spreads`, `held_refund`, `move_plan_before`, `move_plan_adjust`, ~180 lines), and service rebuild orchestration (`services_after`..`services_time`, `lines_touched`, `demand_moved`, ~280 lines). Any edit to undo (`T-8352`), trials, or service dirtying (`c7e4d5d49`, `86cd9dc41`) collides in the same file and risks tripping the 2,000-line gate.
- **Fix**: Split `world/history.rs` along its clean existing boundaries into `world/trial.rs` (`trial*`, `sketch*`, `dry_apply`, `keep_trial`) and `world/service.rs` (`settle_owed*`, `services_*`, `lines_touched`, `demand_moved`, `note_lines`), leaving `world/history.rs` (~1,050 lines) to own undo/redo, commit, and pricing.
- **Production lines**: ~1,922 → ~1,935 (net ~+10 lines for module headers; structural split, on the edge per `T-8037`, justified only because `history.rs` is at 1,922/2,000 with 81 commits in 16 days).
- **Behaviour change**: No.
- **Minutes**: 35 min.
- **Files**: `sim/src/track/world.rs`, `sim/src/track/world/history.rs`, new `sim/src/track/world/trial.rs`, new `sim/src/track/world/service.rs`.
- **Open tasks/trees touching same files**: `T-7911` (taking), `T-8272` (taking), `T-8352` (undo survives crossover). Land after `T-7911` and `T-8272`.

#### 6. `world/ops.rs` `apply_raw` (416 lines) inlines 50–80-line side-effect blocks for four `Op` variants
- **Where**: [sim/src/track/world/ops.rs:651-1067](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L651-L1067) (`TrackWorld::apply_raw`, second-longest non-test function in `track`).
- **Cost**: Four arms (`Op::Edge` spread pruning, `Op::Station` spread/link/keep/bus-stop cleanup, `Op::Line` moves/daily/nudge cleanup, `Op::JoinSpread` push remapping and merging) are 50–80 lines each inline inside one 416-line `match`, making undo-inverse reasoning hard to verify in one read (e.g., `c7e4d5d49` and `86cd9dc41` both touched `world/ops.rs`).
- **Fix**: Extract each of those four arms into a focused private helper (`apply_edge_op`, `apply_station_op`, `apply_line_op`, `apply_join_spread_op`) in the same file so `apply_raw` becomes a ~60-line dispatch table.
- **Production lines**: ~416 → ~425 (net ~+10 lines; readability split only, P3).
- **Behaviour change**: No.
- **Minutes**: 25 min.
- **Files**: `sim/src/track/world/ops.rs`.
- **Open tasks/trees touching same files**: `T-7911`, `T-8218`, `T-4248`.

*(Watchlist, not filed as tasks right now: `net/cycle.rs` is at 1,979 lines / 43 fix commits, and `net/spread.rs` is at 1,992 lines — both are within 21 lines of the 2,000-line gate, but `T-8021` and `T-8217` are actively editing `cycle.rs` and Finding 3 trims `net/spread.rs`. `places/bundle.rs` `find_bundles` is 486 lines, the longest non-test function in `track`, but low-churn so not worth touching now.)*

---

### Do first

1. **Finding 3 — Delete dead `c7e4d5d49` spread paths and redundant `0cf626f1b` cable `fit_shape`** (20 min, -20 lines, no active tree conflict, gives `net/spread.rs` room under 2,000 lines).
2. **Finding 1 — Collapse `wasm/bus.rs` manual stop entry points and double hover work** (35 min, -40 lines, no active tree conflict, halves bus-stop hover work and clears the path for `T-8320`).
3. **Finding 2 — Replace the 9 `world/reroute.rs` `apply_*` wrappers with `Derive` / `Reroute` option structs** (40 min, -45 lines, finishes 12-13 finding 1; land right after `T-7911` and `T-8272`).
4. **Finding 4 — Share `StationInfo` between `StationData` and `Station` in `net.rs`** (35 min, -35 lines, finishes 12-13 finding 9 and trims #1 hot file `net.rs`; land right after `T-7911`).
