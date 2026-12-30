VERDICT: simplest

1. **Simplest?** Splitting the refactor into landing 1a (route every tram check through `Network::run_type` without changing behaviour) before 1b keeps one source of truth and no parallel model.
   rule: unchanged in 1a (a track line's mode is still worked out from its stops' highest track family); exceptions: none.
2. **Edit time:** edit time ok. `run_type` does the same `stops_family` walk `stops_tram` does today (`net/edit.rs:128-130, 178-180`), and `LineView`/`EditFrom` add one `Copy` enum byte. One caveat: `added_hop_refusal` (`wasm/lines.rs:1139`) will collect `s.node` slices instead of an iterator `any(...)` if it calls `run_type`, which is O(stops) on refusal only.
3. **Derived state:** derived state: none. `EditFrom::pick` / `LineView::pick` are ephemeral edit-time parameters, not cached state.
4. **Visible:** visible: as asked (nothing changes for a player in 1a).
5. **Limits:** limits: ok (no fixed speed/memory numbers, no loosened refusal, no new track rule).
6. **Gaps:** gaps: see items (1)–(5) below — missing `world/impact.rs` in 1a's `## Production files`, `crossovers.rs:255` misclassified as bare `View`, `run_type` visibility, `edit-work.mjs` command syntax/WASM build step and instruction-count wording, and minor builder decisions.

## Brief checks (landing 1a, commit `119c69da3`)

### (1) Every reader found?
- **Yes for `stops_tram` / `line_tram` / `tram_stop`-for-line** across Rust, TypeScript (`app/src/workers/clockEdits.ts:419, 576` go through `TrackApi::stops_tram` / `line_tram`), test helpers (`wasm/order_table_tests.rs:81`, `net/cycle.rs:1549` `fixture_path`), and all three bins (`sim/src/bin/edit_fuzz.rs:532`, `frontier.rs:277`, `realsave.rs:866` all call `line_tram`/`line_type`; `realsave.rs:448, 478` reads JSON `tram` bool, not stops).
- Other `stops_family` readers stay for 1b as intended: `net/edit.rs:533` (`fit_kind`, explicitly under **Stays**) and `wasm/money.rs:524` (`line_type_op`, rail-only picker gate, 1b step 5). `net/cut_off.rs:240` is only a doc comment mentioning `stops_tram`.
- **Missed caller on the autofill `pick` path:** [impact.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L399) calls `runs::resplit(..., View::of_built(...), cx)` with a bare `View`. Conversely, [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L252-L256) already passes `view = from.see(&self.w.net, &d)` (a `LineView`), not a bare `View`.

### (2) Same answer today?
- **Single-list calls** (`line_tram`, `order_floor`, `fixture_path`, `line_runs_for`, `order_table.rs:72, 707`, `no_route`, `TrackApi::stops_tram`): **exact match today.** `stop_family` ([edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L108-L120)) returns `0` for empty lists, trackless stations, ports (`station_berth.is_some()`), and `2` for busway stops. `TrainType::of_line(family, pick)` ([params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L1108-L1117)) returns `Tram` iff `family == 1` or (`family ∈ {0, 2}` and `pick == Tram`). Before 1b, nothing in code or tests sets `line_pick` or `d.pick` to `TrainType::Tram`, so buses, ferries, empty lines, and trackless stops all return `false` as today.
- **Tram platform only on the way back:** matches today everywhere (`line_tram` and `order_floor` still read only `line_stops`/`out_at`; `CycleInput::of`, `plain_cycle`, `check_route_with`, `added_hop_refusal` still read both runs).
- **Multi-list / `any` edge case (`max == 1` vs `||` / `any`):** [cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L206), [cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1523), [validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L808), [lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L1139) (`any(tram_stop)`), and [lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L1197) (`!stops_tram && !tram_stop`) currently OR separate `== 1` checks. Combining two lists into `run_type([a, b], pick) == Tram` checks `max(fam(a), fam(b)) == 1`. That is identical for all rail+tram combinations (`max(0, 1) == 1`), and differs **only** if a line mixes a tram stop (`1`) with a family `>= 2` stop (busway `2`, monorail `3`, etc., e.g. an unrouted mixed line or a joined station with tram + monorail anchors as in [station_join_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/station_join_tests.rs#L451)).

### (3) Autofill carrying `pick` in `LineView` and `EditFrom`
- **Same result for every line today:** `plain_cycle` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1523-L1525)) uses `view.pick` only for `tram` when `line.is_none()` (leaving `turn_s` and `motion` as `TrainType::Train`), and `pick` is never `Tram` before 1b.
- **Two wiring details to get right now (matter for 1b):**
  - [paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L305-L307): `edit_from`'s early return for broken or empty-path lines uses `..EditFrom::default()`, which would reset `pick` to `Train` unless `pick: self.line_pick[l as usize]` is set there as well as at line 313.
  - [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1324): `resplit` takes `view: View`, so `resplit_routed` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1364), [L1389](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1389)) and [impact.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L399) must pass `pick` (via `LineView` or an argument) into `resplit`.

### (4) Proof and list of files
- **Proof ([T-8203-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8203-plan.md#L47)):**
  - `edit-work.mjs` requires the tree argument (`node trainworld/checks/edit-work.mjs <tree> --saves typical` / `--saves big`, [edit-work.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/edit-work.mjs#L3)) and building the tree's WASM first (`agent_cargo.py wasm`), both omitted in line 47.
  - "the same counts as master, not merely close" may false-fail on tiny WASM instruction-count differences from the extra `pick` field on `LineView` or collecting `s.node` in `added_hop_refusal`; clarify whether it means identical edit-work / 0-changed-lines (or exact instruction count).
- **`## Production files` for 1a ([T-8203-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8203-plan.md#L114-L131)):** format (one `trainworld/` path per line) is right, with two fixes:
  - **Add:** `trainworld/sim/src/track/world/impact.rs` (for `resplit` at line 399).
  - **Remove:** `trainworld/sim/src/track/wasm/crossovers.rs#*` (line 255 already uses `from.see(...)`).

### (5) Decisions left to the builder
1. **Visibility of `Network::run_type`:** [edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L178) is `pub(super)`; must widen to `pub(in crate::track)` (or `pub`) for `wasm/*` callers.
2. **Three lists in `check_route_with`:** [validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L808) checks `stops`, `&fwd.nodes`, and `&ret.nodes`, while `run_type` takes `[&[u32]; 2]` (builder must choose two `run_type` calls with `||` vs concatenation).
3. **Non-live `line` in `HopTable::prepare_with`:** [order_table.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/order_table.rs#L72) vs [L106](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/order_table.rs#L106) (`!net.line_ok(line)`): indexing `net.line_pick[line as usize]` bare could panic if `!line_ok`; use `net.line_ok(line).then(|| net.line_pick[line as usize]).unwrap_or(view.pick)`.
4. **`resplit` signature:** [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1324) takes `view: View` — change to `impl Into<LineView<'_>>` or add `pick: TrainType` (updating `runs.rs:1364, 1389` and `world/impact.rs:399`).
5. **Dummy `pick` on `waits_on`-only `LineView` literals:** `CycleRuns::line_view` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L480)) and `HopTable::search` ([order_table.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/order_table.rs#L147)) have no `pick` in scope and only feed `waits_on`/`hop_tracks`; pass `TrainType::Train` (or `Default::default()`).
6. **Extracting nodes in `added_hop_refusal`:** [lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L1139) has `[Vec<RunStop>; 2]`, so calling `run_type` needs collecting `s.node` (or `run_stop_nodes(d)`).
7. **`EditFrom::see` on a brand-new line:** [cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L134-L136) has `d: &LineData` — harmless in 1a, but using `d.pick` (or keeping `self.pick`) matters in 1b for a pasted tram line whose `id` is not yet `line_ok`.

### Concurrent landings overlap (with 1a)
- **T-8388** ([T-8388-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8388-plan.md#L39-L45)): `wasm/service.rs#svc_any`, `ring.rs#drop_stops`, `wasm/exact_tests.rs`, `clockPatchLines.ts`, docs/changelog. **None of 1a's places.**
- **T-8394** ([T-8394-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8394-plan.md#L18-L33)): `demand/api/*`, `diagram.rs`, `track/cost.rs`, `net/keeps.rs`, `wasm.rs`, `wasm/{boarding,groups,keeps,oneway,schedule,wedge,world_data}.rs`, `edit_fuzz.rs`, tests. **None of 1a's places.**
- **T-8368** ([T-8368-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8368-plan.md#L52-L60)): `sim/src/demand/*` and `docs/demand-*.md` only. **None of 1a's places.**
- **T-8250** ([T-8250-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8250-plan.md#L32-L36), [L196-L234](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8250-plan.md#L196-L234)): touches [edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L583) (`write_line_with_service`, lines 43, 583, 587) — same file as 1a (`edit.rs:128, 163, 178, 555`), disjoint functions. No other overlap with 1a (its save/decode overlap is with 1b, already noted at plan line 25).

## Goals
T-8203 has no goal in its head tag.
goals: none further away.

CHECK: PASS WITH FIXES
