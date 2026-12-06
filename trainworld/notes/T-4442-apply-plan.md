# T-4442 Design & Implementation Plan: `apply` (`58–99 ms`) and `rows` (`93–97 ms`)

Date: 2026-12-06  
Agent: `t4442-apply-audit` (read-only design & plan; zero edits to `sim/`, `app/`, or `checks/`, waiting on `T-5414` to land `sim/`)  
Prerequisites: `76d4f1a54` (`networkLines` cache), `notes/T-4442-timing-post.md`, `notes/T-4442-retime-plan.md`

## 0. Post-T-5414 Reconciliation (2026-12-06)
Checked against `artifacts/trainworld/gemini/t5414-diff.patch`, `t5414-review.md` and the live `strict-cycle-option-a` tree. Re-grep at launch.
- **Unchanged:** `net/derive.rs` refs (`derive_with` `:54`, crossings `:230-251`, `refresh_line_views` `:279`, `back_watch` call `:272-284`), `net/paths.rs:540` (`back_watch`), `runs.rs:665`, `perdir.rs:1160` (`back_run`), `net/validate.rs:304` (`kept_back`), `net/costs.rs:249`, `world/reroute.rs` (`Frozen::capture` call `:86`, `op_info` `:85`), `wasm/edits.rs`, and all `app/` refs.
- **Shifted:** `world/history.rs`: `commit_local` `:459` (`total_and_built_cost` `:461`, `:469`), `moves_no_train` `:665` (`lines_touched` `:670`), `lines_touched_with` `:1326`, the 2nd `op_info` `:1027`. `TrackWorld::apply` gains a `debug_assert!(!cycle_lenient)` at `:34`. `world/impact.rs`: `Frozen::capture` `:36-54`, `line_plats_snap` `:61-68`, `op_info` `:77`, `affected_lines` `:183`, `diff_impact` `:295`. `stubturn.rs`: `compile_stub_turns` `:63`.
- **Changed behaviour that affects section 2 and section 4:**
  1. `affected_lines`' `Bridged` loop over **all** lines (`impact.rs` ~`:225-237`) now also runs when the op grows a piece (`OpInfo::laid`: more tracks, or a track end that had no link now has one), not only for a manual crossover. So a scoped `Frozen` `pre_pool` (section 4.3) must also take the lines whose path or kept return runs on an `info.laid` piece. Profile whether an anchor `addStation` on edge 1482 fills `laid`.
  2. `OwnedCycle` is deleted. `Frozen.cycle_s` and `rederive_ops` use `CycleInput::filled` (`net/cycle.rs`).
  3. `diff_impact` drops a line's `Rerouted` row when the same line has a `LostStop` row (`:301`).
  4. `compile_stub_turns` now also walks every single-track end that splits onto one 2+ track piece (Y stub turns). That makes each `derive` cost more. It still reads only topology, ports and ways, so the section 4.2 guard holds unchanged.
  5. Crossing hits (`derive.rs` ~`:382`) are placed from the smaller-id edge. This makes the "crossings unchanged when `edges.is_empty()`" invariant stronger.
  6. `check_route_back` adds the strict cycle join (`runs_join` -> `cycle_step`, `net/validate.rs` ~`:334`, `:439`). Each `check_line` from `back_watch` (section 2.2.1) costs a little more, so re-measure before sizing that item.
- **Overlap:** `world/impact.rs` is also on T-5496's (F3/F4) and T-5501's lists (`notes/rust-tail-prep.md`). Land Priority 1's `Frozen` scoping before or after them, never alongside.

---

## 1. Context & Goal

Once `notes/T-4442-retime-plan.md` lands (scoping `own_ends` and `settle_counts` in `sim/src/track/world/load.rs` + `settle.rs`, cutting `settle: timing` from `704–798 ms` to `< 50 ms`), the remaining two costs on Asia `clickrun` (`asianita-day568`, 221 lines, ~1,756 stations, ~2,500+ edges, 4 station clicks on edge 1482 / Tokaido trunk) are:
- **`apply`: `58–99 ms`** (synchronous per click in `clock.worker.ts:handleEdit` -> `wasm/stations.rs:add_station_as` -> `wasm/edits.rs:run_answered` -> `world/history.rs:commit_local` -> `apply_checked_core`). With `post ~15 ms` + `queued ~0–20 ms`, a `58–99 ms` `apply` puts later-click `confirm` right around `80–120 ms` — too close to (or above) the `< 100 ms` goal.
- **`rows`: `93–97 ms`** (`clockMain.ts:buildState(false)` -> `stateRows.ts`), which sits behind `settle: timing` in Click 2's `behind` budget.

---

## 2. `apply` Path Breakdown (`58–99 ms` on a Single Station Placement on Edge 1482)

Tracing `clock.worker.ts:631–675` (`tB - tA`) -> `clockEdits.ts:235–244` -> `wasm/stations.rs:24,330,519,303` -> `wasm/edits.rs:75–92` -> `world/history.rs:458–491,1016–1054` -> `world/reroute.rs:42–201`:

There is **no** JS↔WASM marshalling bottleneck in `apply` itself (only `add_station_as` + `take_trains_bought` + `take_service_moved` + `set_edit_lead(0)`). Virtually 100% of `58–99 ms` is spent in **four full-network scans inside `sim/`** that execute on every single 1-edge anchor station placement:

### 2.1 `Frozen::capture` (`sim/src/track/world/impact.rs:37–55`) — Full-network `back_path` + `line_plats_snap` on all 221 lines
- Called unconditionally at `world/reroute.rs:84–87` before `apply_and_derive_with`.
- Loops `for l in 0..net.line_count()` (all 221 lines on Asia) and for every live non-broken rail line:
  - Clones `line_stops(l)` and `line_picks(l)`.
  - Calls `line_plats_snap(net, l)` (`impact.rs:62–69`), iterating every run's stops and calling `net.side_places(s.node, s.side)` on every stop across the entire map.
  - **Calls `net.back_path(l)` -> `net.back_run(l)` (`perdir.rs:1160–1198`) on all 221 lines:**
    - For lines with `line_back[l].is_some()`, `kept_back(l)` (`net/validate.rs:304–322`) re-validates the entire return path (`steps_on` on every adjacent pair, allocates `nodes`, runs `match_run`, checks `open_to` on every entry) and clones `stops` + `path`.
    - For lines with `line_back[l].is_none()`, runs `partner_back` across the entire forward path (or `derive_run_exact_stops` / Dijkstra `route_exact_hops` / `route_hops_t` if `any_pinned` or asymmetric).
- **Waste:** `Frozen` is only read for `l in pool` (`diff_impact`, `affected_lines`) and `l in affected` (`rederive_ops`). For an anchor `addStation` on edge 1482, `pool` is **3 lines** and `affected` is **0 lines** — ~218 of 221 lines are captured and discarded.
- **Estimated cost on 4c Asia WASM:** **~15–30 ms**.

### 2.2 `Network::derive` (`sim/src/track/net/derive.rs:54–295`) — Called 2× (or 3×) per `addStation`, running 4 full-network scans each time
On an anchor `addStation` with station spread, `apply_rerouted_inner` calls `apply_and_derive_with(..., true)` **twice**:
1. Main station op (`reroute.rs:89`): `t.edges` is empty, `t.nodes = [anchor]`, `t.stations = [anchor]`, `recut = [1482]`.
2. `apply_spread_updates` (`world/ops.rs:333`): `Op::Batch(spread_ops)` sets ONLY `t.spread_edges` (`t.edges`, `t.nodes`, `t.stations`, `t.lines`, `t.backs` are all empty!). A 3rd `derive` fires at `world/ops.rs:380` if any neighbor spread is adjusted (`adj_ops`).

Every single `derive(&t)` call executes **four full-network passes**:
1. **`self.back_watch(&edges)` (`derive.rs:273` -> `net/paths.rs:540–556`) + `self.check_line(l)` (`derive.rs:280–284`):**
   - On Asia, `self.any_one_way()` is always `true`. `back_watch` scans all 221 lines and returns **every** line on the map with `way_beside(l)` or a partnerless entry without `line_back`.
   - `derive_with:280–284` then runs **`self.check_line(l)`** (`check_route_back` -> `kept_back` / `back_run_with` / `match_run` / `pinned_open`) on every returned line — **on BOTH `derive` calls**, including the `Op::Spread`-only derive where `edges` is empty!
   - Furthermore, `moves_no_train` (`world/history.rs:467, 669`) calls `self.lines_touched(t, der)` (`history.rs:1331`), which runs a **3rd `back_watch(&der.edges)`** over all 221 lines!
2. **`self.refresh_line_views()` (`derive.rs:279` -> `runs.rs:665–675`):**
   - Loops `0..self.line_count()` (all 221 lines) and rebuilds `line_plats[i]` (`runs_plats`) and `line_ones[i]` (`ones_of`) on every `derive` (442+ full line rebuilds per click). For a new anchor station (0 lines stop at it) and for `Op::Spread`, **0 lines** need view refresh.
3. **`self.compile_stub_turns()` (`derive.rs:210` -> `stubturn.rs:61–76`):**
   - Loops `0..self.edge_count()` (all ~2,500+ edges), calling `crossover_host_chain(s)` on every 1-track edge and `stub_at`/`stub_walk` on every crossover, then sorting & deduping `moves`/`legs`/`wrong` — on every `derive`, including `Op::Spread`-only derives where no track, port, way, or station changed.
4. **Crossings rebuild + sort (`derive.rs:230–251`):**
   - Even when `edges.is_empty()` (both anchor-only recut and `Op::Spread` derives), `mem::take`s `self.crossings`, clones every crossing into `kept`, and runs `self.crossings.sort_by(...)`.
- **Estimated combined cost on 4c Asia WASM:** **~25–45 ms** (especially `back_watch` + `check_line` × 2 + `refresh_line_views` × 2 + `compile_stub_turns` × 2).

### 2.3 Dead double `total_and_built_cost()` in `commit_local` (`sim/src/track/world/history.rs:460,468`)
- `commit_local` calls `self.net.total_and_built_cost()` (`net/costs.rs:249–305`) **twice** (before and after `apply_checked`), each time iterating:
  - all ~2,500+ edges (`edge_cost`, `planned_cost`),
  - all ~1,756 stations (`station_price`, `station_price_built`, `upgrades_cost`, `priced_ends` × 2, `junction_cost`),
  - all crossings (`water_mask.is_water`),
  - all passages, bus lines, and buildings.
- Exhaustive grep of `cost_before`, `cost_after`, `built_before`, `built_after`, and `self.last` in `sim/src/track/` confirms **ZERO readers** of those four fields on `Local::Answered` (`wasm/edits.rs:88` passes `charge = 0.0` to `settle` -> `done`, which only reads `r.charge` and `r.dirty`; `settle_owed` at `wasm/edits.rs:173` already sets all four fields to `0.0`).
- **Estimated cost on 4c Asia WASM:** **~8–18 ms** (100% dead work).

### 2.4 Synchronous `mapPatch(a)` right after `apply` (`clock.worker.ts:703` -> `stateRows.ts:761–786`)
- Timed as `cs.timing.patch` (not inside `apply`), but still synchronous before `applied` + `edited` are posted.
- `stateRows.touchedRows` (`stateRows.ts:767, 776`) calls whole-map `edgeSets(a)`, `trackSets(a)` (8 full-map WASM calls + 8 `Map` builds over ~2,500 edges), and `nodeSets(a)` (7 full-map WASM calls over ~1,756 stations) on every click, even when `edgeIds.length === 1` and `nodeIds.length === 1`.
- **Estimated cost on 4c Asia WASM:** **~5–12 ms**.

### 2.5 Minor / Secondary items in `apply`
- `impact::op_info(&self.net, &op)` is called twice (`world/history.rs:1026` and `world/reroute.rs:85`); passing `info` from `apply_checked_core` into `apply_rerouted_checked` avoids the duplicate walk.
- `EditProbe::before` (`invariants.rs:351`) returns `None` immediately when `!on()` (zero cost in normal/bench runs).
- `commit_local` does **not** clone snapshots (`undo.push` only stores the small `inv` op).

---

## 3. `rows` Path Breakdown (`93–97 ms` in `clockMain.ts:buildState` + `stateRows.ts`)

### 3.1 What disappears automatically after `T-4442-retime-plan.md` (Bugs A + C: `svc.note_changed(&moved)` instead of `&ids`)
| Step in `buildState(false)` | Before Bug A+C (`&ids` = ~200+ lines) | After Bug A+C (`&moved` = ~3–10 lines) | Expected saving (4c WASM) |
|---|---|---|---|
| `a.take_changed_lines()` (`stateRows.ts:325` -> `wasm/touched.rs:156`) | Calls `line_stamp(l)` (~50 getters + `stamp_phases` hashing up to 276k floats/line + `line_weekend_in`) on **~200+ lines** | Stamps only **~3–10 touched trunk lines** | **~25–40 ms** |
| `stateRows.begin` `readHeavy` (`stateRows.ts:386–407`) | Re-reads heavy rows & diffs paths for ~15–200+ stepped/dirtied lines | Re-reads only **~3–10 lines** | **~10–25 ms** |
| `stateRows.lines` (`stateRows.ts:928–995`) | `weekendsOf` + ~20 per-line WASM calls on ~15–200+ lines | Runs on **~3–10 lines** | **~5–15 ms** |
| `stateRows.phases` (`clockMain.ts:659` -> `stateRowsPhases.ts:63–83`) | When `ids.size > 48` (`wholePhases`), triggers `split(a, true)` reading ALL 221 lines (~10 MB) via `a.phases()` + `sameNumbers` compare across all 221 tables | `ids.size <= 10`: reads only ~3 lines whose phase stamp moved + `layOut()` memcpy | **~10–20 ms** |
| `kept_now()` (`wasm/touched.rs:198`, called by `line_upkeep_periods` & `guard_conflicts`) | Refreshes ~200+ lines in `svc.take_kept()` | Refreshes ~3–10 lines | **~2–5 ms** |

**Total automatic drop in `rows` from `T-4442-retime-plan.md` alone:** **`93–97 ms` -> `~18–35 ms`** (65–80% reduction, with zero `app/` changes required for this drop).

### 3.2 What STILL walks all ~221 lines / ~2,500 edges / ~1,756 stations in `buildState` + `stateRows.ts` on a 1-edge edit
Even when `take_changed_lines()` returns only 3 lines, these passes still scan the full map on every `buildState(false)`:
1. **`stateRows.edges` -> `trackSets(a)` + `tracksMoved(lastTracks, tk)` (`stateRows.ts:453–459`, `stateRowsParts.ts:327–424`):**
   - Calls 8 whole-map WASM getters (`edge_bundles`, `track_rows`, `own_way_pieces`, `planned_tracks`, `spreads`, `loose_track_ends`, `track_purposes`, `set_way_tracks`), allocates 8 `Map`s over ~2,500 edges, recomputes `this.wide`, and diffs every map against `lastTracks`.
   - **Estimated residual cost:** ~4–10 ms (and also runs inside `touchedRows` for `mapPatch`!).
2. **`clockMain.ts:597–625` (`sSamples`):**
   - `drawnLine(a, l.id)` hits `lineDrawn` cache in O(1) for the ~218 unchanged lines, but lines 622–624 still allocate a fresh flat `Float32Array(nSamples * 2)` (`samples`) and run `bendTables(nSamples, runBends)` over all 221 lines.
   - **Estimated residual cost:** ~3–8 ms.
3. **`clockMain.ts:627–652` (`sMarks` + `sFull`):**
   - `markers_in(p)`, `flat_loads_in(p)`, `full_track_in(p)` across each unique period slot (scanning `cap.res`), plus `guard_conflicts()`, `guard_singles()`, `crossings_info()`, `inactive_crossings_info()`.
   - **Estimated residual cost:** ~3–8 ms.
4. **`stateRowsPhases.ts:149–171` (`layOut`):**
   - When 1–3 trunk lines change phase count (`this.layout === true`), allocates and copies all ~10 MB of `Float32Array` phase tables into `allBuf`.
   - **Estimated residual cost:** ~2–5 ms.
5. **`stateRows.begin` (`stateRows.ts:323, 386–393`):**
   - Calls `a.lines_info()` once and `a.is_bus(id)` / `a.is_ferry(id)` for all 221 lines (221–442 WASM calls; trivially cacheable from `prev.row.bus` when `!linesAll && prev && !dirty.has(id)`).
   - **Estimated residual cost:** ~1–2 ms.
6. **`clockMain.ts:575–593` (`sEnds` + `sSync`) & `railLists` (`clockMain.ts:491,507`):**
   - Linear JS loops over 221 lines / 1,756 nodes / 2,500 edges with O(1) map lookups.
   - **Estimated residual cost:** ~1–2 ms.

**Recommendation for `rows`:** Measure `rows` after `T-4442-retime-plan.md` lands before touching `stateRows.ts` or `clockMain.ts`. Once `settle: timing` is `< 50 ms` and `rows` drops to `~18–35 ms`, `rows` will finish well before Click 2's 300 ms cadence and will no longer block Click 2 at all. Only if `rows` still exceeds ~30 ms after `retime-plan` should `trackSets` be made incremental (via `take_flag_changes` / `touched`, matching `eSets`/`nSets` from T-4299) and `is_bus`/`is_ferry` cached from `prev.row.bus`.

---

## 4. Exact Invariants for `apply` Optimization (One Rule, Zero Flags)

1. **`commit_local` cost invariant:** `commit_local` is strictly for non-constructing, zero-charge local edits (`charge: 0.0`); no caller reads `cost_before`, `cost_after`, `built_before`, or `built_after` from `Local::Answered` (matching `settle_owed` at `wasm/edits.rs:173`). Setting them to `0.0` eliminates two full-network `total_and_built_cost()` scans with zero behavioral change.
2. **`Network::derive` locality invariant:**
   - **Crossings (`derive.rs:230–251`):** Only crossings with `e1 ∈ edges || e2 ∈ edges` can be removed, and only `fresh` edges can create new crossings. When `edges.is_empty()` (`t.edges.is_empty() && t.nodes` has no incident edges), `self.crossings` is strictly unchanged.
   - **Stub turns (`derive.rs:210`):** `compile_stub_turns` reads only edge topology, track ways, node ports/moves, and stations (`platform_len(n) > 0`). When `edges.is_empty() && nodes.is_empty() && d.ways.is_empty() && t.stations.is_empty()` (e.g. `Op::Spread`-only derives), `self.stubs` is strictly unchanged.
   - **`refresh_line_views` (`derive.rs:279` -> `runs.rs:665`):** For any live non-share rail line `l`, `runs_plats(line_runs[l])` and `ones_of(line_runs[l], line_one_way[l])` depend solely on `line_runs[l]`, `line_one_way[l]`, and the station metadata (`platform_len`, `by_track`, `side_places`, `one_track`) of nodes appearing in `line_runs[l]`. Therefore, only lines in `t.lines` or having a stop in `nodes ∪ t.stations` can change `line_plats[l]` or `line_ones[l]`. (On load / `migrate_runs`, call `refresh_line_views_all()`.)
   - **`back_watch` (`derive.rs:272–276` & `world/history.rs:1330–1334`):**
     - The global `partner_entry == None` branch of `back_watch` (T-3835: newly built track anywhere may give a partnerless line a return) can only change when track connectivity or ways changed (`!edges.is_empty() || !d.ways.is_empty()`). When `edges.is_empty() && d.ways.is_empty()` (e.g. `Op::Spread`-only derive, or an anchor-only station placement that splits no edge and adds no track), no partnerless line gains or loses a return path; only `back_over(&edges)` (plus `way_beside` lines whose `way_limited` station is within join/beside distance of a node in `t.stations`) can be affected.
     - On `Op::Spread`-only derives (`edges.is_empty() && nodes.is_empty() && d.ways.is_empty() && t.stations.is_empty()`), **zero** lines need `check_line(l)`.
3. **`Frozen::capture` scope invariant (`world/impact.rs:37–55`):**
   - `was.live` and `was.broken` are cheap `Vec<bool>` (221 bytes) and can stay whole-map.
   - `was.stops`, `was.plats`, `was.picks`, `was.vias`, and `was.backs` are only read for `l ∈ pool` (`diff_impact`) and `l ∈ affected` (`rederive_ops`).
   - Any line `l` not in the pre-edit candidate superset `pre_pool` (lines in `info.lines`, lines on `op`'s touched edges/anchors/stations + `back_over`, and lines on any single-track stretch reachable from `op`'s edges/stations, plus `manual_xo` host lines when `manual_xo == true`) cannot be mutated by `op` or `apply_and_derive` unless `derive_ways` / `anchor_follow_ops` / `spread` reaches it. Better yet: if `Frozen` stores `backs: HashMap<u32, Vec<PathEntry>>` (or `Vec<Option<...>>`) populated only for `pre_pool`, and for any rare line not in `pre_pool` that later appears in `pool` (e.g. via `allow_mend` on a previously broken line, where `was.broken[l] == true` so `backs`/`plats`/`picks` were already empty!), `was.broken[l]` is exact and `stops`/`vias` for unmutated lines are identical before and after `op`!
   - **Crucial subtlety to preserve:** If `op` contains `Op::Edge` / `Op::DeleteEdge` / `Op::Split` / `Op::Conns` / `Op::Station` on an existing station, `pre_pool` must include lines on those edges (`lines_on_edge` + `back_over`), lines stopping at those stations, and (if `op` can flip single-track ways) lines on the incident single-track run. For a new anchor `addStation` on double/quad track edge 1482 (`op` only has `Op::Node` + `Op::Station` on a brand-new node anchored to edge 1482), `pre_pool` is just `lines_on_edge(1482) ∪ back_over(&[1482])` = **3 lines** instead of **221 lines**!

---

## 5. Complete File & Symbol Touch List (Post-`T-5414` + Post-`retime-plan`)

### Priority 1 — `sim/` (`apply`: expected `58–99 ms` -> **`~10–25 ms`** on 4c Asia WASM)
| File | Symbols | Change | Expected saving (4c WASM) |
|---|---|---|---|
| `trainworld/sim/src/track/world/history.rs` | `TrackWorld::commit_local` (lines 460, 468, 490) | Remove the two dead `self.net.total_and_built_cost()` calls; construct `EditResult` with `cost_before: 0.0, cost_after: 0.0, built_before: 0.0, built_after: 0.0, charge: 0.0`. | **~8–18 ms** |
| `trainworld/sim/src/track/world/history.rs` & `world/reroute.rs` | `apply_checked_core`, `apply_rerouted_checked`, `apply_rerouted_inner` | Pass `OpInfo` once instead of computing `impact::op_info` twice. | ~0.2 ms (cleanup) |
| `trainworld/sim/src/track/world/impact.rs` | `Frozen::capture`, `op_info` (add `op_edges` / `op_stations` or `pre_pool`) | Keep `live` & `broken` whole-map; populate `stops`, `plats`, `picks`, `vias`, `backs` only for `pre_pool` (lines touched by `op`'s edges/anchors/stations/`info.lines` + incident single-track run + `manual_xo` hosts). Skip `back_path(l)` and `line_plats_snap(net, l)` for the ~218 untouched lines. | **~15–30 ms** |
| `trainworld/sim/src/track/net/derive.rs` & `runs.rs` | `Network::derive_with`, `refresh_line_views` | 1) Guard `compile_stub_turns()` with `if !edges.is_empty() || !nodes.is_empty() || !d.ways.is_empty() || !t.stations.is_empty()`. 2) Guard crossings filter + `sort_by` with `if !edges.is_empty()`. 3) Scope `refresh_line_views` to lines in `t.lines` or stopping at `nodes ∪ t.stations` (keep `refresh_line_views_all` for `migrate_runs`). 4) Gate `back_watch`'s global partnerless scan on `!edges.is_empty() || !d.ways.is_empty()` and its `way_beside` scan on `!t.stations.is_empty() || !edges.is_empty()` (with spatial filter to stations near `t.stations` when `edges.is_empty()`). | **~25–45 ms** |
| `trainworld/sim/src/track/world/history.rs` | `TrackWorld::lines_touched_with` (line 1331) | Apply the same `back_watch` gate when `der.edges.is_empty() && der.ways.is_empty() && t.stations.is_empty()` (or spatial `way_beside` when only `t.stations` changed). | **~2–5 ms** |

**Note on `T-5414` overlap:** `T-5414` (`strict-cycle-option-a`) holds `world/impact.rs`, `world/history.rs` (1 line), `net/derive.rs`, `net/validate.rs`, `stubturn.rs`, `net/cycle.rs`, `capacity.rs` and more (section 0). Do **not** start Priority 1 until `T-5414` lands and `T-4442-retime-plan.md` is applied and profiled.

### Priority 2 — `app/` (ONLY if post-`retime-plan` measurement still shows `patch > 10 ms` or `rows > 30 ms`)
| File | Symbols | Change | Expected saving (4c WASM) |
|---|---|---|---|
| `trainworld/app/src/workers/stateRows.ts` & `stateRowsParts.ts` | `StateRows.touchedRows`, `StateRows.edges`, `StateRows.begin` | 1) In `touchedRows` (called by `mapPatch`), reuse `this.eSets`/`this.nSets` (patched by `take_flag_changes` / `edge_flags_of` / `node_flags_of`) instead of rebuilding whole-map `edgeSets`/`nodeSets`/`trackSets`. 2) In `begin`, reuse `prev.row.bus` instead of calling `a.is_bus(id)` / `a.is_ferry(id)` 221–442× per read. 3) If `trackSets` still dominates `sEdges`, add per-edge `track_sets_of(ids)` / `take_track_changes` in `wasm/` to match `eSets`/`nSets`. | **~5–15 ms** (`patch` + `rows`) |

---

## 6. Verification Plan (Post-`T-5414` + Post-`retime-plan`)

1. **Native micro-profile first (`notes/T-4442/clickprobe.rs` on `asianita-day568` edge 1482):**
   - Measure `apply` sub-timings before editing (`commit_local`: `total_and_built_cost` × 2, `Frozen::capture`, `derive` call 1 vs `apply_spread_updates` `derive` call 2, `back_watch` + `check_line`, `refresh_line_views`, `compile_stub_turns`, `moves_no_train`) to confirm exact native ms per item after `T-5414` lands.
   - Verify `apply` native ms drops from ~15–25 ms to **< 4 ms** after Priority 1.
   - Remove any temporary probe instrumentation before finishing.
2. **Rust unit & parity tests:** `python trainworld/tools/agent_cargo.py test`
   - Add targeted unit tests in `world/impact_tests.rs` and `net/` tests verifying:
     - `Frozen::capture` scoped to `pre_pool` produces bit-identical `LineImpact` rows and `rederive_ops` across station placement, edge deletion, single-track flip (`derive_ways`), `manual_xo`, and `allow_mend`.
     - Scoped `refresh_line_views`, guarded `compile_stub_turns`, and gated `back_watch` produce identical `line_broken`, `line_plats`, `line_ones`, `stubs`, and `crossings` to a full `derive`.
3. **Tree WASM build + typecheck:** `python trainworld/tools/agent_cargo.py wasm` and `npm run check --prefix trainworld/app`.
4. **Pinned 4c Asia & NYC `edit_bench` (`--only clickrun --steps`):**
   - Asia `asianita-day568` edge 1482: verify `apply` drops from `58–99 ms` to **`~10–25 ms`**, `rows` drops from `93–97 ms` to **`~18–35 ms`**, `settle: timing` stays `< 50 ms`, and **later clicks confirm in `< 100 ms`**.
   - NYC `edit_bench` regression check: verify zero figure/timing regression.
   - If `patch > 10 ms` or `rows > 30 ms` still pushes later clicks over `100 ms`, proceed with Priority 2 (`stateRows.ts` `touchedRows` / `trackSets`).
