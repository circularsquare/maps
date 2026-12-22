1.
VERDICT: simplest
- Rejecting options A, B, and C is right: `station_at` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L430-L466)) intentionally places every clicked station as an anchor (T-6485/T-7062), so `derive_parts` ([derived.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/derived.rs#L245-L262)) creates the zero-length part between joint and anchor. Option A reverses T-7062 and reintroduces `StationJunction` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L1123)) + save conversion; Option B rewrites `anchor_of` (200+ uses across `sim/src/track/`) and `path_nodes`; Option C invents a threshold `D`, violates R43, and still draws a `D`-long row.
- Keeping the free zero-length part in routing and enforcing one drawing-boundary invariant across `line_polylines_by`, `split_row_at`, and `stop_stands_in` ([polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L685-L713), [L1058-L1147](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L1058-L1147), [L1207-L1260](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L1207-L1260)) is the simplest model.

2. edit time ok
- One linear pass over a single line's `routed` rows before `cut_rows`, one linear filter over a row's breaks in `split_row_at`, and a local step in `stop_stands_in`. No whole-world scan, skipped cache, or per-edit overhead added.

3. derived state: none
- `line_polylines` and `stop_stand_points` are rebuilt per changed line from the network; no new stored or cached state is introduced.

4. visible: as asked
- Removes stray coloured dots on non-east-west double track at joint stations and silences the dev/8800 I5 "parted rails" banner on the NYC `across` edits; no new player text or controls.

4b. limits: ok
- Stop rule ([T-7292-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7292-plan.md#L78-L79)) uses no fixed speed or memory number. Removes only duplicate/fallback code (`drawnEnd` fallback, alt-row `SAME_S` check now owned by `line_polylines_by`). Adds 0 and rewrites 0 track-rule rows ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L176-L177)).

5. gaps: one minor wording/implementation detail in `stop_stands_in` (and a small edge-case note for `line_polylines_by`)
- **Fix 1 (`stop_stands_in`, [polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L1225-L1240)):** For the `run_ins` arrival hop (`i == 0`, line 1236), `j` is at the *end* of run `o`, even though stop `i == 0` does not end run `r`. Clarify that the helper steps **backward** for `run_ins` (falling back to the other direction if none exists in the preferred direction), and sets `cs` to `entries[..][k'].end()` when stepping backward vs `entries[..][k'].piece_s(0.0)` when stepping forward.
- **Fix 2 (`line_polylines_by` drop pass):** Hand the outermost dropped row's outer node to the first/last *kept* row of the same `(run, branch)` (handles 2+ consecutive zero-length rows at an end, and cleanly skips if a branch has no kept rows).
- **Verified ok:** Readers table matches master (`consecutiveRows` in [railPolylines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/railPolylines.ts#L261), [drawnJoins.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/drawnJoins.ts#L110), [networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L690); `nodeA`/`nodeB` only in [railPolylines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/railPolylines.ts#L162-L163) and `i5Breaks`; `standRows`/`stop_stand_points` only in [railPolylines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/railPolylines.ts#L231-L236) and `polylines_tests.rs`; `drawnJoinBreaks` only in `clockInvariants.ts:44` and `drawnJoins.test.ts`). Done commands, budget, and fixture (`chain` + `tool_station` at `M` with `W->M` and `M->E` terminating lines) are complete; no off-by-default setting or edit-pricing change.

6. goals: none further away
- `T-7292`'s head line ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L945)) carries no goal tag (implicitly advances L2 in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L29)). No refusal, rollback, or rule change is added; no goal is made further away.

CHECK: PASS WITH FIXES
