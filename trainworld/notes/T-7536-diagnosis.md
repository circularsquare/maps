# T-7536: a train end loses its line when the first stop goes

**Settled (orchestrator, 12-23).** The diagnosis below was made by reading (Neon). First run the print of point 4 on the Asia save; if the first entry of the run is not a zero-length one on piece 8661, stop and report. Then build point 3's rule in `entrySamples`. In the check, change `pieceAtRunOffset` only if the rule needs it, and say why it hides nothing. No changelog: a player hardly sees it.

1. **Likely cause, why T-6974 missed it, and source disagreement:**
   - **Cause:** Under T-7154, placing a station on a 2-port joint (`kind == 1`, [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L462-L498)) puts an anchor at the end of an incident piece (`e0` = `8661`, `s = edge_len`, coinciding with joint `n1`). Run 0 then starts with a **zero-length hop** `[len, len]` on `8661` before `e1` (`8658`).
   - [polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L684-L686) / [L1152-L1172](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L1152-L1172) (`drawable_window`) drops zero-length rows from `lr.rows`, while [runrows.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/runrows.rs#L28-L44) keeps them in `line_run_rows`, and [networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L818-L832) (`entrySamples`) assigns sample `k = 0` (`0 m`) to entry `0` even when `lens[0] === 0` (`!(0 * step > 0)` advances `e` to `1`).
   - Before `toggle_stop`, `polylines.rs:1097-1132` emitted a `LINE_TERMINAL` row on `8661` (end of run 1), which `runEntries`'s `onPiece` fallback ([networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1356-L1363)) happened to pick up. After `toggle_stop` removes `st1`, that terminal row disappears, leaving **no rows on `8661`**, so `strokeOf[0] = null` → `sampleStroke[0] = -1` (end at `0.0 m`).
   - Because `strokeOf[0]` is `null`, [networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L920) skips `sampleOnStroke` for `k = 0`, leaving `sampleBand[0] = [0, 0]`. Since `SAMPLE_STEP = 50` ([clockState.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockState.ts#L22)), the other end at `40.0 m` (`f = 0.8` between `k = 0` and `k = 1`) blends 20% of sample 0's zeroed band in `bandAt` ([networkEval.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEval.ts#L306-L314)) → `393.8 mm` off stroke `2873` (`0.2 * ~2 m`).
   - **Why T-6974 missed it & source disagreement:** [nightly-2026-12-23.md](file:///C:/Users/anita/projects/maps/trainworld/notes/nightly-2026-12-23.md#L19-L23) blames `asia` vs `leeds`/`nyc` and points at `matchRunRows`. In fact `midPieceStop` builds fresh track (`lay`), and passed in [T-6974.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6974.md#L30-L31) (12-18) only because **T-7154 landed later**, turning `placeNodeStation` ([t4153-net.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4153-net.mjs#L634-L637)) into an anchor-on-edge with a zero-length hop.

2. **What a player sees, for how long, on which lines:**
   - **Lines:** any running rail line whose first/last stop is a T-7154 joint-anchor station when that end stop is removed, **only** for a train currently within `50 m` of that stop.
   - **Visual:** `(x, y)` still comes from valid `net.samples`; only `sampleBand`/`sampleCurve` is zeroed at `sample 0`. On an unbanded lone line: **0 px** (invisible). With a ~`2 m` shift (`394 mm` at `40 m`, up to ~`2 m` at `0 m`) or on a banded trunk: ~1–4 px at street zoom (up to ~1 line width at mid zoom if multi-line banded).
   - **Duration:** only during the early owed network (`cur.owes_trains()`) until `settle_owed()` finishes (~a few frames / tens–hundreds of ms on normal saves, ~1–2 s on Asia).

3. **General rule and simplest fix:**
   - **Rule:** A zero-length anchor-to-joint routing entry (`len <= 1e-6`, matching `drawable_window` in [polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L684-L686) and `stand_segment` at [L1233](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L1233)) has no drawn rail and **owns zero samples**; every sample belongs to a positive-length entry (first positive-length entry with `end >= k * step`, or the last positive-length entry).
   - **Simplest fix (app + check only; keeps `ownPathOf === l.path` intact for steady-state & schematic):**
     1. [networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L818-L832) (`entrySamples`): skip `lens[j] <= 1e-6` (`ks[j] = k; continue`), and assign any trailing samples to the **last** positive-length entry instead of a zero-length tail entry.
     2. [t4153-net.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4153-net.mjs#L249-L259) (`pieceAtRunOffset`): skip zero-length rows (`if (len <= 1e-6) continue`) so `0.0 m` resolves to `8658` (matching `stand_segment`) rather than the undrawable `8661` hop.

4. **One print that settles what could not be verified from code:**
   - In `runOwedStopClick` ([t4153-net.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4153-net.mjs#L326)) on `asia`, log `line.runRows.own.slice(0, 14)`, `net.sampleStroke.slice(first, first + 2)`, and `net.sampleBand.slice(first * 2, first * 2 + 4)` for `midPieceStop` — confirms `8661` has `w0 === w1` and shows the exact source of sample 1's ~`2 m` band offset (e.g. `places`/`mid`/ribbon).

5. **Worth building? Overlap:**
   - **Yes:** tiny 2-file fix, eliminates a standing nightly `t4153-net.mjs` failure on `asia` and closes the zero-length-entry gap for all T-7154 anchor stations.
   - **No overlap** with `sim/src/track/wasm/{saves,mend,service}.rs`, `net/service.rs`, or `world/load.rs` (zero Rust changes, no WASM build).

## Production files
- `trainworld/app/src/map/networkLines.ts#entrySamples`
- `trainworld/checks/t4153-net.mjs#pieceAtRunOffset`

Builder estimate: **~25 min** (small TS/check edit + `t4153-net.mjs` on `asia` ~10 min + `npm run check` + `gates.mjs`).
