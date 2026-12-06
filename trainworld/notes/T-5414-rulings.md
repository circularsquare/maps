# T-5414 — Anita's rulings & code trace (2026-12-05)

Locked rulings for the post-`T-5476` Opus pass on `.tw-trees/strict-cycle-option-a`:

1. **Q1 — 2-platform end station on single track (`NoRoomForCrossovers`):**
   - **Ruling:** Y-split is effectively a crossover — define validity by **actual reachability** rather than requiring a separate parallel crossover.
   - **Code cause (`loops.rs:17,182-191`, `compile.rs:691-693`, `wasm/crossovers.rs:1407-1435`):** `with_loops` doubles `platform_reach + RUN_OUT_M` (`20.0 m`) into two **one-way** opposite tracks. Because `nt.turns` only allows same-track reversals (`x.track == y.track && x.arrive && y.leave`), a train arriving on a one-way dead-end platform cannot reverse onto the departure track without a crossover inside the 20 m throat (`13.5 m` available < `19.6 m` Regular crossover `geom::s_len`). Fix the underlying representation/reachability (e.g., bidirectional platform stubs off the Y-split at single-track dead ends so trains reverse at the platform and exit through the Y-split) instead of forcing `set_station_one` in `addtrack_tests.rs:506`, `conns_tests.rs:873-880`, `anchor_tests.rs:882-890`.

2. **Q2 — 25.6 tph Regular limit:**
   - **Ruling:** Already live (`capacity.rs:629`, `SECTION_BASE_S = 70.0`, `SIGNAL_BRAKE = 0.6`, `V_TOP = 44.44` → `~25.0–25.6 tph`); fine.

3. **Q3 — 17–18 s split-vs-anchor gap (`derived_route_tests.rs:75,155,203`):**
   - **Ruling:** **Not acceptable** — trace and fix the underlying difference between split track and anchor track so they behave identically (do not waive with `rel = None` or widen tolerances).
   - **Code trace:** Straight `t4036_terminus` (`:75`) and `t4036_stop_clicked` (`:155`) already match to `1e-12`, while straight `t4036_rerouted` (`:203`) had an **untraced** `1757 s` vs `1739 s` (~18 s) gap, alongside real split-track bugs in `t4036_picks` (`T-5414-s3.md:88-90`, missing first stop/turnback nodes in `runs`) and `t3961_chain` (`:86-87`). On curved track, `Op::Split` refits curve arcs and `spot_on_piece_ex` (`crossovers.rs:1339`) snaps to refitted arc ends. Trace and fix the root cause on straight and curved split vs anchor.

4. **Q4 — Express vs local (300 s vs 120 s, `move_train/tests.rs:285,352`, `capacity/tests.rs:943`):**
   - **Ruling:** Fine (`FOLLOW_TIMED` / `MoveKind::With` unchanged; test intervals widened from 30/20 to 36/24 min for HSR turnback slack).
