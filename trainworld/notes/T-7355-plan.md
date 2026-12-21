# T-7355 measuring plan: what a few bus lines add to calculating time

## First question to settle

Do one or a few bus lines on an uncrowded (or lightly crowded) rail save trip crowding (`fac != st.fac || left != st.g.rn_left`) and turn on crowding rounds 1–3 for the **whole network** (`DemandApi::crowd_in`, `EverydayApi::crowd_with_external`), and what share of the added work is **extra crowding rounds** versus **more destination searches** (`|W|`) and **more mode-choice pairs** (subzone splits `sz.n` and `pairs`)?

Prefer deterministic work counts over wall-clock time:
- **Per network (after `set_network`)**: real stops, demand stations $S$ after `busmerge` (`station_map`), single-line leaf stations (`DestSearch::counts` → `leaves`), wanted search destinations $|W|$ (`want` true count), commute subzones (`n_subzones`), everyday pairs (`EverydayApi::pairs.len()`).
- **Per period $q \in 0..5$ and round $r \in 0..3$**: whether the round **ran** or **skipped** (`uniform` vs `settled`), commute `pairs`, `segs_over_seats`, `max_load_of_crush`, and `skims_extend` searches executed.
- **One timing split (only where counts cannot separate cost)**: inside `DemandApi::pass` and `EverydayApi::pass`, wall ms split into **(a) searches (`with_skims` / `skims_extend`)**, **(b) mode choice**, and **(c) assignment**, because one search and one mode-choice pair have different per-unit costs.

## Permanent vs throwaway counters

- **Permanent (kept on master, zero impact on figures or player UI)**:
  - `trainworld/sim/src/bin/demand_mem.rs`: extend `save_net` so `--save` also packs bus lines and their `bus_catches` (currently skipped at line 402), and add a `--counts` flag (plus `--period <q>` and `--count-only` to stop after `set_network` + `DestSearch::counts` without solving) that prints real stops, demand stations $S$, leaf stations, $|W|$, `n_subzones`, everyday pairs, per-period/per-round run-vs-skip, and the 3-way pass timing split (search / mode / assign).
  - `trainworld/sim/src/demand/api/solve.rs` & `trainworld/sim/src/demand/api/pass.rs` & `trainworld/sim/src/demand/everyday.rs`: record the last pass's `[search_ms, mode_ms, assign_ms]` and `skipped: bool` on `Period` (readable by native Rust bins via a `pub fn last_stage_ms(&self, q: usize) -> [f64; 3]` and `pub fn last_skipped(&self, q: usize) -> bool`, not exported to JS/WASM).
- **Thrown away (stay in scratch / worktree only, never committed)**:
  - The temporary node script that generates the edited NYC (3 and 10 bus lines) and Belgrade (10, 3, 0 bus lines) variant `.save` files under `artifacts/trainworld/perfbench/saves/t7355-*` and extracts their `.net` bytes via `checks/save_net.py`.
  - Any ad-hoc `perf_bench.mjs` `--no-ledger` runs and temporary dist `artifacts/trainworld/perfbench/dist/t7355`.

## Variant saves (using existing tools)

1. **Belgrade base (re-converted on current master)**:
   - Run `node trainworld/tools/convert_legacy_saves.mjs artifacts/trainworld/perfbench/saves/belgrade-df9whrkk-r1.save` to refresh `artifacts/trainworld/perfbench/saves/belgrade-df9whrkk-r1-converted.save` and verify 0 reload errors.
2. **New York variants (`nyc-0`, `nyc-3`, `nyc-10`)**:
   - `nyc-0`: `trainworld/T-007-real-nyc.save` as-is (0 bus lines).
   - `nyc-3` and `nyc-10`: load `trainworld/T-007-real-nyc.save` with `decodeSaveBuffer` (from `trainworld/tools/convert_legacy_saves.mjs`) + track WASM `TrackApi`, add 3 then 10 realistic crosstown/corridor bus lines across Manhattan/Brooklyn/Queens via `TrackApi::set_bus_line` (auto 400 m spacing, standard bus size, 12/8/4 tph), save back to `artifacts/trainworld/perfbench/saves/t7355-nyc-3.save` and `t7355-nyc-10.save`, and verify each reloads cleanly with `TrackApi::load`.
3. **Belgrade variants (`bel-all`, `bel-10`, `bel-3`, `bel-0`)**:
   - `bel-all`: `artifacts/trainworld/perfbench/saves/belgrade-df9whrkk-r1-converted.save`.
   - `bel-10`, `bel-3`, `bel-0`: load `bel-all` via `decodeSaveBuffer` + `TrackApi`, list bus lines with `TrackApi::bus_lines()`, keep the first 10 / 3 / 0 (by line id) and delete the rest with `TrackApi::remove_line(id)`, re-encode to `artifacts/trainworld/perfbench/saves/t7355-bel-10.save`, `t7355-bel-3.save`, `t7355-bel-0.save`, and verify reload.
4. **São Paulo (count-only)**:
   - `artifacts/trainworld/perfbench/saves/sao-paulo-buses-day207.save` as-is (do not edit or solve whole).

For native `demand_mem` runs, extract each variant's network bytes with `python trainworld/checks/save_net.py <in.save> <out.net>` and read its level with `python trainworld/checks/save_net.py --level <in.save>`.

## Execution order, worker commands, time & cores

Run inside a worktree created via `node trainworld/checks/agent-tree.mjs new t7355-measure`. Claim cores with `python cores.py claim` before each heavy step and release after.

| Step | What | Worker command | Cores | Time budget |
|---|---|---|---|---|
| **0. Prep** | Add permanent `--counts` / bus-inclusive `save_net` to `demand_mem.rs` + internal timing fields in `api`/`everyday`, run unit tests, convert Belgrade, generate the 5 variant saves + `.net` files | `python trainworld/tools/agent_cargo.py test --lib demand` <br> `node trainworld/tools/convert_legacy_saves.mjs artifacts/trainworld/perfbench/saves/belgrade-df9whrkk-r1.save` | 4 | 15–20 min |
| **1. New York (0, 3, 10 bus lines)** | Native full 5-period solve (`--rounds 3 --app-order --counts`) on `nyc` zone (`--market ""`) to settle the first question (crowding rounds triggered vs searches vs mode choice) | `python trainworld/tools/agent_cargo.py figures -- --zones nyc --market "" --save <t7355-nyc-{0,3,10}.net> --save-level <L> --rounds 3 --app-order --counts` | 2 | 5–10 min |
| **2. Belgrade (all, 10, 3, 0 bus lines)** | Native full 5-period solve (`--rounds 3 --app-order --counts`) on Belgrade's main zone (`--market ""`), plus a sensitivity check on `bus_merge_m` (500 m vs 1000 m vs 1500 m via `--set bus_merge_m=...`) recording line riders (`--lines`) | `python trainworld/tools/agent_cargo.py figures -- --zones beg --market "" --save <t7355-bel-{all,10,3,0}.net> --save-level <L> --rounds 3 --app-order --counts --lines <out.csv>` | 2 | 15–25 min |
| **3. Browser cross-check (optional confirm)** | One `perf_bench.mjs` run on `nyc-0`, `nyc-10`, `bel-3`, `bel-all` to confirm native shares match 3-worker WASM load time | `node trainworld/tools/perf_bench.mjs build . --label t7355` <br> `node trainworld/tools/perf_bench.mjs run artifacts/trainworld/perfbench/dist/t7355 --label t7355 --saves nyc0=...,nyc10=...,bel3=...,belall=... --no-ledger` | 4 | 15–25 min |
| **4. São Paulo (count-only, ≤ 10 min)** | Extract `.net`, run `--count-only` (stops, demand stations $S$ at 500 m / 1000 m / 1500 m, leaves, $|W|$, `sz.n`, everyday pairs), plus at most **one** period (`--period 0 --rounds 0`) if it finishes under the cap | `python trainworld/tools/agent_cargo.py figures -- --zones sao --market "" --save <sp.net> --save-level <L> --count-only` | 2 | **≤ 10 min hard cap** |

## Stop rule

- **Abort São Paulo** immediately at 10 minutes wall-clock (`--count-only` should finish in seconds; only attempt `--period 0 --rounds 0` if `S < 4000`, and kill at 10 min total).
- **Skip Step 3 (browser cross-check)** if Steps 1 and 2 already show an unambiguous dominant mechanism (>60% of added work from one cause) and `perf_bench` is not needed to break a tie.
- **Stop after Step 2** if `nyc-3` vs `nyc-0` and `bel-3` vs `bel-0` disagree on which stage dominates; inspect the per-period round-skip table before running anything else.
- If any `agent_cargo.py test --lib demand` figure hash changes, stop and fix — this plan must change **zero** demand figures.

## Production files

- `trainworld/sim/src/demand/api/solve.rs` (`DemandApi::solve`, `DemandApi::crowd_in`, `Period`)
- `trainworld/sim/src/demand/api/pass.rs` (`DemandApi::pass`)
- `trainworld/sim/src/demand/api/readers.rs` (`DemandApi::last_stage_ms`, `DemandApi::last_skipped`)
- `trainworld/sim/src/demand/everyday.rs` (`EverydayApi::pass`, `EverydayApi::solve`, `EverydayApi::crowd_with_external`, `EverydayApi::last_stage_ms`, `EverydayApi::last_skipped`)
- `trainworld/sim/src/bin/demand_mem.rs` (`main`, `save_net`)

## What the player will see

Nothing. No gameplay, UI, save format, or demand figures change.

## End state

1. A results table added to `trainworld/notes/T-7355.md` covering `nyc-0/3/10`, `bel-all/10/3/0`, and `sao-paulo` (counts only): real stops, demand stations $S$, leaf stations, searches $|W|$, subzones `sz.n`, commute `pairs`, everyday `pairs`, crowding rounds run vs skipped per period, and the search / mode-choice / assign time split.
2. A direct answer to the first question (crowding-round activation share vs search growth vs mode-choice growth).
3. A ranked list in `trainworld/notes/T-7355.md` of the six ideas (plus auto-coarser `bus_merge_m` with Belgrade rider drift), each paired with the exact counts it would eliminate on NYC, Belgrade, and São Paulo and a clear build / skip recommendation.

PLAN COMPLETE.
