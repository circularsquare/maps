# T-5270 — Preliminary v0.5 Benchmark Report

Status: **Preliminary only — `T-5270` stays open for the final post-freeze pass before v0.5 ship.**

## Scope & harness

- **Baseline v0.5 snapshot**: `f1705462` (`build mxb9q499`, `perf_bench.mjs`, 4 held logical cores via `bench_hold.ps1 -Cores 4`, 3 demand workers + 1 aux, 10 `*-converted.save` files, 0 errors across all runs).
- **Controls**:
  - `v0.4.7` (`8d70fe09`, 5 cores, 3 workers, raw saves, `notes/perf-ledger.jsonl`).
  - `v0.4.7.2-rc1` (fair 4-core `bench_hold` control, 3 workers, raw saves, `artifacts/trainworld/perfbench/runs/v0.4.7.2-rc1-*.json`).
  - `pre-v05-fd5468c4` (`fd5468c4`, 4 cores, 3 workers, raw saves) and `t3373-nyc` (`f1705462`, 4 cores, raw NYC save).
- **Follow-up fix runs** (4-core `bench_hold`, converted saves): `t5504-belgrade` and `t5505-p1` (landed at `46bd5202a`).

## 1. Full 10-save converted table at `f1705462` (`t5270-prelim` + `t3373-asia`)

`settled` is `mem.settled.tab / total` (MB); `demandWasm` is `mem.demandWasmSum` (MB); `gpu` is `mem.settled.gpu` (MB). All 10 runs had `errors: 0`.

| Save (`*-converted`) | Lines / Stns | `firstMap` (s) | `trips` (s) | `editShows` (s) | `tabPeak` (MB) | `settled` tab / tot (MB) | `demandWasm` (MB) | `gpu` (MB) | `railTripsPerDay` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T-007-real-nyc` | 109 / 1,756 | 19.1 | 93.2 | 1.9 | 1,994 | 1,531 / 1,883 | 772 | 284 | 12,626,560 |
| `t3939-standin-13zones` (Tokyo) | 165 / 2,411 | 23.0 | 130.3 | 2.2 | 2,234 | 1,980 / 2,353 | 1,028 | 305 | 15,346,092 |
| `belgrade-df9whrkk-r1` | 256 / 334 | 8.0 | 1,133.9 | 2.6 | 3,421 | 2,848 / 3,183 | 1,796 | 264 | 1,312,237 |
| `asianita-day568` (`t3373-asia`) | 242 / 2,698 | 35.3 | 219.8 | 3.5 | 4,373 | 3,833 / 4,338 | 2,191 | 430 | 83,038,319 |
| `asianita-xuzhou` | 244 / 2,714 | 35.5 | 225.1 | 3.9 | 4,988 | 3,975 / 4,514 | 2,299 | 463 | 83,332,298 |
| `ref-na383` | 134 / 1,891 | 28.3 | 162.9 | 1.9 | 3,729 | 3,075 / 3,518 | 1,700 | 370 | 26,678,150 |
| `ref-vienna` | 43 / 759 | 5.6 | 16.3 | 1.4 | 1,678 | 1,114 / 1,421 | 452 | 233 | 1,506,458 |
| `ref-amsterdam` | 46 / 175 | 1.9 | 7.2 | 0.3 | 1,502 | 1,045 / 1,331 | 452 | 214 | 225,305 |
| `t921-montana-4lines` | 4 / 22 | 4.5 | 6.3 | 1.4 | 1,430 | 975 / 1,275 | 452 | 229 | 6,652 |
| `hongkong-tram-bus-day3` | 4 / 15 | 1.5 | 4.2 | 0.1 | 1,371 | 977 / 1,277 | 452 | 229 | 217,311 |

## 2. Side-by-side comparison vs `v0.4.7` and 4-core control `v0.4.7.2-rc1`

| Save | Build / Run | Cores | `firstMap` (s) | `trips` (s) | `editShows` (s) | `tabPeak` (MB) | `settled` tab / tot (MB) | `demandWasm` (MB) | `gpu` (MB) | `railTripsPerDay` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **NYC** | `v0.4.7` (raw) | 5 | 7.4 | 65.3 | 0.4 | 2,410 | — | 932 | — | 12,672,459 |
| | `v0.4.7.2-rc1` (raw)[^1] | 4 | 15.4 | 92.1 | 0.6 | 1,971 | 1,444 / 1,754 | 644 | 242 | 12,529,470 |
| | `pre-v05-fd5468c4` (raw) | 4 | 11.5 | 92.0 | 1.4 | 1,770 | — | 612 | — | 12,626,442 |
| | `t3373-nyc` (`f1705462`, raw) | 4 | 17.2 | 91.5 | 1.4 | 1,994 | 1,547 / 1,887 | 772 | 273 | 12,656,436 |
| | `t5270-prelim` (`f1705462`, conv) | 4 | 19.1 | 93.2 | 1.9 | 1,994 | 1,531 / 1,883 | 772 | 284 | 12,626,560 |
| | **`t5505-p1` (`46bd5202a`, conv)** | **4** | **10.5** | **80.7** | **1.7** | **2,079** | **1,566 / 1,912** | **772** | **277** | **12,626,560** |
| **Tokyo** | `v0.4.7` (raw) | 5 | 6.9 | 92.8 | 0.7 | 2,866 | — | 1,604 | — | 16,262,435 |
| | `v0.4.7.2-rc1` (raw) | 4 | 20.7 | 186.5 | 0.7 | 2,836 | 2,490 / 2,806 | 1,540 | 247 | 16,262,424 |
| | `pre-v05-fd5468c4` (raw) | 4 | 15.9 | 227.1 | 0.9 | 2,625 | — | 932 | — | 15,400,570 |
| | `t5270-prelim` (`f1705462`, conv) | 4 | 23.0 | 130.3 | 2.2 | 2,234 | 1,980 / 2,353 | 1,028 | 305 | 15,346,092 |
| | **`t5505-p1` (`46bd5202a`, conv)** | **4** | **14.9** | **114.4** | **1.8** | **2,408** | **2,005 / 2,370** | **1,028** | **296** | **15,346,092** |
| **Belgrade** | `v0.4.7` (raw) | 5 | 8.2 | 816.8 | 1.9 | 5,383 | — | 3,588 | — | 1,331,616 |
| | `v0.4.7.2-rc1` (raw) | 4 | 9.8 | 1,113.4 | 2.6 | 5,367 | 4,636 / 4,961 | 3,556 | 254 | 1,331,671 |
| | `pre-v05-fd5468c4` (raw) | 4 | 10.1 | 966.9 | 2.3 | 3,392 | — | 1,636 | — | 1,312,102 |
| | `t5270-prelim` (`f1705462`, conv) | 4 | 8.0 | 1,133.9 | 2.6 | 3,421 | 2,848 / 3,183 | 1,796 | 264 | 1,312,237 |
| | **`t5504-belgrade` (conv, pending)** | **4** | **8.8** | **834.0** | **2.5** | **3,878** | **3,466 / 3,800** | **2,436** | **264** | **1,312,237** |

[^1]: In `v0.4.7.2-rc1-nyc-1.json`, the 9 market packs did not finish opening (`markets: 0`, `tag: "New York could not load"`), depressing `demandWasm` (644 vs 932 MB on `v0.4.7`) and `railTripsPerDay` (12.53M vs 12.67M).

### Memory wins vs `v0.4.7` / `v0.4.7.2-rc1`

- **NYC**: `tabPeak` **-416 MB** (`2,410 -> 1,994 MB` at `f1705462`; `-331 MB` at `t5505-p1`), `demandWasm` **-160 MB** (`932 -> 772 MB`).
- **Tokyo**: `tabPeak` **-632 MB** vs `v0.4.7` / **-602 MB** vs `v0.4.7.2-rc1` (`2,866 / 2,836 -> 2,234 MB`; `2,408 MB` at `t5505-p1`), `demandWasm` **-576 MB** vs `v0.4.7` / **-512 MB** vs `v0.4.7.2-rc1` (`1,604 / 1,540 -> 1,028 MB`).
- **Belgrade**: `tabPeak` **-1,962 MB** vs `v0.4.7` / **-1,946 MB** vs `v0.4.7.2-rc1` (`5,383 / 5,367 -> 3,421 MB`; still **-1,505 MB** at `t5504-belgrade`), `demandWasm` **-1,792 MB** vs `v0.4.7` / **-1,760 MB** vs `v0.4.7.2-rc1` (`3,588 / 3,556 -> 1,796 MB`).
- **North America (`ref-na383`)**: `tabPeak` **-1,155 MB** (`4,884 -> 3,729 MB`) and `demandWasm` **-1,376 MB** (`3,076 -> 1,700 MB`) vs `mastertip-refs` (2026-11-29).

### Regressions found, fixed, and pending

1. **`T-5504` — Belgrade demand load-balance / wall-time regression (pending `a-2026-12-06-1`)**:
   - At `f1705462`, Belgrade `trips` was `1,133.9 s` with heavily skewed worker CPU (`1022.1 / 198.7 / 141.8 s`).
   - `t5504-belgrade` rebalances the 3 demand workers (`513.7 / 500.9 / 439.3 s`), cutting Belgrade `trips` by **-26.5%** (`1,133.9 -> 834.0 s`, **-25.1%** faster than 4c control `v0.4.7.2-rc1`'s `1,113.4 s` and close to 5-core `v0.4.7`'s `816.8 s`), with identical `railTripsPerDay` (`1,312,237`), at +457 MB `tabPeak` (`3,878 MB`, still -1.5 GB vs `v0.4.7`). Pending Anita's call `a-2026-12-06-1`.
2. **`T-5505` — `firstMap` regression since `fd5468c4` (split into Part 1 landed + Part 2 pending `a-2026-12-06-2`)**:
   - **Part 1 (landed at `46bd5202a`)**: Replaced O(N²) `centreOffsetAt` polyline rescans in `networkEdges.ts` / `networkLines.ts` with O(1) amortized `centreOffsetWalker`. Cut `firstMap` by **-45%** on NYC (`19.1 -> 10.5 s`, beating `v0.4.7.2-rc1`'s `15.4 s` and `fd5468c4`'s `11.5 s`) and **-35%** on Tokyo (`23.0 -> 14.9 s`, beating `v0.4.7.2-rc1`'s `20.7 s` and `fd5468c4`'s `15.9 s`), and trimmed `trips` to `80.7 s` (NYC) and `114.4 s` (Tokyo, **-38.6%** vs `v0.4.7.2-rc1`).
   - **Part 2 (`lowerOverCap`, pending `a-2026-12-06-2`, see `notes/T-5505-p2-design.md`)**: On Tokyo, 39 over-cap lines run 39 sequential `set_train_counts_unrecorded` commits (~4.1–5.0 s single-threaded; ~6.5 s under 4c `bench_hold`). Exact sequential Rust (`Design A`) cannot eliminate the 39 commits; Rust fixed-point batching (`Design B`, ~2–3 commits / ~0.3 s, reload-stable) can let a neighbour line end 1 train lower. Pending Anita's decision `a-2026-12-06-2`.

## 3. Pan/zoom `fps_bench` summary (`v0471` vs `f1705462`)

Run under `bench_hold.ps1 -Cores 4` (`artifacts/trainworld/benchhold/20261205-233332.json`, 3 sweeps: `street_pan` z15, `city_pan` z12, `zoom_sweep` z11↔z16):

- **NYC**: `56.3 fps / 0% jank` at `f1705462`.
- **Belgrade**: `54.8 fps` at `f1705462` vs `47.9 fps` at `v0471` (**+14%**).
- **Asia** (`asianita-day568`): `54.3 fps` at `f1705462` vs `54.0 fps` at `v0471` (parity).

## 4. Next pass (post-freeze)

`T-5270` **stays open** for the final post-freeze benchmark pass before v0.5 ship (re-running the 10-save `perf_bench` + `fps_bench` suite on the frozen release candidate once `T-5504`, `T-5505` Part 2, and remaining pre-freeze track/app changes land).
