# T-4242 measured: switched lines and New York midday cost

**Answer:**
- **Count (40 held saves, 1,850 running lines `ok && !broken`; 1,847 with `running=1`, 1,848 in `reference.json`):** **2 of 40 saves** (2 distinct games) have switched lines — **12 of 1,850 running lines** (all `running=1`): 6 in Korea (all 5 parts of day; mostly weekend-only) and 6 in São Paulo (5 weekday-only, 1 weekend-only). Zero other saves have switched lines. (For context, 20 of 40 saves — 6 distinct games, 264 of 1,850 lines — have *any* weekend rate difference >= 0.01 tph.)
- **Cost (real New York save, line L16 "F", 45 stops, switched 3->4 rows with weekday midday 32->0 trains):** **24.99%** of a full 5-period calculation in instructions (**500.0G / 2,000.6G**; **25.31%** of solve-only **499.9G / 1,974.7G**) and **25.07%** in bytes copied (**9.95 / 39.68 GB**; **25.16%** solve-only). Single-threaded wait from one uninstrumented run under `bench_hold.ps1 -Cores 4` (busy machine): **33.4 s** of **133.5 s** (**25.03%**; track edit + settle 0.36 s separately).

## 1. Switched lines across the 40 held saves
Read with `checks/held-saves.mjs`'s loader (`TrackApi`, `convert_save_frame`, `set_load_level`, `load`). Saturday and Sunday share one `WEEKEND` service (`DAY_ROWS = 2`), so both agree. Zero saves use exact daily mode, custom hours, or mixed-hour mismatches; `settle_owed()` changes 0 lines; exact `== 0` matches `< 0.01` tph. Player handles removed.

| Save | Switched / Running | Parts of day | Kind |
|---|---:|---|---|
| a-realistic-united-korea-day-1737 | 6 / 157 | morning, midday, afternoon, evening, night | weekend-only (6 lines), weekday-only (1 line: L140 midday) |
| sao-paulo-day-925 | 6 / 28 | morning, midday, afternoon, evening | weekday-only (5 lines), weekend-only (1 line: L8) |
| Other 38 saves (incl. 11 Helsinki, 5 New York player) | 0 / 1,665 | none | none (18 of 38 have non-switched weekend rate diffs) |

Per switched line:
- Korea: L84 (midday, afternoon: wknd), L136 (midday, afternoon: wknd), L137 (morning, evening: wknd), L139 (morning, evening: wknd), L140 (morning, afternoon: wknd; midday: wkday), L141 (night: wknd).
- São Paulo: L7, L18, L19, L22 (morning, afternoon: wkday, off all weekend), L8 (morning, afternoon: wknd), L26 (midday, evening: wkday).
- Non-switched weekend diffs (`|wk - rest| >= 0.01` tph): Korea 76/157 (150 set), delhi-day-244 10/11 (11 set), helsinki-day-99..121 3-4 each (1 set), new-york-day-489..511 10-14 each (1 set), polska-day-15922 60/68 (68 set), sao-paulo-day-925 25/28 (25 set).

## 2. Real New York save: one busy line's weekday midday set to 0
`T-007-real-nyc.save` (109 lines, 1,756 stations, `loadFares` -> $1.50 + $0.10/km, 12,291,567 rail trips/day across 9 reaching zones + market; 8 outer zones are 0.42G / 0.08% of edit work). Edit: L16 "F" (`set_line_periods(16, 4)`, `set_line_row_trains(16, [32,0,24,9])`, `settle_owed`). Only period 1 (midday) changed (`12.482 -> 0` tph, `changedPsig = [1]`, `solved_mask = 29` on `nyc` commute/everyday and `market`); midday rail trips 4,237,256 -> 4,183,912 (-53,344).

Work counts (`checks/lib/wasm-count.mjs` on `app/src/wasm/demand/sim_bg.wasm`, 4.4 MB build with function names) and one timed uninstrumented run (`bench_hold.ps1 -Cores 4`, logical 12-15, **one run on a busy machine**: 159 late arrivals, held busy 40.1% mean / 77% max; 1 thread in Node):

| Step | Instrs | Bytes copied | Share of full (instrs / bytes) | 1-thread time (busy, 1 run) |
|---|---:|---:|---:|---:|
| Full setup (all pops) | 26.0G | 146.7 MB | 1.3% / 0.4% | 1.55 s |
| Full p0 morning (4 passes) | 501.2G | 9.95 GB | 25.1% / 25.1% | 33.86 s |
| Full p1 midday (3 passes; r3 settled) | 378.9G | 7.50 GB | 18.9% / 18.9% | 24.22 s |
| Full p2 evening peak (4 passes) | 499.1G | 9.92 GB | 25.0% / 25.0% | 33.49 s |
| Full p3 evening (3 passes; r3 settled) | 368.2G | 7.38 GB | 18.4% / 18.6% | 26.15 s |
| Full p4 night (2 passes; r2, r3 settled) | 227.2G | 4.79 GB | 11.4% / 12.1% | 14.23 s |
| **Full total (5 periods + setup)** | **2,000.6G** | **39.68 GB** | **100% / 100%** | **133.49 s** |
| **Edit setup + p1 midday (4 passes)** | **500.0G** | **9.95 GB** | **24.99% / 25.07%** | **33.42 s** |

- Edit breakdown: `editSetup` 0.11G (3.2 MB, 0.02 s); `commute:nyc` 306.0G (9.35 GB), `market` 118.5G (0.59 GB), `everyday:nyc` 74.9G (3.1 MB), 8 outer zones 0.42G.
- Removing F kept midday from settling at round 3 (4 passes vs 3 originally), raising it from 18.9% to 25.0% (vs `T-4242-design.md`'s "~15%" arithmetic estimate).
- Note vs `T-4242-design.md`: 1,850 running lines (not ~2,079); Helsinki has 0 switched lines; NYC midday is 25% of total work (33.4 s single-threaded), not ~15%.
- Scripts and JSON outputs: `artifacts/trainworld/scratch/t4242/` (`count.mjs`, `count-result.json`, `cost.mjs`, `cost-count.json`, `cost-time.json`, `summarize.mjs`).
