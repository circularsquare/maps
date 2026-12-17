# T-6801 / T-6603 bench (b6801, 2026-12-17)

## 1. Master a81b4d295 on NYC (edit_bench, 3 runs, quiet, 4 cores)
Run id: m-a81b4d295-a81b4d2958bfd67a700ba5ccb1ad823ebebd4f49+main-json@20261217123156-42920 (593 s, 44 page 404s, 50 ledger lines).
Bus and ferry: "no line on this save". endLineAt 2/3: refused.
Medians against master's old stored baseline (9b8f226c, 12-06), NOT against 0.4.7.4:
track built 137 ms, station shows 13 / built 264, construct shows 15 / built 189, stop removed shows 18 / rows 87 / path 306,
stop added shows 19 / rows 195 / path 512, groups merge shows 9, name 5, look 5, split 7, click run later clicks 50 ms,
delete shows 14 / gone 221, construct blueprints shows 9 / built 230.

## 2. 0.4.7.4 (dist v0474-bench) on the same edits: did not run
edit_bench threw "Error: load dialogs did not clear before timeout" (lib.mjs dismissLoadDialogs, called from edit_bench.mjs:1200)
57 s in, before any action. NYC does not load on this dist under edit_bench. No master-vs-live table exists.

## 3. T-6603: World Sandbox day 73 (held-saves/saves/trainsworld-world-sandbox-day-73.save), v0.5.0.2 vs master a81b4d295, 2 runs each
(First attempt with a bare name failed: save not in perfbench/saves. Rerun with key=path.) Medians as printed:
- base: track 53.5 s, map 53.5 s, trips 84.7 s, edit 20 (nulls), tab 1448 MB, settled 1516 MB, 53.4 MB down, 1676096 rail/day, 2 solves
- head: track 7.1 s, map 8.5 s, trips 38.2 s, edit 1 (nulls), tab 1863 MB, settled 1572.5 MB, 53.8 MB down, 2316029 rail/day, 1.5 solves
- mem.tabPeak 1448 -> 1863 (+29%), chromePeak 1868 -> 2251 (+21%). Rail trips/day changed (+38%), as flagged.
- Per-run values: artifacts/trainworld/perfbench/compare-2026-12-171251.json (spread not printed in the summary).
