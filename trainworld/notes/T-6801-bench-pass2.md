# T-6801 bench pass 2: master vs live 0.4.7.4, NYC, 3 runs each

Master run: m-a81b4d295-...@20261217131214-19668 (607 s, cores 12-15 0-5% busy before, 65% over the game; 46 page errors, all "404 Not Found").
Live run: v0474-bench-...@20261217132234-37464 (617 s, 61% busy over the game; 1 page error, a 404).
bus, ferry: "no line on this save". Both compare outputs also printed against the stale 12-06 baseline; ignored.
Change column = master/live - 1 (positive: master slower). Pass 1: notes/T-6801-bench-live.md.

| action (ms, median) | master | live | pass 2 | pass 1 |
|---|---|---|---|---|
| ghost answer | 6 | 3 | +100% | +100% |
| ghost catch-up | 51 | 50 | +2% | -2% |
| track piece built | 180 | 314 | -43% | -57% |
| station shows / built | 13 / 299 | 11 / 85 | +18% / +252% | +18% / +184% |
| construct shows / built | 16 / 191 | 21 / 236 | -24% / -19% | -17% / -21% |
| stop removed shows / rows / path | 10 / 210 / 411 | 23 / 129 / 646 | -57% / +63% / -36% | -14% / -12% / -51% |
| stop added shows / rows / path | 10 / 125 / 394 | 22 / 124 / 638 | -55% / +1% / -38% | -10% / +89% / -20% |
| undo shows / built | 21 / 278 | 20 / 188 | +5% / +48% | +68% / +54% |
| burst 0.4 long rows / path | 166 / 398 | 123 / 1864 | +35% / -79% | +61% / -81% |
| burst 1.5 long rows / path | 103 / 335 | 104 / 652 | -1% / -49% | -31% / -61% |
| burst 0.4 short rows / path | 96 / 523 | 61 / 2062 | +57% / -75% | +109% / -79% |
| burst 1.5 short rows / path | 64 / 281 | 71 / 731 | -10% / -62% | -20% / -61% |
| group drop end stop network | 818 | 251 | +226% | +226% |
| group drop middle stop network | 239 | 244 | -2% | +74% |
| group end line here network | 253 | 492 | -49% | -12% |
| groups merge shows / rows | 8 / 58 | 14 / 54 | -43% / +7% | -10% / +49% |
| groups name shows / rows | 5 / 55 | 15 / 42 | -67% / +31% | -58% / +24% |
| groups look shows / rows | 5 / 47 | 10 / 44 | -50% / +7% | -17% / +57% |
| groups split shows / rows | 7 / 73 | 30 / 43 | -77% / +70% | 0% / +57% |
| click run first confirm | 35 | 22 | +59% | +164% |
| click run later confirm / answer | 61 / 66 | 226 / 233 | -73% / -72% | -6% / -9% |
| delete shows / gone | 15 / 298->201 | 14 / 298 | -7% / -33% | 0% / +19% |
| construct blueprints shows / built | 8 / 237 | 19 / 243 | -58% / -2% | -53% / +59% |

(delete gone: master 201, live 298.)

## Holding in both passes
Master more than 20% slower in both: station built, undo built, burst panel rows (0.4 s long and short), group drop end stop,
groups name rows, groups split rows, click run first confirm, ghost answer (3-6 ms, ignorable).
Master more than 20% faster in both: track piece built, construct shows and built, stop click line path (removed and added),
all four burst line paths (1.5 to 4x), stop removed/added shows (tiny ms).
Flip between passes (noise): stop added rows, undo shows, group drop middle stop, group end line here, merge/look rows,
click run later confirm, delete gone, construct blueprints built, 1.5 s burst rows.
Noisy: burst line path (24 samples, up to 3 s), station built master samples 124-543, click run later clicks live 25-178 vs 824-3397 on the old baseline, group-panel rows with 3 samples.
