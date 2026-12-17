# T-6801 bench: live 0.4.7.4 vs master, NYC, 3 runs

Run: v0474-bench-882d5358c72cd6ae8acb420c0cadf00bf5f7c4bc+main-json@20261217125320-48140 (ledger notes/edit-ledger.jsonl, 49 lines),
compared with master run m-a81b4d295-...@20261217123156-42920. One pass, quiet, cores 12-15 0% busy before, 61% busy over the game.
The run printed "1 page errors: 404 (Not Found)" (a missing resource, game still ran). bus and ferry: "no line on this save" (skipped).
The compare prints "master -> live (change of live against master)". Master against live below = master/live - 1.

Medians, ms (master / live / master vs live):

| action | master | live | master vs live |
|---|---|---|---|
| ghost answer | 6 | 3 | +100% |
| ghost catch-up | 50 | 51 | -2% |
| track piece shows / built | 11 / 137 | 10 / 315 | +10% / -57% |
| station shows / built | 13 / 264 | 11 / 93 | +18% / +184% |
| construct shows / built | 15 / 189 | 18 / 239 | -17% / -21% |
| stop removed: shows / rows / path | 18 / 87 / 306 | 21 / 99 / 626 | -14% / -12% / -51% |
| stop added: shows / rows / path | 19 / 195 / 512 | 21 / 103 / 643 | -10% / +89% / -20% |
| undo shows / built | 32 / 300 | 19 / 195 | +68% / +54% |
| burst 0.4 s long: rows / path | 169 / 390 | 105 / 2014 | +61% / -81% |
| burst 1.5 s long: rows / path | 81 / 249 | 117 / 645 | -31% / -61% |
| burst 0.4 s short: rows / path | 138 / 359 | 66 / 1674 | +109% / -79% |
| burst 1.5 s short: rows / path | 60 / 265 | 75 / 685 | -20% / -61% |
| group drop end stop, network | 790 | 242 | +226% |
| group drop middle stop, network | 247 | 142 | +74% |
| group end line here: shows / network | 3 / 353 | 6 / 399 | -50% / -12% |
| groups merge shows / rows | 9 / 58 | 10 / 39 | -10% / +49% |
| groups name shows / rows | 5 / 46 | 12 / 37 | -58% / +24% |
| groups look shows / rows | 5 / 47 | 6 / 30 | -17% / +57% |
| groups split shows / rows | 7 / 69 | 7 / 44 | 0% / +57% |
| click run first / later confirm | 37 / 50 | 14 / 53 | +164% / -6% |
| click run later answer | 52 | 57 | -9% |
| delete shows / gone | 14 / 221 | 14 / 185 | 0% / +19% |
| construct blueprints shows / built | 9 / 230 | 19 / 145 | -53% / +59% |

More than 20% slower on master: station built, undo (shows, built), stop added rows, burst rows (0.4 s long and short),
group drop end/middle stop, groups rows (merge, name, look, split), click run first confirm, construct blueprints built,
ghost answer. Many of these have wide sample ranges (e.g. station built live samples 126-329 around a median of 93; burst
lines 24 samples up to 3506 ms), so they are noisy single-pass medians.

Overall (sum of the non-ghost, non-burst, non-group-panel medians above): master 2957 ms, live 3085 ms: master 128 ms (4%) faster.
Master is faster mainly on stop-click line path (306/512 vs 626/643) and bursts' line path (2-5x); live is faster on several rows
times and station built.
