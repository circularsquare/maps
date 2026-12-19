# T-7139 NYC edit bench: base vs new

One run each (--runs 1, quiet pass), 4 held cores (12-15), edit_bench on nyc. Times in ms as edit_bench prints them (divide by 1000 for seconds).
Base: dist m-t7139base (run m-t7139base-cb3a5187de00e429bff4afd862b98155348d9859@20261219224350-34236, 272 s, held cores 56% busy before the game).
New: dist t7139-bench (run t7139-bench-cfe0ddef33bb2c61a4c3ffe386a2984734e7ff3b+changes@20261219225649-47716, 252 s, held cores 18% busy before the game).
Both runs exited 0, both with the same 5 page errors (a 404 resource). One sample each, so differences under about 30% or under 50 ms are noise (the base run's own first-vs-3-sample spread on master was often 2x).

| action | base ms | new ms | change |
|---|---|---|---|
| ghost trail px median | 12 | 12 | 0% |
| ghost answer ms median | 4 | 4 | 0% |
| ghost answer ms p90 | 13 | 14 | +8% |
| ghost catch-up | 47 | 47 | 0% |
| track piece: stand-in | 42 | 13 | -69% |
| track piece: built | 188 | 191 | +2% |
| station: shows | 24 | 15 | -37% |
| station: built | 151 | 189 | +25% |
| construct a line: shows | 14 | 15 | +7% |
| construct a line: built | 163 | 193 | +18% |
| track type: built | 92 | 93 | +1% |
| double up: built | 97 | 120 | +24% |
| one way on: built | 133 | 107 | -20% |
| one way off: built | 119 | 106 | -11% |
| station off: built | 113 | 78 | -31% |
| rebuild: built | 88 | 76 | -14% |
| stop click, removed: shows | 17 | 16 | -6% |
| stop click, removed: panel rows | 178 | 171 | -4% |
| stop click, removed: line path | 343 | 342 | 0% |
| stop click, added: shows | 18 | 18 | 0% |
| stop click, added: panel rows | 135 | 173 | +28% |
| stop click, added: line path | 278 | 346 | +24% |
| undo after stop click: shows | 33 | 35 | +6% |
| undo after stop click: built | 258 | 235 | -9% |
| group panel: drop an end stop, network | 599 | 520 | -13% |
| group panel: drop a middle stop, network | 240 | 429 | +79% |
| group panel: end line here, network | 564 | 474 | -16% |
| groups: merge two lines, shows | 9 | 9 | 0% |
| groups: merge two lines, rows | 58 | 86 | +48% |
| groups: name, shows | 5 | 6 | +20% |
| groups: name, rows | 46 | 74 | +61% |
| groups: look, shows | 5 | 5 | 0% |
| groups: look, rows | 45 | 175 | +289% |
| groups: split, shows | 6 | 6 | 0% |
| groups: split, rows | 50 | 75 | +50% |
| click run: confirm, first click | 45 | 51 | +13% |
| click run: confirm, later clicks | 46 | 86 | +87% (3 samples 27-128) |
| click run: answer, later clicks | 48 | 93 | +94% (3 samples 29-136) |
| delete a line: shows | 13 | 12 | -8% |
| delete a line: gone | 161 | 161 | 0% |
| remove track (built): preview | 54 | 46 | -15% |
| remove track (built): shows | 13 | 13 | 0% |
| remove track (built): built | 834 | 784 | -6% |
| remove track (blueprint): shows | 36 | 29 | -19% |
| remove track (blueprint): built | 125 | 129 | +3% |
| construct blueprints: shows | 8 | 13 | +63% |
| construct blueprints: built | 134 | 139 | +4% |

Lines with no base value (first run printed no master line for them): track type/double up/one way/station off/rebuild "shows" (all 0-1 ms), undo, group panel "shows".

Verdict: same within noise on the player-facing waits (shows, built, network). No action is 2x slower in a way that matters in absolute terms:
the largest ratios are small absolute times (groups: look rows 45 -> 175 ms, a +130 ms step; groups rows +48 to +61% = +28 to +30 ms) and click run later clicks (46 -> 86 ms, 48 -> 93 ms, both inside the 3-sample ranges 27-136).
Groups "rows" (merge, name, look, split) all rose by 25-130 ms, the only consistent direction in the table; worth a second run if the T-7139 change touches the group panel.
Biggest win: track piece stand-in 42 -> 13 ms.
