# bench2 (2026-12-18): T-7011 and T-7019, Lines tab open, 4 cores, two runs each
Cells: rAF frames over 50 ms as count/worst ms/sum ms, run 1 | run 2. Raw: runs/*.json here; table by `node sum2.mjs off`.

| save, scenario | master | t7011 | t7019 |
|---|---|---|---|
| Asia first-zoom | 0/18/0 \| 2/83/150 | 3/83/183 \| 4/67/217 | 4/133/301 \| 3/83/200 |
| Asia zoom-in-out | 1/100/100 \| 1/67/67 | 3/100/223 \| 0/17/0 | 0/50/0 \| 1/50/50 |
| Asia pan-z10-clock | 1/147/147 \| 1/133/133 | 2/167/233 \| 4/167/384 | 1/67/67 \| 1/67/67 |
| Leeds first-zoom | 0/17/0 \| 0/33/0 | 0/17/0 \| 0/33/0 | 0/33/0 \| 0/17/0 |
| Leeds zoom-in-out | 0/17/0 \| 0/33/0 | 0/33/0 \| 0/33/0 | 0/33/0 \| 0/33/0 |
| Leeds pan-z10-clock | 3/500/683 \| 2/83/150 | 3/83/217 \| 2/83/150 | 3/100/250 \| 2/100/183 |

## T-7011 own owners (zonePlace bumpLoaded timer, coarseOutlines zonesOfLines), >50 ms frames count/worst
- master: Asia zoom-in-out zonePlace timer 0 | 3/61; Leeds pan coarseOutlines 1/130 | 0; none in Asia pan-z10-clock.
- t7011: none in any run.
Other owners, Asia pan-z10-clock: rAF :125772 1/164,1/168 (master has this as maplibre mousedown 1/158,1/136); rAF :1416137 1/81,0; clockClient port 0,1/56; clockClient timer 0,1/113; render/GC 0,2/79.
Verdict: owner not shown on master (no zonePlace/zonesOfLines frame in either Asia pan master run).

## T-7019 own owner (pan stroke's mousedown frame)
- master Asia pan-z10-clock: maplibre onmousedown 1/158, 1/136 (forced layout 57, 44 ms). t7019: none.
- t7019 Asia pan: only the frame-loop rAF callback :125783 (same function as master's :125772), 2/88 and 1/89 ms; master has none from it on Asia pan.
Verdict: left: frame-loop rAF callback (88-89 ms) on Asia pan-z10-clock; the mousedown frame itself is gone.

## Twice as bad as master
Asia pan run 2: t7011 sum 384 vs 133. Asia zoom-in-out run 1: t7011 223 vs 100. Asia first-zoom run 1: t7011 183 vs 0, t7019 301 vs 0 (mousemove, map worker message, rAF, StartLogo timer frames; same kinds on both trees, likely run noise). Leeds pan run 2: t7019 183 vs 150.
Note: the probe logged a 404 for city pack "nig" in every dist (pack.unreachable); same in master.
