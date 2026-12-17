# T-6807 DEV step split, NYC (one run, one sample each, ms)

Command: edit_bench.mjs --save nyc --only order --steps --no-ledger, bench_hold 4 cores, DEV Vite. Single sample (not a median). Run noted 2 page errors (T-3896 phase tables 81452 vs 83138).

| step | end drop | middle drop | (endLineAt) |
|---|---|---|---|
| state | 66.5 | 22 | 35.7 |
| buffers | 599.4 | 70.2 | 145.3 |
| n.pre.counts+splits | 3.5 | 0.5 | 5.5 |
| n.edges.loop | 2.6 | 0 | 1.2 |
| n.stations.ways | 1.5 | 0.4 | 1.1 |
| n.stations.turnbacks | 0.4 | 0.1 | 0.2 |
| n.stations.loop | 5.4 | 6.2 | 4.5 |
| n.lines.setup | 0.2 | 0 | 0.2 |
| n.lines.arrays | 1 | 0.4 | 0.2 |
| n.lines.bandRows | 0.8 | 0.3 | 0.3 |
| n.lines.bands | 80.4 | 0.7 | 27.3 |
| n.lines.plans | 1.2 | 0.2 | 0.2 |
| n.lines.slots | 331.3 | 43.1 | 54 |
| n.lines.samples | 22.9 | 2.1 | 4.3 |
| n.lines.loop | 101.5 | 12.4 | 10.1 |
| n.speeds | 49.1 | 0.4 | 1.3 |
| n.rest.buildings1 | 0.1 | 0.2 | 0.2 |
| n.rest.facilities | 0.5 | 0.4 | 0.5 |
| n.rest.buildings2 | 0 | 0 | 0 |
| n.rest.links | 3.6 | 1.4 | 1.7 |
| n.rest.oneWayLoops | 0 | 0.1 | 0.1 |
| n.rest.marks | 1 | 0.3 | 0.5 |
| n.rest.oneWayTrack | 8.2 | 0.7 | 33 |
| n.rest.pathTable | 1.1 | 0.8 | 0.5 |
| w.edges | 4 | 0 | 4 |
| w.lines | 14 | 2 | 1 |
| w.entries | 0 | 0 | 0 |
| w.samples | 27 | 4 | 2 |
| w.kept | 276 | 8 | 0 |
| w.stations | 5 | 0 | 3 |
| w.speeds | 108 | 0 | 1 |
| w.keptAll | 276 | 572 | 580 |
| w.speedsKept / Made | 0 / 106 | 0 / 212 | 27 / 215 |
| b.orders | 1.8 | - | 1.5 |
| b.beside | 14.7 | - | 6.4 |
| b.steady | 54.3 | - | 4.2 |
| b.pairs | 8.6 | - | 14.7 |
| b.records | 0.7 | - | 0.3 |
| bw.whole | 12 | - | 9 |
| bw.followed | 1 | 3 | 4 |

(w.* are counts/work sizes, not ms; middle drop emitted no b.* or bw.whole.)

Work counts: end drop nEdges 129, nNodes 1661, nLines 109 (this run), nRegions 4; middle nEdges 0, nLines 1.
Totals: end drop built 955 ms (first sample; master 728), middle 325, endLineAt 336.

Biggest end-drop buffers steps (of 599.4): n.lines.slots 331.3 (55%), n.lines.loop 101.5 (17%), n.lines.bands 80.4 (13%; of which b.steady 54.3, b.beside 14.7, b.pairs 8.6), n.speeds 49.1 (8%), n.lines.samples 22.9 (4%).
