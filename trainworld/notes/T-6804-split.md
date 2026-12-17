# T-6804 split: undo after a stop click, NYC, 3 runs, 4 held cores, --steps

Master: dist m-a81b4d295, run id m-a81b4d295-a81b4d2958bfd67a700ba5ccb1ad823ebebd4f49+main-json@20261217135449-23616
Live 0.4.7.4: dist v0474-bench, run id v0474-bench-882d5358c72cd6ae8acb420c0cadf00bf5f7c4bc+main-json@20261217135709-3876 (--compare master)
Ledger headline: shows 38 -> 36 (-5%), built 395 -> 227 (-43% for live).

Per-undo samples (undo 1, 2, 3), ms from the input. m = master, L = live.

| leg | m samples | L samples | m median | L median | m - L |
|---|---|---|---|---|---|
| post | 26, 39, 37 | 16, 30, 28 | 37 | 28 | +9 |
| word | 57, 72, 88 | 25, 41, 38 | 72 | 38 | +34 |
| rowsIn | null x3 | null x3 | - | - | - |
| netIn | 283, 246, 278 | 76, 89, 86 | 278 | 86 | +192 |
| netTake | 386, 274, 300 | 138, 161, 151 | 300 | 151 | +149 |
| built | 498, 372, 395 | 207, 252, 227 | 395 | 227 | +168 |
| answer | 515, 389, 408 | 228, 268, 251 | 408 | 251 | +157 |

Answer's work laps (worker ms):

| lap | m samples | L samples | m med | L med | m - L |
|---|---|---|---|---|---|
| queued | 25, 38.7, 37.7 | absent | 37.7 | - | +37.7 |
| behind:* | 0.2 (one sample, "its own ground and masks") | absent | ~0 | - | ~0 |
| forced:* | absent | absent | - | - | - |
| apply | 27.6, 31.4, 48.2 | 6.1, 4.8, 4.8 | 31.4 | 4.8 | +26.6 |
| patch | absent | absent | - | - | - |
| state | 37.9, 41.7, 45.0 | 5.9, 5.8, 7.6 | 41.7 | 5.9 | +35.8 |
| buffers | 141.5, 76.1, 77.9 | 16.9, 15.8, 11.5 | 77.9 | 15.8 | +62.1 |
| board | 3.1, 3.1, 3.0 | 31.2, 39.0, 38.3 | 3.1 | 38.3 | -35.2 |
| total | 320, 218, 247 | 116, 104, 107 | 247 | 107 | +140 |

n.* laps exist only on master (live's build does not report them). Master medians: lines.slots 47.5 (samples 100.2, 47.5, 45.5),
lines.loop 21.5 (21.5, 15.6, 22.8), lines.samples 2.7, stations.loop 2.7, rest.links 2.0, rest.pathTable 0.7, others under 2.
Live has no queued, behind, forced, n.*, sAhead, pSame wait fields. fromApply: master 54.5, live 27.
trips lap: master 58.8, 4.2, 3.4 (median 4.2); live 4.8, 5.6, 6.8 (median 5.6).

## Reading
- Largest master-minus-live median: netIn (+192 ms, 278 vs 86), i.e. the network reaches the page late. netIn - post - answer
  chain: the worker's answer is +157, so the gap is made before the page receives the net, in the worker.
- Inside the worker the biggest parts are buffers (+62), state (+36), queued (+38, waiting behind other work),
  apply (+27). Of the n.* breakdown, lines.slots (~48 median, 100 in sample 1) and lines.loop (~21) dominate.
- netTake -> built is 95 on master vs 76 on live (+19, small); netIn -> netTake +57 vs +65 (live slightly more).
  So the page leg after the net is not where the gap is. Board lap is the opposite way (live 38, master 3).

## Noise
- n=3 per build. Master undo 1 is an outlier (buffers 141, slots 100, trips 58.8, built 498).
- Master's first pass: those cores 10% busy before the game, 1 late chrome arrival; live: 33% busy before.
- Both runs: 1 page error, a 404 resource. No baseline line for the 9b8f226c ledger run (message only).
- The stop click before master's undo 1 had a long hold (apply 90, rows 31, queued 5.6 plus behind:question clickPath).

Benchmark runs: 2 edit_bench runs (about 2.2 and 2.0 minutes each).
