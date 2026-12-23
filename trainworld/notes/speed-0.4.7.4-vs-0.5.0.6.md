# 0.5.0.6 against 0.4.7.4 on New York (12-23, one pair, 2 workers in both)

**Not like with like (found 12:13, by reading, not yet proven):** 0.4.7.4 very likely ran with a blank map. perf_bench blocks outside addresses, and builds before 13477921c (12-06, T-5402) fetch the map style from OpenFreeMap; without it neither the map nor the lines are drawn. So its graphics memory, page time and "lines shown" are too low, and perhaps its waits. Don't use the memory, page or lines rows. The double calculation finding stands. To fix: answer the old style address from our own file and check that both sides drew the map (T-7306).

Record: artifacts/trainworld/perfbench/compare-2026-12-23164208.json. Read by an Explore agent, nothing rerun.

- **Processor time while loading 181 -> 275 s (+94).** 55 s of it sits in threads outside the six busiest, workers that ended included. Very likely the city in view being calculated a second time beside the main load (notes/T-7305-diagnosis.md). T-7305 removed that on 12-21, after this beta's code. The page itself is +12 s. Don't quote +52% for 0.5.1: measure it.
- **Settled memory 1,732 -> 2,058 MB (+326).** Graphics process +237, unnamed tab memory +234, clock +34, trip workers -192. Graphics memory rose 273 -> 432 MB between two builds of about 12-08 (T-6192 calls it drawing) and is about 485 MB on master. No fix is on master, so 0.5.1 is probably about the same.
- **Trips after an edit 48 -> 67 s.** The two trip workers do the same total work (85 against 84 s) but split it 57/27, against 43/42 before. T-7265 changed the sharing on master: check with 2 workers.
- **An edit shows up 0.4 -> 1.0 s:** T-6596 (open).
- **Downloads 52.7 -> 77.3 MB:** about 13 MB is the whole world's outlines, fetched because a converted 0.4 save has no start city (fixed on master, T-7252); about 7.5 MB is probably New York fetched again for the second calculation.
- T-7259.md's "6% slower after an edit" is out of date: its 0.4.7.4 opened no markets.

**12:52, current code (tree t7552 on master of 12-23, 3 workers, one run):** one calculation at the load (the beta makes 2), 194 s of processor time against the beta's 286 to 297 with 3 workers the same morning (orch15/compare-same.log).
- Settled memory was 2,269 MB in this `run`, against 2,067 to 2,073 for the beta in `compare`. The two commands open different saves and settings, so this isn't a comparison, but the gap isn't explained: tonight's compare of 0.5.1 with 0.5.0.6 answers it. By `run` alone 0.5.0.5 read 2,313 to 2,385 and master 2,306 to 2,325.
- The processor times come from the two commands too, but the single calculation is counted, not timed: T-7305's fix shows.
