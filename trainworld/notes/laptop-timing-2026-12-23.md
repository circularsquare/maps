# Laptop timing 2026-12-23: master d6a70b92d against v0474-t6758, New York, Cores on Auto

Anita's laptop (i7-13620H, Intel UHD graphics, on mains, locked, none of her programs open), 07:53 to 09:14. Save T-007-real-nyc (a converted 0.4 save).
Master is the dist 8800 served from 06:55 (build my02qhfn), opened with `?published=1` (old line drawing). v0474 ignores that flag.
Five pairs, the starting build alternating, Chrome on 4 fast processors (0x154). Auto started 2 solving workers in both builds.
(How to run one now: docs/orchestrator/publish.md "The full speed test". What follows is how this one was run.)
Command there: `perf_bench.mjs compare <a> <b> --saves nyc --runs 1 --edit-trips --no-core-ledger --workers auto --query published=1`, one connection a pair.
Record: `artifacts/trainworld/perfbench/laptop/2026-12-231414-fast-auto/compare.json` (base = v0474, head = master, whichever ran first).

Range is highest minus lowest as a percent of the middle value. p is an exact rearrangement test on the means, 5 against 5 (0.008 is the least it can be).
"first map" is the bench's name: the lines are in. "track shown" is what DECISIONS.md 12-17 calls the first map.

| measure | v0474 middle (low-high, range) | master middle (low-high, range) | master against v0474 | chance p |
|---|---|---|---|---|
| track shown s | 7.6 (7.2-7.8, 8%) | 10.7 (10.2-11.8, 15%) | +41% (+3.1) | 0.008 |
| first map s | 7.6 (7.2-7.8, 8%) | 18.9 (18.6-19.8, 6%) | +149% (+11.3) | 0.008 |
| trips calculated s | 95.6 (95.3-96, 1%) | 163.8 (162.4-164.4, 1%) | +71% (+68.2) | 0.008 |
| edit shows s | 0.5 (0.5-0.5, 0%) | 1.3 (1.2-1.7, 38%) | +160% (+0.8) | 0.008 |
| trips after edit s | 87.3 (87.1-87.6, 1%) | 110.0 (67.2-118.5, 47%) | +26% (+22.7) | 0.048 |
| CPU load s | 230.8 (228.4-232.4, 2%) | 281.8 (279.7-282.1, 1%) | +22% (+51.0) | 0.008 |
| CPU edit s | 174.3 (171.7-179.5, 4%) | 201.6 (190.4-206.4, 8%) | +16% (+27.3) | 0.008 |
| tab peak MB | 1702.0 (1646-1778, 8%) | 2272.0 (2177-2354, 8%) | +33% (+570.0) | 0.008 |
| Chrome peak MB | 1960.0 (1878-2010, 7%) | 2706.0 (2613-2785, 6%) | +38% (+746.0) | 0.008 |
| settled MB | 1442.0 (1437-1444, 0%) | 1893.0 (1888-1898, 1%) | +31% (+451.0) | 0.008 |
| settled tab MB | 1198.0 (1194-1201, 1%) | 1462.0 (1456-1466, 1%) | +22% (+264.0) | 0.008 |
| settled gpu MB | 179.0 (179-179, 0%) | 366.0 (365-367, 1%) | +104% (+187.0) | 0.008 |

| build | run | track | first map | trips | edit shows | edit trips | CPU load | busiest threads, load | busiest threads, edit | tab peak | settled | data MB | solves | markets | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v0474 | 1 | 7.3 | 7.3 | 95.3 | 0.5 | 87.3 | 228.4 | 90.5/72.9/8.7 | 85.6/67.8/6.8 | 1702 | 1440 | 49 | 2 | 0 | 0 |
| v0474 | 2 | 7.6 | 7.6 | 95.6 | 0.5 | 87.6 | 230.8 | 90.9/73.5/8.4 | 85.4/67.6/8.5 | 1688 | 1444 | 49 | 2 | 0 | 0 |
| v0474 | 3 | 7.6 | 7.6 | 95.6 | 0.5 | 87.2 | 229.4 | 91.1/73.2/8.5 | 85.4/67/7.5 | 1778 | 1442 | 49 | 2 | 0 | 0 |
| v0474 | 4 | 7.8 | 7.8 | 96 | 0.5 | 87.4 | 231.8 | 91.1/73/8.7 | 86.1/67.8/9.3 | 1646 | 1442 | 49 | 2 | 0 | 0 |
| v0474 | 5 | 7.2 | 7.2 | 95.4 | 0.5 | 87.1 | 232.4 | 91.3/73.2/9.1 | 85.2/67.4/7.5 | 1733 | 1437 | 49 | 2 | 0 | 0 |
| master | 1 | 10.2 | 18.6 | 162.4 | 1.3 | 109.1 | 279.7 | 141.7/57.5/20.5 | 60.9/60.9/32.6 | 2272 | 1893 | 51.4 | 1 | 9 | 0 |
| master | 2 | 11.6 | 19.8 | 164.4 | 1.7 | 111.4 | 282.1 | 143.9/57.9/20.7 | 63.7/61/32.8 | 2296 | 1898 | 51.4 | 1 | 9 | 0 |
| master | 3 | 10.7 | 18.9 | 164.4 | 1.3 | 67.2 | 281.9 | 142.6/57.8/20.3 | 62/60.1/21.3 | 2186 | 1888 | 49.5 | 1 | 9 | 0 |
| master | 4 | 11.8 | 19.4 | 163.8 | 1.4 | 110 | 281.8 | 144/57.5/20.3 | 62/60.4/30.3 | 2177 | 1894 | 51.4 | 1 | 9 | 0 |
| master | 5 | 10.6 | 18.9 | 162.7 | 1.2 | 118.5 | 280.1 | 143/57.1/20.2 | 63.8/62.2/33.7 | 2354 | 1892 | 51.4 | 1 | 9 | 0 |
failed: {'base': 0, 'head': 0}

## The edit's calculation (96 St on the 1 removed right after the load's trips)

    pairs\pair1                  v0474  87.3 {'solves': 1, 'periodsSolved': 5, 'units': 5} [85.6, 67.8, 6.8, 6.3] {'bootMB': 44.4, 'allMB': 62.7, 'packsMB': 49, 'requests': 69}
    pairs\pair1                  master 109.1 {'solves': 1, 'periodsSolved': 8, 'units': 16} [60.9, 60.9, 32.6, 19.6] {'bootMB': 42.6, 'allMB': 65.7, 'packsMB': 51.4, 'requests': 82}
    pairs\pair2                  master 111.4 {'solves': 1, 'periodsSolved': 8, 'units': 16} [63.7, 61, 32.8, 20.5] {'bootMB': 42.6, 'allMB': 65.7, 'packsMB': 51.4, 'requests': 82}
    pairs\pair2                  v0474  87.6 {'solves': 1, 'periodsSolved': 5, 'units': 5} [85.4, 67.6, 8.5, 4.9] {'bootMB': 44.4, 'allMB': 62.7, 'packsMB': 49, 'requests': 69}
    pairs\pair3                  v0474  87.2 {'solves': 1, 'periodsSolved': 5, 'units': 5} [85.4, 67, 7.5, 4.3] {'bootMB': 44.4, 'allMB': 62.7, 'packsMB': 49, 'requests': 69}
    pairs\pair3                  master 67.2 {'solves': 1, 'periodsSolved': 5, 'units': 10} [62, 60.1, 21.3, 20.4] {'bootMB': 42.6, 'allMB': 63.8, 'packsMB': 49.5, 'requests': 79}
    pairs\pair4                  master 110 {'solves': 1, 'periodsSolved': 8, 'units': 16} [62, 60.4, 30.3, 20.2] {'bootMB': 42.6, 'allMB': 65.7, 'packsMB': 51.4, 'requests': 82}
    pairs\pair4                  v0474  87.4 {'solves': 1, 'periodsSolved': 5, 'units': 5} [86.1, 67.8, 9.3, 7.5] {'bootMB': 44.4, 'allMB': 62.7, 'packsMB': 49, 'requests': 69}
    pairs\pair5                  v0474  87.1 {'solves': 1, 'periodsSolved': 5, 'units': 5} [85.2, 67.4, 7.5, 5.7] {'bootMB': 44.4, 'allMB': 62.7, 'packsMB': 49, 'requests': 69}
    pairs\pair5                  master 118.5 {'solves': 2, 'periodsSolved': 0, 'units': 1} [63.8, 62.2, 33.7, 23.1] {'bootMB': 42.6, 'allMB': 65.7, 'packsMB': 51.4, 'requests': 82}

## What limits these figures

- **The two builds don't do the same work.** v0474 opens no market packs in today's data (0 markets against 9; 12,400,989 rail trips a day against 11,864,222), as notes/T-7259.md found. Its trip times lack that work.
- **New York is on one worker for this load.** On Auto a save with no recorded sizes keeps each city on one worker until a calculation has measured it (a-2026-12-06-10, option b; notes/T-5504.md). That fits master's busiest threads (143 and 57 s; v0474 91 and 73), but the record doesn't keep which worker held which city. It applies once per save.
- Seconds are for this laptop over ssh (page put together in software): compare the builds, not with this PC.

## Runs not counted

- A trial pair and one more pair: small cities' files (kgo, kte, bew) and outlines.json had not been sent. Master's loads were 162.2 and 163.7 s, its edits 66 and 67.3 s; v0474 95.5 and 95 s, 87.6 and 88 s.
- One pair stopped by me to send those files.
- A six-pair session (07:36) and five single pairs (08:06, 08:32, 08:47, 08:57, 09:03) ended when the ssh connection dropped; the laptop's Wi-Fi log shows reconnects around them. compare saves only at its end, so their finished runs are lost.
