# T-6806 split: station built, NYC, 3 runs, 4 held cores, --steps

Master: dist m-a81b4d295, run id m-a81b4d295-a81b4d2958bfd67a700ba5ccb1ad823ebebd4f49+main-json@20261217150835-3160
Live 0.4.7.4: dist v0474-bench, run id v0474-bench-882d5358c72cd6ae8acb420c0cadf00bf5f7c4bc+main-json@20261217151122-34280 (--compare master)
Ledger headline: station built master 120 (p90 178), live 69 (p90 130): live is 42% lower (master 1.7x). Shows 15 vs 11.

Counted samples (station 1, 2, 3), ms from the click. m = master, L = live. The "b" stations are logged, not counted.

| leg | m samples | L samples |
|---|---|---|
| post | 9, 11, 8 | 10, 8, 7 |
| word | 23, 24, 20 | 31, 18, 17 |
| netIn | 154, 97, 107 | 112, 56, 55 |
| netTake | 169, 107, 115 | 126, 66, 62 |
| built | 178, 114, 120 | 130, 69, 65 |
| takeMs / setNetMs | 14/5, 10/5, 7/4 | 14/6, 9/5, 7/3 |
| stateMs [rows, net] | [8.5,44.8] [8.6,21.0] [8.0,19.6] | [6.0,41.2] [5.2,11.4] [4.4,8.2] |

Answer's work laps (worker ms): the station's answer carries only the apply-side laps on both builds.
- queued: m 0.4, 0.4, 0.4; live absent
- behind:its own ground and masks: m 0.1 (s1), absent (s2), 0.1 (s3); live absent
- apply: m 3.5, 3.0, 2.2; L 6.2, 5.8, 6.1
- patch: m 2.2, 1.6, 1.3; L 1.2, 0.8, 0.6
- state, buffers, board: absent on every station sample, both builds
- total: m 6.7, 5.1, 4.0; L 7.6, 6.8, 6.9

stateTiming.fromApply: absent on every station sample, both builds (it appears only on live's construct samples: 12.1, 9.8, 9.8,
and master's construct samples carry no state laps either). The station name's arrival (the stationName post) is not
recorded in the `--steps` output, so before or after the state began cannot be read from this run. The `stateMs` second
element is the only trace of the state's network build, and that is not a restart marker.

## Reading
- The plan's check (fromApply large on slow samples) cannot be evaluated: the field is missing on the station records.
  Not confirmed, not refuted. The dist builds are perf builds, and they omit the state laps for these samples.
- The 3x slowdown did not reproduce. Master medians 120 vs live 69 (1.7x). The plan's slow cluster (264-543 ms) did not
  show: master's slowest is 178 (station 1, the first, which is also live's slowest at 130).
- Where master's extra time sits: after the word and before netIn. word is equal (master 23, 24, 20 vs live 31, 18, 17); netIn
  is +42, +41, +52 higher on master; netIn to built is about the same (master 24, 17, 13 vs live 18, 13, 10). Master's
  net-build leg (word to netIn) is about 40-50 ms longer than live's on samples 2 and 3; sample 1 differs by +42.
- stateMs net element mirrors it: master 44.8, 21.0, 19.6 vs live 41.2, 11.4, 8.2: master's network build takes +3, +10, +11 ms more.
- Not the page: takeMs and setNetMs match.
- Master's own "b" second stations are quick (98, 109, 110), live's 75, 74, 83.

## Noise
- n=3 per build. Master 17% busy before, live 12%. Both: 1 page error, a 404 resource.
- Master's first run also had track piece 1 built at 191 and live's 314: the track-piece column is the other way round
  (master 169 vs live 300), so master is not slower across the board.

Benchmark runs: 2 edit_bench runs (about 2.6 and 2.5 minutes each).
