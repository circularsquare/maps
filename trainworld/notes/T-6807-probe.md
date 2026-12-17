# T-6807 Step 0 probe

Native test, `agent` profile (opt-level 1, no LTO; `--release` is refused for workers), `T-007-real-nyc.save`, line 1
(49 stops), auto crossovers on. `drop_stop(1, 0)` (end) and `drop_stop(1, 24)` (middle), each then `undo`, 3 rounds.
Scopes are nested (inclusive); ms are per call. Probe and scopes removed afterwards.

| per call | end r0 | end r1 | end r2 | end med | mid r0 | mid r1 | mid r2 | mid med |
|---|---|---|---|---|---|---|---|---|
| total ms | 125.7 | 101.0 | 140.8 | **125.7** | 115.1 | 125.8 | 119.9 | **119.9** |
| route cycles | 7 | 7 | 7 | 7 | 4 | 4 | 4 | 4 |
| proposals | 2 | 2 | 2 | 2 | 1 | 1 | 1 | 1 |
| quickest_runs | 58.9 | 27.4 | 25.9 | 27.4 | 87.3 | 96.3 | 79.4 | 87.3 |
| plan_removal_ops | 0.9 | 0.9 | 1.0 | 0.9 | 0.8 | 8.7 | 2.2 | 2.2 |
| base sketch | 5.3 | 5.0 | 5.6 | 5.3 | 6.5 | 5.4 | 6.7 | 6.5 |
| lay_line (whole) | 31.4 | 31.1 | 39.1 | 31.4 | 6.1 | 4.1 | 6.1 | 6.1 |
|  terminal_scissors | 0.7 | 0.7 | 0.8 | 0.7 | 0.8 | 0.8 | 0.8 | 0.8 |
|  existing_cycle (2 calls end, 1 mid) | 1.4 | 1.5 | 1.4 | 1.4 | 2.0 | 0.6 | 0.7 | 0.7 |
|  propose_cycle (2 calls end, 1 mid) | 5.1 | 5.3 | 7.5 | 5.3 | 3.2 | 2.5 | 4.4 | 3.2 |
|  lay_candidate (1 call, end only) | 18.1 | 17.9 | 22.4 | 18.1 | - | - | - | - |
|  write_cycle_runs | 6.0 | 5.7 | 6.8 | 6.0 | 0.1 | 0.1 | 0.1 | 0.1 |
| sketch_cleanup_turnbacks | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| unsketch_laid | 13.9 | 17.4 | 41.3 | 17.4 | 6.5 | 4.6 | 8.6 | 6.5 |
| final commit | 15.1 | 19.1 | 27.7 | 19.1 | 7.7 | 6.6 | 16.8 | 7.7 |
| all `w.sketch` (calls) | 10.4 (2) | 9.9 (2) | 11.5 (2) | 10.4 | 6.5 (1) | 5.4 (1) | 6.7 (1) | 6.5 |
| undo ms | 42.7 | 92.6 | 52.3 | 52.3 | 42.4 | 41.7 | 44.2 | 42.4 |

Edge count is 1647 before and after both drops (the crossover laid in the sketch is on an existing piece).

## Reading

- Native end minus middle: about +6 ms (126 vs 120). The browser gap on live-vs-master is 818 vs 239 ms.
- The end drop's turnback stage (lay_line 31 vs 6, unsketch_laid 17 vs 7, commit 19 vs 8) adds about 50 ms, but the
  middle drop spends about 60 ms more in `quickest_runs` (87 vs 27), which nets the two out. In the browser the
  `quickest_runs` difference may not hold, so the 50 ms is the figure to compare, not 6.
- Routes and proposals (A): route cycles 7 vs 4, proposals 2 vs 1; their scopes (existing_cycle + propose_cycle +
  terminal_scissors) are 7.4 ms vs 4.7 ms. A is under 3 ms of the extra: Fix A would save at most about 3 ms of 126.
- Sketches (B): all `w.sketch` calls are 10 ms in the whole end drop (2 calls). `lay_candidate` is 18 ms, but only
  a part of that is sketching: the rest is the placer (spot search and `plan_crossover_ex`). Fix B as written
  (fewer sketches) has at most about 5 ms to win.
- C: `unsketch_laid` (17 ms, up to 41) and the final commit (19 ms, up to 28) are the track-change commit, about 36
  ms against 14 for the middle drop.
- Noise: end totals ran 101-141 ms and `undo` 43-93 ms, so differences of 10 ms are inside the spread.

Rule outcome: the end drop's native extra (about 6 ms net, about 50 ms for the turnback stage alone) is under a quarter of
the browser gap (818 - 239 = 579 ms, a quarter is about 145 ms, native at 2-3x WASM about 190-290 ms, a quarter 50-70 ms
at best), and neither routes/proposals (A) nor sketches (B) dominates. Stop and report (C).

## Browser split (edit_bench --only order --steps, NYC, 3 runs, 4 held cores)

Master: dist m-a81b4d295, run `m-a81b4d295-a81b4d2958bfd67a700ba5ccb1ad823ebebd4f49+main-json@20261217140723-37788`.
Live 0.4.7.4: dist v0474-bench, run `v0474-bench-882d5358c72cd6ae8acb420c0cadf00bf5f7c4bc+main-json@20261217141019-9020`
(--compare master). Ledger headline: end drop network 865 -> 186 (-78%), middle drop 276 -> 172 (-38%).
Group panel drop, line 2 in the bench (49 stops). Medians of 3 samples, ms from the input. m = master, L = live.

| leg | end m | end L | end m-L | mid m | mid L | mid m-L |
|---|---|---|---|---|---|---|
| post | 0 | 0 | 0 | 0 | 0 | 0 |
| word | 90 | 14 | +76 | 95 | 13 | +82 |
| rowsIn | 139 | null | - | 115 | null | - |
| netIn | 770 | 77 | **+693** | 211 | 64 | +147 |
| netTake | 862 | 172 | +690 | 244 | 154 | +90 |
| built | 865 | 186 | +679 | 276 | 172 | +104 |
| answer | 155 | 215 | -60 | 125 | 168 | -43 |

Samples (1, 2, 3): end netIn m 770, 801, 715, L 179, 76, 77; end built m 881, 865, 792, L 311, 175, 186;
mid netIn m 208, 211, 240, L 64, 50, 76; mid built m 276, 271, 311, L 175, 151, 172.

Answer's work laps (worker ms), medians:

| lap | end m | end L | mid m | mid L |
|---|---|---|---|---|
| queued | 0.4 | absent | 0.3 | absent |
| behind:* | 0.6 (1 sample) | absent | 0.1 | absent |
| forced:*, patch | absent | absent | absent | absent |
| apply | 88.3 | 9.0 | 94.2 | 8.7 |
| state (stateMs[0]) | 42.7 | 19.6 | 15.9 | 17.3 |
| buffers (stateMs[1]) | 529.5 | 32.5 | 62.4 | 12.2 |
| board | 2.5 (tripsTiming) | 37.4 | 2.6 (tripsTiming) | 35.5 |
| total (work) | 138.4 | 204.6 | 114.9 | 113.8 |

Master's work block here has no `state`, `buffers` or `n.*` laps (only counts nEdges, nNodes, nLines); state and buffers
are read from `stateMs`, board from `tripsTiming.boardMs`. Counts for the end drop on master: nEdges 129-133,
nNodes 172 (1661 on the first), nLines 21 (109 on the first); middle drop: nEdges 0, nNodes 31-33, nLines 1. Live end
drop: nEdges 2, nLines 1.

## Reading

- Largest master-minus-live median: netIn on the end drop, +693 ms (770 vs 77). Master's answer is 155 ms but the net
  reaches the page 615 ms after it; the middle drop's net arrives 86 ms after its answer.
- That 615 ms is the `buffers` lap: 529.5 on the end drop against 62.4 on the middle drop (live 32.5 and 12.2).
  `apply` (the sim edit) is 88 on the end drop and 94 on the middle drop, so it matches the native probe: the sim is not
  where the end drop is slower than the middle drop. It is +80 over live for both drops.
- The end drop changes about 130 edges and touches 21 lines on master (0 edges, 1 line for the middle drop; live
  touches 2 edges). The extra is the buffer build for those, not routes, proposals or sketches.
- Compared with T-6804 (undo): the same legs grew (netIn, buffers, state, apply), but not `queued` (0.4 here against
  +38 there), and `buffers` is far larger here (+497 end drop against +62 in undo). Undo may share this cause where the
  undone edit changed many edges; a middle drop's +50 on buffers is the same effect at small size.
- Noise: n=3; master end totals 185/138/109, buffers 530/559/510 are tight. Master had 7 page errors (404), live 1.
  Master's cores were 10% busy before the game, live's 41%.

Benchmark runs: 2 edit_bench runs (about 2.8 and 2.4 minutes).

# Rewrite 5, Step 1 probe (tree t6807, DEV, NYC, one edit_bench run under bench_hold -Cores 4, 1 sample per edit)

Counters ran as `bandWork` fields (out in `stateTiming` as `bw.*`; a counter at 0 is not printed). Removed afterwards.

| count | end drop (dropStop index 0) | middle drop | endLineAt |
|---|---|---|---|
| (a) relChanged came / went / flipped | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| (b) edges `lows` adds beyond record's | 0 | 0 | 0 |
| (b2) edges the helper would add | 0 (relChanged empty) | 0 | 0 |
| (c) ribbonSlots dirty.size | 42 | 1 | 10 |
| (c) near.size | 105 | 6 | 14 |
| (c) lines redone | 14 | 2 | 2 |
| (c) lines whose slots came out different | 14 | 2 | 1 |
| (d) speeds loop: samePhasesOf failed | 108 (of 109 lines; w.speedsMade 106) | 0 | 0 |
| bw.whole (record's changed edges) | 12 | not printed | 9 |

Same sample, end drop: buffers 583 ms, n.lines.slots 330, n.lines.loop 80, n.lines.bands 102 (b.steady 67), n.speeds 40.

Reading: `relChanged` is empty on the end drop, so `lows` adds nothing and the plan's premise (a flipped pair rule widens
`ribbon.changed`) does not hold. The widening is in ribbonSlots: line 1's strokes changed (dirty 42 against 12 record
edges), the corridor walk grows it to 105 edges, 14 lines are redone and all 14 come out different (a real redraw).
Separately 108 of 109 lines fail `samePhasesOf` on the end drop (n.speeds 40 ms): the sim retimed nearly every line.
Run notes: 6 page errors incl. "pack.unreachable market:nyc" (harness). Typecheck passed with the counters.
