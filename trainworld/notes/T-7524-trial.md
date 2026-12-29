# T-7524 trial on nine held saves

**All 39 lines that lost a move still ran. Only six kept both their platform visits and a route within the held tolerances.** Trying R33 first cut the worst outward detour from 162.1 to 123.1 km. It built 14 pieces, four without a recorded user. Nothing was charged or saved.

## What was tried

On tree base `1ca4ca992`, I loaded each held save at its own level, through the Rust test loader and its frame conversion. I checked the file hashes against the held reference. All 612 pinned routes matched before either pass. The 615 running lines include game day 324 lines 48 and 132 and Polska line 29 without pins. None of those three lost a join.

I took the 253 node/single/wider triples from the original [screen](T-7524.md). At each node I read the actual joins in both directions with `joined_at`. A through slot joins a further piece of at least two tracks across the node, irrespective of allowed train direction. The lists below give node/wider piece, with zero-based slots looking from end A to B. On 148 four-track pairs only slots 1 and 2 continue. I left joins to ending slots alone.

I kept a joined rail meeting the single within 0.5 m. Where none met, I preferred a rail used by its lines, then the closest. Ties within each group went to a used rail, smaller gap, then lower slot. If none was used I kept the closest joined rail. I read both runs, including mirrored returns, by actual path track key. The old screen inferred joins and slot use from reachability and repeated drawing offsets. It cannot distinguish coincident rails. For example, Helsinki day 105 singles 529 and 531 each had only slot 0 joined on piece 780. Neither had a second join to remove.

The 343 drawn leads are a different count from the stored joins. Of 253 pairs, 103 had no joined rail meeting the single. Removing **every** other through join took 562 stored joins from 238 pairs, including joins with no separate visible diagonal. At 58 pairs at least one removed join carried a route. The other 180 changed pairs lost only unused joins. Both passes applied the same removals together per save and checked the remaining joins. No fallback was applied. The five examples below describe a whole-save trial, so an individual join need not explain the entire change.

- **Reroute first** applied the connection edits through `apply_rerouted`, then tried built crossovers for lines still disconnected. All had found a route.
- **R33 first** sketched the connection edits, passed the severed lines in ID order to `relay_broken` with built crossovers, undid the sketch and committed the combined operations through `apply_rerouted`. This follows the station edit order. Both passes rebuilt service after edits. Stops and waypoints were left to the existing router.

## Reading the tables

Each line counts once per save. Affected means it used a removed join. All 39 affected lines were on four-track rows. The second drawing count includes tiny sampling differences after track splits. The extra 30 lines in that count stayed within the route tolerances and their outward lengths changed by less than 0.001 m. The longest outward increase uses service length. The two-direction estimate uses the sampled drawing and the held save’s scale, so it can differ from service length.

I used `held-saves.mjs`’s `compare` for routes only. It checks stop count, outward length within 1 m and both runs in both directions for over 100 m of drawing more than 8 m away. A line can exceed these limits while still running. A break means loss of valid service, failure of the route check in the sim or losing built status. No line broke.

Stop lists compare saved stops and return service stops. Platform visits compare run, stop node and service platform ID at each stop within the loaded network. IDs are local to the load. These are service observations, not a count of rebuilt platforms. The same 26 lines changed visits in both orders, with 49 visits differing reroute first and 47 R33 first. Round-trip time includes waits and delay. Time counts a difference above 0.0000001 minute in any service row. Rounded minutes compare each row rounded to the nearest minute before and after. Changes on other lines include network effects. Signed differences below are rounded to two decimal places.

Construction value is the net increase in built network value in millions of US dollars after the join sketch. It includes junction effects. The player pays zero. In game day 324, pieces 4719 and 4731 each serve several lines. Pieces 4735, 4739, 4745 and 4746 have no users in `crossover_users`. The last two share endpoints 5719 and 5720 near node 4190. The 14 built pieces therefore give ten used pieces and 13 line uses.

## Total

| Measure | Reroute first | R33 first |
|---|---:|---:|
| Running lines / pinned | 615 / 612 | 615 / 612 |
| 2 tracks, pairs / joins removed / lines losing a join | 17 / 2 / 0 | 17 / 2 / 0 |
| 4 tracks, pairs / joins removed / lines losing a join | 236 / 560 / 39 | 236 / 560 / 39 |
| Lines rerouted / lines with any drawing change | 39 / 39 | 39 / 69 |
| Affected running without / with new crossovers | 39 / 0 | 26 / 13 |
| New crossover pieces / construction value ($M) | 0 / 0 | 14 / 472.17925 |
| Pieces used × affected lines | none | 1 × 13 |
| Lines left without a route | 0 | 0 |
| Longest outward increase, km | 162.067 (L24) | 123.089 (L55) |
| Largest increase on either drawn run, km (approx.) | 163.919 (L24) | 123.009 (L55) |
| Outside held route pins | 22 | 22 |
| Changed stop lists / platform visits | 0 / 26 | 0 / 26 |
| Changed time / rounded minutes | 174 / 80 | 174 / 64 |
| Affected with changed platform visits / time / rounded minutes | 26 / 39 / 30 | 26 / 39 / 23 |

2 tracks, through slots 0, 1 (17 pairs).

4 tracks, through slots 0, 1, 2, 3 (88 pairs).

4 tracks, through slots 1, 2 (148 pairs).

## trainsworld-game-day-324.save

| Measure | Reroute first | R33 first |
|---|---:|---:|
| Running lines / pinned | 164 / 162 | 164 / 162 |
| 2 tracks, pairs / joins removed / lines losing a join | 7 / 0 / 0 | 7 / 0 / 0 |
| 4 tracks, pairs / joins removed / lines losing a join | 221 / 521 / 35 | 221 / 521 / 35 |
| Lines rerouted / lines with any drawing change | 35 / 35 | 35 / 63 |
| Affected running without / with new crossovers | 35 / 0 | 23 / 12 |
| New crossover pieces / construction value ($M) | 0 / 0 | 13 / 407.99390 |
| Pieces used × affected lines | none | 1 × 12 |
| Lines left without a route | 0 | 0 |
| Longest outward increase, km | 162.067 (L24) | 54.842 (L153) |
| Largest increase on either drawn run, km (approx.) | 163.919 (L24) | 67.846 (L41) |
| Outside held route pins | 20 | 20 |
| Changed stop lists / platform visits | 0 / 23 | 0 / 23 |
| Changed time / rounded minutes | 151 / 68 | 151 / 57 |
| Affected with changed platform visits / time / rounded minutes | 23 / 35 / 26 | 23 / 35 / 20 |

2 tracks, through slots 0, 1 (7 pairs) at node/piece 2183/2406, 2185/2382, 2958/3385, 3101/3453.

4 tracks, through slots 0, 1, 2, 3 (79 pairs) at node/piece 22/0, 68/0, 134/109, 395/18, 520/522, 654/322, 656/429, 737/7, 795/4504, 984/837, 1017/774, 1194/246, 1329/981, 1439/1304, 1450/1098, 1481/1601, 1483/988, 1515/637, 1540/1510, 1547/955, 1582/1541, 1849/1864, 2082/2094, 2255/2315, 2273/564, 2283/1760, 2424/2385, 2426/2335, 2758/2136, 3003/1289, 3101/2713, 3126/3243, 3237/3238, 3258/3371, 3277/673, 3289/677, 3490/3195, 3821/4043, 4090/3103, 4132/4011.

4 tracks, through slots 1, 2 (142 pairs) at node/piece 127/4215, 131/88, 281/228, 379/220, 399/159, 406/431, 426/461, 436/510, 445/4383, 497/517, 538/579, 556/51, 567/103, 758/774, 793/4260, 970/1046, 982/637, 997/665, 1018/769, 1258/984, 1310/1000, 1312/777, 1348/912, 1448/925, 1462/933, 1497/4552, 1503/992, 1560/910, 1570/1263, 1584/1279, 1602/1271, 1625/574, 1891/1833, 1897/1894, 1953/1896, 2009/1857, 2036/1869, 2050/565, 2060/522, 2069/575, 2071/575, 2094/2066, 2170/566, 2183/2364, 2185/2309, 2257/2315, 2267/2380, 2271/564, 2281/1760, 2286/549, 2292/549, 2746/1911, 2748/1957, 2958/676, 2968/665, 3198/2906, 3253/3313, 3256/3313, 3260/3371, 3268/3485, 3270/3485, 3493/3774, 3497/793, 3546/1168, 3579/3269, 3586/3323, 3596/3324, 3900/4042, 3918/4042, 4053/4040, 4190/4039.

Lines losing a join — 3, 4, 6, 9, 16, 20, 22, 24, 32, 33, 35, 39, 41, 44, 54, 55, 56, 75, 76, 80, 85, 90, 91, 92, 104, 119, 121, 124, 128, 129, 143, 152, 153, 154, 163.

Outside pins after R33 first — 3, 4, 6, 9, 16, 24, 32, 35, 39, 41, 55, 56, 119, 121, 124, 129, 143, 153, 154, 163. Changed platform visits — 6, 9, 20, 24, 35, 41, 44, 54, 55, 56, 76, 80, 85, 91, 104, 119, 121, 128, 129, 152, 153, 154, 163.

R33 first, change in round-trip minutes by line (high / medium / low)

- L3  6.47 / 5.11 / 5.11
- L4  6.11 / 5.11 / 5.11
- L6  -0.60 / 0.10 / 0.10 with new pieces 4719
- L9  0.19 / 0.09 / 0.09 with new pieces 4719
- L16  -0.21 / 0.01 / 0.01 with new pieces 4722
- L20  -0.07 / 0.00 / 0.00
- L22  0.31 / 0.00 / 0.00
- L24  0.09 / 0.08 / 0.08 with new pieces 4725
- L32  -0.90 / -0.04 / 0.01
- L33  -0.44 / -0.05 / 0.00
- L35  4.31 / 0.31 / 0.32
- L39  -0.12 / 0.01 / 0.01
- L41  35.24 / 31.90 / 31.90
- L44  -0.81 / 0.00 / 0.00
- L54  -0.01 / 0.00 / 0.00
- L55  58.33 / 39.90 / 39.90
- L56  0.08 / 0.10 / 0.10 with new pieces 4728
- L75  0.16 / 0.00 / 0.00
- L76  -0.51 / 0.00 / 0.00
- L80  -0.02 / 0.00 / 0.00
- L85  0.12 / 0.00 / 0.00
- L90  0.01 / 0.00 / 0.00
- L91  0.13 / 0.00 / 0.00
- L92  0.20 / 0.00 / 0.00
- L104  0.05 / 0.00 / 0.00
- L119  -1.98 / 0.08 / 0.13 with new pieces 4731
- L121  -1.82 / 0.08 / 0.13 with new pieces 4731
- L124  52.71 / 34.96 / 34.91
- L128  0.07 / 0.00 / 0.00
- L129  -0.89 / 0.08 / 0.13 with new pieces 4731
- L143  0.40 / 0.03 / 0.03 with new pieces 4734
- L152  0.30 / 0.02 / 0.00
- L153  34.14 / 31.78 / 29.87 with new pieces 4738
- L154  0.92 / 1.05 / 1.00 with new pieces 4742
- L163  0.01 / 0.09 / 0.10 with new pieces 4749

## trainsworld-helsinki-day-105.save

| Measure | Reroute first | R33 first |
|---|---:|---:|
| Running lines / pinned | 42 / 42 | 42 / 42 |
| 2 tracks, pairs / joins removed / lines losing a join | 2 / 0 / 0 | 2 / 0 / 0 |
| Lines rerouted / lines with any drawing change | 0 / 0 | 0 / 0 |
| Affected running without / with new crossovers | 0 / 0 | 0 / 0 |
| New crossover pieces / construction value ($M) | 0 / 0 | 0 / 0 |
| Lines left without a route | 0 | 0 |
| Longest outward increase, km | 0 | 0 |
| Largest increase on either drawn run, km (approx.) | 0 | 0 |
| Outside held route pins | 0 | 0 |
| Changed stop lists / platform visits | 0 / 0 | 0 / 0 |
| Changed time / rounded minutes | 0 / 0 | 0 / 0 |
| Affected with changed platform visits / time / rounded minutes | 0 / 0 / 0 | 0 / 0 / 0 |

2 tracks, through slots 0, 1 (2 pairs) at node/piece 623/780.

## trainsworld-helsinki-day-106.save

| Measure | Reroute first | R33 first |
|---|---:|---:|
| Running lines / pinned | 44 / 44 | 44 / 44 |
| 2 tracks, pairs / joins removed / lines losing a join | 2 / 0 / 0 | 2 / 0 / 0 |
| Lines rerouted / lines with any drawing change | 0 / 0 | 0 / 0 |
| Affected running without / with new crossovers | 0 / 0 | 0 / 0 |
| New crossover pieces / construction value ($M) | 0 / 0 | 0 / 0 |
| Lines left without a route | 0 | 0 |
| Longest outward increase, km | 0 | 0 |
| Largest increase on either drawn run, km (approx.) | 0 | 0 |
| Outside held route pins | 0 | 0 |
| Changed stop lists / platform visits | 0 / 0 | 0 / 0 |
| Changed time / rounded minutes | 0 / 0 | 0 / 0 |
| Affected with changed platform visits / time / rounded minutes | 0 / 0 / 0 | 0 / 0 / 0 |

2 tracks, through slots 0, 1 (2 pairs) at node/piece 623/780.

## trainsworld-helsinki-day-107.save

| Measure | Reroute first | R33 first |
|---|---:|---:|
| Running lines / pinned | 48 / 48 | 48 / 48 |
| 2 tracks, pairs / joins removed / lines losing a join | 2 / 0 / 0 | 2 / 0 / 0 |
| Lines rerouted / lines with any drawing change | 0 / 0 | 0 / 0 |
| Affected running without / with new crossovers | 0 / 0 | 0 / 0 |
| New crossover pieces / construction value ($M) | 0 / 0 | 0 / 0 |
| Lines left without a route | 0 | 0 |
| Longest outward increase, km | 0 | 0 |
| Largest increase on either drawn run, km (approx.) | 0 | 0 |
| Outside held route pins | 0 | 0 |
| Changed stop lists / platform visits | 0 / 0 | 0 / 0 |
| Changed time / rounded minutes | 0 / 0 | 0 / 0 |
| Affected with changed platform visits / time / rounded minutes | 0 / 0 / 0 | 0 / 0 / 0 |

2 tracks, through slots 0, 1 (2 pairs) at node/piece 623/780.

## trainsworld-helsinki-day-99.save

| Measure | Reroute first | R33 first |
|---|---:|---:|
| Running lines / pinned | 41 / 41 | 41 / 41 |
| 2 tracks, pairs / joins removed / lines losing a join | 2 / 0 / 0 | 2 / 0 / 0 |
| Lines rerouted / lines with any drawing change | 0 / 0 | 0 / 0 |
| Affected running without / with new crossovers | 0 / 0 | 0 / 0 |
| New crossover pieces / construction value ($M) | 0 / 0 | 0 / 0 |
| Lines left without a route | 0 | 0 |
| Longest outward increase, km | 0 | 0 |
| Largest increase on either drawn run, km (approx.) | 0 | 0 |
| Outside held route pins | 0 | 0 |
| Changed stop lists / platform visits | 0 / 0 | 0 / 0 |
| Changed time / rounded minutes | 0 / 0 | 0 / 0 |
| Affected with changed platform visits / time / rounded minutes | 0 / 0 / 0 | 0 / 0 / 0 |

2 tracks, through slots 0, 1 (2 pairs) at node/piece 623/781.

## trainsworld-new-york-boblovespi-day-506.save

| Measure | Reroute first | R33 first |
|---|---:|---:|
| Running lines / pinned | 90 / 90 | 90 / 90 |
| 2 tracks, pairs / joins removed / lines losing a join | 1 / 1 / 0 | 1 / 1 / 0 |
| Lines rerouted / lines with any drawing change | 0 / 0 | 0 / 0 |
| Affected running without / with new crossovers | 0 / 0 | 0 / 0 |
| New crossover pieces / construction value ($M) | 0 / 0 | 0 / 0 |
| Lines left without a route | 0 | 0 |
| Longest outward increase, km | 0 | 0 |
| Largest increase on either drawn run, km (approx.) | 0 | 0 |
| Outside held route pins | 0 | 0 |
| Changed stop lists / platform visits | 0 / 0 | 0 / 0 |
| Changed time / rounded minutes | 0 / 0 | 0 / 0 |
| Affected with changed platform visits / time / rounded minutes | 0 / 0 / 0 | 0 / 0 / 0 |

2 tracks, through slots 0, 1 (1 pair) at node/piece 4881/4089.

## trainsworld-new-york-boblovespi-day-511.save

| Measure | Reroute first | R33 first |
|---|---:|---:|
| Running lines / pinned | 92 / 92 | 92 / 92 |
| 2 tracks, pairs / joins removed / lines losing a join | 1 / 1 / 0 | 1 / 1 / 0 |
| Lines rerouted / lines with any drawing change | 0 / 0 | 0 / 0 |
| Affected running without / with new crossovers | 0 / 0 | 0 / 0 |
| New crossover pieces / construction value ($M) | 0 / 0 | 0 / 0 |
| Lines left without a route | 0 | 0 |
| Longest outward increase, km | 0 | 0 |
| Largest increase on either drawn run, km (approx.) | 0 | 0 |
| Outside held route pins | 0 | 0 |
| Changed stop lists / platform visits | 0 / 0 | 0 / 0 |
| Changed time / rounded minutes | 0 / 0 | 0 / 0 |
| Affected with changed platform visits / time / rounded minutes | 0 / 0 / 0 | 0 / 0 / 0 |

2 tracks, through slots 0, 1 (1 pair) at node/piece 4881/4089.

## trainsworld-polska-day-15922.save

| Measure | Reroute first | R33 first |
|---|---:|---:|
| Running lines / pinned | 69 / 68 | 69 / 68 |
| 4 tracks, pairs / joins removed / lines losing a join | 1 / 3 / 1 | 1 / 3 / 1 |
| Lines rerouted / lines with any drawing change | 1 / 1 | 1 / 1 |
| Affected running without / with new crossovers | 1 / 0 | 1 / 0 |
| New crossover pieces / construction value ($M) | 0 / 0 | 0 / 0 |
| Lines left without a route | 0 | 0 |
| Longest outward increase, km | 123.089 (L55) | 123.089 (L55) |
| Largest increase on either drawn run, km (approx.) | 123.009 (L55) | 123.009 (L55) |
| Outside held route pins | 1 | 1 |
| Changed stop lists / platform visits | 0 / 1 | 0 / 1 |
| Changed time / rounded minutes | 10 / 3 | 10 / 3 |
| Affected with changed platform visits / time / rounded minutes | 1 / 1 / 1 | 1 / 1 / 1 |

4 tracks, through slots 0, 1, 2, 3 (1 pair) at node/piece 1245/1259.

Lines losing a join — 55.

Outside pins after R33 first — 55. Changed platform visits — 55.

R33 first, change in round-trip minutes by line (high / medium / low)

- L55  76.18 / 66.82 / 61.04

## trainsworld-world-sandbox-day-73.save

| Measure | Reroute first | R33 first |
|---|---:|---:|
| Running lines / pinned | 25 / 25 | 25 / 25 |
| 4 tracks, pairs / joins removed / lines losing a join | 14 / 36 / 3 | 14 / 36 / 3 |
| Lines rerouted / lines with any drawing change | 3 / 3 | 3 / 5 |
| Affected running without / with new crossovers | 3 / 0 | 2 / 1 |
| New crossover pieces / construction value ($M) | 0 / 0 | 1 / 64.18535 |
| Pieces used × affected lines | none | 1 × 1 |
| Lines left without a route | 0 | 0 |
| Longest outward increase, km | 1.728 (L4) | 0.166 (L4) |
| Largest increase on either drawn run, km (approx.) | 1.740 (L4) | 0.169 (L4) |
| Outside held route pins | 1 | 1 |
| Changed stop lists / platform visits | 0 / 2 | 0 / 2 |
| Changed time / rounded minutes | 13 / 9 | 13 / 4 |
| Affected with changed platform visits / time / rounded minutes | 2 / 3 / 3 | 2 / 3 / 2 |

4 tracks, through slots 1, 2 (6 pairs) at node/piece 161/31, 165/171, 446/20.

4 tracks, through slots 0, 1, 2, 3 (8 pairs) at node/piece 209/41, 220/21, 248/255, 369/390.

Lines losing a join — 4, 18, 25.

Outside pins after R33 first — 4. Changed platform visits — 4, 25.

R33 first, change in round-trip minutes by line (high / medium / low)

- L4  -2.45 / -0.86 / -1.30 with new pieces 319
- L18  0.46 / 0.39 / 0.45
- L25  0.13 / 0.12 / 0.19

## Five places to inspect

1. **New York boblovespi day 511, node 4881, single 4079 to double 4089.** Slot 0 meets the single. Slot 1 loses an unused join. No line changes.
2. **Game day 324, node 68, single 68 to piece 0.** All four slots continue. Keeping slot 2 costs lines 3 and 4 about 7.2 km outward each, even with R33 first.
3. **Game day 324, node 445, single 486 to piece 4383.** Only slots 1 and 2 continue. Line 24 uses crossover 4725 with R33 first. Its added outward distance falls from 162.067 km to 0.166 km. Both visits at node 377 change platform.
4. **Game day 324, node 4190, singles 4510 and 4511 to piece 4039.** Line 163 uses 4749. The two additional pieces 4745 and 4746 at the same pair of endpoints have no recorded users.
5. **Polska day 15922, node 1245, single 1258 to piece 1259.** All four continue. Keeping slot 1 leaves line 55 running without a new crossover, but it gains 123.089 km outward, changes platform at node 2405 and takes 76.18 extra minutes at high service.

## Which branch

On the narrow question of losing a route this is the **few** branch, with zero failures. For the promised same-platform conversion I recommend the **unused joins first** branch. R33 first changes platforms on 26 of 39 affected lines and misses 22 pins, with 33 lines in the union. It also leaves two unused pieces at one throat. A fallback triggered only by a stopped line would miss all of this. The track lead decides whether to convert the used joins.
