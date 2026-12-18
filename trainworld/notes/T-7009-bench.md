# T-7009 bench (bench1, 2026-12-18)

Same run as notes/T-7012-bench.md: one bench_hold (-Cores 4), master (b-master-e27bec4) beside b-t7009 and others, her Asia and Leeds saves, first-zoom, zoom-in-out, pan-z10-clock, two runs each.

Owner "sums worker result": no frame over 50 ms on Asia in any scenario, on the tree or on master. The plan's figures for it (55-129 ms, T-6976's bench) came from runs where the sums answer landed during the scenario; in these runs it didn't stall on master either, so the gain can't be shown from this bench and nothing got worse. The only demand-worker message frames seen were solver results (53 ms once on t7009, 56 ms once on t6946, none on master), T-6946 plan 2's L5 owner, not this task's.

All owners, Asia, count/worst/sum (run1 | run2): first-zoom master 4/160/360 | 3/67/167, t7009 2/67/133 | 3/117/249; zoom-in-out master 1/67/67 | 1/67/67, t7009 1/67/67 | 1/83/83; pan-z10 master 3/150/317 | 2/167/233, t7009 3/167/283 | 2/167/234. Leeds quiet.

Verdict: the change is in (one kind of day per task, verified in the game run: figures identical, superholiday aliases kept); the frame it targets did not appear on master in this bench.
