# T-6253: why the one big passing edit ends with 83 broken lines, not master's 79 (read-only, 2026-12-12)

Baseline first: master also lays every station's passing tracks (T-6243-plan.md: all 559 kept one at a time, 565 of 565 by platform count). So both runs end with the same stations laid. What differs is one edit against 559, and master's port-side corruption (fixed by plan 2).

## 1. Why lines master mends are now left broken
- The batch guard is lenient. `ran` and `broken` in `lay_old_passing` (passing.rs:444, 455) call `check_line` while `cycle_lenient` is still on (saves.rs:162; `mend_old_cycles` turns it off at mend.rs:65). The lenient check skips only the open-line test that the two runs join into one cycle (validate.rs:426). So "the edit broke no line" means every run still passes, while run 0 and run 1 may no longer meet. Master's `lay_one_passing` has the same lenient guard (passing.rs:518).
- Mending is not skipped by any rule. `m` (mend.rs:70) is the lines that ran leniently and fail the strict check, plus open loops and old-link lines. `mend_one` keeps a line only if all of these hold: it lays a crossover, no spread is refused, the line passes strict, its runs join, and every line already valid on the new pieces still passes (mend.rs:126-130). Lines are mended in id order, and a crossover kept for one line is existing track for the next. `lay_line`'s cycle search has no budget of its own. It inherits the cycle search's state cap, and on master 58 of the 79 broken lines already had every start starved during mending (T-6253.md, korea.log).
- The new state that mend starts from. One `apply_rerouted` reroutes each touched line once against all 559 changes, and `outer_plat_ops` picks outer platforms once, from runs as they stood before the edit. Master rerouted each line once per station on it, each time from the path the last edit left. Stored paths, returns and platform picks therefore differ before the mend. The mend is order-dependent and search-capped, so individual lines flip both ways: 6 fixed, 10 broken, net +4. Fix-run `m` is 140 lines against master's 147.
- 77 and 83 passed the strict check after master's passing step (never in its `m`). Most likely the one edit left their runs unjoined (strict NoWayBack, lenient Ok). They entered `m`, and mend found no closing crossover. Less likely: the `reload_as_saved` after the mend broke them. Not proven: r-41bcf422 printed no `m`, mended or stopped list.

## 2. Is landing plan 2 alone worse for a player?
- By count, slightly: 83 lines stopped against 79 (+4 of about 161). A different 6 now run.
- On balance, no. Master takes 1373 s on this save, which is a stall a player gives up on. The fix takes 293 s. Live v0.4.7.2 has neither step, so neither result is released. Plan 2 is also a correct invariant fix in its own right: a refused raw edit gives each end back its side and rank, which matters for any refused edit in play, and the old load order masked it. Line 93's I1 panic (T-6270) only fires at test-build drop.
- Recommendation: land plan 2 now, leave T-6253 open with only the broken-line part left, and publish nothing on the strength of it (T-6243 still gates).

## 3. Next step: one probe, then one landing
- Probe (prints only, one Korea load on each of master and this tree). For lines 21, 34, 35, 64, 66, 75, 77, 83, 91, 99, 115, 117, 129, 131, 138, 156, print:
  - the lenient and strict `check_line` issue just before and just after `lay_old_passing`;
  - whether the line is in `m`;
  - for `mend_one`, the first keep clause that fails (nothing sketched, refused spread, own issue, runs not joined, or which valid line it broke);
  - whether that line's cycle search hit the cap.
- If mostly capped searches: the fix is the search's lower bound. T-6253's Context already names it as the shared fix, and it belongs in T-6252 (or T-6243). T-6253 then needs nothing more.
- If mostly NoWayBack left by the batch: the one-landing fix in T-6253 is the guard rule "each line that ran keeps the standing it had". A line strict-valid before must stay strict-valid. A lenient-only line must stay lenient-valid (passing.rs:444/455; strict = check with `cycle_lenient` off for that call). On this save that probably refuses the single edit and falls to T-6243's halving. In that case, restate T-6253's goal as "few edits, no more broken lines than master": one edit with none broken is not reachable while about 79 lines need a capped mend anyway.
