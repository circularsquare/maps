# T-7295 diagnosis 2: cross-piece folded crossover misses `lineSlots` candidate bucket

1. **Failed run's premise (disproved):** `notes/T-7295-plan.md` assumed two strokes on piece `449` missed each other across a `JOINT_M` (`0.5 m`) rounding bucket edge (`p449:10` vs `p449:11`) in `lineSlots` (`app/src/map/ribbonSlots.ts:616`). Astra's dump found only one live stroke on piece `449` (`k=92`).

2. **Observation (Warsaw day-382 save, `localExtras` packing on, `drawnJoinBreaks` reproduces `3.5983 px` at z12, Line 1 / id 4, `pieces 449 -> 449, run 0 (pair)`):**
   - `row[93]` (`piece=449`, `a=484, b=259, len=105.794m`, `from=5.050..105.794`, `dir=1`, `drawnBy=-1`): drawn by `SlotStroke k=92` (`e=449, w0=0.047732, w1=1, rev=true`). Its trailing end `x=185` is interior to piece `449` (`5.050 m` from node `484`), at `(2329281.327, -6838047.669)`, candidate key **`p449:10`**, joint size `1` (solo ribbon: `slot=0.0000, n=1, metres=0.0078, shift=0.001px`).
   - `row[94]` (`piece=449`, `from=0.000..5.050`, `dir=1`, `drawnBy=7`, `isPairXo=true`): folded into `LINE_PAIR` stroke `lr.strokes[7]` (`SlotStroke k=177`) whose **host piece is `791`** (`a=484, b=818, len=5.050m`, `from=0.000..5.050`, `dir=0`, paired with `row[107]` on `791`). Its `w1` end `x=355` is at node `818` `(2329281.337, -6838047.649)`, candidate key **`n818`** (joined only with `k=93` on piece `811`), ribbon `slot=0.3999, n=2, metres=-5.3439, shift=3.599px` (opposite axis `(-0.4772, -0.8788)` vs `(0.4772, 0.8788)`).
   - Quoted print output:
     - `k=92: piece=449 (a=484, b=259, len=105.794) w0=0.047732 w1=1.000000 rev=true end0(x=184): w=1.000000 key=n259 | end1(x=185): w=0.047732 key=p449:10`
     - `k=177: piece=791 (a=484, b=818, len=5.050) w0=0.000000 w1=1.000000 rev=false end0(x=354): w=0.000000 key=n484 | end1(x=355): w=1.000000 key=n818`
     - `Distance k=92 end1 <-> k=177 end1 (pair.pts): 0.0133 m (row[93] <-> row[94] pts: 0.0000 m)`
   - Even though `planOf` (`networkLines.ts:1212-1224`) already added `row[94]`'s endpoints onto `k=177` via `plan.rowEnds` (putting an exact `0.0000 m` match into `points[355]`), `candidates` (`ribbonSlots.ts:616-617, 642-647`) only compares ends sharing the same key, so `p449:10` and `n818` are never tested with `near`.

3. **Not the same fault as T-7292:** Plainly different. T-7292 is `"I5 parted rails"` (`2.00 m`, `HALF_GAP_M`) in `drawnEnd` (`drawnJoins.ts:50-69`). Here `"parted rails"` does not fire (`0.00 m`; `isPairCrossover(lr, q)` is `true`); the `3.60 px` gap is a packed-band slot jump (`0.001 px` vs `-3.599 px` at z12) from a missed joint in `lineSlots`.

4. **One owner & invariant:**
   - **Owner:** `lineSlots` in `trainworld/app/src/map/ribbonSlots.ts` (candidate grouping at lines `611-654`).
   - **Invariant:** Any two live stroke ends of one line whose `points[x]` and `points[y]` (including `rowEnds` of folded pair crossovers) lie within `JOINT_M` (`0.5 m`) must be tested by `near` and placed in the same joint, regardless of whether one end is keyed by a node (`n818`) and the other by an interior cut on a different piece (`p449:...`).

5. **What the revised plan should change:**
   - Replace the same-piece bucket-split fix (`p<piece>` key) with cross-key candidate matching in `lineSlots` (`ribbonSlots.ts:611-654`): e.g. replace `candidates` with a spatial grid over every point in `points[x]` (cell size `>= JOINT_M`, checking the 3x3 cell neighbourhood with `near`, union-finding across buckets so `near` is the sole join test and both cross-piece `rowEnds` and bucket-edge cuts are fixed in one rule). Once `x=185` (`k=92`), `x=355` (`k=177`), and `x=186` (`k=93`) share one 3-end joint, `lineSlots:665` pins all three to piece `791`'s ribbon (`K=2`) via `pinFor`.
   - Replace the planned `ribbonSlots.test.ts` test with a cross-piece fixture: a single-track stroke starting partway along piece B (`w0 > 0`) meeting a `LINE_PAIR` stroke on host piece A (`w1 = 1`, node end) carrying `rowEnds` from a folded crossover on piece B at that interior point; assert both ends land in one joint and match slot/metres within `TOL`.
