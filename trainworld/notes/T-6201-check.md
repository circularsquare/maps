1.
VERDICT: simplest
A row per run would roughly double NYC's samples; keeping the app's fixed 2 m shift breaks at joints between plain doubles and spread tracks. One `(x, y, side)` row from the sim's lead-moved `Rail` removes the app's second copy (`sampleTrack`, `railOffAt`, `trackAt`, `laneShiftM`, `u_keep`, `passM`) while keeping `MIRROR` single-row sharing.

2. edit time ok
`spread_all` is cached ([drawn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/drawn.rs#L230)), `leads_at` only inspects the range's pieces' end nodes ([ends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L390-L395)), rails are built once per entry in the range, and capacity keeps `Derived::edges`.

3. derived state: none
No new derived state is introduced; the existing cached samples in [clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts) remain, synced through `Derived::rails` (sync gaps in item 5).

4. visible: as asked
Trains stay on their rail through turns past platforms, spread stations, and single-to-double leads; no new player text or unrequested visual changes.

4b. limits: ok
The stop rule compares tree against master in the same `edit_bench` and `perf_bench` run with no fixed speed/memory threshold; no penalty, rule, or test limit is relaxed ([t4075-on-track.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4075-on-track.mjs#L65-L77) tightens from 1 m skipping 30 m ends to 0.5 m on the run with side shift).

5. gaps:
- **Check hard (1) — cause verified:** [networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L780-L786) signs `railOffAt` by `sgn = rev ? -1 : 1` and [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L1410-L1418) linearly blends (`mix`) adjacent samples in `trackAt`, so opposite signs across a mid-run turn cross zero. Step 0 probe confirms on the day-121 Tallinn save first.
- **Check hard (2) — `MIRROR` with signed `side` verified:** [runrows.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/runrows.rs#L87) sets `MIRROR` only when `reverse_entry(a) == b` and `(!drawn_by_track(e) || path_key(a) == path_key(b))`. On a paired piece (`!drawn_by_track` with partner), both rails share `(x, y, th, k_at)` at chainage `s` ([drawn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/drawn.rs#L167-L172)), so `mid ± side` recovers both rails; everywhere else under `MIRROR`, both runs share the same track so `side = 0`.
- **Check hard (3) — `Derived::rails` sync gaps (must fix in T-6480):**
  1. **`note_moved` misses lines on `Derived::rails` neighbours:** [build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L890) iterates only over `rebuilt`, which comes from `lines_touched_with` ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1434-L1470)) reading `der.moved` and `der.edges`, not `der.rails`. A line running only on an end-node neighbour piece (where a `Lead` ramp sits, so it is in `der.rails` but not `der.moved`) is never passed to `note_moved`, leaving its kept samples stale. Either include `der.rails` in `lines_touched_with` or have `note_moved` also mark un-rebuilt lines whose `segs` touch `der.rails`.
  2. **Run-1 scan skipped when `der.edges` is empty:** [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1447) guards the run-1 `der.moved` scan with `if !der.edges.is_empty()`. An edit that only changes `t.spread_edges` (e.g. a node station spread with no recut or centre-line change) leaves `der.edges` empty and skips an exact line whose run 1 alone is on a spread piece or follower; guard on `!der.rails.is_empty()` (or `!der.moved.is_empty()`).
  3. **`merge_derived` omits `der.rails`:** [reroute.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L651-L675) is missing from the plan's Production files; it must merge `der.rails` with `der2.rails` or two-batch edits drop the second batch's moved rails. Also expand end-node neighbours in [derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L242-L268) from `edges` + `fresh` (not `fresh` alone) so a deleted piece in `edges` still notifies neighbours whose `Lead` disappeared.
- **Check hard (4) — T-6480 landing alone:** safe and backwards-compatible, provided [bends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/bends.rs#L33-L39) keeps the 2-number `bends`/`bends_in` working for `run_bends`/`run_bends_range` until T-6201 deletes them.
- **Missed app readers / Production files (T-6201):**
  1. [trainCull.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainCull.ts#L49-L56) reads `n.sampleBend` and indexes `n.bends` with stride 2 (`(start + q - 1) * 2`); changing `bends` to stride 3/4 breaks culling AABBs unless updated (missing from Readers table and Production files; plan wrote `pick.ts line blocks` instead).
  2. [bandConstants.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandConstants.ts#L435) (`bandShiftAt`) takes `off` and `share` from `sampleTrack`; add to Production files if simplified alongside `bandConstants.test.ts:147`.

CHECK: PASS WITH FIXES
