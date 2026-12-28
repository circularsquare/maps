VERDICT: simplest

1. Returning `None` in `one_side` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L799-L804)) when the single constructed platform's track has `laid_way` (`WAY_AB | WAY_BA`, [compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L400-L414)) is ~6 lines, reuses the existing single-track convention (`station_one` stays 1|2, `station_one_code` returns 2, all `by_track` readers already serve both ways), and adds no second model or old-save fallback.
   rule: A platform serves one direction only when every track it touches runs one way; exceptions: none.

2. edit time ok
   `one_side` adds one O(1) lookup (`slot_of` + `laid_way` on `k <= 16` tracks, no allocations or scans).

3. derived state: none
   `one_side` already derives from `node_platforms` and `edge_recs` on demand; reading `laid_way` shares the single source with `platform_one_way` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L221)).

4. visible: as asked
   Stopping both ways, dropping the "one way" note/half dot (`one_way_station`, [perdir.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/perdir.rs#L75-L91)), and showing the existing `"Shift click to stop both ways"` hint on saved one-way stops follow directly from `TASKS.md:457`. No new player text.

5. limits: ok
   No fixed speed/memory numbers; no penalty, rule or test limit loosened. R17 as kept is 14 words (<= 30); the fallback R17 (plan lines 55-56) is 25 words (<= 30) and notes it needs Anita's OK.

6. gaps: main risk (3 tracks between double track) is guaranteed from master's code and is not in Checks; one duplicate TS comment missed.
   - **Main risk traced on master:** `fan_pairs` ([conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L36-L61)) emits 3 pairs between a 3-track piece and a 2-track piece, so the two-way middle track joins **only one** of the two one-way rails at each double-track end. With `one_side` returning `None`, `anchor_serves` ([perdir.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/perdir.rs#L115-L117)) is true both ways, so `way_limited` ([perdir.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/perdir.rs#L63-L71)) and `one_way_station` become `false`.
     - **On a saved line's next edit** (where the middle stop was auto-split one-way on master, so `s.one == false`): no stop is lost and there is no refusal. Instead, `autofill_in` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L796-L802)) sees `!s.one && !way_limited` and adds the stop to **both** runs. `lay_input` runs with `MidRun::Lay` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L110-L129) -> `Candidates::default()`, `MidPieces::Anywhere`), and `build_cands(..., turn=false)` ([propose.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/propose.rs#L298-L355)) proposes mid-line crossovers on the 3-track piece to reach and leave the middle track. If room fits (and auto-crossovers are on), the edit **lays up to two crossovers** (charging on a built line); if not, the line **commits broken / unrouted**.
     - That means the plan's own stop rule (lines 51-52) **will fire** on 3 tracks between double track, yet Checks (lines 42-47) does not include that shape. Fix before launch: either decide now whether laying crossovers / breaking on 3-between-2 is acceptable (drop that stop rule) or take the fallback now (ask Anita to approve the reworded R17 instead of running a worker to rediscover it); or, if keeping the stop rule, add the 3-between-2 case to Checks.
   - **Readers verified:** all 21 `one_side(` callers in `sim/src/track/` (`stations.rs:824,845`, `validate.rs:711`, `perdir.rs:64,131,174,257`, `platgoal.rs:72,95`, `runs.rs:109,657,1085`, `migrate_runs.rs:242,258`, `service/build.rs:127`, `wasm/flip.rs:29`, `wasm/lines.rs:1801`, `wasm/onetrack.rs:66,97,130,225,259`) and all app readers of `one`/`oneHeading` (`stateRowsParts.ts:584`, `upgradeEligibility.ts:30,32`, `terminalBays.ts:22,125,177`) match the plan. Minor omission: [protocolState.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/protocolState.ts#L245) has the same `one?: 1 | 2` comment as [types.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/types.ts#L88) and should be updated with it.
   - **Commands, tests, budget:** all `python trainworld/tools/agent_cargo.py test ...` commands are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L140) and fit budget row "Trip figures, sim" ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L120)). R17 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L89)) currently names 3 tests (< 5), so adding the new test in `wasm/bundle_ways_tests.rs` raises no unnamed track tests.

## Goals

- No goal tag on T-7134 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L456)).
- goals: none further away
  No new refusal or rollback (Track 4, 9); saved lines keep their stored runs on load (Saves 1); player-set one-way stops (`s.one`) stay one-way (Track 6).

CHECK: PASS WITH FIXES
