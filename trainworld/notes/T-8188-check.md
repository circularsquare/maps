VERDICT: simplest

1. **Simpler model & rule:** No simpler model exists: `Trip::end` is already per-trip from the sim (`service.rs:1507`), while `tripSeconds` (`meta` `M.z`) is per-profile (`wasm/kept.rs:500`), so clamping screen length to `min(tripSeconds, end - dep)` when `end` is given needs no new data or second model.
   - **Late trains:** for `end - dep <= L`, `len = end - dep`, so Trip 1 is drawn until `dep + len + lag = end + lag`, and `trainGuard.ts:988-996` sets Trip 2's lag to `lag`, starting Trip 2 at `end + lag` (and `trainFollow.ts:25` hands selection over at `end + lag`); for `end - dep > L`, `len = L`, unchanged from master. Every train is drawn once.
   - **No next trip (`t.next.is_none()`):** in [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L1379-L1389) and [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L1519-L1524), `for_floor` is `false` in `line_window_as`, so `ready_len == len` and `t.end >= t.draw + len`; `min(L, end - dep) == L`, unaffected.
   - **Eras (across an edit):** in [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L1418-L1433) and [eras.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/eras.rs#L352-L369), `t.draw` already includes the shift and `t.end` is floored at `from[i] >= ready[i]`, so `end - dep >= L` unless handed over early to `t_next.draw`, where stopping at `t_next.draw` is still right.
   - rule: a train's trip ends on screen when its next trip leaves, so it is never drawn twice at a line's end and a delay only carries its own lateness onto the next departure; exceptions: none.

2. edit time ok
   - Only O(1) arithmetic in draw/cull/guard/pick/follow; no sim or edit-path work added.

3. derived state: none
   - Screen length is computed on the fly from existing `meta` and `ends` buffers.

4. visible: as asked
   - Removes the duplicate train at line ends and stops the guard from inflating a 1 s delay up to 89 s on the next trip; no unasked UI or visual extras.

5. limits: ok
   - No fixed speed/memory stop rules, no penalties/refusals/test limits loosened, no `track-rules.md` rows changed.

6. gaps:
   - **Shader & `trainCull` sentinel `-1e9` (bug in plan item 2):** [rendererTrains.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererTrains.ts#L362), [trainCull.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainCull.ts#L216), [trainCull.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainCull.ts#L266), and [networkEval.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEval.test.ts#L205) / [L225](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEval.test.ts#L225) use `-1e9` (finite) when `ends` is absent. Naive `min(M.z, a_end - a_trip.y)` in [trainEval.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainEval.ts#L166) (and in `trainCull.ts:216` if the JS helper only checks `isFinite`) makes every trip without `ends` vanish and breaks `networkEval.test.ts`. Guard for the sentinel in GLSL (`a_end > -1e8 ? min(M.z, a_end - a_trip.y) : M.z`) and pass `-Infinity` (or guard `end > -1e8`) in `trainCull.ts:216`.
   - **Missed `tripAt` callers / parameter order:** Plan item 4 and `Production files` omit [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L1168) (`checkPrecision`), [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L1221) (`tw.tripAt`), [curvedTerminus.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/curvedTerminus.test.ts#L204), [networkEval.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEval.test.ts#L517) / [L525](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEval.test.ts#L525), and [t4153-net.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4153-net.mjs#L271). Append `lag = 0` as the last optional parameter of `tripAt` ([networkEval.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEval.ts#L231)) so these callers stay intact, or list and update all of them.
   - **Missed `tripSeconds` reader in `trainGuard.ts`:** `holdOnSingles` ([trainGuard.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L1456)) reads `tOut` from `singleSpan` ([trainGuard.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L1557-L1583)), which returns `tripSeconds` when a run ends on single track—the same over-long occupation bug the plan fixes in `span` ([trainGuard.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L1288)). Cap `tOut` at the trip's screen length in `holdOnSingles` too. (Other readers verified safe: `pick.ts:307` uses default `duration = Infinity` as a coarse pre-filter; `trainGuard.ts:884` is already gated by `tripDrawn`; `trainSound.ts:285-286` has `v = a = 0` once `tau >= arriveS`; `networkEval.ts:192`, `networkLines.ts:317`, `MareyChart.tsx`, `TrainStops.tsx`, `TrainTable.tsx`, `t4153-net.mjs:413` are profile/UI reads.)
   - **Test file, docs heading, done commands, budget & changelog:** No `trainGuard.test.ts` or `profiles.test.ts` exists on master; name [trainFollow.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainFollow.test.ts) or [networkEval.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEval.test.ts) and cite [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L2498) `"Trains on a running line"`. Add the `App logic` budget row, exact done commands (`npm run check --prefix trainworld/app`, `npm run test:ts --prefix trainworld/app ...`, `node trainworld/checks/gates.mjs --change fix`), the save names from [player-saves.json](file:///C:/Users/anita/projects/maps/trainworld/checks/player-saves.json) for the first step, and lowercase changelog text with an area from [changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L60) (`--area schematic --fix` or `--area track --fix`, `"fixed trains showing twice at the end of a line"`).

## Goals

- No goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L127-L128).
- goals: none further away

CHECK: PASS WITH FIXES
