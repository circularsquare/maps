VERDICT: simplest
One production file ([ribbonSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts)) and per-call memos inside `context` (alongside existing `places`/`groups`/`walks`), skipping dead packing work (`contacts`, per-member `bends`, `members` sign lookup) when `read.pack` is false and gating part-place memoization and flat-chain skipping on step 0 counts. Bigger cuts (saving slots, drawing before slots, one value per ribbon stretch) either add derived save state or change what is drawn.

2. edit time ok
All new memos live inside `context` ([ribbonSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L270-L444)) for a single `ribbonSlots` call, which on edits only runs `lineSlots` for `redo` lines ([ribbonSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L159-L167)). Whole-sample `places` and `groups` caches stay intact, and step 4's flat check reads only the chain's own `spans[k]`, `fixed[k]`, and two pins.

3. derived state: none
Nothing is added to `SlotState` ([ribbonSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L68-L78)); every memo is discarded when `ribbonSlots` returns, and `?patch=check` ([ribbonSlots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L170-L175)) checks against a fresh `context`.

4. visible: as asked
Byte-identical posted state (packing off and on), no visual or text change, only a small load speedup on first map.

4b. limits: step 0's early-stop rule at [T-6269-L6-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6269-L6-plan.md#L59-L60) uses a fixed speed number (`under 60 ms on NYC`) instead of a share of step 0's master `lines.slots` in the same session.
- **Fix:** replace `under 60 ms on NYC` with a relative threshold against step 0's master `lines.slots` (e.g. `under 3% of lines.slots on NYC`), matching step 4's `5% of lines.slots`.
- Post-edit stop rules ([T-6269-L6-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6269-L6-plan.md#L77-L79)) properly compare against step 0's master runs in the same session, and no penalty, rule, or test limit is removed.

5. gaps: none
- Verified by search against master: every reader in the plan's table matches (`contacts` at [ribbonSlots.ts:358,384-385,399](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L358-L399); `bends` at [ribbonSlots.ts:359,365,391,791,819-820,900](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L359-L391); `members` sign at [ribbonSlots.ts:317-318](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L317-L318) and `ribbonAt`/`put` hit guarantee at [lineBands.ts:1023-1027,1091-1099](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineBands.ts#L1023-L1099); `valAt` alone fallback at [ribbonSlots.ts:411](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L411); flat-chain rows test at [ribbonSlots.ts:764-765](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.ts#L764-L765); only production caller [networkLines.ts:1113](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1113)).
- Fixtures (`resaved-nyc.save`, `resaved-tokyo.save` under `artifacts/trainworld/scratch/bench6269c/`), [laps.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t6751/laps.mjs), [t4153-net.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4153-net.mjs), and [ribbonSlots.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ribbonSlots.test.ts) (runs via `vite-node` with `DEV=true`, packing on) all exist and cover both packing on and off. No new mode/setting or edit-pricing step is added.

6. goal P2 still untrue: NYC first map remains ~1.5-2.4 s above the 20% v0.4.7 target after this ~0.1-0.25 s cut, and Tokyo/Belgrade loads, NYC trip calculation, and editing are untouched; held by T-6269, T-6260, T-6596, T-6311, T-6275, T-6603, T-6595.
goals: none further away
Output is byte-identical (L1-L4 unchanged), track and demand are untouched (T1-T9, D1-D5 unchanged), and load time/allocations only improve (P1-P3).

CHECK: PASS WITH FIXES
