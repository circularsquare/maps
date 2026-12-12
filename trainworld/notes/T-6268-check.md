VERDICT: simplest
- Removing the 14 names from `perfOff`'s union in [perfFlags.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/perfFlags.ts#L93) makes the TypeScript check catch any leftover reader, and deleting `nearChunks` (plus `FocusPool`'s `withAux` — see gaps) removes the dead plumbing instead of leaving always-false parameters behind.

2. edit time ok
- Only always-false `perfOff(...)` branches and dead plumbing are deleted; no new scans, loops, or per-edit/preview work are added.

3. derived state: none
- No new state is introduced.

4. visible: as asked
- Without `?perfOff` in the URL, every removed condition already takes the remaining branch ([perfFlags.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/perfFlags.ts#L1-L2), [perfFlags.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/perfFlags.ts#L89-L93)).

4b. limits: ok
- No fixed speed or memory stop rules; no penalties, rules, or test limits are removed (every switch named by `checks/` — `cap`, `keepSlack`, `bandGap`, `noise`, `focus`, `bays`, `fareHold`, `split`, `reach`, `chunks` — is kept).

5. gaps: `FocusPool`'s `withAux` plumbing, 3 missed `?perfOff=` comments in `app/src/workers/`, and 1 misnamed function in Production files
- **`focusAux` dead plumbing (missed from readers/deletes):** [demandAside.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandAside.ts#L720) (`perfOff("focusAux")`) is the only caller that ever passed `true` to `FocusPool` ([demandAside.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandAside.ts#L454-L459) passes `false`). Deleting `focusAux` makes `withAux`, `auxAt`, and the `aux = i === n` init branch in [demandFocus.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandFocus.ts#L44-L54) dead (and `pool.auxAt` in [demandQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandQueries.ts#L295) always `0`); drop them alongside `nearChunks`.
- **Missed `?perfOff=` comments in `app/src/workers/`:** [demandFocus.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandFocus.ts#L5) (`?perfOff=focusAux`), [demandAside.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandAside.ts#L773) (`?perfOff=focusEnd`), and stale [demandAside.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandAside.ts#L659) (`?perfOff=refineAside`, already gone from `perfFlags.ts`).
- **Minor function-name slip:** [T-6268-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6268-plan.md#L41) lists `demandClientPublish.ts#unsettledZone`, but the `perfOff("viewRound")` site at [demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L502) is in `selectedRound` (`unsettledZone` is `:492-494`).
- **Verified ok:** all 20 `perfOff(...)` call sites, all 5 `nearChunks` worker sites (`far_chunks: true` default confirmed at [pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/pass.rs#L44)), all listed doc lines in `demand-runtime.md`, `demand-worldwide.md`, `regional.md` and [exports.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/exports.rs#L80), no check or tool sets any of the 14 switches, and the done commands (`npm run check --prefix trainworld/app`, `node trainworld/checks/boot-smoke.mjs --city nyc`, `node trainworld/checks/gates.mjs --change delete`) are valid.

CHECK: PASS WITH FIXES
