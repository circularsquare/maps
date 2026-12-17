VERDICT: simplest
One monotonic change counter owned by the worker (`cs.changes`, stamped as `upTo`) replaces page arrival order (`clockClient.ts:931-936`), and across L1–L4 one table in [pending.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/pending.ts) replaces the three partial stores (`pending.ts` `out`, `clickMap.ts` `patches`/`openUnder`, `clockClient.ts` `patchLog`/`patched`) and four backstop timers, with every landing net-negative in lines (~-220 total). Keeping `editGuess.ts` and `clockWord*.ts` is necessary for click-to-word latency and non-patched edits.

2. edit time ok
L1 runs the same comparisons on `upTo` numbers instead of arrival order (`clockClient.ts:1040-1057`, `pending.ts:428-430,518`, `clickMap.ts:68`); no new scans or whole-save work. L2–L4 remove `openUnder`'s 9-sample polyline scan (`clickMap.ts:159-214`) and keep `clickNet`/`clickWorld` incremental and cached on `(drawn/world, table version)`.

3. derived state: none
L1 adds only the worker's single counter `cs.changes` (read-only on the page) and deletes `arrived`/`orders` (`clockClient.ts:931-932`), `OUT_MAX_MS`/`outDrop` (`pending.ts:477,527`), and `CLICK_WAIT_MAX_MS` (`toolWait.ts:27`). L2–L4 delete duplicate patch lists and replace them with caches keyed on `(drawn/world, table version)`.

4. visible: as asked
L1 fixes her two reported symptoms (blueprint track staying drawn after switching tools, and stations landing on it) and removes the 5 s click backstop approved in [edit-speed-review-2026-12-16.md](file:///C:/Users/anita/projects/maps/trainworld/notes/edit-speed-review-2026-12-16.md#L38-L41) so clicks wait with the existing spinner instead of firing on a map without the track; L2–L4 add no visible changes or player text.

4b. limits: ok
No fixed speed or memory stop rules. L1 removes `OUT_MAX_MS` (30 s, [pending.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/pending.ts#L477)) and `CLICK_WAIT_MAX_MS` (5 s, [toolWait.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolWait.ts#L27)); L4 removes `ANSWER_MAX_MS` (120 s) and `ARMED_MAX_MS` (30 s) ([pending.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/pending.ts#L105-L109)). The plan names what they held up (arrival-order slips), and load/restart/Escape still clear entries and waiting clicks.

5. gaps: three fixes needed in L1 (two correctness bugs, one minor cleanup)
- **`buildStateSteps` `upTo` capture point ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L679-L825)):** The plan sets `state.upTo` beside `rowsRead` at line 825, but `buildStateSteps` yields three times *after* `stateRows.begin` (line 680): at lines 737, 744, and 778. During those yields, async ground callbacks (`clockGround.ts:155,267,485,580` -> `patchOutside`) or `stationName` (`clock.worker.ts:970-977`) can call `sendOutside` and increment `cs.changes`. Reading `cs.changes` at line 825 would stamp a `upTo` higher than the rows actually hold, dropping that outside patch early. Fix: capture `const upTo = cs.changes` at line 680 (right after `patchOutside(a, true)` and `stateRows.begin`) and put that captured `upTo` on `state` at line 825.
- **`checkPatched` still uses `<` ([clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L856)):** `this.patchLog.filter((x) => x.order < order)` will skip the patch for edit `n` when `state.upTo === n` (equal to `applied.upTo`). Change `<` to `<=` (the plan caught `<=` for `clockShares.ts`, `pendingNetIn`, and `last.word`, but missed `checkPatched`).
- **`tk.waitTimer` reader ([tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L90), [toolWait.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolWait.ts#L90-L96)):** Deleting `CLICK_WAIT_MAX_MS`'s timer leaves `tk.waitTimer` unused (the spinner `setTimeout` at `toolWait.ts:96` is untracked). Either reuse `tk.waitTimer` for the spinner timer or delete `waitTimer` from `tools.ts:90` and `toolWait.ts:90,156`.
- All other L1 readers (`orderOf`, `pendingTaken`, `pendingWord`, `pendingAnswer`, `pendingNetIn`, `patchClickNet`, `clickNetIn`, `patchFresh`, `ChargeShareTracker`, `OUT_MAX_MS`, `outDrop`, `outside`, `postState`), done commands, fixture (her North America save, step 0 before edits), and `clockShares.test.ts` (all existing cases use strictly unequal gens) check out; no off-by-default setting or post-edit pricing step is added.

6. goal P1 still untrue: L1–L4 stop the page from dropping stand-ins/patches during big-save waits and simplify the page store, but do not make worker/sim edit wait independent of save size; held by T-6558, T-6560, T-6565, T-6566, T-6567, T-6764, T-6767.
goals: none further away

CHECK: PASS WITH FIXES
