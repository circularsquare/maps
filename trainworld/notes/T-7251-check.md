VERDICT: simplest
Adding optional `db` to `SaveSlot` and threading `db?` through `deleteSlot`, `readSync`, `leaseSlot`, `forgetSlot`, `removeSlot`, `deleteVersions` and `exportSlot` keeps one delete path and one download path, folds the duplicated slot-key list ([saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L1086-L1092) and [saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L1248-L1254)), and collapses the cross-channel guards ([accountGames.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/accountGames.ts#L177-L187)) into one beta-only rule.

2. edit time ok
Nothing runs per edit, trial, or preview; only on explicit card download/delete or panel/menu open.

3. derived state: none
`slot.db` is populated directly by `listOtherDbSlots` ([saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L1016-L1035)); existing `otherDbCache` is cleared in `deleteSlot` when `db` is given, and UI lists re-read on `slotsChanged`.

4. visible: as asked
Outside beta, "Copy from beta" cards on the start menu and saves panel get the existing Download and Delete controls and existing confirmation/error strings; "Copy from 0.4" in beta is left unchanged and raised in "Not asked for".

4b. limits: ok
No fixed speed or memory stop rule, no penalty/rule/test limit removed, and 0 track rule rows added or rewritten.

5. gaps: three small fixes before/during build:
- **`syncSeen` collision on `db` calls:** `readSync` ([saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L1176-L1184)) calls `seeSync(key, v)` and `deleteSlot` ([saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L1256)) calls `syncSeen.delete(key)`. Because `syncSeen` is keyed by `key` alone (both channels can have `ORIGINAL_SLOT`), both must skip `syncSeen` when `db` is passed (`deleteSlot` drops `otherDbCache.delete(db)` instead).
- **`playing` key collision in `deleteVersions`:** [accountGames.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/accountGames.ts#L194) and [accountGames.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/accountGames.ts#L200) check `s.key === playing`; guard `!s.db && s.key === playing` so a caller passing `saves.active` cannot skip deleting an `ORIGINAL_SLOT` in `anitabuilder-beta`.
- **Readers table omissions:** `removeSlot` is also called at [slots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/slots.ts#L524) and [slots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/slots.ts#L743), and `readSync` (changed to accept `db?`) is not listed (callers: [accountGames.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/accountGames.ts#L324), [cloud.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/cloud.ts#L274), `:340`, `:373`, `:419`, `:464`, [slots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/slots.ts#L313), `:335`, `:364`, `:391`, `:421`, `:459`, `:635`). All pass one argument so none break. Done command, tests, and fixture are complete (no existing check references `other-slot` / `other-account` / `anitabuilder-beta`).

6. goals: none further away
[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L707) has no goal tag on T-7251, [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) has no saves goal, and no new refusal or rollback is introduced.

CHECK: PASS WITH FIXES
