VERDICT: simplest
Storing `opening` once in [clockSaves.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaves.ts) and keeping IndexedDB `pending-load` until the open finishes avoids any repair pass and touches only the 5 app files in the load/reload path ([saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L1608-L1632), [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L280), [clockSaves.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaves.ts#L234-L249), [clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L432), [StartMenu.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/StartMenu.tsx#L46-L79)).

2. edit time ok
Nothing runs per edit, preview, or tick; only startup (`ClockClient.start`), load completion (`receiveMessage`), and explicit reload (`reloadIntoGame`) are touched, adding at most one IndexedDB delete per pending open.

3. derived state: `opening` in `clockSaves.ts` and `pending-load` in IndexedDB, paired across the open lifecycle
Neither is derived from edits; both are set at `ClockClient.start` and cleared together in `openingDone` (subject to Gap 1 below).

4. visible: as asked
Try again and Play without intercity trips reopen the game that was loading (Community view, file, backup, or slot) instead of the previous slot or start menu; no new player text; New game sheet starts still return to the menu.

4b. limits: ok
No fixed speed or memory numbers, and no penalties, rules, or test limits removed.

5. gaps: 1 required fix (empty new-game fallthrough never sends `loaded`), plus 3 minor notes; readers table verified complete
- **Missing clear on empty new-game start (fix required):** In [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L329-L383), an empty new game on the default clock (e.g. New York via `?next=new` from [clockSaves.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaves.ts#L192-L195), where `startClock(empty) === START_CLOCK`, or a fresh browser with `stored === null`) falls through to `sendOpened()` / `sendState()` / `snapshot` and **never sends `"loaded"` or `"openFailed"`**. With `openingDone()` only in `case "loaded"` and `case "openFailed"` ([clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L1192-L1240)), `opening` and `pending-load` stay set for the whole session, so a later `playWithoutIntercity()` ([DemandStopped.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/DemandStopped.tsx#L11-L14)) would reload `?next=new...` and start a brand-new empty slot instead of reloading the player's saved slot. **Fix:** also call `openingDone()` in `case "state"` ([clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L1102)) — `"state"` never arrives before an open completes, and `openingDone()` is idempotent.
- **Async `dropPending()` before synchronous navigation in `openFailed` (minor):** [clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L1235-L1240) calls `toStartMenu()` synchronously (`location.replace`/`reload`), which can abort an unawaited IndexedDB delete in `openingDone()`. Harmless per the plan's Derived state section, or await `openingDone()` before `toStartMenu()`.
- **Community like button lost on retry (minor gap):** [community.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/community.ts#L89-L96) deletes `sessionStorage` key `tw.community.viewed` immediately at module init, so a retried Community view opens the network without `viewedShare` (no heart/like button). Acceptable to list alongside the plan's other two gaps.
- **Check assertion shape (minor):** Plan line 120 says `saveSlotsState.viewing` is `"viewed"`, but it is an object (`viewing?.name === "viewed"`, see [clockSaves.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaves.ts#L142) and [t3734-load-gap.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t3734-load-gap.mjs#L77)).
- **Readers & done command:** Verified via `git grep` that `takePending`, `pending-load`, `reloadIntoGame`, `canReloadIntoGame`, `GameChoice`, and `openFailed` match the plan's readers table. Done command (`npm run check`, `t3734-load-gap.mjs`, `gates.mjs --change fix`) is appropriate.

CHECK: PASS WITH FIXES
