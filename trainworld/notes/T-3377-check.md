VERDICT: simplest

1. Reuses existing saved fields (`SaveHeader.newHeadway`, `SaveHeader.fares` via `kindFares`, `SaveHeader.modded`), initializing them once at new-game start with no separate mod layer, file reference, or post-edit reapplication. Carrying `string[]` on `MoneyState.modded` instead of a boolean avoids duplicating mod reasons into `SlotSummary` / IndexedDB.
   rule: In New game, load one local settings file to set that game's initial new-line timetables and kind fare multipliers; you can change them afterwards, and the game and its copies stay marked with the mod's name and off the leaderboards; exceptions: none.
2. edit time ok. Validation runs once on file selection in [NewGame.tsx] and initialization runs once in `newGameHeader` / `startFares` ([clockSaveOpen.ts], [clockState.ts]); no per-edit work or world scans are added.
3. derived state: none. Existing `SaveHeader` / `cs.*` fields remain authoritative; the plan reuses `kindFares` ([fareCurve.ts]), `cleanNewHeadways` ([saveFile.ts]), `headwaysIn` ([newLine.ts]), and `withModded` ([clockState.ts]).
4. visible: as asked. Matches Anita's 12-29 direction ("a settings file seems a good idea if it costs little; modded games stay off the leaderboards, marked"): file picker/preview/errors in New game, `Modded ({name})` on the active save, and the reused `leaderboard.modded` note.
5. limits: ok. No fixed speed/memory thresholds, no removed penalties/refusals/test limits, and no track rule changes.
6. gaps:
   - **Missing `newHeadway` sync on default-clock (NYC) empty starts:** On an empty start where `startClock(empty) === START_CLOCK` (including New York, the default city in [NewGame.tsx]), [clock.worker.ts] calls `setNewGame(empty)` and skips `newGame()`/`restart()`, so `send({ kind: "newHeadway", seconds: cs.newLineHeadway })` ([clockMain.ts]) never runs. The main thread's `newHeadway` signal ([newHeadway.ts]) stays `{}`, breaking "Apply default" ([schedule.tsx]) and causing "Make default" ([newHeadway.ts]) to overwrite `cs.newLineHeadway` and wipe the mod's other kinds. Fix: send `newHeadway` in [clock.worker.ts] and add `clock.worker.ts` to Production files.
   - **Missed `MoneyState.modded` reader type in `account.ts`:** Step 5 updates `unranked` ([account.ts]), but `latch` ([account.ts]) also types `modded?: boolean` and must be updated too. Ensure [clockMoney.ts] omits `modded` when empty (`cs.modded?.length`) so truthiness checks in [account.ts], [achievementCounts.ts], and [Leaderboard.tsx] stay exact.
   - **Guide file path, test doc heading, and explicit allowlisted commands:** Step 6 does not name the guide path (e.g. `trainworld/docs/modding.md`) in Production files; if a new `modSettings.test.ts` is added, name the exact docs heading its top comment will cite; and spell out the allowlisted verification commands (`npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs`, `node trainworld/checks/i18n.mjs`, `npm run test:ts --prefix trainworld/app src/game/<test>.test.ts`, `node trainworld/checks/play.mjs ...` — all permitted by [worker_allowlist.py] and matching the App logic budget in [CLAUDE.md]).
   - **Active-only badge note:** Step 5 shows `Modded ({name})` only on the active save in [SavesPanel.tsx] (not inactive save cards or Start menu cards). That is a valid simplification over extending `SlotSummary`, worth stating explicitly.

## Goals

No numbered goal in the task head tag ([TASKS.md]).
goals: none further away.

CHECK: PASS WITH FIXES
