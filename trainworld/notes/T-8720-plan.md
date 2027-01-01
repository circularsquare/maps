# Shared maps check in, open, upload and hand over: landing 3 of T-5138's part A5

The plan is `notes/T-5138-A5-plan.md`; this file only names which part of it this task builds. Build section 6's row 3: the map in
hand. Measure first (section 4), then checking in, opening (with Open on a friend's row), uploading, handing over, loading the newest
and going over to the own copy, by the rule of section 1 and against every way to lose work in section 2. Landings 1 (T-8646) and 2
(T-8659) and the share window (T-8650) are on master; use `workers/turn.ts` and the calls in `cloud.ts` as they stand.

Also in this landing, from the calls under that plan's "Later landings' files": the owner keeps the sharing button (`gameIds` asks
`tieOf`), `changeShared` runs changes one after another, `slotOfMap` in `saveFile.ts` and `giveBack` in `slots.ts` as the one place for
their rule.

Not in it: row 4 (menus, closing, second tab, sign-out, deleting), A6's texts and A7's earlier copies.

**What the player will see**: nothing. Everything needs `sharingOn`, which only the local test server gives. No changelog item.

**Proof**: section 7, "Landings 3 and 4": two browser profiles and a local server as `T-5138-A4-plan.md` section 6 has it; the scenes
that row 3 can do. After each, every edit's station is in the newest version or in an own copy.

**Stop and report** if the longest gap between checks reaches the server's 3 minutes, before building the rest.

Checks of the plan: `notes/T-5138-A5-check*.md`. Edit time, derived state, goals, deletes: as in the plan, none.

VERDICT: simplest

## Production files
- `trainworld/app/src/game/turnCheck.ts#*`
- `trainworld/app/src/workers/slots.ts#*`
- `trainworld/app/src/workers/saveFile.ts#slotOfMap`
- `trainworld/app/src/workers/saveFile.test.ts#*`
- `trainworld/app/src/workers/clock.worker.ts#dispatch`
- `trainworld/app/src/workers/clockFollowUpOrder.ts#CLOCK_MSG_CLASS`
- `trainworld/app/src/workers/clockClient.ts#*`
- `trainworld/app/src/workers/protocolEdits.ts#*`
- `trainworld/app/src/workers/protocolState.ts#*`
- `trainworld/app/src/game/accountGames.ts#*`
- `trainworld/app/src/game/withFriends.ts#gameIds`
- `trainworld/app/src/game/withFriends.test.ts#*`
- `trainworld/app/src/ui/SavesPanel.tsx#*`
- `trainworld/app/src/ui/StartMenu.tsx#*`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/docs/architecture.md`
- `trainworld/docs/code-map.md`

**After the two reviews (01-01, orchestrator):** the edit a save confirms is captured with its bytes; a slot stores only the really confirmed edit, and the lock says which tab settles it; an edit time never repeats or goes back (max of now and the last known one plus 1), which changes T-5138-A5-plan.md lines 18-20; the notice about an own copy waits until the page is visible and stays until closed. Reviews: artifacts/trainworld/review/takingturns-T-8720-final-20270101152349276907-astra.md and ...152351779212-opus.md.
