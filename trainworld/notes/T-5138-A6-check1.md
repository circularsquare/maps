1. **A6 coverage & stuck states**:
- Stuck: `trainworld/notes/T-5138-A6-plan.md:28` gives an unlocked second tab no button ("can't take it"), contradicting `T-5138-A5-plan.md:51` ("Ask tries the lock"); once the first tab closes, this tab is stuck until reload.
- Missing rows: wrong account signed in (`T-5138-A5-plan.md:53`, `T-5138-A6-plan.md:43`) has no buttonless row (Ask/Take over dead-ends); `gone`+unsent (`T-5138-texts.txt:36-37`) vs row 1 precedence is unspecified; row 2 with `save: false` (`.tw-trees/turnrule/trainworld/app/src/workers/turn.ts:122`) has no row.
- Row 5's 1 s delay (`T-5138-A6-plan.md:21`) needs timer state outside pure `turnNote(turn, news, mine, hidden)` (`:37`). Row 8 signed-out/no-answer text (`:29-30,58`) says "your changes" even when watching.
2. **Top-centre placement**:
- `.map-top-notices` (`trainworld/app/src/main.ts:309-314`, `ui/style-main.css:155-158`) is the simplest place and stacks under toolbars without fighting `DemandStopped`/`NewVersion`/`FiguresStopped`/`ModelStopped` or phone `.tool-chip` (`ui/style-screens.css:380`, `top: 10px` vs `114px`).
- Two CSS details: on phones `.map-top-notices` inherits `padding-inline: 44px` (`style-main.css:163`, `style-screens.css:353`), leaving 287 px (not `100% - 20px`) at 375 px; `html.ui-hidden` (`style-screens.css:427`) omits `.map-top-notices`.
3. **A7 ranking & achievement leaks**:
- **Leak 1 (`workers/saveFile.ts:1239-1255` `fillEarned`)**: a friend's stored slot has unmarked bytes and no `earned` (`.tw-trees/turnrule/.../workers/cloud.ts:501`); `fillEarned()` decodes it and awards the owner's achievements/goals to the friend's other games. `T-5138-A7-plan.md:5` only guards `slotSummary`.
- **Leak 2 (`workers/slots.ts:725-755` `saveCopy`, and `ownCopy`)**: moving `saves.activeSlot` to the new non-friend slot without reloading leaves `copyOf` (`workers/clockState.ts:118`) `undefined`, so `unranked()` turns false, the next autosave strips the mark, and `sendScores`/`achievementCounts` rank it.
- **Leak 3 (`ui/saveRun.tsx:138`, `workers/saveFile.ts:1055-1069` `writeClonedSlot`)**: cloning a friend's slot across channels (beta/stable) copies unmarked bytes into a normal ranked slot. Also `whole` (`workers/clockSaveOpen.ts:495`) calls `saveParts()`, not `saveBytes()` (`T-5138-A7-plan.md:6`).
4. **Going back**:
- Cannot lose the newest version: open-map saves and confirms owner edits before `back` (`T-5138-A7-plan.md:13`), start-menu settles then `want`s with 40 s (`:14`), and the server keeps the replaced head as a turn copy (`T-5138-design.md:78`).
5. **Cuttable from v1**:
- Row 5's 1 s delay (`A6:21`), `me: true` own-device wording (`A6:42,90`), `WindowNotice.tsx` edits (`A6:89`; `ui/WindowNotice.tsx:12` already reads `notice`), and full-date hover on "saved new changes" (`A6:61`).
6. **File overlaps with unlanded trees**:
- `t8646` (A5 L1): `clockFollowUpOrder.ts`, `clock.worker.ts`, `slots.ts`, `issues.ts`, `en.json`, `context.json`, `architecture.md` (touched by A6 and/or A7).
- `t8650` (A4): `cloud.ts`, `account.ts`, `accountGames.ts`, `withFriends.ts`, `SavesPanel.tsx`, `StartMenu.tsx`, `Friends.tsx`, `en.json`, `context.json`, `ui-windows.md`, `code-map.md`. `turnrule` (A5 L2): `saveFile.ts`, `cloud.ts`, `cloud.test.ts`.
VERDICT: wrong: A7 leaks a friend's achievements via `fillEarned` and lets Make a copy / `ownCopy` / cross-channel clone rank unmarked; A6 leaves an unlocked second tab stuck without an Ask button.
