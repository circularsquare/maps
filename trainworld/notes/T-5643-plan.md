# T-5643 plan: devil0213's "6 saveDamaged failures"

Plan helper, 2026-12-08, read-only. Verdict: **nothing is damaged; close T-5643 without code.** One optional small
change to the report line is below, in case the orchestrator wants it filed.

## What the reports actually say

Both of devil0213's threads (1796614894-65bad9e4, 12-06 22:41, and 1796641866-2b8a3e07, 12-07 06:11, v0.4.7.2 mxb06f5v)
carry the same saves line (`tools/ops/feedback.py <id>`):

    slots 22; damaged 0; playing synced; unreadable copies 0; signed in yes; persisted yes;
    open failures 6, last file: clockWorker.saveDamaged (3449)

- `damaged 0`, `unreadable copies 0`, `playing synced`: none of his 22 slots is marked damaged, no damaged slot was ever
  set aside, and the game he was playing is in sync with his account.
- `open failures 6` is `OpenFailures.count` (app/src/game/openFailures.ts): **every failed open in this browser since
  the record began**, of any kind. It never goes down. It is not "6 saveDamaged failures".
- Only the last one is named: `last file: ...`, `from: "file"` = Open a file from disk (clockSaveOpen.ts `whole`,
  import), not a slot or an account game. The game kept what it had and wrote nothing (T-3773).
- `(3449)` is the build's `git rev-list --count HEAD` (vite.config.ts `version()`); commit 3449 on master is
  5a04f5b59 of 2026-11-25. So that file failed in a build from about 11-25, at least 10 days before his reports, and
  every slot has opened fine since (a slot failure would still be listed as `last slot` until it opened).
- Account side (`tools/ops/save_health.py`, 2026-12-08): scan pass 5, check v3, reports 12-06, 12-07, 12-08 all
  "new damage 0", every rev checked intact (13,862 / 13,156 / 18,627 revs). Quarantine: 3 records, all one other
  account (uad72a8ab66f84c44, 11-29, upload refused for a bad node level). Nothing on the server for him.

Most likely cause of the one named failure: a file that really was cut short or not a whole save (a partial
download, or a save copied mid-write). Not knowable without the file; he did not mention it in either report.

## Simplest model and invariant

The save state is already stored once and reads correctly; the fault is that the report line was misread by the
feedback-scan agent (12-07), which read a lifetime count plus "the last reason" as "6 of that reason".
Invariant worth having: a feedback report's saves line says by itself how old and how many recent its failures are.
Owner: `saveStateReport` (app/src/game/saveState.ts), the one writer of the line.

Readers (search `saveStateReport|readOpenFailures(`):
- app/src/ui/FeedbackPanel.tsx:86  `ctx.saves = await saveStateReport(saveSlotsState.peek().active);`
- app/src/game/saveState.ts:23     `const f = readOpenFailures(), last = f.recent[0];`
- openFailures.ts:48,55,69 (its own writers and the start menu notice; unchanged)
- tools/ops/feedback.py prints the line as is; no change.

## Optional change (only if filed; happened once, so a judgement call under "a new rule pays its way")

saveState.ts only: write `open failures 6 in all, 0 in 7 days, last 2026-11-25 file: clockWorker.saveDamaged (3449)`
from data already stored (`recent[].at`, KEEP 10). No new storage, no server change, no player text, no changelog
(diagnostic text only). Check: typecheck + one feedback report from the start menu read with feedback.py (App logic row,
no benchmarks). About 10-15 minutes of one agent (agent_tokens.py stats: UI/text median 10 min, App logic 18).
Leaves nothing guessed. Runs beside t5671 and t5800: no shared files.

## Recommendation

Close T-5643: "devil0213 has damaged 0 and 0 unreadable copies; 6 is a lifetime count of failed opens, the last a
damaged file opened from disk in a build from about 11-25; account scan shows no damage." No reply to him needed for
saves (he did not report a save problem). File the optional change only if the orchestrator wants the line clearer.
