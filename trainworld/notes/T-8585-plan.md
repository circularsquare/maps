# T-8585: the opening card names lines the update stopped, for 0.5 saves too

By orch14 from notes/live-saves-0.6.md "Fix proposal" (measured on 289 networks). Anita, 12-31: "yeah should name". One landing, app only, about 30 minutes, for 0.6. Plan check 12-31: PASS WITH FIXES (T-8585-check.md), taken in below.

## What the player will see

Opening a game from 0.5 where the update stopped a line: the card that already tells what changed names that line, as it does today for 0.4 games. Where nothing stopped: nothing new. No new text.

## The change

A save without the header's `running` list (every version before 0.6) says which lines ran by its day record `lineDays` (fares and running cost per line per day).

- `workers/ranInV04.ts`: one function for both ages. A 0.5 save: a line ran if it has an entry on the save's newest day or the day before. A 0.4 save keeps its 7 days and its guess without a record. A 0.5 save without a record names nothing. Rename it, and its test, for what it now does.
- `workers/clockSaveOpen.ts` `openSave`: `h.running ?? (legacy ? ranInV04(..) : [])` becomes `h.running ?? <the function>(..)`.
- A 0.5 save with no day record, or one whose line numbers lie past its lines (`unusable`), gives an empty list: never the 0.4 guess, never matching by shifted numbers. A test for both.
- `tools/old-save-survey.mjs` imports and calls the function: update its import and call.
- `docs/ui-panels.md` "Save update card": "Older v0.5 saves without that list skip those groups until saved again" is no longer true; say how 0.5 saves know now.
- The card's other groups (lines that lost over half their trains, or whose way is over 5% longer) then also work for 0.5 saves, as they do for 0.4: right, and to be named in the report.
- `load_changes`, `clockMain.ts` `restart`, the card (`ui/ToolNotes.tsx` `changeRows`) and its strings stay. Saves written by 0.6 carry `running`.

Accepted: a line the player broke on the save's last day or the day before is named too; a weekday-only line saved on a Sunday isn't.

## Checks

`ranInV04.test.ts` (renamed): newest day and the day before count, the third day back doesn't, no record names nothing, 0.4 unchanged. Typecheck, gates, app tests of the files touched. One opening of a 0.5 save whose line stops: put together in your scratch folder from the header of artifacts/trainworld/scratch/t7363/community/w995skpk-r3.save (its level set to 118, no `running`, day record kept) and the track in
artifacts/trainworld/scratch/live-saves/in/w995skpk-r3.track; its line 50 (Toyokawa Line local) stops. A picture of the card naming it, and one of the typical save of checks/player-saves.json, where nothing should be named. If that save's day record doesn't say line 50 ran, set the entry in the copy and say so.
Changelog: none (a line for it only if the preview has none about lines that stop on opening).

## Production files

- `trainworld/app/src/workers/ranInV04.ts`
- `trainworld/app/src/workers/clockSaveOpen.ts`
- `trainworld/app/src/workers/ranInV04.test.ts`
- `trainworld/tools/old-save-survey.mjs`
- `trainworld/docs/ui-panels.md`
