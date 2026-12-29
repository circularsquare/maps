# T-3377: Start a game with a settings file

Anita, 12-29. **Worth doing.** About 150–220 lines of production code for timetables, another 30–50 for fare multipliers. Both use settings the game already saves. Opening every table to mods would cost considerably more.

[trainworld/TASKS.md:287-290] [artifacts/trainworld/review/mods-design.md:3-43,52-60] [trainworld/notes/T-3707.md:3-26]

## Calls of 12-29 (orchestrator, after the check; they win over the text below)

- The guide is `trainworld/docs/modding.md`; the new test's comment cites its heading "The settings file".
- The mod's name shows on the active save only.
- Built after T-8227 part 1 (both use en.json) and before 0.6 if it fits; nothing waits on it.

**Rule.** In New game, load one local settings file to choose the defaults for that game. You can change them afterwards, but the game and its copies stay marked with the mod's name and off the leaderboards. Exceptions: none.

**Simplest model.** A file supplies named entries of existing, editable, per-game tables. At Start, the entries become ordinary game settings. Keep no separate mod settings, file reference, or code that reapplies them after edits.

## What fits

| Setting | Cost and what the save carries |
|---|---|
| Timetables | **Include.** All nine existing kinds of line have named defaults. Save their usual headways in seconds. [trainworld/app/src/game/trainTypes.ts:30-36] [trainworld/app/src/workers/saveFile.ts:83-98,202] |
| Fares | **Include.** Seven existing multipliers for high-speed trains, maglev, three sizes of ferry, buses and bus stations' services. Save in ordinary fares. Reuse `kindFares`. [trainworld/app/src/game/fareCurve.ts:128-168] [trainworld/app/src/workers/saveFile.ts:151-152] |
| Base fare and price per km | Leave out. The starting country's income, rounded fare curve and other countries' scales interact. Would need a rule for replacing the curve and saving its nodes and scales. [trainworld/app/src/workers/clockState.ts:35-40] [trainworld/app/src/game/fareDefault.ts:23-37] |
| Cars and weekend service | Cheap candidates later. Already saved as `newCars` and `newWeekendShare`, but some types choose their own cars and editing a train changes the default. [trainworld/app/src/workers/clockEdits.ts:423-432,528,581] [trainworld/app/src/workers/clockSaveOpen.ts:411-413] |
| Starting money | Cheap for normal games alone. Set the initial balance once, then save cash as usual. Sandbox totals subtract the fixed starting balance and would need the original amount saved too. Leave out to avoid a mode exception. [trainworld/app/src/workers/clockSaveOpen.ts:356,482] [trainworld/app/src/ui/MoneyTab.tsx:397] [trainworld/app/src/ui/TopBar.tsx:212] |
| Vehicle speed, capacity, acceleration | Expensive. Rust owns the figures and generates the app's tables. Both would need the same per-game specs, saved for future journeys. [trainworld/app/src/game/trackSpecs.ts:1,33-45] |
| Construction, running and vehicle prices | Expensive for the same reason. Quotes, charges and upkeep must agree for the life of the save. [trainworld/app/src/game/trackSpecs.ts:3-11,33-39] |
| Colours | Leave out. The player's swatches and automatic line colours have different owners. A mod palette would need saving per game and passing to both. [trainworld/app/src/game/ui.ts:339-345] [trainworld/app/src/game/colourPick.ts:4-15] |

## File

`night-buses.json`

```json
{"version":1,"name":"Night buses","minutes":{"bus":{"day":8,"evening":15,"night":10}},"fares":{"bus":0.7}}
```

New buses start every 8 min by day, 15 min in the evening and 10 min at night. Their distance fare is 70% of the usual curve, up from the base fare. The current bus multiplier is 0.8. [trainworld/app/src/game/fareCurve.ts:142-149]

- UTF-8 JSON, proposed maximum 4 KB, plain nonempty name up to 40 characters, at least one setting. No scripts, links, city data or arbitrary property assignments. [trainworld/app/src/game/modded.ts:22-26]
- `minutes` takes `rail`, `fast`, `tram`, `bus`, `ferry`, `monorail`, `rubberTyred`, `maglev`, `cable`. Require all three named periods for each supplied kind. Whole minutes 1–240, or 0 for no service. Omitted kinds keep their usual defaults.
- Day is 06:00–20:00, evening 20:00–00:00, night 00:00–06:00 initially. Use the existing conversion for four or five rows. [trainworld/app/src/game/periods.ts:19-25,35-42] [trainworld/app/src/game/newLine.ts:25-52] [trainworld/app/src/game/world.ts:435,470-473]
- A ferry entry covers long crossings too. Without one, crossings over 40 km keep their special timetable. Requiring complete entries avoids inventing missing defaults for rail and long ferries. [trainworld/app/src/game/newLine.ts:10-23,49-52]
- `fares` takes `hsr`, `maglev`, `ferrySmall`, `ferry`, `ferryLarge`, `bus`, `brt`. Accept 0–5 in hundredths. Reject values the existing cleaner would change. [trainworld/app/src/game/fareCurve.ts:114-125,158-168]

## Do

1. Add Load a mod to the shared New game sheet. Validate before replacing the selection. Preview its name, supplied entries and ranking consequence. Remove mod or Back discards it. A failed read changes nothing. [trainworld/app/src/ui/NewGame.tsx:138-146,195-211,267-271]
2. Pass the validated values in `NewGameSpec`. Both menus already carry the complete spec, including across a reload. [trainworld/app/src/workers/saveFile.ts:424] [trainworld/app/src/workers/clockSaves.ts:282-286] [trainworld/app/src/workers/clock.worker.ts:324-325,367-395]
3. Give `newGameHeader` ownership of the initial headways and mod name. Use it for empty and real-network starts, removing the later empty reset. Merge fare entries in `startFares`. Existing lines keep their schedules. [trainworld/app/src/workers/clockSaveOpen.ts:356,394,413-419,445-465,497-500]
4. Merge the name through `withModded`. Never call the public page mark for this import, which would disqualify unrelated games. Keep the existing server latch and achievement exclusion. [trainworld/app/src/workers/clockState.ts:120-123] [trainworld/app/src/game/modded.ts:24-30] [trainworld/app/src/game/account.ts:504-510,534-538] [trainworld/app/src/game/achievementCounts.ts:39]
5. Send the existing reasons with the money state in place of its boolean. Update the boolean comparison in `unranked` and show the names beside the active saved game, including sandbox games. [trainworld/app/src/workers/clockMoney.ts:241] [trainworld/app/src/ui/SavesPanel.tsx:525] [trainworld/app/src/ui/Leaderboard.tsx:79-81]
6. Write a short guide with Night buses, Frequent trams and Island ferries. Promise version 1 keys, units, period meanings, affected lines, omission rules and permanent marking. Old files must remain readable. Alice's file compatibility is unverified. [artifacts/trainworld/review/mods-design.md:25-33,52-54,68]

## Player text

| Key | Where | Old | Proposed | Why |
|---|---|---|---|---|
| newGame.loadMod | Button | new | Load a mod | Action |
| newGame.removeMod | Button | new | Remove mod | Action |
| newGame.modWarning | Preview | new | This game will stay off the leaderboards. | Consequence |
| savesPanel.modded | Active save | new | Modded ({name}) | State |
| newGame.modRead | Read or JSON error | new | Couldn't load this mod. | Plain refusal |
| newGame.modSize | Oversized file | new | The mod file is larger than {size}. | Name the limit |
| newGame.modSetting | Unknown key or version | new | Unknown mod setting: {setting} | Identify the entry |
| newGame.modValue | Invalid or missing value | new | {setting} needs {value}. | Give the accepted value or range |
| leaderboard.modded | Leaderboards | Modded games are not listed | Modded games are not listed | Reused |
| newGame.start | Button | Start | Start | Reused |
| newGame.startInCity | Button | Start in {city} | Start in {city} | Reused |
| T-3377 | Community changelog | new | load a settings file to start a game with different timetables and fares | Lowercase |

**Done when.** Typecheck, gates, i18n and one App logic game run. Start with the example, check the preview, new bus, fare, mark, save and reopen without the file. Verify another ordinary game stays unmarked. Cover malformed entries, removal, real-network initialization and copies in focused tests. Existing headway tests cite Trains and lines [trainworld/app/src/game/newHeadway.test.ts:1-23]. No benchmarks.

## Production files

- `trainworld/app/src/game/modSettings.ts`
- `trainworld/app/src/ui/NewGame.tsx`
- `trainworld/app/src/ui/SavesPanel.tsx`
- `trainworld/app/src/workers/saveFile.ts`
- `trainworld/app/src/workers/clockSaveOpen.ts`
- `trainworld/app/src/workers/clockState.ts`
- `trainworld/app/src/workers/clockMoney.ts`
- `trainworld/app/src/workers/protocolState.ts`
- `trainworld/app/src/game/account.ts`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`

VERDICT: simplest
edit time ok. Validation happens once on file selection. No new work per edit.
derived state: none. Existing save fields remain authoritative.
visible: as asked. limits: ok. goals: none further away. No numbered goal in the task tag.
gaps: The line count is an estimate. Read-only review, no game runs or current master suite results. Worker permissions verified for typecheck, gates, i18n and the headway test. Full enabled-suite and closing-command verification remain open.
CHECK: PASS WITH FIXES
