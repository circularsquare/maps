# T-7985: an old game is asked once whether its close-stop lines should run Metro

New modes, the last part of landing 5 (notes/T-7581-plan.md). Written 12-27 by reading master 8c586ca1e; nothing was run. Not checked yet. Can be built now; a player meets it when 0.6 is out, as old games open under the next rules only then.

Hers, 12-24: "on first load of old game i think offering to convert lines to metro would be nice yeah. optional." And the same day: "i dont think we neeed to add a way to set type of many lines at once". So this is one question at a load, and no button anywhere else.

## The rule

**A game begun before trains had types is asked once, at its first load under the new rules, whether the lines a metro would suit should run Metro.** Saying no is remembered too. Nothing changes without a yes.

## The model: the question that already exists

Games from v0.4 are asked at load whether to redraw their stations (T-6239): a mark in the save (`legacyAsked`), a question in the confirmation dialog, one edit that is one undo step, and a line saying what was done. This is the same thing a second time, with the same parts.

## Steps

1. **The mark**, `metroAsked` in the save's header, beside `legacyAsked` in each place that has it (saveFile.ts, clockState.ts, clockSaveOpen.ts, sharedSave.ts's list of known fields, clock.worker.ts, protocolEdits.ts, clockFollowUpOrder.ts). Two differences, both because it means "this game knows about Metro":
   - a new game, real-network starts included, sets it from the start, so a player who chose Train for close stops is never asked;
   - a copy of a shared game keeps it (`copyFromShare` drops `legacyAsked`).
   It is written and read under the next rules only: a published game must not get it.
2. **Which lines** (game/metroOffer.ts, a small function of the world): the line runs Train, its trains have 12 cars or fewer (`TRAIN_TYPES.metro.maxCars`), and its stops are under 2.55 km apart on average, its length one way over the gaps between stops. 2.55 km is where a Metro gets ahead of a Train with the numbers agreed 12-24. It is written once with that reason, and if landing 7 changes the Train's numbers it is worked out again.
3. **The edit**: one op, `lineTypes` with the lines and the type. In the simulation `set_line_types` makes the same line change as `set_line_type` for each and runs them as one `Op::Batch`, so it is one undo step and one new solve of the trips. `set_line_type` becomes the case of one line.
4. **The question** (ToolNotes.tsx): shown as the redraw question is, when the game is ready and no other question is open; on a v0.4 save it comes after that one is answered. It lists the lines with their chips, the first five and then how many more, as other questions do. No on Escape, on a click outside and on its button; each marks the game asked.

Not asked: a game someone is only looking at (`saves.loadingInto === ""`, as for the redraw), a game with no such line (and it is not marked, so nothing is lost), published play.

Derived state: none. The list is worked out once, when the question opens.

## What it does to an old game

Metro and Train cars are one pool, so nothing is bought for the change of type. A Metro's stops take less time where stops are this close, so a line set by a headway needs the same trains or fewer. Running cost goes up: $4 a km and $2.50 a car against $4 and $2, so 17% for 4 cars and 21% for 10. The question says so.

If the game is short of cars at that load for another reason (landing 7's rule, "Old games" in the plan), the edit is charged and can be refused like any other. It then says why, as any refused edit does, and the game is not marked, so it asks again next time.

## Strings for Anita's review

- Question (new): `{count} lines have stations close together. Switch them to Metro? Metro trains speed up faster and stop for less time, but cost about 20% more to run.` (one line: `1 line has stations close together. Switch it to Metro? ...`)
- Buttons: `Switch to Metro` (new), `Keep as is` (reused)
- Afterwards (new): `Switched {count} lines to Metro`

Changelog: none now; it belongs to 0.6's item about train types.

## Production files

- `trainworld/app/src/workers/saveFile.ts#*`
- `trainworld/app/src/workers/clockState.ts#*`
- `trainworld/app/src/workers/clockSaveOpen.ts#*`
- `trainworld/app/src/workers/clockMain.ts#*`
- `trainworld/app/src/workers/clockClient.ts#*`
- `trainworld/app/src/workers/clock.worker.ts#*`
- `trainworld/app/src/workers/clockEdits.ts#*`
- `trainworld/app/src/workers/clockFollowUpOrder.ts#*`
- `trainworld/app/src/workers/protocolEdits.ts#*`
- `trainworld/app/src/game/sharedSave.ts#*`
- `trainworld/app/src/game/ui.ts#*`
- `trainworld/app/src/game/metroOffer.ts#*`
- `trainworld/app/src/game/metroOffer.test.ts#*`
- `trainworld/app/src/ui/ToolNotes.tsx#*`
- `trainworld/app/src/map/lineToolAhead.ts#*`
- `trainworld/app/src/map/buildSound.ts#*`
- `trainworld/sim/src/track/wasm/money.rs#set_line_type`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/messages/ar.json`
- `trainworld/app/src/i18n/messages/ca.json`
- `trainworld/app/src/i18n/messages/de.json`
- `trainworld/app/src/i18n/messages/es.json`
- `trainworld/app/src/i18n/messages/fr.json`
- `trainworld/app/src/i18n/messages/id.json`
- `trainworld/app/src/i18n/messages/it.json`
- `trainworld/app/src/i18n/messages/ja.json`
- `trainworld/app/src/i18n/messages/ko.json`
- `trainworld/app/src/i18n/messages/pl.json`
- `trainworld/app/src/i18n/messages/pt.json`
- `trainworld/app/src/i18n/messages/ru.json`
- `trainworld/app/src/i18n/messages/tr.json`
- `trainworld/app/src/i18n/messages/zh-Hans.json`
- `trainworld/app/src/i18n/messages/zh-TW.json`
- `trainworld/app/src/i18n/sources/ar.json`
- `trainworld/app/src/i18n/sources/ca.json`
- `trainworld/app/src/i18n/sources/de.json`
- `trainworld/app/src/i18n/sources/es.json`
- `trainworld/app/src/i18n/sources/fr.json`
- `trainworld/app/src/i18n/sources/id.json`
- `trainworld/app/src/i18n/sources/it.json`
- `trainworld/app/src/i18n/sources/ja.json`
- `trainworld/app/src/i18n/sources/ko.json`
- `trainworld/app/src/i18n/sources/pl.json`
- `trainworld/app/src/i18n/sources/pt.json`
- `trainworld/app/src/i18n/sources/ru.json`
- `trainworld/app/src/i18n/sources/tr.json`
- `trainworld/app/src/i18n/sources/zh-Hans.json`
- `trainworld/app/src/i18n/sources/zh-TW.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/architecture.md`

## Size and order

About 130 lines plus text, 50 min, Sonnet. Beside T-7995, T-7996 (shares only the text files and clockMain.ts, at another place) and T-8001.

Nothing changes without the player's click, and nothing of this runs in published play.

## Test and run

- One table test of the rule in step 2: a Train line at 2.5 km, one at 2.6 km, one with 13 cars, a High speed line, a tram line, a loop.
- Rust: `set_line_types` on two lines is one undo step that gives both back.
- The save checks near the header (the budget's exception for changes to how saves are written).
- One game run on `?channel=next` with the typical save as a file: asked once; yes changes the listed lines and one undo gives them back; save and load again: not asked. The same with no. A new game with a close-stop Train line, saved and loaded: not asked. One screenshot of the question.
- Published play on the same save: no question, and the save written has no new field.
- Budget row: App logic, plus Rust tests.

**Done when** an old game under the next rules is asked once and remembers the answer, a new game never is, and published play is as on master.
