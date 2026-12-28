# T-7985: an old game is asked once whether its close-stop lines should run Metro

New modes, the last part of landing 5 (notes/T-7581-plan.md). Written 12-27 by reading master 8c586ca1e; nothing was run. Checked 12-27 (notes/T-7985-check.md): the simplest model; its fixes are folded in. Can be built now; a player meets it when 0.6 is out. **After T-7795** (the switch goes, notes/T-7795-plan.md) it runs on 8800's ordinary page too; a save opened there before this lands has no mark, so it is asked at its next opening.

Hers, 12-24: "on first load of old game i think offering to convert lines to metro would be nice yeah. optional." And the same day: "i dont think we neeed to add a way to set type of many lines at once". So this is one question at a load, and no button anywhere else.

## The rule

**A game begun before trains had types is asked once, at its first load under the new rules, whether the lines a metro would suit should run Metro.** Saying no is remembered too. Nothing changes without a yes.

## The model: the question that already exists

Games from v0.4 are asked at load whether to redraw their stations (T-6239): a mark in the save (`legacyAsked`), a question in the confirmation dialog, one edit that is one undo step, and a line saying what was done. This is the same thing a second time, with the same parts.

## Steps

1. **The mark**, `metroAsked` in the save's header, beside `legacyAsked` in each place that has it (saveFile.ts, clockState.ts, clockSaveOpen.ts, sharedSave.ts's list of known fields, clock.worker.ts, protocolEdits.ts, clockFollowUpOrder.ts). It differs in three ways:
   - A new game has it from the start, so a player who chose Train for close stops is never asked. New games start in two places: `setNewGame`, and `openSave` with `fresh` set, which is how a real-network start comes in (clockSaveOpen.ts:347 and :409). Both set it.
   - A copy of a shared game keeps it (`copyFromShare` drops `legacyAsked`).
   - `header()` writes it always (after T-7795). The published build refuses a save from master already.
2. **Which lines** (game/metroOffer.ts, a small function of the world): the line runs Train, its trains have 12 cars or fewer (`TRAIN_TYPES.metro.maxCars`), and its stops are under 2.55 km apart on average. The spacing is read from `st.stopS[0]`, where the first direction's stops lie along its run: last minus first, over one less than how many there are; a line with fewer than two stops there, or no length, isn't listed. The line's km over its stops is wrong for loops, exact and broken lines. 2.55 km is where a Metro gets ahead of a Train with the numbers agreed 12-24. It is written once with that reason, and the Train's numbers of that day are the ones T-8014 puts in, so it stands.
3. **The edit**: one op, `lineTypes` with the lines and the type. In the simulation `set_line_types` makes the same line change as `set_line_type` for each and runs them as one `Op::Batch`, so it is one undo step and one new solve of the trips. `set_line_type` becomes the case of one line. editTraits.ts gets `lineTypes`, with `buys: "trains"`, so a refusal for money talks about trains.
4. **The cars it would buy**, asked of the simulation before the question opens: `line_types_cars`, which hands the same batch to `batch_quote` (wasm/money.rs). That tries an edit, puts everything back and answers the cars missing by kind; line and blueprint quotes use it already. What is over the cars the game owns is what the click buys. The line panel's own sum (`carsAs`) is not enough here: it counts a change in cars per train, and a Metro of a listed line has the same cars. What can change is how many trains a line set by a headway needs, when one long stretch makes the round trip longer at 100 km/h. One trial, once, and only in a game with lines to list. An old game may be short of cars already (T-8005's free cars were dropped 12-27): the yes buys those too, so the number is all the cars the click pays for.
5. **The question** (ToolNotes.tsx): the confirmation dialog, with the lines and their chips, the first five and then how many more, as other questions do. No on Escape, on a click outside and on its button; each marks the game asked, and so does a yes that went through. It opens when all of these hold:
   - the game is ready, the Saves panel is closed and no other question is open, as for the redraw question;
   - `loadingCardShown()` is false: `startup` stays "ready" when a second game is opened from the Saves panel or a file, so it can't be the only test;
   - on a v0.4 save, the redraw question is answered and, after "Redraw all", the redraw is done: `redrawLegacyStations` clears the question before its edit is in, so the wait is on that edit;
   - this tab can keep the answer: it holds the game's slot and may write to it (`writeBlock`, slots.ts). A second tab, a game only looked at and a test page can't. This is read when the question is about to open, as a file takes its slot only once it is open.

Not asked: a game with no such line (and it is not marked, so nothing is lost).

Derived state: none. The list and the cars are worked out once, when the question opens. main.ts puts the waiting question on `window.tw` beside `legacyPromptPending`, and `dismissLoadDialogs` (checks/lib.mjs) waits for it too, or checks run past it.

## What it does to an old game

Nothing changes without the player's click.

Metro and Train cars are one pool. A Metro's stops take less time where stops are close, so most lines set by a headway need the same trains or fewer. A line with one long stretch can need more, and then the question says how many cars and what they cost, before the click. Running cost goes up: $4 a km and $2.50 a car against $4 and $2, so 17% for 4 cars and 21% for 12. The question says so.

If the cars the switch itself adds cost more than the cash, the edit is refused and says why, as any refused edit does (T-8016: cars missing from before are bought as the game opens, so they never refuse it). The game is then not marked, so it asks again next time.

## Strings for Anita's review

- Question (new, by count): `{count} lines have stations close together. Switch them to Metro? Metro trains speed up faster and stop for less time, but cost about 20% more to run.` (one line: `1 line has stations close together. Switch it to Metro? ...`)
- After it, only when cars must be bought (reused, `schedule.buys`): `Buys 24 cars for $60M`
- Buttons: `Switch to Metro` (new), `Keep as is` (reused)
- Afterwards (new, by count): `Switched {count} lines to Metro`, `Switched 1 line to Metro`

Changelog: none now; it belongs to 0.6's item about train types.

## Production files

- `trainworld/app/src/workers/saveFile.ts#SaveHeader#HEADER_FIELDS`
- `trainworld/app/src/workers/clockState.ts#cs`
- `trainworld/app/src/workers/clockSaveOpen.ts#header#openSave#setNewGame`
- `trainworld/app/src/workers/clockMain.ts#restart`
- `trainworld/app/src/workers/clockClient.ts#use#markLegacyAsked#ClockClient`
- `trainworld/app/src/workers/clock.worker.ts#MESSAGE_HANDLERS`
- `trainworld/app/src/workers/clockEdits.ts#applyInner`
- `trainworld/app/src/workers/clockFollowUpOrder.ts#CLOCK_MSG_CLASS`
- `trainworld/app/src/workers/protocolEdits.ts#EditOp#ToClock`
- `trainworld/app/src/workers/protocolState.ts#FromClock`
- `trainworld/app/src/workers/clockQueries.ts#QUERY_HANDLERS`
- `trainworld/app/src/workers/editTraits.ts#TRAITS`
- `trainworld/app/src/main.ts#use#lastSpeedStep`
- `trainworld/checks/lib.mjs#dismissLoadDialogs`
- `trainworld/app/src/game/sharedSave.ts#FIELDS#copyFromShare`
- `trainworld/app/src/game/ui.ts#AskBase#legacyPromptPending`
- `trainworld/app/src/game/metroOffer.ts#*`
- `trainworld/app/src/game/metroOffer.test.ts#*`
- `trainworld/app/src/ui/ToolNotes.tsx#use#ConfirmationLines#Ask#redrawLegacyStations#ToolNotes`
- `trainworld/app/src/map/lineToolAhead.ts#lineGuess`
- `trainworld/app/src/map/buildSound.ts#soundOf`
- `trainworld/sim/src/track/wasm/money.rs#set_line_type#batch_quote`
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

About 190 lines plus text, 80 min, Sonnet. After T-8001, which holds the text files. Beside T-8014, T-7998 and T-8009, not beside T-8016 (`restart`, `FromClock`, `ClockClient`, `ToolNotes`). With T-7964 it shares `applyInner`, `EditOp`, `ToClock` and `ClockClient`, and with T-7996 `cs`, at other lines (read in their trees 12-27): no real clash, but the overlap tool counts by item and refuses the start until those have landed.

## Test and run

- metroOffer.test.ts (docs/architecture.md "Format and compatibility"), the rule in step 2: a Train line at 2.5 km, one at 2.6 km, one with 13 cars, a High speed line, a tram line, a loop, a line with one stop.
- Rust, one test: `set_line_types` on two lines is one undo step that gives both back, and `line_types_cars` answers what that edit then needs and leaves the world as it was. A line set by a headway with one long stretch is one of the two.
- `node trainworld/checks/t1826-saves.mjs`, in the tree and on master, both results in the report (the budget's exception for changes to how saves are written).
- One game run with the typical save as a file: the question comes after the loading card, once; its cars and price are what the edit charges; yes changes the listed lines and one undo gives them back; save and load again: not asked. The same with no. Not asked: a new game with a close-stop Train line, a new real-network game, both saved and loaded; the same save in a second tab. One screenshot of the question.
- The same yes once on the big save, which lists about 155 lines: the edit goes in, and its trips finish. T-8004 switched them one edit at a time and its solve wasn't done after 35 minutes on a busy computer; this is one edit with one solve, so say how long it took.
- Budget row: App logic, plus Rust tests.

**Done when** an old game is asked once and remembers the answer, and a new game never is.
