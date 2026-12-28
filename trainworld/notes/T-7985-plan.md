# T-7985: an old game hears once what the new train types mean for its lines

**Call made mid-build, 12-28 16:40 (orchestrator, to t7985):** Good work, the model is right. Opus review: FIX 1, 2, both to do: C:\Users\anita\projects\maps\artifacts\trainworld\review\t7985-T-7985-code-written-20261228163845311797-opus.md. 1: after the last await check the same opening conditions on current values and that the world is still the one asked about; if not, drop the answers and clear typesQueryGame.current so it asks again. 2: one shared dismiss function (respects locked, clears the question, calls stay) for Ask and for main.ts's key handler. Then finish: WASM, typecheck, gates, both Rust tests, and one game run on a real old save with close stops and at least one High speed line: a picture of the question, Escape counts as No and it does not come back after a reload, and one click switches the lines as one undo step. In the report: every string exactly as shown, which of them follow Anita's own words in the plan, the picture's full path, and Fate: done when nothing is left.

**Call made mid-build, 12-28 16:58 (orchestrator, to t7985):** Hold: let what is running finish, then start no new Rust build, WASM build or game until I write again, about 17:45. A landing and the start of a world run need the cores. Code, typecheck, reading and docs can go on.

**Call made mid-build, 12-28 17:22 (orchestrator, to t7985):** The hold is over; thanks for stopping cleanly. The dialog looks right. Rebase (T-8144 and T-8171 are in, so changelog/next.json is free: add your item under c104), then the rest of run_t7985.mjs (reload after Escape, Switch to Metro, one step undo, the trains bought named before the click) and held-saves.mjs --landing, typecheck and gates. Then the report with Fate: done and one picture after the switch.

New modes, the last part of landing 5 (notes/T-7581-plan.md). Written 12-27 by reading master 8c586ca1e; nothing was run. Checked 12-27 (notes/T-7985-check.md): the simplest model; its fixes are folded in. Can be built now; a player meets it when 0.6 is out. **After T-7795** (the switch goes, notes/T-7795-plan.md) it runs on 8800's ordinary page too; a save opened there before this lands has no mark, so it is asked at its next opening.

Hers, 12-24: "on first load of old game i think offering to convert lines to metro would be nice yeah. optional." And the same day: "i dont think we neeed to add a way to set type of many lines at once". So this is one question at a load, and no button anywhere else.

**Changed 12-28, her answer on High speed lines** (to the orchestrator): "hm so i think if people have built high speed rail, they probably want them to stay high speed. i think if they have stop spacing that is so cloes that it would be faster to run another type of train (maybe intercity) then we should instead say like "high speed train acceleration has been lowered. consider having high speed lines skip more stops." and not convert / offer to convert anything." So High speed lines are never converted and never offered it: they get a notice. The offer for Train lines stays. Checked the same day (notes/T-7985-check.md): the simplest model; its fixes are folded in, and lines are now judged stop by stop, not by their average.

## The rule

**A game begun before trains had types is told once, at its first load under the new rules, which of its lines the new types matter to: Train lines a Metro would run faster are offered the switch, and High speed lines an Intercity would run faster get a word of advice.** Any answer is remembered. Nothing changes without a yes.

## The model: the question that already exists

Games from v0.4 are asked at load whether to redraw their stations (T-6239): a mark in the save (`legacyAsked`), a question in the confirmation dialog, one edit that is one undo step, and a line saying what was done. This is the same thing a second time, with the same parts.

## Steps

1. **The mark**, `typesAsked` in the save's header, beside `legacyAsked` in each place that has it (saveFile.ts, clockState.ts, clockSaveOpen.ts, sharedSave.ts's list of known fields, clock.worker.ts, protocolEdits.ts, clockFollowUpOrder.ts). It differs in three ways:
   - A new game has it from the start, so a player who chose a type knowing the rules is never asked. New games start in two places: `setNewGame`, and `openSave` with `fresh` set, which is how a real-network start comes in (clockSaveOpen.ts:347 and :409). Both set it.
   - A copy of a shared game keeps it (`copyFromShare` drops `legacyAsked`).
   - `header()` writes it always (after T-7795). The published build refuses a save from master already.
   - Its handler in clock.worker.ts saves at once (`void autosave()`, as `modded` and `sandbox` do). `legacyAsked` waits up to a minute for the next autosave, so a tab closed soon after the answer would ask again.
2. **Which lines.** One rule: **another type would get from the line's first stop to its last sooner, and the line's trains aren't longer than that type allows.** Train is held against Metro (the offer), High speed against Intercity (the notice). Intercity because she named it, and because it is the nearest type: the same 60 s stop and the same room in a car, so only the speed differs.
   - The simulation answers it: `faster_lines(from, to)`, the ids of the built lines that run `from` and pass the rule, called twice as the dialog is about to open. For each line it adds up, over the stretches between its first direction's stops (`runs[0].stop_s`), the time each type takes from stop to stop. A line with fewer than two stops there isn't listed.
   - **One source for that time**: `stop_to_stop_s(kind, metres)` in track/profile.rs, on straight level track at the lower of the type's and its own track's top speed, one stop's wait included. It is what T-8002's `train_figures` works out inside sim/src/app_tables.rs; that file is built for tests only, so the function moves out and `train_figures` calls it. The generated trackSpecs.ts must come out the same to the byte.
   - No distance is written anywhere. With evenly spaced stops a Metro is ahead under about 2.3 km and an Intercity under about 5.2 km (my sum; the 2.55 km this plan had came from older Metro numbers and goes). Summing stop by stop is what makes it right for uneven lines: nine hops of 0.5 km and one of 15 km average 1.95 km, and a Train is still some 80 s faster over the whole run.
   - A High speed line on ordinary track (160 km/h) is judged the same way. An Intercity is as fast there whatever the stops, but skipping stops isn't the cure for that, so it gets no word of its own.

   What it lists: by average spacing, 20 of the big save's 48 High speed lines, the ones that lost 17 to 26% of their riders to the new numbers, against 6% for those with stops over 20 km apart (T-8004's runs A and C), and 146 of its 207 Train lines with 12 cars or fewer; in the typical save 2 of 3, and 31 of 46. Stop by stop it is a little fewer: report the counts.
3. **The edit**: one op, `lineTypes` with the lines and the type. In the simulation `set_line_types` makes the same line change as `set_line_type` for each and runs them as one `Op::Batch`, so it is one undo step and one new solve of the trips. `set_line_type` becomes the case of one line. editTraits.ts gets `lineTypes`, with `buys: "trains"`, so a refusal for money talks about trains.
4. **The cars it would buy**, asked of the simulation before the question opens: `line_types_cars`, which hands the same batch to `batch_quote` (wasm/money.rs). That tries an edit, puts everything back and answers the cars missing by kind; line and blueprint quotes use it already. What is over the cars the game owns is what the click buys. The line panel's own sum (`carsAs`) is not enough here: it counts a change in cars per train, and a listed line keeps its cars a train. What can change is how many trains a line set by a headway needs, when the real track (its curves, ramps and turns) makes the round trip longer at 100 km/h. One trial, once, and only in a game with lines to list. Cars the game was short of before are bought as it opens (T-8016, on master), so they aren't in this number.
5. **The dialog** (ToolNotes.tsx): one, whatever the game has. It is the one v0.5 used to say what changed (`update.rows`): a lead, then a row with its icon, its text and its lines' chips for each thing.
   - The notice's row, if there are High speed lines to list.
   - The offer's row, if there are Train lines to list.
   - With an offer the buttons are the offer's two. With the notice alone there is one, Close.
   - A row lists five lines and then how many more: `AskRow` gets an optional `limit`, passed on to `ConfirmationLines`, which has it already. The big save lists over a hundred Train lines.
   - Today `update` also switches off Escape and the click outside (ToolNotes.tsx `Ask`). That becomes a flag of its own on `AskBase`, `locked`, which the v0.4 and v0.5 dialog sets and this one doesn't.
   - No on Escape, on a click outside and on its button; each marks the game asked, and so does a yes that went through, and closing the notice.

   It opens when all of these hold:
   - the game is ready, the Saves panel is closed and no other question is open, as for the redraw question;
   - `loadingCardShown()` is false: `startup` stays "ready" when a second game is opened from the Saves panel or a file, so it can't be the only test;
   - on a v0.4 save, the redraw question is answered and, after "Redraw all", the redraw is done: `redrawLegacyStations` clears the question before its edit is in, so the wait is on that edit;
   - this tab can keep the answer: it holds the game's slot and may write to it (`saveSlotsState.value.writable`, which the page already has; no second flag). A second tab, a game only looked at and a test page can't. Reading the signal also covers a file, which takes its slot only once it is open.

The notice of cars bought at opening (T-8016, `seen` in ToolNotes.tsx) waits until this dialog is gone too, as it waits for the other load questions.

Not asked: a game with no such line (and it is not marked, so nothing is lost).

Derived state: none. The lists and the cars are worked out once, when the dialog opens. main.ts puts the waiting question on `window.tw` beside `legacyPromptPending`, and `dismissLoadDialogs` (checks/lib.mjs) waits for it too, or checks run past it.

## What it does to an old game

Nothing changes without the player's click, and a High speed line changes only if the player edits it.

Metro and Train cars are one pool. A Metro's stops take less time where stops are close, so most lines set by a headway need the same trains or fewer. A few can need more, and then the question says how many cars and what they cost, before the click. Running cost goes up: $4 a km and $2.50 a car against $4 and $2, so 17% for 4 cars and 21% for 12. The question doesn't say so: hers, 12-28, "lets just mention the speed tradeoff. can keep metro running cost  as is". The Modes window has every type's running cost.

If the cars the switch itself adds cost more than the cash, the edit is refused and says why, as any refused edit does (T-8016: cars missing from before are bought as the game opens, so they never refuse it). The game is then not marked, so it asks again next time.

## Strings for Anita's review

Her sentence for the notice, 12-28, was "high speed train acceleration has been lowered. consider having high speed lines skip more stops." The draft adds the longer wait at stops (30 s to 60 s), which costs these lines more than the slower start (30 s a stop against about 20), and says "these lines", since they are listed under it.

- Lead (new, as `toolNotes.changesLead` did for v0.5): `Your save was updated for v0.6.`
- Notice (new, by count): `High speed train acceleration has been lowered, and stops take longer. Consider having these lines skip more stops.` (one line: `... Consider having this line skip more stops.`)
- Offer (new, by count): `{count} lines have stations close together. Switch them to Metro? Metro trains have faster acceleration but lower top speeds.` (one line: `1 line has stations close together. Switch it to Metro? Metro trains have faster acceleration but lower top speeds.`)
- After it, only when cars must be bought (reused, `schedule.buys`): `Buys 24 cars for $60M`
- Buttons: `Switch to Metro` (new), `Keep as is` (reused); with the notice alone `Close` (reused, `modal.close`)
- Afterwards (new, by count): `Switched {count} lines to Metro`, `Switched 1 line to Metro`

Neon's text review is done (12-28): the lead is fine, and the notice is its wording, nearer to hers. **Anita approved all of these 12-28** ("yes all fine except" the offer's second sentence, which is now in her own words). Nothing here waits for her.

Changelog: one item under the group "new modes!" (c104 in changelog/next.json, `add ... --area track --under c104`): `an old save can switch lines with close stations to Metro when you open it`.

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
- `trainworld/app/src/game/ui.ts#AskRow#AskBase#legacyPromptPending`
- `trainworld/sim/src/track/profile.rs#stop_to_stop_s`
- `trainworld/sim/src/app_tables.rs#train_figures`
- `trainworld/app/src/ui/ToolNotes.tsx#use#ConfirmationLines#Ask#redrawLegacyStations#ToolNotes`
- `trainworld/app/src/map/lineToolAhead.ts#lineGuess`
- `trainworld/app/src/map/buildSound.ts#soundOf`
- `trainworld/sim/src/track/wasm/money.rs#set_line_type#batch_quote#faster_lines`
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

About 210 lines plus text, 90 min, Sonnet. **After T-8002**, whose `train_figures` it takes the stop-to-stop time from, and after t3654, which holds many of its files. Not beside T-8137 (sim/src/track tables and the generated file).

## Test and run

- Rust, the rule in step 2 (docs/track-and-service.md "Trains and lines"), hand-laid lines: a Train line with stops 1 km apart is listed; the same with 13 cars isn't; stops 4 km apart, not; nine short hops and one of 15 km, not; a High speed line with stops 3 km apart is listed against Intercity and never against Metro; one with stops 10 km apart, not; a tram line and a line with one stop, not.
- Rust, one test: `set_line_types` on two lines is one undo step that gives both back, and `line_types_cars` answers what that edit then needs and leaves the world as it was. A line set by a headway with one long stretch is one of the two.
- `node trainworld/checks/t1826-saves.mjs`, in the tree, and on master only if it fails there: it passed on master in T-8016 (notes/T-8016.md) (the budget's exception for changes to how saves are written).
- One game run with the typical save as a file: the question comes after the loading card, once; its cars and price are what the edit charges; yes changes the listed lines and one undo gives them back; save and load again: not asked. The same with no, with the page closed within a few seconds of the answer. Then the big save: both rows in one dialog, and its High speed lines are still High speed after the yes. Not asked: a new game with a close-stop Train line, a new real-network game, both saved and loaded; the same save in a second tab. Two screenshots of the dialog, with both rows and with the notice alone.
- The same yes once on the big save, which lists up to 146 lines: the edit goes in, and its trips finish. T-8004 switched them one edit at a time and its solve wasn't done after 35 minutes on a busy computer; this is one edit with one solve, so say how long it took.
- Budget row: App logic, plus Rust tests.

**Done when** an old game sees the dialog once and remembers it, a new game never does, and no High speed line changes type.
