# T-3572 plan: a game keeps its currency on every device

Anita, 11-17: "we can store currency in save i guess yeah". Checked against master dfc5c6a24 by reading.
**What a player sees now.** Amounts are US$ in the save and shown in `display.currency` (game/ui.ts), which each browser keeps for
itself. A browser with no choice starts from its language (`defaultCurrency`, game/currency.ts). Sign in on a phone set to another
language and the same game can read 150 times higher, in yen. T-3316 (11-12) fixed only browsers set to plain ja, ko or zh.

**Rule.** A game shows money in the currency last used in it. A game with none stored, or a new one, takes the one the browser shows.
Exception, keep: a Community copy or view carries none, so nobody gets a stranger's currency. (A save file sent by hand does carry it.)

**Change.** Copy the path the schematic's cities take (`SaveHeader.schematic`, `cs.diagramCities`), in and out:
1. `SaveHeader.currency?: string`, listed in `HEADER_FIELDS` and in sharedSave.ts `FIELDS` (`opt(str)`). `forShare` and
   `copyFromShare` drop it beside `drawings`.
2. clockState.ts `cs.currency`; clockSaveOpen.ts writes it in `header()`, reads it in `openSave`, and leaves it unset for every new
   game, real-network starts included.
3. `restart` (clockMain.ts) sends `{ kind: "currency", code }` beside `diagramCities`. The page (clockClient.ts) shows it with
   `previewDisplay` if `isCurrency`, which makes no sound, then posts back the currency now shown. It also posts on each change in Settings.
4. The worker's `currency` handler in `MESSAGE_HANDLERS` (class `flush`, as `diagramCut`): same code, nothing. None stored yet: keep it without marking the
   game edited, so opening an old save writes nothing by itself. Different: keep it and `markEdited()`.

**Stays the same.** Every amount in the save and on the server is US$. The Settings row, the rates and the first guess from the language
stay. A code this build doesn't know is ignored. The start menu has no currency row, so a choice is always made in a game. No other
setting moves into the save. shonei-server names none of these header fields (grep of its code), so no deploy.
**Shared files**, other functions than the waiting trees': saveFile.ts (t5764: `earnedOf`), clockMain.ts and protocolState.ts (t8183b:
`readPlan`, `lineLists`, `buildStateSteps`, `ClockNode`), clock.worker.ts (T-8352: `handleEdit`).

**Tests.** Extend game/sharedSave.test.ts: a save with a currency goes up and comes down without it. One game run on a copy of the typical
save: set yen, save, set the browser to US$, open it again: yen. Open a save with none: the shown one stays, not marked unsaved. Then
`checks/t1826-saves.mjs` once (how saves are written changes). Budget row: App logic.
**Docs, strings, changelog.** docs/localization.md, "Not on the account" becomes the rule above. For the orchestrator: DECISIONS.md's
T-2860 line gains "the choice is kept in the save". No strings. Changelog, other, fix: "a game keeps its currency when you open it on
another device".

## After the check (this wins over the steps)
- **The game's currency and the browser's own stay two values.** A signal `gameCurrency` (a currency or null, never written to localStorage) is set when a game opens; `display.currency` stays the browser's choice. The three readers (game/format.ts, ui/SettingsTab.tsx, ui/FeedbackPanel.tsx) read one helper, `gameCurrency ?? display.currency`. Opening a friend's save must not change what new games, older saves and Community copies show.
- Picking a currency in Settings while in a game sets the game's and the browser's own, as today.
- A save without the field: it gets the currency shown, without counting as edited. A code this build doesn't know: the page shows the browser's own, and the stored code stays in the save untouched until the player picks one.
- Community copies and views carry none (both go through `copyFromShare`), and neither do real networks started fresh.
- Give master's result beside `checks/t1826-saves.mjs`.
- The signal stands beside `display` in game/ui.ts.

## Production files
- `trainworld/app/src/workers/saveFile.ts#SaveHeader`, `trainworld/app/src/workers/saveFile.ts#HEADER_FIELDS`
- `trainworld/app/src/workers/clockState.ts`, `trainworld/app/src/workers/clockSaveOpen.ts`, `trainworld/app/src/workers/clockClient.ts`
- `trainworld/app/src/workers/clockMain.ts#restart`, `trainworld/app/src/workers/clock.worker.ts#MESSAGE_HANDLERS`
- `trainworld/app/src/workers/protocolEdits.ts#ToClock`, `trainworld/app/src/workers/protocolState.ts#FromClock`
- `trainworld/app/src/workers/clockFollowUpOrder.ts`, `trainworld/app/src/game/sharedSave.ts`
- `trainworld/app/src/game/format.ts#cu`, `trainworld/app/src/game/ui.ts#gameCurrency`
- `trainworld/app/src/ui/SettingsTab.tsx#SettingsTab`, `trainworld/app/src/ui/FeedbackPanel.tsx#FeedbackPanel`
