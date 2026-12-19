# T-7121 diagnosis: a game that goes back to the menu on opening (helper d7121, 12-19)

## The reports
- 1797554548-83839872, 12-18 00:42 UTC, account yomogi (u9e4819746f2380e8), iPhone Safari 27.2 / iOS 18.7, ja. Sent
  from the live 0.4.7.4 page: "after a crash while trying the 0.5 beta, the game won't open even on the 0.5 page".
  One picture: a bare world map, no UI. Diagnostics line: slots 12, damaged 0, unreadable 0, **open failures 0**,
  page open 2 min, worker not started (sitting at the start menu).
- 1797674943-80c5003c, 12-19, not signed in, Android Chrome 159 (Adreno 618 phone), ja, also sent from 0.4.7.4:
  "I tried to open it and was sent back to the menu". slots 12, damaged 0, **open failures 0**, page open 1 min.
- No diagnostics file with either. The anon player has no server saves; their 12 local slots read as intact.

## The saves
yomogi has 22 live games on the server, all "intact", none deleted. I fetched the five newest (three "World 2",
one ferry-only "World", one 0.4 Tokyo copy) and loaded each in master's built track WASM (probe in
artifacts/trainworld/scratch/d7121/probe.mjs, as held-saves.mjs loads): **all five load**, in 0.03-1.05 s (the 0.4
Tokyo copy converts in 9 s), 68 MB of WASM at most. The player went on saving World 2 on the beta 75 min after the
report and again on 12-19. The save is not the fault and nothing is lost on the server. (Copies deleted after the probe;
`restore_game.py fetch` gets them again.)

## What can send a game back to the menu
1. The worker's `openFailed` (damaged, newer build, panic, storage read): writes `tw-open-failures` and the menu says
   why. That key is shared by 0.4 and the beta (same origin, not beta-prefixed), so "open failures 0" on both
   reports rules this path out, on either channel.
2. **Any page reload during or after an open.** `choiceFromUrl` strips `?slot=` / `?load=` from the address as the
   page starts (T-1196), so a plain `location.reload()` lands on the start menu with no notice and no record:
   - "Reload page" / "Save and reload" on the demand-stopped note (DemandStopped.tsx:22), shown when demand runs out
     of memory after the first estimate or the map stops drawing. Its text promises "Reload the page to start it
     again"; it goes to the menu. Same for FiguresStopped.tsx:28, NewVersion.tsx:13, ModelStopped.tsx:12.
   - Graphics lost while the page sets up: LoadingScreen.tsx:222 reloads once, to the stripped address.
   - The tab dying (iOS or Android killing it for memory) after the load's died flag is cleared at `gameReady`
     (loading.ts:450), or in a new tab: the browser's reload opens the bare menu. `pagehide` also clears the flag.
   `reloadIntoGame` (clockSaves.ts:303, `?slot=` of the game in hand) exists for exactly this and none of these use it.
3. A load that dies before its first estimate: handled (T-2545/T-3933): retried with less, then the out-of-memory
   screen. Not the menu.

Both reports fit 2 and nothing else: phones short of memory, menu reached by a reload, no failure recorded. Which
branch each player hit can't be told without their console; the out-of-memory note's "Reload page" is the likeliest
(a big multi-region World on an iPhone, memory crashes are the most reported 0.5 bug). Picking the game again repeats
it, which reads as "the game won't open".

## The rule that should hold
A game the page opened stays the page's game until the player leaves it on purpose: any reload of that tab (a
button, lost graphics, the browser after a crash) reopens it, or says why it can't. Never a silent start menu.
(The brief's form also holds: an old build's save opens or says why; path 1 already does that.)

## Fix I'd plan (app logic, about 1-2 h one agent; no save format change)
- One owner: the open's address (`GameChoice.url`, already kept for T-6180's Try again) goes in sessionStorage as
  the tab's game, cleared only by a purposeful leave (`leaveToMenu`, `switchGame`, delete). main.ts reads it when the
  address has no switch: the last load died -> the existing retry; it was playing -> open it again, saying the game
  stopped and reopened from its last save. This covers the browser's own crash reload too.
- Every in-game reload goes through `reloadIntoGame` (ModelStopped, which cannot save, through its target without the
  save); LoadingScreen's graphics reload replaces to the choice's address.
- Then a gate: no bare `location.reload()` outside clockSaves.ts, its error naming `reloadIntoGame`.
- Record a reload-to-menu after a stop in `tw-open-failures` so the next report shows it.
- Check: one game run on a slot, force demandStopped("memory"), press the button, land back in the same game.

## Old saves on the server
Not at risk from this: the path never writes or marks a save. All 22 of yomogi's games check intact and the five read
load in master. What a player can lose is play since the last autosave when the tab dies.

## Why the Neon build run (t7121, 12-19 11:29) went silent (d7121, 12-19 second look)
- **Premise the run assumed:** in Playwright, `await cdp.send('Page.crash')` returns (or throws) once the tab is
  down, and `page.reload()` then reopens that same tab with its sessionStorage.
- **Test** (scratch/t7121/d7121_crash_probe.mjs, a blank page, every await raced against a timer):
  `page crash event fired` at +3.5 s; `await cdp.send("Page.crash"): STILL PENDING after 20 s`;
  `page.reload after crash: rejected Error: page.reload: Page crashed`; `page.evaluate after crash: rejected ... Target crashed`;
  `close(): resolved` in 2 s. So the send never answers, and a crashed Playwright page cannot be reloaded at all.
- **Where it hung:** the last step (agy.log step 132, 11:48) ran `node .../scratch/t7121/verify_crash.mjs`, whose
  step 2 awaits `cdp.send('Page.crash')` with no timeout. It never returned, so its `finally { close() }` never ran: its
  Chrome and 3-core claim stayed, and agy's run_command (no timeout) waited on it until the 13:15 stop. The run never
  read the 12:39 rebase or 13:00 cores messages.
- **The play.mjs serve on 6173** was a second casualty: the 11:35 `play.mjs do --file verify.js` ran the same crash in
  play.mjs's own page. Its log: "16:35:48 page crashed", "stopping", then nothing; its state file stayed, so `status`
  kept saying "ready" and pid 14448 held 3 cores. Why its shutdown never finished is not proven (follow-up for play.mjs).
- **Code against the plan: done, and sound.** Every plan item is in the diff (record kept as `playing` with its slot,
  `noteLoad`/`noteLoadWorkers`/`loadStepNow`/`loadInHand`/`loadFailed` idle while playing, "while playing" in the
  report, saveSlots follows the active slot, `loadedInto` gone, `reloadIntoGame({ save: false })`, the four notes and
  the graphics reload, `openingFrom` in main.ts, the gate and its tests, docs). Before the game runs: typecheck exit 0,
  gates.test.mjs 6/6, `gates.mjs --change fix` ok. Step 1 (Save and reload lands back in the game) passed twice by
  screenshot (11:35, and 11:50 in scratch/t7121/T-7121-reload.png); its assertions never printed. Small gap, not a
  regression: a page put in the back-forward cache drops the record at `pagehide` and does not set it again on restore.
- **Next run:** (1) `node trainworld/checks/agent-tree.mjs rebase t7121`: master's T-7154 clockClient hunks (EditAnswer
  `stations`, lines 158 and 1342) don't touch this diff's (374, 1199, 1273); ui-panels.md also moved on master, so check
  that it merged cleanly. (2) typecheck and gates again. (3) One game run in its own script, every await raced against
  a timer and the script stopped by a hard `setTimeout(process.exit)`: step 1 as written, printing its JSON. Step 2
  without a Playwright crash: while playing, assert `sessionStorage['tw-load-started']` holds `playing: true` and the
  slot; then fire `cdp.send('Page.crash')` without awaiting it, `await page.waitForEvent('crash', { timeout: 15000 })`, and
  reopen with raw CDP `Page.reload` on the same session, raced against 20 s. If that rejects or comes back on the menu
  with no record, stop and report it (the plan's own stop rule); never crash play.mjs's page. (4) changelog item,
  notes/T-7121.md, report.
