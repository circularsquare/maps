# T-7121 plan: a reload never drops the player's game for a silent start menu

**Call made mid-build, 12-19 12:06 (orchestrator, to t7121):** Orchestrator: t7154 makes a small change in app/src/workers/clockClient.ts (the addStation answer returns placed station ids) and lands first. When it has, rebase with agent-tree.mjs rebase t7121 and keep both changes; no need to stop now.

**Call made mid-build, 12-19 12:39 (orchestrator, to t7121):** T-7154 just landed on master and also changed app/src/workers/clockClient.ts (EditAnswer gains stations). Rebase your tree onto master with node trainworld/checks/agent-tree.mjs rebase t7121 before your final checks (agent-tree.mjs continue t7121 after resolving any conflict).

**Call made mid-build, 12-19 13:00 (orchestrator, to t7121):** Your play.mjs serve (pid 14448, 1h24m) and verify_crash.mjs (pid 41548, 1h11m) hold 6 of the 14 cores and other workers are waiting. If you are not using them this minute, stop them now (play.mjs stop; end verify_crash.mjs), and start them again only for a run you need.

**Call made mid-build, 12-19 13:10 (orchestrator, to t7121):** Diagnosis: notes/T-7121-diagnosis.md in your tree (last section). Your last run hung for 1.5 h: await cdp.send('Page.crash') never returns and a crashed Playwright page can't be reloaded; it also left play.mjs's serve on 6173 holding 3 cores. The code is done and sound. Next, in order: (1) node trainworld/checks/agent-tree.mjs rebase t7121 (T-7154 changed clockClient.ts elsewhere; check docs/ui-panels.md merged cleanly). (2) typecheck and gates. (3) ONE game script with every await raced against a timer and a hard setTimeout(process.exit): step 1 as written, printing its JSON; step 2 without awaiting the crash, as the diagnosis's step 3 says (fire Page.crash unawaited, waitForEvent('crash', 15 s), raw CDP Page.reload raced against 20 s); if that rejects or lands on the menu with no record, stop and report (the plan's stop rule). Never crash play.mjs's page; stop any play.mjs serve you start when done. (4) changelog item, notes, report. Ask before changing any expected result, loosening or skipping a check, or changing a rule.

**Call made mid-build, 12-19 14:05 (orchestrator, to t7121):** review findings: artifacts/trainworld/claude-reviews/t7121-code.md (PASS, but finding 1 is a PLAN CHANGE that would hurt phone players: an iOS or Chrome background-tab eviction now goes through the out-of-memory retry, halving cores, failing on the second app switch, and on 1 worker turning intercity trips off for good). Orchestrator call: only a tab that dies while visible counts as out of memory. Mark the record hidden on visibilitychange to hidden (and back to visible on return), and a reopen after the tab died while hidden opens the same game normally: no retry, no core change, no dropMarket. Also clear the retry flag once the game is playing (loading.ts markPlaying). Add a unit test for each case if cheap. Then typecheck, gates, and one game run of step 1 again with every await timed, as before; report.

Written 12-19 by d7121 against master c9bfe5890, after notes/T-7121-diagnosis.md. Paths are under `trainworld/app/src/`
unless they say otherwise. Nothing here was run. One landing. No goal is made less true (GOALS.md names nothing on
reloads), and the plan does what the task asks.
Folded the plan check's four fixes, 12-19.

## Simplest model and invariant
- **Invariant: the game a tab holds is written once, in the tab's session record, from the pick until the page leaves
  on purpose. Every reload the game starts goes to `reloadTarget()`. A page that starts with the record still there
  opens that game again, or says why it can't.**
- **The record already exists:** the died-load mark (`tw-load-started` in sessionStorage, game/loading.ts `mark`,
  T-2545/T-3933). It already has the slot (`noteLoadSlot`), it is already cleared by `pagehide` (any navigation, a
  reload the player starts included) and kept across the retry reload (`leavingForRetry`). It is just dropped too
  early, at `gameReady`. This plan keeps it for the whole time the tab holds the game, in two phases: `loading` (as
  today) and `playing` (from `gameReady` on). No second store, nothing derived.
- **Why nothing simpler works:**
  - Leaving `?slot=` in the address would undo T-1196 (a reload from the address bar goes to the menu), would reopen
    a game that crashes as it loads in a loop, and still leaves the graphics reload and the buttons to fix.
  - Fixing only the four buttons leaves the browser's own reload after a tab death (no button is pressed) on the bare
    menu. That is the iPhone case.
- **The three paths after the fix:** a button reload goes through `reloadIntoGame` to `?slot=`. A tab death needs
  no navigation code: the next page in the tab finds the record. The player's own browser reload is unchanged: it
  goes to the menu, because `pagehide` cleared the record.
- Track rules: none touched (0 rows added, 0 removed).

## Every reload path, and what it does after the fix
| Path (from a search) | Today | After |
|---|---|---|
| ui/DemandStopped.tsx:22 "Save and reload" (demand out of memory, error, updated; map stopped drawing) | saves, `location.reload()` to the bare menu | `reloadIntoGame(undefined, true)`: saves, then opens the same game |
| ui/FiguresStopped.tsx:28 "Save and reload" | same as above | same as above |
| ui/NewVersion.tsx:13 "Save and reload" | same as above | same as above |
| ui/ModelStopped.tsx:12 "Reload page" (model down, can't save) | `location.reload()` to the menu | `reloadIntoGame` with no save (new `save: false` option), same game from its last autosave |
| ui/LoadingScreen.tsx:222 graphics lost while the page starts | reloads to the bare address; `pagehide` clears the record: menu | `reloadIntoGame({ save: false })`: the picked game's own address (`reloadTarget()`) |
| Browser reload after a tab death (iOS jetsam, Android renderer kill), while loading | record found: T-3933 retry, then the out-of-memory screen | unchanged |
| Same, while playing (the record was gone) | bare menu, nothing said | record found (phase `playing`): the same retry (half the solving workers, then intercity off, then less detail); then the out-of-memory screen |
| Player's own reload from the browser | `pagehide` clears the record: menu (T-1196) | unchanged |
| game/loading.ts:442 `reloadForRetry` (in-page out of memory while loading) | keeps the record, reloads, retry | unchanged |
| clockSaves.ts:307 `reloadIntoGame`, :335 `toStartMenu`, :279 `switchGame`, :177 `openView` | already address-aware | unchanged; they stay the only navigations |
| SettingsTab.tsx:512 Cores reload; LoadingScreen.tsx:54 Try again; DemandStopped.tsx:13 Play without intercity | already `reloadIntoGame` | unchanged |

## Changes
- **game/loading.ts**
  - `LoadMark` gets `playing?: true`. The effect that clears the mark at `gameReady || demandIdle` sets `playing`
    instead, and writes it once. The died-slot clear stays where it is.
  - Clear the mark only on `pagehide` (as today) and `setLoadFlag(true)` for the next pick (as today).
  - `writeMark` persists `LOAD_FLAG` only when `!mark.playing || mark.slot`; with `mark.playing && !mark.slot` it
    removes the key. The mark stays in memory with `playing: true` either way, so a new game from the menu (no
    `choice.slot`) that is ready before its first autosave still gets `noteLoadSlot(msg.active)` at that autosave and
    is persisted from then on. `?new=1` pages and viewed Community networks never get a slot (see the `saveSlots`
    case), so they leave nothing in sessionStorage while playing.
  - `noteLoad`, `noteLoadWorkers` and `loadStepNow` do nothing while `playing`. This keeps a sessionStorage write out
    of every edit's demand steps, and keeps the watchdog's step text to loads.
  - `loadInHand` returns null while `playing`. Its readers are the in-page retry (oomRetry.ts:72, :82), so a demand
    failure mid-game still shows the stopped note, as today.
  - The `loadFailed` guard (`mark && onLoadFail`) reads "a load in hand" (`!mark.playing`) for the same reason.
  - `noteLoadSlot` follows the active slot while playing, so a game saved under a new name is the one reopened.
  - `lastLoadDied` adds "while playing" to `diedLoadReport` when the record had `playing`. The retry fields are read
    the same way.
- **workers/clockClient.ts `saveSlots` case:** call `noteLoadSlot(msg.active)` whenever `!this.testPage &&
  !msg.viewing` and the active slot is a readable listed slot. Today it only does this for the slot just loaded
  (`loadedInto`). The guard matters: on `?new=1`, `slot` still defaults to `anitabuilder-save-slot` from localStorage
  (line 461-462), which can be a listed slot unrelated to the page. Delete the now-unused `private loadedInto` (field
  and its assignment in the open-result case).
- **workers/clockSaves.ts**
  - `reloadIntoGame` gets an options form with `save: false` for ModelStopped. It goes straight to `reloadTarget()`
    after `afterDrops`, through no `host.leave`.
  - `reloadTarget`'s doc comment: the one address every in-game reload uses.
- **main.ts:** import `openingFrom` from `./workers/clockSaves` (clockClient does not re-export it) and call
  `openingFrom(urlChoice)` as soon as the choice is read, so `reloadTarget()` knows the game before
  the page's setup ends (graphics loss happens there). `ClockClient.start` calls it again; that is harmless.
- **ui/DemandStopped.tsx `DemandStopped`, ui/FiguresStopped.tsx `FiguresStopped`, ui/NewVersion.tsx `NewVersion`:**
  the button calls `reloadIntoGame(undefined, true)`. The `save` prop and main.ts's `saveGame` pass-through go,
  because `leave` saves.
- **ui/ModelStopped.tsx `ModelStopped`:** `reloadIntoGame({ save: false })`.
- **ui/LoadingScreen.tsx `graphicsLostAtStart`:** `reloadIntoGame({ save: false })` in place of `location.reload()`.
  It handles `reloadTarget() === location.href` (reload instead of a no-op replace) and passes the gate. The
  `GL_RELOAD_KEY` once-per-tab guard stays.
- **game/oomRetry.ts:** only the header comment (a death while playing is retried the same way).
- **checks/gates.mjs:** `rawNavigations(text)` counts `location.reload(`, `location.replace(`, `location.assign(`
  and `location.href =` in code (strings and comments blanked with `JS_QUOTED`), and `navigationGate` refuses a change
  that adds any in `trainworld/app/src/**` outside workers/clockSaves.ts and game/loading.ts (`reloadForRetry`): it
  compares `rawNavigations(p.after) > rawNavigations(p.before)` per file, a delta like `shapeOpGate`, so
  SavesPanel.tsx:515 and SettingsTab.tsx:269 (`location.assign(otherChannelHref())`, a switch to the other channel,
  not a reload) stay as they are and are not blocked. The error:
  "the page's game lives in reloadTarget(): go through reloadIntoGame, toStartMenu or switchGame
  (workers/clockSaves.ts)". It sits in `sourceGates` beside `shapeOpGate`. This is a check whose error names the
  fix, not a written rule.
- **docs:** `docs/ui-panels.md` "Loading", the died-load paragraph ([T-3933, T-4396]) gets one sentence: a tab
  that dies while playing opens its game again the same way.

## Readers, from a search (one owner each)
- **Record (`mark`, `tw-load-started`), owner game/loading.ts:** writes in `setLoadFlag`, `noteLoad`,
  `noteLoadWorkers`, `noteLoadSlot`, `reloadForRetry`; read by `lastLoadDied`. Outside: `noteLoad` from
  clockClient.ts:455, :1018, :1198, main.ts:997, demandProgress.ts:294; `noteLoadWorkers` from
  demandClientMemory.ts:609, :621 (no-op while playing, so a later shrink writes nothing); `noteLoadSlot` from
  loading.ts:161, clockClient.ts:1274; `loadInHand` from oomRetry.ts:72, :82; `diedLoad` from oomRetry.ts:44;
  `loadStepNow` from LoadingScreen.tsx:189 and game/diagnostics.ts:36 (the diagnostics "load" part is empty while
  playing, as it is after ready today); `diedLoadReport` from FeedbackPanel.tsx:77; `lastLoadDied`/`retryDiedLoad` from main.ts:209-210.
- **`reloadTarget` / `reloadIntoGame`, owner workers/clockSaves.ts:** LoadingScreen.tsx:47, :54; SettingsTab.tsx:512;
  DemandStopped.tsx:13; and, after this plan, the four stopped notes and `graphicsLostAtStart`.
- **`openingFrom`** (owner workers/clockSaves.ts; clockClient imports it from there, no re-export): clockClient.ts:446,
  plus main.ts after this plan.
- **Navigations today:** DemandStopped.tsx:22, FiguresStopped.tsx:28, NewVersion.tsx:13, ModelStopped.tsx:12,
  LoadingScreen.tsx:222, loading.ts:442, clockSaves.ts:177, :279, :307, :335-336, and the channel switches
  SavesPanel.tsx:515, SettingsTab.tsx:269 (`location.assign(otherChannelHref())`, unchanged).
- **`tw-open-failures`:** not touched. It stays the record of opens the worker refused.

## Deletes
- The `save` prop of DemandStopped, FiguresStopped and NewVersion, and their `saveGame` arguments in main.ts.
  `saveGame` stays for `onGraphicsGone` (main.ts:259).
- The three `save().finally(() => location.reload())` lambdas, ModelStopped's bare reload, and LoadingScreen's bare
  reload.

## What the player will see
On a phone that runs out of memory mid-game, the note still says "Demand ran out of memory, so the game is paused.
Reload the page to start it again." Tapping Save and reload saves and loads the same game again, with its loading
card. The tab's solving workers are already halved by the failure (`rememberPoolCap`). Today that tap lands on the
start menu with no word, which is what both reports describe. The other three notes behave the same way: their
"Save and reload" now goes back into the game. If the phone kills the tab while the player is playing, the page
comes back into the same game, retried with fewer workers (the existing retry notice). A second death in a row
shows the existing "Ran out of memory. Close other apps and tabs, then try again." screen. A reload the player
starts from the browser still goes to the start menu. **No new or changed player text:** every string involved
already promises "start it again", and now the button does it. Changelog item (raw): "Save and reload after the game
runs out of memory, or after a crash on a phone, opens the same game again instead of the start menu." (`--fix`,
area loading).

## Not asked for
- After a tab death while playing, show a short line once the game is back: "The game stopped and was opened again
  from its last save." It's new text, and out of the build unless she wants it.
- The out-of-memory screen's Try again goes to the start menu after a death, which asks before opening that game
  again (T-3940). It could open the died game itself. I'd leave it: that ask is her 11-23 call.

## Edit time and derived state
- Edit time: no change. Fewer sessionStorage writes than today (none while playing). No scan or cache touched.
- Derived state: none new. The record's slot follows `saveSlotsState.active` from one writer (the `saveSlots`
  case).

## Done command, test, budget
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix` (the new gate must pass on
  the tree and refuse a scratch file with a bare `location.reload()`: the builder shows both).
- **One game run** (budget "App logic"), on its own Vite, on a slot made by the player's path
  (`play.mjs reload nyc`, then save to a slot):
  1. Open by `?slot=`. Once ready, set `demandStopped` to "memory" from the page (dynamic import of
     `/src/game/loading.ts` in an evaluate). Click the note's Save and reload. It must land in the same slot,
     loading and then ready, with `saveSlotsState.active` equal to the slot and the start menu not shown.
  2. In the same run, crash the renderer (CDP `Page.crash`) and reload the tab. It must come back into the same
     slot, with `diedLoadReport` saying "while playing". If headless Chrome loses sessionStorage on a crash, stop and
     report that rather than faking the crash.
- `node trainworld/checks/held-saves.mjs` is not needed: the load path in the sim is untouched.
- Screenshot: one, of step 1 landing back in the game (artifacts/trainworld/review/T-7121-reload.png).

## Production files
- app/src/game/loading.ts#setLoadFlag#noteLoad#noteLoadWorkers#noteLoadSlot#loadStepNow#lastLoadDied#loadInHand#loadFailed (and the ready effect)
- app/src/game/oomRetry.ts (header comment only)
- app/src/workers/clockSaves.ts#reloadIntoGame#reloadTarget
- app/src/workers/clockClient.ts (the `saveSlots` case of the message handler; delete `loadedInto`)
- app/src/main.ts (choice read; the `openingFrom` import; the notes' mount)
- app/src/ui/DemandStopped.tsx#DemandStopped
- app/src/ui/FiguresStopped.tsx#FiguresStopped
- app/src/ui/NewVersion.tsx#NewVersion
- app/src/ui/ModelStopped.tsx#ModelStopped
- app/src/ui/LoadingScreen.tsx#graphicsLostAtStart
- checks/gates.mjs#rawNavigations#navigationGate#sourceGates
- docs/ui-panels.md ("Loading", the died-load paragraph, one sentence)

## Estimate and builder
- Similar landings: T-6180 (open and retry addresses, +160/-68) took 108 min; T-3773 (failed opens to the menu) took
  66 min; T-3933 (out-of-memory retry) took 106 min.
- This one is about +110/-40 lines with one game run: **75-90 min**.
- **Builder: Claude Opus.** It is app logic on the save and open path, where a wrong call is quiet: a record left
  behind would reopen a game the player left. Not track work.

VERDICT: simplest
