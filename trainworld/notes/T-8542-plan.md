# T-8542 plan: the messages nobody sends go, a new game starts on fresh state, one function handles a failed opening

Planner, 2026-12-31, read against master 73ad460d4. Nothing was built or run. Paths in the text are under `trainworld/app/src/workers/` unless they start otherwise.

**This differs from the task's model.** "A clock worker opens exactly one game" is false, so `openSave` stays whole and no per-game state object is built. Finding 1's holiday bug does not exist. What is left is smaller: findings 2 (minus `import`) and 5, and the part of finding 1 about `newGame`.

## What the code does

**Refuted: one game per worker.** Two routes put a second game into a running worker:
- **A player's:** `openOnAccount` (slots.ts:400) calls `loadGame` in the message queue (slots.ts:458) when a signed-in player opens a game whose account copy is newer and nothing changed here. The local copy is already open and the newer one replaces it, with no reload.
- **The checks':** the `import` message. Finding 2 calls it unsent because it searched for double quotes. `checks/lib.mjs:127` `importSave` sends it, as do `tools/perf_bench.mjs:596` and `tools/fps_bench.mjs:365`; 8 checks and `checks/lib/play.mjs` use `importSave`. It stays: it is how the tools load a save, and it goes through the same `loadGame` as the account copy.

**Refuted: a recovery needs the resets.** `rebuildModel` (clockPanic.ts:291) runs `openNetwork` and `restart`. It never calls `openSave` or `newGame`, and it must keep every `cs` field, since the fields are the game the player has.

**Refuted: the stale holiday key (finding 1).** `cs.holidaysSent` mirrors `TrackApi.boarding.holidays` (boarding.rs:525). A load replaces `TrackApi.w` (saves.rs `open_save`), not `boarding`; `clear_riders` calls `Boarding::clear` (boarding.rs:648), which leaves `holidays` alone. So after a load the key and the table still agree. Only a new `TrackApi` empties the table, and `replaceModel` clears the key there (clockPanic.ts:238). `cs.rowsSent` mirrors `w.svc.cal`, which a load does replace, and `openSave` clears it (:359). Both are right as they are. **No player fix, no changelog line.** Clearing them in `restart` would be needless work.

**Proved: `newGame` only runs on fresh state once its message goes.** Its other two calls are in `init` (clock.worker.ts:394, :415).

## Model
**Invariant: a new game starts in a worker that has held no game; every later game in that worker comes through `loadGame`, which sets each field from the file.**
`newGame` then only sets what the player's choice (`NewGameSpec`) decides. Every other field already has its starting value in `cs`.

Why not state built new per game: `openSave`'s 25 lines are not a reset. Each reads a field out of the save's header, so an object would need the same 25 lines, and every reader of `cs.x` would change.

What would be simpler still: reload the page for a newer account copy too. Not proposed: the player would see the game open twice, and a copy that fails to load must leave the slot as it was (T-3788).

## Question 1: every way a game is opened
| Way | Route | Ends in |
|---|---|---|
| Title screen: a save, or New game | `client.start(choice)`, main.ts:462, :1172 | the worker's first game (`init`) |
| Real network | New game sheet, StartMenu.tsx:236, always with `newSlot` | first game |
| New game while playing | `newGame`, clockSaves.ts:284, `?next=new` | page reload |
| Open a file | `importGame`, clockSaves.ts:276, `?load=file` | page reload |
| Open a backup | `backupPending`, clockSaves.ts:271 | page reload |
| Another saved game | `manageSaveSlot("open")`, clockSaves.ts:125 | page reload |
| Community: view a map | `openView`, clockSaves.ts:193 | page reload |
| Community: Share again | community.ts:255, `manageSaveSlot("open")` | page reload |
| Game with a mod | the New game sheet's spec (`spec.mod`) | as New game |
| Calculate trips | `calculateTrips`, clockSaves.ts:204 | page reload |
| **Newer account copy** | `openOnAccount`, slots.ts:458 | **stays in the worker** |
| Panic recovery | `rebuildModel`, clockPanic.ts:291 | stays, same game, `openNetwork` only |
| Side switch | `flipSide`, clock.worker.ts:1139 | stays, same game, `restart` only |
| **Checks and tools** | `import` | **stays in the worker** |
| groundOrder.test.ts:623 | `newGame` message, its only sender | stays (this plan changes it) |

## Question 2: the fields
**`openSave`:** all stay. The account copy and `import` load over a game in hand, so each must be set from the file. `lineShares`, `upkeepFactor`, `rowsSent`, `todayLast`, `goneLineFares` and `heldCharges` are true resets and are needed for the same reason. A recovery uses none of this.

**`newGame` and `setNewGame`**, against the starting value:
| Field | Before the first open | Now |
|---|---|---|
| `currency`, `demandFine`, `demandBuilt`, `demandCosts`, `home`, `busesOpposite`, `legacyAsked`, `typesAsked`, `borders`, `loan`, `stars`, `goals`, `bought`, `achievements`, `lineNotes`, `lineShapes`, `madeSymbols`, `hiddenLines`, `drawings`, `diagramCities`, `diagramInside`, `newLineCars`, `newLineWeekendShare` | the same value, clockState.ts:313-396 | line goes |
| ledgers, `lineDays`, `heldCharges`, `goneLineFares` | empty; `settle` does nothing before `saves.initDone` (`canSettle`, clockMoney.ts:289) | line goes |
| `panicState.lastEdit`, inactive cities | empty, on the page too | line goes |
| model's cash, fleets | `newModel` sets `START_CASH`; `TrackApi::new` has fleets 0 | line goes |
| mode, start zone, `opened`, `guide`, lineage, `modded`, `newLineHeadway`, `fares` | decided by the choice or this page | stays |
| `load(emptyTrack)`, `forgetTrackGround`, `set_right_hand` | | stays: whether a decoded empty network equals `TrackApi::new`'s in every flag is a Rust question, not worth it for two lines |

`init`'s fallback after a failed real network (the lines after `if (msg.newSlot)`) would run `newGame` on used state. It can't be reached: `game.real` comes only from the New game sheet or a pending new game, and both set `newSlot`; `?new=1` builds a game without `real` (StartMenu.tsx:51). It goes.

## Question 3: a failed opening today, all kept
Each ends on the start menu (`openFailed`, clockClient.ts:1313). For `slot` and `new` the notice is "{name} could not be opened."; for `file`, `restore` and `view` it is the reason itself (openFailures.ts:74). A slot's card also shows the reason.
| Copy | `from` | Reason when neither a panic nor memory | Only here | Console |
|---|---|---|---|---|
| picked game (clock.worker.ts:353) | file, view, restore (with the backup's slot) | the error's own message | | none |
| saved game (:371) | slot | `SAVE_DAMAGED` if damaged, else `loadFailKey` | kept aside, marked, good copy found, all after the panic is dealt with and before the slot is let go | "last game did not load", not for a newer save |
| real network (:398) | new | `loadFailKey` | | "real network did not load" |
| unreadable record (:422) | slot | `SAVE_DAMAGED` (from `openFailReason`) | | none |
| account copy (`failInPlace`, clockPanic.ts:395) | slot | `loadFailKey` | `badRev` written by its caller first | "account copy did not load" |

The finding missed the fifth copy. The outer catch's other branch (`failed`, the failure screen) is a different ending and stays.

## Question 4: running work
- **t8473b (T-8473 landing 2) edits `clockSaveOpen.ts`: `loadGame`, `openSave`, one line of `newGame` and the import line.** This plan rewrites `newGame`. **Start after it is on master**; it can't be avoided, as `newGame` is where the lines are. realSave.ts and newGame.ts are not touched.
- t8484c: protocolState.ts is not touched (the `openFailed` message keeps its shape).
- t8438 adds `useBuildSettings` to clockPanic.ts and edits its import line in clock.worker.ts: a one-line merge for whichever lands second.

## Changes
1. **clockPanic.ts:** `failInPlace` becomes `failOpen`. It takes the error, `from`, `name`, and optionally the slot, the reason to give (default `loadFailKey`) and the panic's message if the caller has already dealt with the panic. In order: `afterLoadPanic` if it is a panic not yet dealt with, `letGoSlot`, send `openFailed` with `openFailReason`. It logs nothing: callers keep their own console lines, since checks fail on new console errors. Callers read `saves.activeSlot` before calling, because `letGoSlot` clears it.
2. **clock.worker.ts**
   - `dispatch`, `init`: the four copies call `failOpen`. The saved game's keeps `afterLoadPanic` first and passes its message on. The unreachable fallback goes, so `if (msg.newSlot)` goes too.
   - `bindSlots`: `openFailed` calls `failOpen` with the active slot, then logs as today.
   - `dispatch`: `newGame` leaves the three conditions; `import` stays in them. In the `trackVersion` line the `saveSlot` clause goes too: it was there for `open`, and no other slot action changes track.
3. **clockSaveOpen.ts:** `setNewGame` folds into `newGame`, which keeps only the "stays" rows above. `whole` handles `import` and `export` only.
4. **slots.ts**
   - `manageSlot`: the `open` branch goes. `renameSlot`, `removeSlot` and the rest keep their behaviour.
   - `intoNewSlot`: `writeNow` goes. Both callers left pass true.
5. **clockSaves.ts `manageSaveSlot`:** its action type is the message's plus `"open"`. `open` always ends here: another slot reloads the page, the slot being played does nothing (today the worker only sends the slot list again). Callers and checks stay as they are.
6. **protocolEdits.ts, clockFollowUpOrder.ts, stopSign.ts:** `newGame` and the `open` action leave the types and tables. `import`'s comment says who sends it: checks and tools.
7. **ledgerStore.ts:** `clearLedgers` goes (no caller left).
8. **groundOrder.test.ts, case 8** ("another game opens while the ground's state is owed"): opens the second game with `import`. Its bytes come from `saveBytes()` right after the worker's first game opens, before the test replaces the timers, so the second game is empty as today. Wait for `loaded` the way the test waits for `openEnded`. The expected results don't change. If it doesn't work in 2 tries, call `loadGame` with those bytes in the worker's queue, as the account copy does.
9. **docs/architecture.md, "Switching games reloads the page":** its last sentence names the two loads that stay in the worker: a newer account copy, and the checks' `import`.

## Deletes
- `ToClock` `newGame`, and its branch in `whole`, `dispatch`, `CLOCK_MSG_CLASS` and `GOES_FIRST`
- `saveSlot` action `open`, and its branch in `manageSlot`
- `setNewGame`; the lines of `newGame` that set a starting value again
- `failInPlace` and the four written-out copies of a failed opening
- `init`'s empty game after a failed real network
- `intoNewSlot`'s `writeNow`; `clearLedgers`

No old saves are involved and nothing is left for a later landing.

## Readers (from a search)
- **`newGame` message:** clock.worker.ts:461, :488, :502; clockSaveOpen.ts:512-538; clockFollowUpOrder.ts:81; stopSign.ts:73; protocolEdits.ts:564; groundOrder.test.ts:623. Owner after: none.
- **`newGame()` in clockSaveOpen.ts:** clock.worker.ts:394, :415; clockSaveOpen.ts:537 (goes). The page's `newGame` (clockSaves.ts:284) is another function and stays.
- **`setNewGame`:** clockSaveOpen.ts:484. **`clearLedgers`:** clockSaveOpen.ts:492.
- **`open` action:** slots.ts:783; clockSaves.ts:125. Through `manageSaveSlot`: community.ts:255; checks/t988-cloud.mjs:333; checks/t3734-load-gap.mjs:135.
- **`intoNewSlot`:** clock.worker.ts:352; clockSaveOpen.ts:534, :537 (goes).
- **`failInPlace`:** clock.worker.ts:68, called at slots.ts:461. **`openFailReason`:** clock.worker.ts:358, :384, :403, :422; clockSaveOpen.ts:544 (`import`, stays); clockPanic.ts:399.
- **`cs.trackVersion`:** clock.worker.ts:481, :507; clockDemand.ts:184, :186; clockPanic.ts:359. None waits for a slot action.

## What the player will see
Nothing. The start menu's notices and card lines after a failed opening are word for word the same. No strings, no changelog item, no wiki change.

## Not asked for
Nothing.

## Edit time, derived state, rules
- **Edit time:** unchanged; no work is added to an edit or preview.
- **Derived state:** none added.
- **Track rules:** no rows added or removed. **Goals:** none made less true.

## Production files
- `trainworld/app/src/workers/clockPanic.ts#failInPlace#failOpen` (`failOpen` is new and replaces `failInPlace`)
- `trainworld/app/src/workers/clock.worker.ts#dispatch#bindSlots`
- `trainworld/app/src/workers/clockSaveOpen.ts#setNewGame#newGame#whole`
- `trainworld/app/src/workers/slots.ts#manageSlot#intoNewSlot`
- `trainworld/app/src/workers/clockSaves.ts#manageSaveSlot`
- `trainworld/app/src/workers/protocolEdits.ts#ToClock`
- `trainworld/app/src/workers/clockFollowUpOrder.ts#CLOCK_MSG_CLASS`
- `trainworld/app/src/workers/stopSign.ts#GOES_FIRST`
- `trainworld/app/src/workers/ledgerStore.ts#clearLedgers`
- `trainworld/app/src/workers/groundOrder.test.ts`
- `trainworld/docs/architecture.md`

## Done
- `npm run check --prefix trainworld/app`
- `npm run test:ts --prefix trainworld/app src/workers/groundOrder.test.ts`, and the same for `clockPanic.test.ts` and `stopSign.test.ts`
- `node trainworld/checks/t5495-clock-msg-table.mjs` (every message has a class)
- **One game run:** `node trainworld/checks/t3395-saves.mjs <own Vite>`. It opens damaged saved games and reads what the start menu says, which covers `failOpen` for a slot. (Its damaged file is refused by the page before a worker sees it.) It builds a server from ../shonei-server. Master's result today is not known to me: if a line fails, run master once and compare.
- **By `play.mjs`, in the same Vite:** one new game from the start menu, left-hand side and Sandbox. It opens empty, paused, trains keeping left, with the first-game guide as on master.
- The picked file, real network, unreadable record and account copy failures are read, not run: each is one call with the table's values.
- `node trainworld/checks/gates.mjs --change refactor`
- Fixture: the ones those tests have. No new test.

**Stop and report** if a "line goes" field turns out to be set before `init` calls `newGame`; keep that line and name who sets it.

## Estimate
About 120 lines removed, 55 added. 45 minutes: T-8538 (21 added, 35 removed) took 29 from launch to landing, T-8540 (78 added, 99 removed) took 25; this adds a check with a server build. Builder: Sonnet, as every choice is made here.

VERDICT: simplest that changes nothing a player sees

## After the check (this wins over the steps)
1. In `init`'s outer catch, `letGoSlot()` stays on the branch that isn't a `StorageReadError` when that one goes to `failOpen`.
2. `t3395-saves.mjs`: only if it fails in your tree, run it once on master too, and count only what master doesn't have.
