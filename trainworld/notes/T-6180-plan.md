# T-6180 plan: Try again retries the game that failed to load

Written 12-11 against master 0fe44a9e9, read-only. Background: notes/load-retry-optin-2026-12-11.md section 2. Paths
are under `trainworld/app/src/` unless they start with `trainworld/`. Nothing here was run.

## Simplest model and invariant
- **Cause.** Until a load finishes, the page keeps no record of what it is opening. The worker deletes the pending
  load as it reads it (saveFile.ts `takePending`), `choiceFromUrl` strips `?load=` from the address, and the saves
  state names the slot the open came *from* (`msg.slot = pending.from`). So `reloadIntoGame` reopens that slot.
- **Model: the page's choice is stored once, as the address that opens it, until its open is answered.**
  - `clockSaves.ts` owns one value, `opening`: the address that opens this page's choice again. `ClockClient.start`
    sets it; the open's answer clears it (below, "The open's answer").
  - The pending load stays in storage exactly as long: the worker reads it without deleting it, and the page drops it
    when it clears `opening`.
- **Invariant (I-retry):** while `opening` is set, reloading to it opens the same game the page was opening (the slot,
  or the pending load still in storage); `reloadIntoGame` reloads to `opening` whenever it is set, else to the game
  in hand by today's rule.
- **Why nothing simpler works.**
  - Reload the plain address: the address was stripped, so it opens the start menu.
  - Keep the pending but leave `reloadIntoGame` alone: it still reads the published `active`, which is the "from" slot.
  - Publish "viewing" or the incoming slot before the load: the worker holds no slot for a view and no slot key for a
    file until the load ends (intoView, intoNewSlot). That would be a second flag kept in step with the first.
  - Keeping the pending past `loaded` (so a viewed network that runs out of memory later could also reopen) holds it
    for the whole view session; a second tab's open in that time would replace it, and Try again would open the
    other tab's game. Not done; see "Gaps".

## The open's answer
Every open the worker's init finishes ends in exactly one of three messages, and `openingDone` runs on each:
- `loaded`: a slot, file, backup, view or new game whose load ran (clockMain.ts:801; new games through `newGame`).
- `openFailed`: a load that failed and sent the page to the start menu (clock.worker.ts:320, :342, :374,
  clockPanic.ts:317).
- `snapshot` with `why: "start"` (clock.worker.ts:383, its only sender): the fall-through for an empty slot or an
  empty new game on New York's clock (a `?next=new` New game, a first visit), which sends no `loaded` (found by the
  Neon check, notes/T-6180-check.md). Without it `opening` and the pending would stay for the whole session, and a
  later "Play without intercity trips" would start another empty game in place of the player's slot.
- Not `state`: queued messages (`wholeState`, `anchor`) send states too, so a state is not proof the open ended.
- `failed` (the init threw) clears nothing: the failure screen's Try again should open the same choice again.

## What `opening` is, per choice
`againUrl(choice)` in clockSaves.ts, beside `pageWith` (one function, no table elsewhere):
- **From the address** (`choiceFromUrl`, including the `?next=new` choice it builds): the address as the page opened,
  before stripping. `GameChoice` gets one optional field, `url`, set only there. Keeps `paused`, `trips=off`,
  `real`, `at` exactly.
- **Menu pick of a slot, or a died-load retry** (`{ slot }`, oomRetry.ts `retryDiedLoad`): `pageWith({ slot })`.
- **Menu pick of a file or backup** (`{ pending }`, `fileChoice`, `backupChoice`): `pageWith({ load: "file" })`, plus
  `trips: "off"` when `noTrips`. Any `load` value but "new" reads the pending whatever its kind (StartMenu.tsx:70).
- **Menu New game sheet** (`{ newGame, newSlot, game }`): null. Its spec is not in storage (a real network's bytes
  are transferred to the worker), so Try again goes where it goes today, the start menu. Low risk: an empty city
  has nothing to hang on, and a real network that fails to start already goes back to the menu (`openFailed` "new").

## Changes
- **workers/saveFile.ts**: `takePending` becomes `readPending` (get, no delete) and `dropPending` (delete). The
  doc comment on `PendingLoad` says who drops it.
- **workers/clock.worker.ts `processMessage`** (init): `takePending()` becomes `readPending()`. Nothing else; the
  worker never drops it.
- **workers/clockSaves.ts**
  - `GameChoice` gets `url?: string` (the address it came from).
  - New module state `opening: { url: string | null; pending: boolean } | null`, with `openingFrom(choice)` (sets it
    from `againUrl(choice)`, pending = `!!choice.pending`) and `openingDone()` (clears it; when it was pending,
    `dropPending()`; returns that promise, and does nothing when already cleared). Skip both for `choice.fresh` (a
    check's page never touches storage, T-320).
  - `reloadIntoGame`: work out the target inside `go`, at navigation time, not at the click (the tolerant path waits
    up to 10 s, and `loaded` may arrive meanwhile): `opening?.url` when set, else today's rule.
  - Fold: `reloadIntoGame`'s `hasSlot` and `canReloadIntoGame` repeat the same slot test (`st.at > 0 ||
    slots.some(...) || world has nodes or lines`); one helper both call (`canReloadIntoGame` keeps `.value`,
    `reloadIntoGame` `.peek()`). Behaviour unchanged.
- **workers/clockClient.ts**
  - `start`: `openingFrom(choice)` before anything posts.
  - `receiveMessage`: `openingDone()` first thing in the `"loaded"` case (before its `from === "file"` error break),
    in the `"snapshot"` case when `why === "start"`, and in the `"openFailed"` case, where `toStartMenu()` runs once
    its promise settles (a navigation at once could cut the IndexedDB delete short).
- **ui/StartMenu.tsx `choiceFromUrl`**: read `location.href` before the `history.replaceState`, and put it on every
  non-null choice it returns and on `nextNew.choice` as `url`.
- **Not changed**: LoadingScreen.tsx (Try again and Back to start keep their calls), DemandStopped.tsx
  (`playWithoutIntercity` goes through `reloadIntoGame`, so it is covered), SettingsTab.tsx:499 (guarded by
  `canReloadIntoGame`, false until `loaded`), oomRetry.ts, slots.ts `leave` (still writes a pending only when the
  leave carries one, so a Try again's leave never drops the kept one).

## Readers, from a search (owner: clockSaves.ts for `opening` and the page side of the pending)
- **`takePending` / `pending-load`:** saveFile.ts:1608-1632 (def); clock.worker.ts:26 (import), :280 (call).
  Writers: clockSaves.ts:115 (`openView` from the menu), :179 (`fileChoice`), :186 (`backupChoice`); slots.ts:492
  (`leaveNow`, a switch's pending).
- **`reloadIntoGame`:** clockSaves.ts:234 (def), re-exported clockClient.ts:74; LoadingScreen.tsx:53 (Try again);
  DemandStopped.tsx:13 (`playWithoutIntercity`, called at LoadingScreen.tsx:59 and DemandStopped.tsx:27);
  SettingsTab.tsx:499.
- **`canReloadIntoGame`:** clockSaves.ts:220; clockClient.ts:72; SettingsTab.tsx:16, :499.
- **`GameChoice` made:** StartMenu.tsx:46-78 (`choiceFromUrl`, `nextNew` :74), :257-271 (slot picks), :315-340
  (file and backup picks), :353 (New game sheet); clockSaves.ts:174 `fileChoice`, :183 `backupChoice`;
  oomRetry.ts:43 `retryDiedLoad`. **Used:** main.ts:202, :225, :408, :1012-1016; clockClient.ts:432 `start`;
  loading.ts:124-126 (`waitKey`, `startGameWait`: structural, ignore `url`).
- **`loaded` / `openFailed` / `snapshot` answers:** handled clockClient.ts:1192, :1235, :1370. Sent: clockMain.ts:801,
  clockSaveOpen.ts:486, :490, clock.worker.ts:320, :342, :346-347, :374, :383 (`why: "start"`), clockPanic.ts:317.
  The first one after `start` is the open's answer; later ones (a side switch's "rebuilt", edit snapshots) find
  `opening` already cleared.

## Deletes
- `takePending` (saveFile.ts), replaced by `readPending` and `dropPending`.
- The duplicate slot test inside `reloadIntoGame` (`hasSlot`), folded into the helper `canReloadIntoGame` uses.
- The click-time `to` in `reloadIntoGame`, replaced by the target worked out in `go`.

## What the player will see
When a game stops loading and the failure screen offers Try again, Try again opens the game that was loading: a shared
network from Community opens as that shared network again, a save file or a backup opens it again, a saved game opens
its slot (as before). Before, a shared network or file sent the player back into the game they came from (her
Asahikawa view reopened her Sydney save) or to the start menu. "Play without intercity trips", offered when a load
runs out of memory before the network is in, reopens the same game too. A new game started from the start menu's
New game sheet that fails still goes back to the start menu. No new player text. One changelog item, area saves,
`--fix`: "Try again after a failed load opens the same game again, not the game you came from."

## Edit time
Nothing per edit or preview. One IndexedDB delete per page open whose choice was a pending load.

## Derived state
- `opening` and the stored pending must end together: both cleared in `openingDone`, the only place either is
  dropped on the page side, on the open's one answer (`loaded`, `openFailed`, or the `"start"` snapshot).
- A tab closed or killed mid-open leaves its pending in storage. Harmless: only a page whose address says `?load=`
  or `?next=new` reads it, and every such address comes from a write of a new pending or from this page's own Try
  again. The next pending written replaces it.
- Two tabs: tab B writing a pending while tab A's open is still unanswered would make A's Try again open B's game.
  Today's write-then-take has the same window, a few seconds to minutes; not widened beyond the open.

## Done command, check, fixture
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/t3734-load-gap.mjs http://localhost:<own vite port>/` (whole check, about 3 min with the
  new part; parts 1 and 2 must still pass, since part 2 is Save and quit while a picked file opens)
- `node trainworld/checks/gates.mjs --change fix`
- **The check (a standing one: the bug happened, it is a save-loading path, and it would come back quietly):** add part
  3 to trainworld/checks/t3734-load-gap.mjs, `ONLY=retry`, for `view` and `file`, reusing its set-up (slot A, SB,
  `call('view'|'file')`, `reloadedBy`, routes):
  - from slot A, with `quietMs=5000` in the page address so the failure screen comes quickly (it survives the
    switch's `pageWith`), hold a download the open needs *after* the worker has read the pending (find it by reading
    `loadGame`; a data file the page serves the worker through `serveDataFiles` is the likely one, since routes see
    it); open SB that way; wait for `.loading-screen`; click Try again (`.loading-screen .loading-actions button`,
    the first); release the hold;
  - must show: view: `saveSlotsState.viewing?.name` is "viewed" (as the check's `slots` call reads it) and
    `active` is not A; file: a new slot named "gap check"
    and `active` is not A; both: `readPending()` is null once loaded.
  - On master the view case must FAIL (reopens A); say so in the report with the line it printed.
  - If no hold after the read reproduces in 2 runs, stall the track script as part 2 does (`stallNow`; then the
    worker never reads the pending, which tests the address half only) and say so.
- Budget row: App logic. One game run is the check above. No benchmarks.

## Production files (for `--files`)
- trainworld/app/src/workers/saveFile.ts#takePending#readPending#dropPending#PendingLoad
- trainworld/app/src/workers/clock.worker.ts#processMessage
- trainworld/app/src/workers/clockSaves.ts#GameChoice#reloadIntoGame#canReloadIntoGame#againUrl#openingFrom#openingDone
- trainworld/app/src/workers/clockClient.ts#start#receiveMessage
- trainworld/app/src/ui/StartMenu.tsx#choiceFromUrl
- trainworld/checks/t3734-load-gap.mjs#*
- trainworld/docs/ui-panels.md (the failure screen bullet: "Try again (reload)" says what it opens)
- trainworld/docs/architecture.md ("Switching games reloads the page": the worker reads `pending-load`; the page
  drops it once the open is answered)
- **Overlap with open trees:** none. t6179 (the hang itself) touches the load in the track model, not these files;
  t5900's diff against master is an old hotfix branch with no live edits to them.

## Gaps
- A viewed network that runs out of memory *after* its network is in: "Play without intercity trips" still goes to
  the start menu (as today). Fixing it means keeping the pending for the whole view session; see the model's last
  point. Worth a task only if she meets it; the orchestrator can file it as an ack.
- A tab that died while opening a file or view (iOS): `retryDiedLoad` still says "not in a slot yet" and shows the
  out of memory screen, although the pending is now still in storage. Rare; not filed unless she wants it.
- A retried Community view opens without its like button: the share id rides the reload in sessionStorage
  `tw.community.viewed`, which community.ts:89-96 removes as the first page starts, so the retry has no
  `viewedShare`. The network itself is right. Small; listed with the other two, not filed.

## Estimate and builder
- About 60-80 lines of app code plus about 50 of check. Similar finished runs: T-6178 (loading, 29/24 lines) 10 min,
  T-6165 (54/24) 17 min, T-6167 (41/18) 31 min, all Opus; a Playwright check part on top.
- **About 45 min**, Claude Opus (`builder.py new --model opus`): app logic and saves, not track rework. Saves are on
  her must-have list, so the Neon audit runs before landing.

VERDICT: simplest
edit time ok
derived state: `opening` and the stored pending, cleared together in `openingDone` on the open's one answer
visible: Try again after a failed load opens the game that was loading (shared network, file, backup, slot); New game sheet games still go to the menu
gaps: three, above (a view out of memory after its network is in; a died tab's file or view open; a retried view's like button)
revised 12-11 after Neon's check (notes/T-6180-check.md): the "start" snapshot also ends the open; openFailed navigates after the drop; the check reads `viewing?.name`; the like-button gap listed
