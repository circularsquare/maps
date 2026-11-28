# Code health review 2026-11-28: workers and game state

The clock worker side (`app/src/workers/clock*.ts`, `protocol.ts`, `slots.ts`, `saveFile.ts`, `stateRows.ts`) and `app/src/game/` work, and each piece is carefully commented, but they are getting slower to change. The cost sits in a few places that every feature touches. The edit pipeline in the worker has grown one feature at a time (T-1407, T-2404, T-2766, T-3803, T-4214, T-4272, T-4281), and it is now the hottest code in the app: 208 commits to `clock.worker.ts`, 172 to `protocol.ts` and 136 to `clockClient.ts` since 10-31, with five rounds of "review findings fixed" in the last week. Its rules are lists of op names and message kinds kept in several files, and nothing checks that they agree. The T-2374 split cut the worker into 15 files, but they still behave as one module: they import each other in cycles, share about 60 mutable exports, and no Node check can import any of them without the WASM. Below that, most of `game/` is small single-purpose files in good shape; `game/world.ts` is the exception (two service models side by side). `demandClient.ts` (7,393 lines) and `demand.worker.ts` (3,814) are the biggest files in `workers/`, but they belong to the demand area and are left to that review. This is the first run, so no finding is a repeat.

Sizes are minutes of one agent, calibrated on the T-2374 and T-3734 stage 4 splits (about 25 minutes each).

## 1. Each edit op's traits are lists of op names in many files

**What.** Whether an edit op posts its own state, changes only the service, is only a name change, sends rows first, needs masks, bumps the track version or schedules a demand snapshot is decided by `op.op === ...` chains and name sets in separate places:
- `clock.worker.ts` `handleMessage`: the fare, border, fareRef, loan, link and building branches (936-1015), the snapshot list in `rest()` (1149), and the track-version list in `processMessage` (798)
- `clockFollowUp.ts`: `OWN_STATE_OPS` and `isServiceOp`
- `clockDemand.ts` `nameOnly`, `clockWordLines.ts` `rowsFirst`, `clockEdits.ts` `paidFor`, `clock.worker.ts` `masksFor`
- on the page: `game/editCap.ts`, `game/pending.ts`, `game/world.ts`

There are 112 ops, and nothing makes a new op choose a value for each trait.

**Cost.** This has already caused drift. T-4617 (committed today) added the `border` op. It is handled like the fare ops (it posts money and answers at once) but is missing from `OWN_STATE_OPS`, so `goesAhead` treats it as a main-path edit: it makes the waiting follow-up stand aside and then restarts it. It works, but by accident. The fare list is also written twice, once as the `if` chain in `handleMessage` and once as `OWN_STATE_OPS`.

**Fix.** Add one `workers/editTraits.ts` with `const TRAITS: Record<EditOp["op"], Traits>` (`ownState`, `service` (with the undo/redo case as a function), `nameOnly`, `rowsFirst`, `snapshot`, `bumpsTrack`, `paysNow`, `autosaves`). Because it is a `Record` over the op union, the typecheck refuses a new op without an entry. Then fold the six settings-like branches (fares, border, fareRef, borrow/repay, link, buildings) into one handler driven by the traits. They repeat the same five lines (`plainWord`, the `saves` marks, `sendMoney`/`sendState`, `scheduleSnapshot`, `send edited`).

**Size** 40 min. **P2.**

## 2. The clock worker's message handler is one 560-line function

**What.** In `clock.worker.ts` (1,477 lines), `handleMessage` (895-1456) is a single if-chain over about 40 message kinds, and `processMessage` (571-800) holds init, follow-up routing and the model-down path. The `edit` branch alone is 230 lines. It can answer the edit from four places (`early`, `renamed`, `patched`, `rest`) and is steered by seven booleans (`early`, `hold`, `stops`, `renamed`, `patched`, `noNet`, `trips`). Also long: `clockEdits.ts` `applyInner` (a 419-line switch, which is fine as a switch), `clockMain.ts` `buildState` (172 lines) and `clockClient.ts` `receiveMessage` (304 lines).

**Cost.** `clock.worker.ts` is the file most often changed in the app (208 commits in 4 weeks). Every edit-speed task (T-4214 stages A-E, T-4272, T-4442) had to read and change the edit branch, and the four answer paths are where the review rounds found ordering bugs (T-4311, T-4307, T-4297, the show-at-click final review).

**Fix.** Use a dispatch table by message kind, with handlers in files grouped by kind:
- the settings messages (`opened`, `lineShape`, `hideLines` and the like; see finding 6) to `clockSettings.ts`
- the money and figures messages (`income`, `points`, `regionShares`, `star`, `achieve`) to `clockMoney.ts`
- previews and queries to `clockAsk.ts`
- the edit branch to `clockEdits.ts` as `runEdit`, with its answer decided in one place (a small `answerWhen` that returns early, rows, patched or after the state)

Do this after finding 1, which shrinks the edit branch first.

**Size** 45 min (after 1). **P2.**

## 3. The rules for which message goes before which are spread over many predicates and have no fast test

**What.** Whether a message goes ahead of an edit's follow-up, waits for it, runs it first or leaves it held is decided in `clockFollowUp.ts` by `jumpsAhead`, `waitsFollowUp`, `passesFollowUp`, `passesHeld` and `goesAhead`, plus five sets (`STOP_KINDS`, `HELD_KINDS`, `HELD_QUERIES`, `STOP_QUERIES`, `OWN_STATE_OPS`). `processMessage` combines them in a three-line condition (`clock.worker.ts` 751-756). The page has its own half of the ordering in `clockClient.ts` (the held state and `HOLD_MS`, `patchLog`, the panel-read hold `PANEL_READS`) and in `game/pending.ts`.

**Cost.** This is the code the recent reviews keep finding bugs in: T-4311 (a click on an unanswered segment), T-4297 (held train counts), T-4307 (quick figures), and the T-3932 review fixes. The only checks are headless browser runs (`t4214-waiting-clicks.mjs`, `t2763-edit-lag.mjs`, `t2404-loop.mjs`), which are slow and outside an agent's budget in its tree. In the whole app there is one unit test (`map/roadOneWay.test.ts`).

**Fix.** Sort each message kind (and query `what`) into one table of classes: reads the model only, reads the state, money figures, demand results, changes the model, settings. Then write one pure function, `order(msg, followUp): "go" | "keep" | "runFirst" | "standAside" | "join"`, in a file that imports only types. `processMessage` calls it. Add a Node check (`--experimental-strip-types`, as `t2022-loan-schedule.mjs` does) that walks the table for every message class against every follow-up state (none, held, stop-held, building). This depends on finding 8's leaf state, or on the function taking its inputs as arguments.

**Size** 60 min. **P2.**

## 4. Clock query answers are untyped number arrays, and each layout lives in three places

**What.** The 38 query kinds (`ToClock` `kind: "query"`) are all answered as a bare `Float64Array` (`clock.worker.ts` 1298-1338). Each layout is written in the Rust export, sometimes reshaped in the worker (`passingSpots` as pairs, `linePairs` as a flag then reasons, `doubleUp` as a cost or `-1` then refusal kinds as character codes joined by newlines), and decoded again at the UI call site. The decoders are scattered across `LineInspector.tsx` (`spotsFrom`, `heldFrom`, `limitsFrom`, `marksFrom`), `JunctionInspector.tsx` (`parseJunction`), `RelatedStops.tsx`/`TrainTable.tsx` (`decodeRelated`) and others: 26 `useClockQuery` sites in 13 UI files, plus game/ and map/ callers.

**Cost.** A change to one answer's layout must find every decoder by hand, and the typecheck cannot help because every decoder accepts any `Float64Array`. `lineHeld` answers in two layouts depending on `rows` and the line's period count. A decoder that misses that reads the wrong numbers without any error.

**Fix.** Add a typed answer map in `protocol.ts` (`QueryAnswer = { junction: JunctionInfo; lineRelated: RelatedGroup[]; ... }`) with one decoder per kind in `game/clockAnswers.ts`. `ClockClient.ask` and `useClockQuery` then return the decoded type, and call sites lose their parsers. Keep the wire format as it is.

**Size** 45 min. **P3.**

## 5. lines_info and edges_info are read with hard-coded strides in about 40 places

**What.** `TrackApi.lines_info()` is read as stride 22 with numeric field offsets (`li[i + 2]`, `li[i + 3]`) at 22 sites in 11 files (`clockEdits.ts` 6, `stateRows.ts` 4, `clockFares.ts`, `clockDemand.ts`, `clockMoney.ts`, `clockPatch.ts`, `clockWordLines.ts`, `clockMain.ts`, `clock.worker.ts`, `lineProfile.ts`, `game/complexBuilder.ts`). `edges_info()` and `nodes_info()` are read as stride 10 at about 18 more (`regions.ts` 4, `clockDemand.ts` 4, `clockGround.ts` 3, ...). No constant names the layout on either side. `savedShapes` and `savedHidden` (`clockEdits.ts` 84-99) are the same "ids of lines that exist" loop written twice.

**Cost.** Adding a field to `lines_info` in Rust means changing about 22 readers, and any reader that is missed reads the next line's fields without an error. Nothing has gone wrong yet (the stride has not changed in recent history), but it is cheap to close off.

**Fix.** Add `workers/infoRows.ts` with `LINE_INFO = { stride: 22, id: 0, ... } as const`, `EDGE_INFO` and `NODE_INFO`, plus `eachLine(info, f)` and `lineIds(api)` helpers, and have Rust export the strides (`line_info_stride()`) so a startup assert compares them. Do the lines part now. `edges_info` is track data that track rework (T-4521) may reshape, so its part waits for that merge.

**Size** 30 min. **P2.**

## 6. Every saved setting is wired by hand through about 8 places

**What.** A setting kept in the save header and mirrored on the page passes through many places. Hidden lines (T-3420) is an example:
- `protocol.ts`: two messages, `hideLines` and `hiddenLines`
- `clockState.ts`: `hiddenLines` and `putHiddenLines`
- `clock.worker.ts`: read from the header at load (369), reset for a new game (443), the message (916)
- `clockEdits.ts`: `savedHidden`, and the reset in `newLineShape`
- `clockMain.ts`: sent after a load (673)
- `clockClient.ts`: the sink in the constructor and the case in `receiveMessage`
- `game/lineVisibility.ts`: `setHiddenLinesSink`, `takeHiddenLines`
- `saveFile.ts`: the `SaveHeader` field

Line shapes, new-line headways, hand order, home, the guide, `bindNew`, diagram cities, opened zones and `demandFine` each repeat the same pattern.

**Cost.** Each new setting is about 10 small edits in 8 files, and the load-reset and new-game-reset steps are the ones that get missed (T-3420 needed the "new line or copy is shown whatever a deleted line of its id was" fix). This is a large share of `protocol.ts`'s 172 commits.

**Fix.** Use one generic channel: `ToClock { kind: "setting"; key; value }` and `FromClock { kind: "settings"; values }`, with a registry of header keys, each with `clean(raw)` (from the header), a default, and whether it is outside the undo history. The worker reads, resets and saves all of them in one loop, and the page side gets `settingSignal(key)`. Settings with real worker logic (`lineShapes` pruning dead lines) keep a hook in their entry.

**Size** 60-90 min (move a few settings per stage). **P3.**

## 7. Two service models side by side: three levels and period rows

**What.** A line with 3 or fewer periods has no `rows` (`stateRows.ts` `periodsOf`, line 258) and is edited through the three-level API in `game/world.ts` (`setTrainCount`, `setHeadway`, `weekendShown`, `setWeekendCount`, `stepWeekendHeadway`, `headwaysOfTrains`, ...). A line with more periods uses the row API (`setRowCount`, `setRowHeadway`, `rowWeekendShown`, ...). Each row function starts with `if (!...rows) return <three-level function>(...)`, so lines 184-910 of the 1,162-line `world.ts` hold every service rule twice. The worker carries both sets of ops (`setTrainCount`/`setHeadway`/`weekendShare`/`weekendCounts` next to `setRowTrains`/`setRowHeadways`/`rowWeekend`) and both query layouts (`line_held` next to `line_row_held`, finding 4). `stepWeekendCount` has no caller at all.

**Cost.** A service rule change (a cash check, a weekend step, a headway limit) has to be made in both functions. The UI calls only the row functions, so a mistake on the three-level side only shows on 3-period lines.

**Fix.** Always send `rows` (a 3-period line is 3 rows) and delete the three-level functions and their ops from the page. First check in `sim/` whether `line_rows`, `line_row_trains` and `set_line_row_headways` already cover 3-period lines. If the Rust side keeps the two models apart, this grows into a sim task (another area). `stepWeekendCount` can go now.

**Size** 60 min if the sim's row API already covers 3 periods (to confirm first). **P3.**

## 8. The clock worker's 15 files share global mutable state and import each other in cycles

**What.** Since T-2374, `clockState.ts` holds about 60 `export let` bindings with 55 `put*` setters, and `clockMain`, `clockGround`, `clockMoney`, `clockDemand` and `clockFollowUp` hold about 37 more. `clockState` imports back from `clockMain`, `clockMoney`, `clockDemand`, `clockFares`, `clockPanic` and `slots`, so even the state module has no bottom. Nearly every `clock*.ts` imports `clockMain`, `clockState` and `clockFollowUp` (82 internal imports). The `saves` object in `slots.ts` is a 30-field bag of flags, written 38 times from `clock.worker.ts`, and 15 of those are the same line, `saves.dirty = saves.edited = true; saves.editAt = Date.now()`.

**Cost.** No piece can be imported by a Node check without loading the whole worker and the WASM, which is what blocks finding 3's test. Understanding any change means reading across most of the 15 files.

**Fix.** Do it step by step:
- (a) make `clockState.ts` a leaf by moving its helpers that call out (`sendTrips`, `firstBuiltAt`, `gameNow`, `startFares`, `afterLoadPanic`) to their owners
- (b) add `markEdited()` in `slots.ts` for the 15 repeated lines
- (c) leave the larger untangling to findings 2 and 3, which move code along the new lines anyway

**Size** 30 min for (a) and (b). **P3.**

## 9. clockClient.ts holds money rules inside its constructor

**What.** `clockClient.ts` is 2,415 lines. Its constructor (1303-1490) sets up effects that hold game rules, not transport:
- the income stand-in for a line being recalculated (T-2773, T-4615: a "change" line is paid its settled figures, a "build" line its current ones)
- the deltas of the per-line income and points tables (T-4284)
- the regional shares in idle time (T-1021)
- the star goals (T-685, T-3509)
- the riders sent per kind of day

**Cost.** Anyone working on fares or money has to know that part of the money rule lives in the worker client's constructor. `code-map.md` points to `game/money.ts` for income.

**Fix.** Move the outgoing feeds to `game/clockFeeds.ts` (or into `money.ts` and `points.ts`), each a function `startIncomeFeed(post)` that the constructor calls. `receiveMessage` can stay a switch.

**Size** 30-40 min. **P3.**

## 10. saveFile.ts mixes the save format with IndexedDB storage

**What.** `saveFile.ts` (1,293 lines) holds two different things:
- the format: `SaveHeader`, encode, decode, check and the error kinds (lines 1-480)
- the IndexedDB store with about 10 key spaces: slots, backups and their tiers, clips, sync records, cloud deletes, unreadable and deleted copies, demand caches and their net and ahead keys, the pending load, and the slot lease

**Cost.** Its 60 commits in 4 weeks are mostly new header fields and save levels (SAVE_LEVEL is now 44), and each one has to page past the storage code. The demand cache keys here are also read by the demand area's `demandCache.ts`.

**Fix.** Split it, unchanged in behaviour, as T-3734 stage 4 did for `slots.ts`: `saveFormat.ts` (header, encode, decode, check), `saveStore.ts` (the database, retries, slots, leases) and `saveExtras.ts` (backups, clips, demand caches, pending).

**Size** 25 min. **P3.**

## Next time

- Save the outline script I wrote for this run (function lengths by brace matching, plus `git log --name-only` churn per file) as `tools/code_health.mjs`, so each area agent starts from the same numbers and runs can be compared week to week.
- Say in the brief which files in `workers/` belong to the demand area (`demand*.ts`, `commuters*`, `selectionMerge`, `cacheWrite`). The folder mixes both areas.
- `git log -S` over the whole app is slow (about 15 s a pattern); `-G` limited to one folder is enough.
- Unrelated to the code, found on the way: an empty untracked `C:\Users\anita\projects\maps\clockClient.ts` (0 bytes, from 11-23) sits at the maps root, and so does `scratch_probe.js`. They look like an agent's leftovers and can probably be deleted.
