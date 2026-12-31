# Code health: app workers and sim bridge (reading only)

Overall, the worker/sim bridge is in good shape: loading/failure state (`game/loading.ts`, `DemandClientPacks`), money/points rules (`moneyRules.ts`/`pointsRules.ts`/`regionRules.ts` shared with `clockWorked.ts`), and stored modes (`clockDemand.ts`, `demandPack.ts`) have single owners and no mode guessing. Five concrete issues remain — none overlap held files (`realSave.ts`, `newGame.ts`, `modSettings.ts`, `protocolState.ts`, `realJoin*`, `en.json`, `sim/src/track/wasm/{lines,platforms,saves}.rs`) or prior reviews.

## Findings

### 1. Worker calendar/today caches cleared in three places with three different subsets (Categories 2 & 4)
- **Where:** [clockPanic.ts:238](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPanic.ts#L238) (`cs.rowsSent = ""; cs.holidaysSent = "";`), [clockSaveOpen.ts:357-359](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L357-L359) (`openSave`: resets `todayState.todayGen++`, `todayState.todayLast = null`, `cs.rowsSent = ""` — **misses `cs.holidaysSent`**), [clockSaveOpen.ts:477-509](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L477-L509) (`newGame`: resets **none of them** nor `newClipBox()`), and [clockMain.ts:928-976](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L928-L976) (`restart`: runs after every load/new game/rebuild, yet resets none of them).
- **Disagreement:** `TrackApi::load` replaces `TrackWorld` and wipes its holiday/row tables, but `openSave` leaves `cs.holidaysSent` holding the previous game's key; if `syncHolidays()` ([clockState.ts:87](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockState.ts#L87)) matches that stale key after a reload/recovery, `set_line_holidays` is skipped and lines run ordinary service on national holidays. `openSave` (L408-438) and `setNewGame`/`newGame` (L454-508) also hand-reset ~25 `cs.*` fields twice.
- **One owner:** Clear `cs.rowsSent`, `cs.holidaysSent`, `todayState.todayGen`/`todayLast`, and `newClipBox()` once in `restart()` (`clockMain.ts:928`); share one `resetGameState` helper between `openSave` and `newGame` in `clockSaveOpen.ts`.
- **Lines:** ~45 removed, ~20 added. **Risk:** Verify `restart("sideSwitched")` still wants `rowsSent`/`holidaysSent` re-synced (harmless, idempotent). **Player sees:** Fixes stale holiday calendars after in-worker loads/recoveries. **Check:** `npm run check` + `groundOrder.test.ts` + unit test asserting `holidaysSent` clears on `restart`.

### 2. Dead in-worker game-switch messages left over after page-reload switching (Categories 3 & 5)
- **Where:** [protocolEdits.ts:562,564](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/protocolEdits.ts#L562-L564) (`import`, `newGame`), [clockSaveOpen.ts:512-551](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L512-L551) (`whole`), [clock.worker.ts:461,488,502](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L461), [clockFollowUpOrder.ts:79,81](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockFollowUpOrder.ts#L79-L81), [stopSign.ts:73](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stopSign.ts#L73), and [slots.ts:783-805](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/slots.ts#L783-L805) (`manageSlot` `action === "open"`).
- **Proof:** Since T-1196, `switchGame` reloads the page via `pending` storage, and [clockSaves.ts:125](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaves.ts#L125) intercepts `manageSaveSlot("open", key)` when `key !== active`. Greps: `git grep -n 'kind: "import"' trainworld` → 0 matches; `git grep -n '"newGame"' trainworld/app/src trainworld/checks` → 0 production senders (only [groundOrder.test.ts:623](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/groundOrder.test.ts#L623)).
- **One owner:** Page-reload `init` (`pending` / `slot` / `newSlot`) is the sole game-open path; drop `import`/`newGame` from `ToClock` and the unreachable `action === "open"` body in `slots.ts`.
- **Lines:** ~65 removed, ~8 added. **Risk:** Update `groundOrder.test.ts:623` to invoke `newGame()` directly. **Player sees:** None. **Check:** `npm run check` + `groundOrder.test.ts` + `t5495-clock-msg-table.mjs`.

### 3. Five unread fields populated, cloned, and cached on every `NetworkSnapshot` (Category 3)
- **Where:** [protocolDemand.ts:21,35,41,60,96](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/protocolDemand.ts#L16-L100) (`NetworkSnapshot.city`, `SnapshotStation.name`, `SnapshotStation.platform`, `SnapshotLine.name`, `SnapshotLine.turnaroundS`), written in [clockDemand.ts:461,560,572,587,800](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L461) and ignored by the sole consumer `serviceFromSnapshot` ([demandClientCores.ts:396-420](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientCores.ts#L396-L420)).
- **Proof:** `git grep -n "onNetworkSnapshot" trainworld/app/src` → only [main.ts:1136](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L1136) (`submitNetwork`); `git grep -n "turnaroundS" trainworld/app/src/workers` → only `protocolDemand.ts:96`, `clockDemand.ts:572` (plus unrelated `clockSnapshot.ts:554`). Every service edit calls `stateRows.nameOf` for every built station and `a.line_name` for every running line, clones those strings across `postMessage`, and stores them in IndexedDB (`CacheAhead.snapshot`).
- **One owner:** `NetworkSnapshot` carries only what `serviceFromSnapshot` reads; drop the 5 unread fields.
- **Lines:** ~20 removed, ~5 added. **Risk:** Bump or check `CacheAhead` compatibility (older cached snapshots simply have extra ignored keys). **Player sees:** None (slightly faster snapshot builds and smaller demand cache entries). **Check:** `npm run check` + `demandKept.test.ts` + `cityBubbles.test.ts`.

### 4. Eleven `#[wasm_bindgen]` methods on `TrackApi` with zero JS/TS callers (Category 5)
- **Where:** [upgrades.rs:150,165,199](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/upgrades.rs#L150-L201) (`add_passing_tracks`, `passing_cost`, `line_waits`), [service.rs:413](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L413) (`line_delays`), [links.rs:350,650,750,755](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L750-L757) (`line_build_cost`, `delete_pieces`, `removal_lines`, `removal_parts_lines`), [money.rs:195](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L195) (`line_upkeep`), [boarding.rs:71](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/boarding.rs#L71) (`today`), [draw.rs:621](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L621) (`trace_route`).
- **Proof:** `git grep -n "add_passing_tracks\|passing_cost\|line_waits(\|removal_lines\|removal_parts_lines\|delete_pieces\|line_build_cost\|line_upkeep(\|trace_route(\|\.today(\|\.line_delays(" trainworld/app/src/workers trainworld/app/src/game trainworld/app/src/ui trainworld/app/src/map trainworld/checks trainworld/tools` → 0 JS/TS call sites (only comments in `upgradeRules.ts` and `protocolEdits.ts`, and Python `date.today()`). Each was superseded (`line_waits_in`, `line_delays_in`, `delete_parts`/`delete_pick`, `removal_report`, `line_upkeep_periods`, `past_day`, `trace_start`/`trace_kind`/`trace_road`).
- **One owner:** Move test-only helpers to `#[cfg(test)] impl TrackApi` and delete any with no Rust callers either.
- **Lines:** ~60 removed from WASM exports/glue, ~10 added (`#[cfg(test)]` blocks). **Risk:** Low; `cargo test` catches any Rust test caller. **Player sees:** None (smaller track WASM). **Check:** `agent_cargo.py test` + `agent_cargo.py wasm` + `npm run check`.

### 5. Startup open-failure handling repeated 4× in `clock.worker.ts` (Category 4)
- **Where:** [clock.worker.ts:353-359](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L353-L359) (`picked` file/view/restore), [L371-387](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L371-L387) (`stored` slot), [L398-406](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L398-L406) (`msg.game.real`), and [L416-427](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L416-L427) (outer catch).
- **One owner:** One `failOpen(from, name, err, slot?, fallback?)` helper in `clock.worker.ts` running `afterLoadPanic`, `letGoSlot()`, `openFailReason`, and `send({ kind: "openFailed", ... })`.
- **Lines:** ~28 removed, ~12 added. **Risk:** Preserve slot-only `unreadableKey`/`markDamaged`/`rescueGood` before calling `failOpen`. **Player sees:** None. **Check:** `npm run check` + `clockPanic.test.ts`.

---

## Tasks (best first)

1. **Worker calendar, today, and clip caches reset in one place on every game load**
   - *Context:* `cs.rowsSent`, `cs.holidaysSent`, `todayState.todayLast`, and `newClipBox()` are cleared in three different places with different subsets (`openSave` skips `cs.holidaysSent`, `newGame` skips all of them, and `restart` clears none). `openSave` and `setNewGame`/`newGame` also duplicate the ~25-field `cs.*` reset.
   - *Goal:* Centralize the per-game cache resets in `clockMain.ts` `restart()` and share one `resetGameState` helper between `openSave` and `newGame` in `clockSaveOpen.ts`.
   - *Files:* `trainworld/app/src/workers/clockMain.ts`, `trainworld/app/src/workers/clockSaveOpen.ts`, `trainworld/app/src/workers/clockPanic.ts`
   - *Effort:* 30 min. *Overlap:* None with tasks 2–5 except `clockSaveOpen.ts` with task 2.

2. **Dead in-worker game-switch messages (`import`, `newGame`, `saveSlot.open`) are removed**
   - *Context:* Game switches have used page reloads since T-1196, leaving `ToClock` `import` (0 senders), `newGame` (0 production senders; 1 test call), and `manageSlot`'s 20-line `action === "open"` body unreachable. Keeping them forces every follow-up/sign/panic table to carry dead branches.
   - *Goal:* Remove `import` and `newGame` from `ToClock` and its dispatch tables, remove the unreachable `open` branch in `slots.ts`, and update `groundOrder.test.ts` to call `newGame()` directly.
   - *Files:* `trainworld/app/src/workers/protocolEdits.ts`, `trainworld/app/src/workers/clockSaveOpen.ts`, `trainworld/app/src/workers/clock.worker.ts`, `trainworld/app/src/workers/clockFollowUpOrder.ts`, `trainworld/app/src/workers/stopSign.ts`, `trainworld/app/src/workers/slots.ts`, `trainworld/app/src/workers/groundOrder.test.ts`
   - *Effort:* 30 min. *Overlap:* `clockSaveOpen.ts` with task 1; `clock.worker.ts` with task 5 (can fold task 5 here).

3. **`NetworkSnapshot` drops five unread station/line fields**
   - *Context:* `clockDemand.ts` populates `city`, `station.name`, `station.platform`, `line.name`, and `line.turnaroundS` on every snapshot, cloning them across `postMessage` and storing them in IndexedDB (`CacheAhead`), even though `serviceFromSnapshot` (the only consumer) reads none of them.
   - *Goal:* Remove the five unread fields from `NetworkSnapshot` and stop computing/packing them in `clockDemand.ts`.
   - *Files:* `trainworld/app/src/workers/protocolDemand.ts`, `trainworld/app/src/workers/clockDemand.ts`, `trainworld/app/src/game/cityBubbles.test.ts`
   - *Effort:* 20 min. *Overlap:* None.

4. **Eleven uncalled `TrackApi` WASM exports move off the JS boundary**
   - *Context:* Eleven `#[wasm_bindgen]` methods (`add_passing_tracks`, `passing_cost`, `line_waits`, `line_delays`, `line_build_cost`, `delete_pieces`, `removal_lines`, `removal_parts_lines`, `line_upkeep`, `today`, `trace_route`) have zero JS/TS callers across `app/src/`, `checks/`, and `tools/`, having been superseded by newer period/report/trace methods.
   - *Goal:* Move the test-used methods to `#[cfg(test)] impl TrackApi` and delete any with no Rust callers either, regenerating the track WASM bindings.
   - *Files:* `trainworld/sim/src/track/wasm/upgrades.rs`, `trainworld/sim/src/track/wasm/service.rs`, `trainworld/sim/src/track/wasm/links.rs`, `trainworld/sim/src/track/wasm/money.rs`, `trainworld/sim/src/track/wasm/boarding.rs`, `trainworld/sim/src/track/wasm/draw.rs`
   - *Effort:* 35 min. *Overlap:* None.

5. **Startup open-failure paths in `clock.worker.ts` share one `failOpen` helper**
   - *Context:* The four startup open branches in `clock.worker.ts` (`picked`, `stored`, `msg.game.real`, and outer catch) each repeat `afterLoadPanic`, `letGoSlot()`, `openFailReason`, and `send({ kind: "openFailed", ... })`.
   - *Goal:* Extract one `failOpen` helper in `clock.worker.ts` and route all four failure branches through it.
   - *Files:* `trainworld/app/src/workers/clock.worker.ts`
   - *Effort:* 15 min. *Overlap:* `clock.worker.ts` with task 2.
