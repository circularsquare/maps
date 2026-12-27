1.
VERDICT: simplest
Buying missing vehicles once on open through one helper shared with `pay_owed_step` ([edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L226-L236)) leaves all edit pricing untouched, needs no save-format change or second model, and closes all three holes from [T-8014-check.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8014-check.md#L21-L24) (cross-fleet subsidy, `LongerPlatforms` mid-expand stranding, and `HistoryMode::Off`/`self.join` free cars) because `fleet[k] >= need[k]` holds for every fleet once a game opens (and normal play cannot make a game short afterward, [T-8005-check.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8005-check.md#L25)).
rule: A game that opens short of cars, buses or boats buys them at the usual price, even if cash goes below zero; exceptions:
- Sandbox games (`mode === "sandbox"`) — keep (money is unlimited; fleet is filled without charging or notice).
- New games started from a real network (`fresh`) — keep (reset to `START_CASH`; not an existing player save).
- Shared games only looked at (`saves.loadingInto === ""` in `intoView`, [slots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/slots.ts#L281-L285)) — keep (avoids charging or popping a purchase notice while viewing another player's save; if later saved as a copy via `saveView`, it is unranked anyway).

2. edit time ok
Nothing runs per edit. `buy_missing` runs once per save open in `openSave` ([clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L415-L420)); `cars_needed` ([money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L535-L547)) is a single O(lines) pass, and `sendState()` → `moneyState()` ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L893), [clockMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMoney.ts#L240)) already computes the same fleet need right after.

3. derived state: none
`self.fleet`, `self.cash`, and the one-shot `trains_bought`/`bought_fleets` queue are updated once at open and drained in `restart()` before `sendState()`; no cache or synced copy is added.

4. visible: as asked
Matches Anita's 12-27 words ("it can just charge them money to be consistent", "they can go negative?") and reuses the existing `"More trains bought for {price}."` notice ([en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L610)).

5. limits: ok
No fixed speed or memory stop rule, no removed penalty/rule/limit, and no track rule row touched.

6. gaps: three fixes needed before launch
- **Clear `trains_bought`/`bought_fleets` (and `owed_pending`/`owed_from`) in `TrackApi::load`:** [saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L239-L426) never clears these fields on load. Switching away from a viewed game (`intoView`) or read-only second tab skips `saveBytes()`/`settleOwedNow()` in `flushBeforeSwitch` ([slots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/slots.ts#L225-L233)), so uncollected `trains_bought` from the previous game would survive `load()` and be booked into the newly opened game's ledger in `restart()`. **Fix:** clear `self.trains_bought`, `self.bought_fleets`, `self.owed_pending`, and `self.owed_from` in `TrackApi::load`, and add `trainworld/sim/src/track/wasm/saves.rs` to Production files.
- **Name the docs heading for the new Rust test:** The plan's new test in [fleet_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/fleet_tests.rs) does not name the docs heading its comment will cite (should cite `docs/track-and-service.md` `"Blueprint, trains and running costs"`, [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L2642)).
- **State master's result for `t1826-saves.mjs`:** The plan adds `node trainworld/checks/t1826-saves.mjs` ([T-8016-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8016-plan.md#L46)) without recording its result on master.

Specific checks verified:
- **Need is final in `openSave`:** `openNetwork` ([clockGround.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockGround.ts#L835-L852)) awaits water masks and bus street speeds before and after `TrackApi::load`, and `TrackApi::load` ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L278-L422)) completes all conversion, mending, stopping, and allocation synchronously; `tidyStationFares` ([upgrades.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/upgrades.rs#L249-L264)) is off-history and restores `self.fleet` ([edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L131-L135)); `adopt_old_names` ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L702-L708)) only changes station names.
- **Booking in `restart`, unsaved close, and two tabs:** In `restart()` ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L859-L893)), `cs.clk` and `cs.settledT` are set and `loadLedgers` has run, so `bookTrains(a.take_trains_bought())` after `loaded` and before `sendState()` books into today's/this hour's `trains` ledger and region `""` (`u32::MAX` → `-1.0`) so `moneyState()` shows it in the Money tab immediately. Leaving `saves.dirty` false means closing without saving reopens the same file with the same cash and buys the same cars once (no double charge); once saved, the fleet matches need so later opens buy 0; a second tab has no lease and never writes. (Minor UX note: on slow big saves where synchronous `sendState()` + loading card exceed `NOTICE_MS = 7000` ms in [ToolNotes.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolNotes.tsx#L134-L166), the toast posted before `sendState()` can expire before the map finishes drawing.)
- **Undo after opening:** `TrackApi::load` starts with empty history and `buy_missing` pushes no history entry, so `can_undo()` is false.
- **Leaderboard, goals, achievements:** None are affected by cash dropping at open — leaderboards use weekday points and `dayProfit` (explicitly excluding new trains, [profitEstimate.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/profitEstimate.ts#L46-L52), [account.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/account.ts#L469-L500)), goals check rail mode share ([goalRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/goalRules.ts#L11-L20)), and the `money` achievement checks daily profit ([achievements.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/achievements.ts#L682)).
- **Commands & files verified:** `vtqzeg83-r1.save` exists; `agent_cargo.py test fleet_tests`, `agent_cargo.py test owed`, `npm run check --prefix trainworld/app`, and `node trainworld/checks/t1826-saves.mjs` are all allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L86-L91), [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L590); `--area scheduling --fix` is valid; budget row matches App logic + save check.

## Goals

No `{goal:...}` tag in `T-8016`'s head in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L439-L442).
goals: none further away

CHECK: PASS WITH FIXES
