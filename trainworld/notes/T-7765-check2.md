VERDICT: simplest

1. Replacing the two parallel fallback chains (`oomRetry.ts` and `graphicsInfo.ts`'s `slot`/`calc`/`lostCalculatingTwice`/`lostCalculatingBefore` + `coresPicked`'s phone case) with one ordered step table in [oomRetry.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/oomRetry.ts) and a per-save `{step?, cores?, once?}` entry in [graphicsInfo.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/graphicsInfo.ts) (~25 fewer lines net) is the simplest model; no old system is kept beside it, and cutting `lighter.ts` and the store migrations left nothing excess to trim (item 6 in [crashCount.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/crashCount.ts) is already marked first to drop if over line count).
   - rule: When a game stops unexpectedly, its next opening is one step lighter (lower quality map, half the cores, no intercity trips on 1 core, no trips) until you press "Reload with my settings", raise the setting, or a new version comes; exceptions: skip steps that lower nothing (keep: avoids no-op loops on phones/1-core); a lighter opening that fails while loading jumps to no trips (keep: caps consecutive load failures at 2); a vanished tab or idle map loss persists a step only if that save's last session also ended badly (keep: prevents one power cut or idle hiccup from taking trips, per Anita 12-24); a duplicated tab whose save lock is held opens normally (keep: prevents false-alarm downgrade); Calculate trips steps back from no trips to the step before it (keep: avoids jumping straight back into a crash).

2. edit time ok
   - Touches only startup, crash/graphics recovery, and settings/notice UI; no simulation, track, or per-edit loop work.

3. derived state: none
   - `saves[slot]` (`{step?, cores?, once?}`) and `plain` are stored directly in `localStorage` and read on open; existing tab stores stay as-is.

4. visible: as asked
   - Keeps Anita's 11-23 start-menu warning (`tw-died-slot`), keeps "Play without intercity trips", and proposes 4 unified `"stopped unexpectedly"` strings (normal post-landing text review per [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L33)).
   - **Texts true in every case:** `"This game stopped unexpectedly, so it now loads with fewer cores."`, `"... without intercity trips."`, `"The game stopped unexpectedly, so the map is now drawn in lower quality."` (uses `"The game"` so it stays true on refused-at-start and cross-save browser-wide `plain`), and `"This game stopped unexpectedly, so its trips aren't calculated."` (only for chain-triggered `tripsOff`; `?trips=off` keeps `"Trips aren't calculated for this game."`). Live halving (`memoryShort`) stays unchanged with no note.

5. limits: ok
   - No fixed speed/memory stop rules, no track rules touched; expected test changes in [oomRetry.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/oomRetry.test.ts#L127-L212) (tests 6, 10, 11, 12) and `crashCount.test.ts` are all named with what each was holding up.

6. gaps: none
   - **First-check gaps closed:** Duplicate Tab guarded via `navigator.locks.query()` against [saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L1855)'s `${saveDb()}-save-${key}` lock; single power cut/restart only lowers the tab and sets per-save `once` (never lowers the map); cross-save / days-apart idle map loss fixed by per-save `once` cleared on clean `pagehide`; step 4 (`noTrips`) permanently shows both `"Calculate trips"` and `"Reload with my settings"` in [TopBar.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/TopBar.tsx#L330-L333); live halving left unchanged; `marketChanged`/`marketRun` ([ui.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/ui.ts#L386-L409)) and `keepLossLine`/`lossLine` ([graphicsInfo.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/graphicsInfo.ts#L76-L77)) stay in place; scratch script copied into the builder's own scratch folder.
   - **`once` mark lifecycle:** Cannot stick or be lost in ordinary play (clean close, reload, or save switch via [clockSaves.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaves.ts#L306-L309) fires `pagehide` and clears `once`; restored canvas reverts it; crash, lost map, `tripsOff`, or `demandStopped` leaves it). Builder note: in [loading.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loading.ts#L521), read `mark?.slot` before `setLoadFlag(false)` and clear `once` only when `!leavingForRetry && mark?.playing && mark.slot && !tripsOff.peek() && !loadFailure.peek() && !demandStopped.peek() && !lostCanvases.size && !graphicsLost.peek() && !graphicsGone.peek()`.
   - **Way back to own settings:** `"Reload with my settings"` is on every `RetryNote` and permanently in `TopBar` for `noTrips` (clears this save's step and `once`, `plain`, and this tab's cap and intercity mark without touching other saves), plus raising cores or reloading under intercity in [SettingsTab.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SettingsTab.tsx#L494-L540). Builder note: have `IntercityCheck`'s `ReloadRow` also call `forgetPoolCap()` when clearing a save's `intercity` step so the same tab does not stay at 1 core.
   - **Remaining known edges** ([T-7765-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7765-plan.md#L72-L75)) are all fair low-cost cases with a clear way back.

## Goals
- T-7765 has no `{goal:...}` head tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L132).
- goals: none further away

CHECK: PASS
