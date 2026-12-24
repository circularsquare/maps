# T-7505: players can deactivate cities they built

Nothing is built yet, and none of it lands before 0.5.1 is out. This comes from reading code; nothing was run.

## What a player sees

1. **The button.** The top bar of the Cities panel gets one icon button. Its tooltip is "Deactivate cities for performance".
2. **The map.** It zooms out to fit every city the player has built in. Each has one bubble with its name. Other bubbles are hidden, and build tools are off. On a phone the panel folds away.
3. **Choosing.** Click or tap a bubble to switch it.
   - Active: filled blue, white outline, normal name.
   - Inactive: hollow, grey outline, grey name. In dark mode the inside is dark and the outline is light grey.
4. **The bar.** It sits where the build tools have theirs, at the bottom on a phone, and updates with each click:
   - "3 cities and 14 lines will be inactive"
   - "Also serve active cities:" and up to five line bullets, then "+4 more"
   - "No running lines left: Kyoto, Nara", if that happens to an active city
   - "Memory: about 5 GB now, about 4 GB after", if the number proves good enough
   - Buttons: "Deactivate all" (or "Activate all" when all are inactive), "Cancel", "Save and reload"
5. **Keeping one city out of 150** is "Deactivate all", then one click on that city.
6. **Leaving.** Escape, the cross, Cancel, or picking another tool closes it, and nothing has changed. "Save and reload" works only once something is different.
7. **After the reload.**
   - Lines with any stop in an inactive city have no trains and are faded. They say "Inactive because it stops in Osaka".
   - Track and stations stay on the map.
   - The city stays in the Cities panel, greyed, marked "Inactive".
   - It costs and earns nothing, and its people aren't loaded.
   - Trips are calculated again for what still runs.
8. **Activating** is the same: click the hollow bubble, then "Save and reload". The trains are still there, so nothing has to be bought back.

Neighbours change too. If an Osaka to Kyoto line stops, Kyoto loses those riders.

## The rule

**A line runs only if it is built and none of its stops is in an inactive city. An inactive city's people and stations take no part in trips, and what is built there costs nothing to keep.**

Exceptions:
- Building in an inactive city costs the normal price.
- Loans go on.
- Trains stay owned and reserved for their lines.
- Earned achievements stay.
- Track over a border belongs to the city its middle is in, as upkeep is divided today.

## What the reload makes simpler

The list changes only while a game opens. These parts of the first plan go:
- buttons on rows and in the city view, and a question for each city
- switching cities in a running game, and the extra trip calculation there
- asking every line again when the list changes
- the separate reload notice and "still in memory" wording
- undoing a deactivation
- the price, the cash check and the refusal on activating

**Trains.** The first plan let an inactive line's trains go to other lines, so activating could cost money. Now the count of trains needed includes every built line, active or not (`sim/src/track/wasm/money.rs:574`). If activated lines share track again, a few may need an extra train. The game's existing rule buys it at the next edit.

**Edits can still make a line inactive while playing:** adding a stop there, building a line there, or undo and redo of either. So lines must still ask the list whenever they are built.

## The build

**Stored once:** a list of inactive city ids in the save, beside the sandbox border settings. Nothing is stored per line or station.

**One owner:** a new `app/src/game/inactiveCities.ts` answers "is this place in an inactive city?" using the existing city lookup (`zonePlace.ts:121`). The bar uses it too, with the list being picked, so its line count follows the same rule.

**How the list changes:**
- "Save and reload" sends the picked list with the existing leave-and-reload message (`clockSaves.ts:318`).
- The clock worker writes it into that one save. The running game never uses it.
- If the save fails, the picked list is dropped and the player stays, with the existing notice.
- The save must be forced, because an unchanged game is not written today (`slots.ts:215`).

**Who asks:**

| Place | Change |
|---|---|
| Rail, bus and ferry line builders (`service/build.rs:576`, `:677`, `:726`) | Runs = built and not inactive |
| Stations sent for trips (`clockDemand.ts:436`) | Leaves out inactive cities |
| Opening a city's people (`demandClientPacks.ts`) | One refusal where cities are fetched. Covers viewed, nearby, crossed and early-loaded cities |
| Upkeep (`clockMoney.ts:221`) | Total minus the inactive cities' shares. The remaining shares are scaled back to 100% |
| Totals and new achievements (`worldTotals.ts:82`, `achievements.ts:531`) | Leaves them out. The shared built-city list keeps them, so they stay in the Cities panel |
| Memory check before opening (`memoryCheck.ts:104`) | Leaves them out. The saves list must carry the inactive ids |

**A new line status, "inactive",** sits beside running, planned and broken. Without it, these lines would look like blueprints with a Construct button (`clockSnapshot.ts:540`). Every reader of the status gets the new case: Lines tab, line and bus panels, bus map layer, track hover, schematic, trouble list, crowding panel, `bridge.ts`, `lineRunning.ts`.

**Traps for the builder:**
1. **Wrong trips after the reload.** Each save files the trips on screen under that save's key (`demandClientCache.ts:428`). This save has the new list but the old trips. It must skip that step, and the key must include the list (`demandCache.ts:90`).
2. **Built and running are one value today.** `running` also picks which track a route is read from (`build.rs:488`, `:506`, `:535`, `:572`). The line needs a separate `built` for that, and for platform drawing (`wasm/kept.rs:375`).
3. **City outlines first.** With a non-empty list, wait for the outlines before the network loads. Otherwise the nearest city centre stands in and lines can flip.
4. **Upkeep at opening.** City shares are empty until the first trips arrive (`clockWorked.ts:67`). With a non-empty list, work them out from the network at load, or the full upkeep is charged meanwhile.
5. **Old saves.** `loadStopped.ts` must not report inactive lines as stopped by an update.

**On the edge:** the track model asking the app about each stop. Handing it a finished list of lines would need redoing after every edit and undo. Answers are cached and an empty list skips the question. The edit work count confirms the cost.

### The mode on the map

- It is a new map tool, so other tools, the cross and Escape already work with it (`ui.ts:395`, `tools.ts:707`). Its bar follows the fare zone bar.
- The zoom is the existing "all cities" one (`locate.ts:144`). It works for one city.
- Bubbles reuse the city overview's drawing, click test and names (`intercityView.ts`), as a third mode. This mode shows built cities only, at every zoom, even with trip bubbles switched off.
- Bubbles are all one size, with a bigger tap area on touch. Where they overlap, zooming in separates them. Only some names fit at once with 150 cities; the rest show on hover or after zooming in.
- With one city the button still works. All cities may be inactive.
- The button is disabled with no built city, and in a shared network that hasn't been saved.

### Memory

Measured with one city kept:

| | North America | Asia |
|---|---|---|
| Today | 5.1 GB | 5.2 GB |
| Only the trip workers shrink (expected here) | about 3.75 GB | about 3.7 GB |
| Other lines and stations deleted too | 2.7 GB | 2.8 GB |

Opening was 78-79% shorter when the rest was deleted (North America 662 and 428 s to about 120 s, Asia 339 to 70 s). Deactivating should get much of that, but it is unmeasured.

**The number in the bar.** "Now" is the reading Settings already shows. "After" moves it by a fixed amount per million trips a day in the switched cities, fitted on landing 1's runs. It is rounded to half a GB. It ships only if it lands within 20% on both big saves, about the error of the saves list's estimate. Otherwise it is left out. It is also left out when the browser gives no reading.

**Not loading inactive track** could save about 0.7 GB more. I recommend no: it takes several landings of 60-140 minutes, and a mistake could lose a player's track.

## Ways to gain

| Trick | Matters? | Answer |
|---|---|---|
| Score | No, it goes down | Only running cities count |
| Dropping a losing city for profit | A little, same as deleting it | Allow |
| Deactivating before costly hours | No. Each change is a reload and a new calculation | Allow |
| Bigger loan after a week without a losing city | Little | Allow |
| Using its trains elsewhere | Not possible | They stay reserved |
| Achievements | Small | Inactive cities don't count toward new ones |

## Edits, saves and versions

- **Building there** is allowed. New lines there are inactive, and a notice says why.
- **Removing a line's last inactive stop** makes it run again.
- **Deleting everything in an inactive city:** the city leaves the list at the next load.
- **Share links and community saves** carry the list and open with those cities inactive. An older version opening a community copy runs everything.
- **An older version opening the player's own save** refuses it as newer, with nothing lost. The field is written only when the list isn't empty.
- **Redrawn cities** are renamed in the list as in the save's other city lists (`saveFile.ts:413`).

## Landings

**Landing 1: the rule, then measure. About 80-130 minutes, plus the runs.** Saves with inactive cities load and play correctly. There is no button yet; checks send the list directly. Memory is measured here, so a poor result stops the work before the map mode is built.
- Production files:
  - `sim/src/track/`: `service.rs`, `service/build.rs`, `wasm/kept.rs`, `wasm/money.rs`, `wasm/snapshot.rs`, `world/history.rs`, a small new `inactive.rs`
  - `app/src/game/`: new `inactiveCities.ts`, `types.ts`, `regionRules.ts`, `regionMoney.ts`, `worldTotals.ts`, `achievements.ts`, `lineRunning.ts`, `memoryCheck.ts`, `sharedSave.ts`, `bridge.ts`
  - `app/src/workers/`: `saveFile.ts`, `clockSaveOpen.ts`, `clockSaves.ts`, `clockClient.ts`, `slots.ts`, `protocolEdits.ts`, `clockState.ts`, `clockMoney.ts`, `clockWorked.ts`, `clockDemand.ts`, `clockSnapshot.ts`, `loadStopped.ts`, `demandCache.ts`, `demandClient.ts`, `demandClientPacks.ts`
  - the status readers in `app/src/ui/` and `app/src/map/`
- Rust tests, in `service/`, on the `double_line()` scene from `docs/test-scenes.md`:
  - a two-city line stops, and comes back with the same route and timetable
  - the same for a bus and a ferry
  - adding then undoing an inactive stop leaves the line running
  - an inactive line takes no room on shared track, and its trains stay reserved
- App test: active plus inactive upkeep equals the full upkeep.
- Checks:
  - typecheck and the full Rust suite
  - one game run: deactivate, reload, add a stop, undo, activate
  - `held-saves.mjs`, with master's result beside it
  - one `edit-work.mjs`
- The orchestrator runs one trip comparison on the real New York save with an empty list, which must not change. It also runs one New York `perf_bench`, and both big saves with one city active against all active in the same run.

**Landing 2: the button, the map mode and the bar. About 45-80 minutes.** It ends with pictures for Anita: light, dark, phone, and a big save with many cities.
- Production files: `Achievements.tsx`, `ToolBar.tsx`, `ToolNotes.tsx`, a new `CitiesBar.tsx`, `Cities.tsx`, `CityDetails.tsx`, `LineInspector.tsx`, `BusInspector.tsx`, `ui.ts`, `intercityView.ts`, `main.ts`, `memoryEstimate.ts`, the English text file.
- Checks: typecheck and one screenshot pass that takes those pictures.

The minutes are estimates. The sandbox border setting took 26 minutes, memory work 14-77, recent track work 47-136.

**Stop and report if:**
- any route or trip figure changes with an empty list
- an inactive city's people still load
- the work per edit grows with an empty list
- leaving out stations breaks a station group across a border
- the big saves don't get clearly smaller than the same save all active

## Strings

New:
- "Deactivate cities for performance" (tooltip, Anita's words)
- "Deactivate cities" (the mode's name)
- "{n} cities and {k} lines will be inactive"
- "Also serve active cities:"
- "No running lines left: {cities}"
- "Memory: about {a} GB now, about {b} GB after"
- "Deactivate all" / "Activate all"
- "Inactive" (city row, line status)
- "Inactive because it stops in {city}" (line panel)
- "{line} is inactive because it stops in {city}." (notice after an edit)
- "Save this network before deactivating cities." (disabled button)

Reused: "Save and reload", "Cancel", "+{n} more".

## Docs

- SPEC section 11, `docs/track-and-service.md`, `docs/demand-runtime.md`, `docs/ui-panels.md`, `docs/memory-breakdown.md`
- the wiki money page
- DECISIONS.md: the list changes only at a reload, and trains stay reserved
- one changelog item and one ack

## Not checked

- What a real deactivation saves in memory and opening time.
- That every built but inactive line keeps its train count. The code reads that way for set counts and exact timetables. Lines set by headway need a test.

**For you**

Questions
- Should the bar have a "Deactivate all" button, so keeping one city of 150 takes two clicks? I'd add it.
- Can inactive lines keep their trains reserved, so activating is free and other lines can't use them? I'd do that.

VERDICT: PASS - one stored list that changes only at a reload, each line asks it when built, and trains stay reserved

## Added to landing 2 on 12-24: the account fix (T-7664)

Found by the builder's account check, decided by the orchestrator, reviewed by Neon
(artifacts/trainworld/review/t7505-T-7505-final-20261224085027180514-neon.md). "Save and reload" can reload the page before the upload's
answer arrives; the page then took its own upload for another device's change and split the game in two. 0.5.1 has the fault too.

Rule: an account copy that holds the edit this slot last sent is this slot's own, never another device's. The slot's record keeps that
edit (`SyncRecord.sent`), and `editedThere` compares with it. A real change from another device still splits the game as before.

Files: trainworld/app/src/workers/cloud.ts, trainworld/app/src/workers/saveFile.ts, trainworld/docs/architecture.md.
