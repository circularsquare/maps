# Release review for 0.6 (2026-12-31)

Range: 56ff0943c (0.5.2.1, what players have) to b961b4055 (master, 12-31 14:14). 4,584 commits, 509 of them in app/src or sim/src,
1,114 files. Not covered: anything landed since (2a69179c7, 2372803b9, 13c84a2f6), and what is still to land: T-8371, T-8408, T-8544, T-8570.

Fourteen Neon audits (medium), one per area, then each finding read against the code. Eleven areas first; then three more for parts the
first pass left out (route search, schematic and page, phones). Nothing was run: no build, test, game or browser, so "sure" means sure from the code.
Audit answers: `artifacts/trainworld/scratch/review06/out/`.

Nothing found that loses a save, or charges money without a reason. No case found of an ordinary line stopping on opening, but saves from 0.5.2.1 itself
haven't been tried: see item 2.

## Mend before the release

### 1. The notice of trains bought on opening is wiped by "Switch to Metro"
- Where: `app/src/ui/ToolNotes.tsx`, the `run` of the types question and the `loadBought` effect below it; `say` in `game/world.ts` keeps one notice.
- What happens: an old company opens in 0.6. Trains are slower now (140 km/h, was 160), so lines on a headway can need more trains; the game buys
  them at once (`buy_missing`, T-8016), below zero cash if need be. The notice of the price waits for the question to close. On "Switch to Metro" it
  shows, and is replaced as soon as the switch is answered, by "done" or by a refusal.
- Steps: open a 0.5 save, Normal mode, with headway lines that need more trains and lines with close stations; click Switch to Metro.
- The player sees less cash and no reason, except in the Money tab.
- Sure: of the code, yes. How many saves need more trains: not measured.
- Smallest fix: in `run`, take `loadBought` first and say both texts together, after a refusal too. 10 to 15 minutes.

### 2. A check to run, no code: open saves made by 0.5.2.1
- The newest of the 42 held saves is level 93 (0.5.0.1). 0.5.2.1 writes 118, and no check found opens one.
- Why it matters: R121 (T-8370, against a track's direction) and R123 (T-8418, one hour) are new since then and can stop a line on opening.
  `route_broken_lines` (`wasm/mend.rs`) looks for another way on the track there is and lays no crossover. In the held saves T-8370 stopped
  nothing, and T-8418 only Polska L29.
- And it would be silent: a 0.5 save has no list of lines that ran, so `openSave` (`workers/clockSaveOpen.ts`) passes an empty one and the update card names
  no stopped line. The line only shows as broken in Issues. Anita chose that on 12-28 (T-7469), before R123.
  `notes/heldsaves-2026-12-31.md` says the card lists L29. True for that save, which is from 0.4 (level 39); a 0.5 save would say nothing.
- Cheapest: the 41 real networks published with 0.5.2.1 are level 118, in `artifacts/trainworld/publish/20261225-120044-r2/dist/packs/real/`. Open each with
  the 0.5.2.1 WASM and the new one and compare which lines run. About 30 minutes. Any save from a 0.5.2.1 player is better still.
- If lines stop: `ranInV04` for every save without the list is one line in `openSave`, but it can name a line the player broke, which is why
  it was left out. Then it is worth asking Anita again.

### 3. Order on the day: server first, and don't roll it back alone
- The page now takes account saves up to 6 MB (`MAX_SAVE`, `workers/cloud.ts`). The live server takes 4 MB until shonei-server 09ac3fc is deployed.
- If the page is out first, or the server goes back: a save of 4 to 6 MB is sent whole and refused about every minute while playing, some
  300 MB an hour. The card says the limit is 6 MB, or that the server can't be reached. The copy in the browser is safe.
- Everything else new falls back quietly on the old server: Friends stay hidden, modded scores are sent the old way, a daily update moves the
  share to the top of Newest.
- Once 0.6 is out, going back to the 0.5.2.1 page locks players out of games saved in 0.6 (level 138; it says they are from a newer version). Mend forward.
- Smallest fix if the order can't be kept: no retry after a 413. 15 minutes.

## Can wait

1. **Rebuild button stays off.** `game/rebuild.ts` `fetchRebuildQuote`: pick a level or type for built track, then save or switch tabs before the price arrives. The
   question is called off and never asked again; picking again helps. New. Fix: retry on `SKIPPED_QUERY`, as `game/quotes.ts` does. 10 minutes.
2. **Demand window on a phone:** tapping a curve never shows its number. `ui/DemandSheet.tsx`: `data-tip` is missing before the tap, and lifting the finger clears it.
   `CountryArcs.tsx` has the right pattern. 5 minutes.
3. **Draw bar on a narrow phone:** with longer words the Color button can run off the left edge, out of reach. `ui/style-main.css` `.draw-bar .tb-row`: wrap it. Look at 360 px in German
   with the T-8526 pictures. 5 minutes.
4. **Dragging a train in the schedule chart on a phone** shows no new time or price until it is let go (`ui/tip.ts` skips touch).
5. **One-way loop, Exact:** the timetable still offers the other direction; adding a train there is refused without a reason. `inspector/TrainTable.tsx` never reads `st.oneWay`. 10 minutes.
6. **"Switch to Metro" can leave out its price** if the question for the cars fails. `ToolNotes.tsx` checks the two answers before it, not this one. 5 minutes, with mend 1.
7. **The Metro/Train/High speed hover** counts today's trains, so it can leave out cars a slower train will need. `inspector/LineInspector.tsx` `buys`.
8. **Rebuild price without trains:** a rebuild that slows a line buys trains the quote didn't show. `wasm/rebuild.rs` `rebuild_quote`. Already so in 0.5.2.1 for whole pieces; new for one track of several.
9. **Rebuilding only a planned track beside built track** clears undo, and can stretch a short ramp on the built one. `wasm/rebuild.rs` `edge_ops`, `rebuild_pieces`.
10. **Two-way loop with a waypoint:** taking out a stop may leave it a loop where it should open. `track/circuit.rs` `other_lap_first` gives `Circuit::of` laps without their first stop; use `laps_with`.
11. **Picked Terminal platforms on a line with no route yet** keep old numbers when track is joined there. `world/remap.rs` `touches` asks for `side < 2`; add `|| s.lit != 0`.
12. **Bus lines and deleted stations** (the open point): confirmed. `removal_rows` reads `line_stops`, which is empty for bus lines, so the question before deleting never names a bus line that loses
    its stop, and I found no other notice. The stop becomes a street stop there. Same in 0.5.2.1. Fix: read the bus route's stations.
13. **Share window opened before the player's shares arrive:** "Update daily" shows ticked, an untick is undone, and a quick Share turns it on. `ui/Community.tsx` `ShareAsk`. 10 minutes.
14. **Travel time map across 180 degrees** (Fiji) is blank on the far side. `demandWorkerTravel.ts`, `map/travelTime.ts`. New map mode.
15. **Old trip figures flash** on the first opening of some 0.5.2.1 saves, then go until the new ones are in. `demandClientCores.ts` `serviceFromSnapshot`.
16. **New game:** while a real network downloads you can pick another city, and the first one still opens. `ui/NewGame.tsx` `go`.
17. **Small ones:** a planned cable car station is called a normal one in the upkeep hover (`Blueprint.tsx`); "This trip" sits at 6% instead of 0 on the share chart for very slow trips
    (`EffectiveTimeSheet.tsx`); a cancelled drag in the schedule chart still moves the train (old).

## Translations

The 15 languages must redo texts whose English changed, not only missing ones: they show the old meaning without any error. Seen: `sideSwitch.ask` (falls back to English), `issues.buildingCorners` (24 points, now 200),
`toolNotes.changesLead` (says v0.5), `settingsTab.lineShapes`, `upgrades.terminalMissingCrossover`, `accountPanel.deleteQuestion` (leaves out friends), `stopMarkers.reverseEnd`, `toolNotes.lineHint`.

## Thrown out

- Terminal platforms not moved when the running side switches: decided so (T-8528 plan and check).
- Old TWT4/TWT5 saves losing their crossover marks: `convert_frame` marks them itself.
- The Cores setting ignored: `growTo` and `capPool` return early when cores were picked.
- Turning back past a one-way stop breaks saved lines: on double track the case contradicts itself, and on four tracks 0.5.2.1 didn't allow that turn (by reading, not tried).
- Drawing stuck after releasing outside the window: the listeners are on the window; only switching apps mid-stroke does it, and Undo is there.
- Daily update against the old server overwriting a newer title: needs an edit on another device during the upload.
- Two tabs using the last daily shares; rides counted in a city whose data failed to load; a very long ferry over 180 degrees in the schematic: too rare.
- The "Was 12 trains" button not saying what it does: a wording call, not a fault.
- The three lines in `notes/release-findings.md` (T-7316, T-7360): not visible to players.

## How well each area is covered

- Well: old saves up to level 93, saves and accounts, community and Friends (hidden everywhere while off, in the page and the server), prices and Modes, schedules, start menu and new game.
- Fairly: laying track, Terminals, route search, edits and panels, demand, phones (style sheets read, nothing looked at).
- Thin: map drawing. `ribbonSlots`, `lineBands`, `corridors`, `networkLines` and most shaders were skimmed or not opened; also the schematic's `sheetLines.ts` and `layout.ts`. A walk over the held saves tells more than reading.
- Not answered: whether a 0.5 company still makes a profit. Upkeep and running costs are up on purpose and I found no wrong sum, but nobody has compared one company before and after. TASKS.md also has an
  open report of bus lines going deep into the red.

# Second half (2027-01-01)

Range: b961b4055 to bf2e139d2 (master), 83 commits, app/src and sim/src only. It includes what the first half left out: 2a69179c7, 2372803b9, 13c84a2f6, T-8371, T-8408, T-8544, T-8570,
all landed. Not covered: 30931962a (lost connection) and 164e31594 (Navigation window), which landed while this was being written.

Six Neon audits (medium): Terminals and routes, laying track, saves and money, demand and travel times, accounts and new game, windows and drawing. Each finding was then read against the code, and the
riskiest landings (save level 139, end gaps, turn back signs, loop riders, attractions' own cells, rebuild prices, achievements) once more by hand. No build, test, game or browser.
Answers: `artifacts/trainworld/scratch/review06/second/`.

**Nothing found that should stop the cut.** No save that opens wrong, no money taken without a reason, no crash.

## The first half's three mends, on bf2e139d2

1. Notice of bought trains wiped by "Switch to Metro": mended (395445de0). `ToolNotes.tsx` puts both texts in one notice.
2. Opening 0.5.2.1's own saves: done (`notes/live-saves-0.6.md`, 289 networks, 27,637 running lines, 1 stopped; again on 61 in `notes/T-8679.md`). The opening card now names a line the update stopped (b7ea6a7ff).
   Landings after about 02:00 on 01-01 were not in those two counts, only in their own checks.
3. Server first: no code changed, so it stands as an order rule. shonei-server goes out before the page (`notes/plan-0.6.md` has it so).

From its "can wait" list these are mended too: 1, 6, 8, 12, 13, 14, and the cancelled drag in 17.

## Mend before the release

### 1. Intercity chart in the Navigation window is squeezed flat on a phone
- **Where:** `ui/EffectiveTimeSheet.tsx` `PlotHalf` (`x1`), since 47393f438 put the fare multiple in the line's name. Still so after 164e31594.
- **What happens:** the whole right margin is as wide as the longest name ("Hochgeschwindigkeit, Tarif x1,25"). On a 360 px phone that leaves the curves about 20 px in German and Russian, 35 in Polish,
  about 85 in English (worked out from Segoe UI's widths, other phone fonts differ a little).
- **Steps:** phone at 360 px, German, Help, Navigation, second chart.
- **Sure:** yes from the code; not looked at.
- **Smallest fix:** on a narrow screen put the fare multiple on a second line under the name, and take the margin from the wider of the two. 10 to 15 minutes and one picture. It only touches a help window, so
  it need not hold the cut if no tree is free.

## Can wait

1. **Terminal platforms after Exact stops on, then off:** the platform a player picked stays lit but is no longer held, so trains may turn past it on a later route, and a second on and off lights another platform too.
   2a69179c7 (always turn at the picked platforms) and aebc2447b disagree here. `wasm/lines.rs` `set_line_exact` sets every stop back to Auto. Sure of the code, route effect not tried. Keep the pin where
   one platform is lit; 20 minutes and a sim test. The first to take after the release.
2. **Travel time map, car times near the pin too short:** zoomed far out, in a city with dear parking, squares near the pin that transit doesn't reach can show too few minutes, in the worst case below zero ("-360s").
   `map/travelWorld.ts` `ownDrives` scales the parking with the distance. Take the parking off before dividing and add it back after. Sure of the sum, rare on screen. New map mode. 10 minutes.
3. **Attractions file fails once:** no attraction gets visitors until the page is reloaded, so fares are lower, with no message. `game/attractions.ts` `loadAttractions`: try twice more. Sure, rare. 10 minutes.
4. **Turn back signs missing** at a Terminal where trains stop on the way out and turn beyond it. `wasm/platforms.rs` `TurnEnd::at`. Likely. 20 minutes.
5. **Schedule window after switching saves** may show the old save's Exact timetable for a moment on a line with the same number. `inspector/SchedulePanel.tsx`, `useClockQuery.ts`: compare the game too. Not sure the
   window survives the switch. 10 minutes.
6. **Community after signing out or changing account:** an open share still shows the earlier account's like and "mine". `ui/Community.tsx`: key `Browse` by account. Same in 0.5.2.1. 2 minutes.
7. **Share window left open after signing out elsewhere** says "Open a saved game to share it". `ui/Community.tsx` `ShareDialog`: close it. Same in 0.5.2.1. 2 minutes.
8. **Leaderboard asked just before signing in** lacks your own row for a minute. `account.ts` `api`. Rare. 5 minutes.
9. **Shift+click on a cable car station** to go back past it by more than 90 degrees is refused, though its other end is open. Without Shift it works. `wasm/draw.rs` `branch_end`. Likely. 15 minutes.
10. **Two quick clicks on two platforms:** the second flickers back for a moment. `map/stopMarkers.ts` `settlePlatform`. Looks only. 10 minutes.
11. **Weekend-only lines the update stops** are not named on opening when a 0.5 save was last played midweek. Known limit of T-8585; 1 stopped line in 27,637.

## Translations

`modesSheet.gameDay` and `modesSheet.beforeScaling` (bf2e139d2) are English in all 15 languages. No other text was missing at bf2e139d2, and no placeholder is lost. Texts from 30931962a and 164e31594 come on top.

## Thrown out

- Speed limit stepper 1 km/h too low: the sums come out right (100, 140, 320, 600 and 80, 70 tried).
- The lines in `notes/release-findings.md` (T-7316, T-7360): not visible to players.

## How well each area is covered

- Well: saves and money, accounts and new game, Terminals and turn back signs, travel time map, help windows.
- Fairly: laying track, demand (attractions' own cells and islands read once, the gravity around them lightly), translations (checked for missing texts and placeholders, not for meaning).
- Thin: map drawing, as in the first half, and how any of it looks on a phone.
