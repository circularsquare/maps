# T-7984: pick Metro, Train, Intercity or High speed in the line panel

Landing 5 of the new modes (notes/T-7581-plan.md). After landing 4 (T-7929, T-7927, T-7928) and T-7981, whose `modeShown("hsr")` it asks. Written 12-27 by reading, against landing 4's plan rather than its code, nothing run. Checked 12-27 (notes/T-7984-check.md: the longest train was done the wrong way, now changed, the rest folded in). Read again 12-27 against T-7927's tree (1146c2fbe), its places and line numbers below are from there. Second check once T-7928 is on master.

Hers, 12-24: metro, train and intercity are picked on the line, as icon buttons in the line panel ("yeah"); they count as trains in statistics and in showing and hiding modes ("yeah, though might want to change this in the future"); one pool of cars, a switch costs nothing itself ("yeah"). 12-26: high speed can be turned off in the Modes window.

Under the next rules only (`nextRules()`). Published play keeps its two buttons, Normal and High speed.

## The rule

**The line panel offers the train types that can run at the line's stations, and one click makes the line that type.** What a type means comes from its row of `TRAIN_TYPES`; the panel writes no number of its own.

What landing 4 leaves: `st.type` on a line, the edit `lineType`, the simulation's refusal of a pick that doesn't fit the stops, game/trainTypes.ts with `pickable` (a type the player picks, from `TrainType::PICKS`), `trainFleet` in game/fleets.ts (the pool a type draws on), and rows for Metro and Intercity that no player can reach. This task is the button and the places that still think there are two kinds.

## Steps

1. **What the page knows of a pick**, game/trainPicks.ts (new): name, icon and colour of metro, train, intercity and highSpeed, in that order (icons and colours from modes_sheet.py `ICON` and `C`; high speed and train reuse the game's). Which types are picks is `pickable`'s answer, never a second list: the test compares the two. `picksFor(st)`: under today's rules train and highSpeed; under the next rules all four, without highSpeed while `modeShown("hsr")` is false and the line isn't high speed already. A file of its own, since the workers read trainTypes.ts and `modeShown` brings the page's clock client.
2. **LineInspector.tsx `TrainType` (:530)**: shown where `pickable(st.type)`, as T-7927 left it, so not on tram or monorail lines. Its two written-out options become `picksFor(st)`. Under the next rules, icon buttons with `aria-label`s in the game's `Segmented`; under today's, the text buttons unchanged. `pendingShown(..., "type", st.type)` stays.
3. **The hover of a button**, under the next rules only; Normal and High speed keep theirs in published play (her hover rules: the name on its own line, then only what the panel doesn't show):
   ```
   Metro
   Up to 100 km/h, stops for 25 s
   160 riders per car
   ```
   Built from the type's row. High speed keeps its line about normal track. Under it, the line that is there today when the switch buys cars (`carsBought`), shown when `trainFleet(type)` is another pool than the line's `fleetKind(st)`, not merely when it is another type (`type !== st.type` today): metro, train and intercity share one.
4. **Longest train: a cap where the train's length is worked out, never a repair of the edit.** A line stores the cars the player asked for, 0 for "the most that fits", and service/build.rs:507 works out what runs: `fit` is what the platforms take. It becomes the smaller of that and the line type's `max_cars` (12 for Metro, 20 for the others). So a 16-car line made Metro runs 12, a "most that fits" line too, longer platforms don't get past it, and switching back or undoing gives 16 again, since the asked number never changed. The cars taken off are spare in the pool at once: what a line needs is its trains times the cars it runs, worked out from the same figure. Metro is always offered, however long the trains are.
   `line_cars_cap` (wasm.rs:684, read only by tests and edit_fuzz.rs today) takes the same cap, and so does the stepper (`cap` in `TrainLength`, LineInspector.tsx:404). The edit's check in workers/clockEdits.ts:586, trams only, stays as it is: a cap there would change the asked number. Where the type stops it before the platforms do, the offer to lengthen platforms doesn't come, and the hover on "Train length" says "Metro trains have up to 12 cars" in place of which platform fits how many.
   Published play: Train's and High speed's 20 cars are what a 400 m platform takes, so nothing moves. Trams have 4 and an 80 m platform, the same.
5. **Speed limit**, LineTopSpeed.tsx: `kindTop` (320 or 160 today, by hand) is `TRAIN_TYPES[st.type].topKmh`: 100 for Metro, 80 for monorail, and in published play 75 for a tram, whose stepper then stops where the simulation holds it already. A limit above it that was set on a faster type shows as the type's top and is kept, as when high speed is switched to normal today.
6. **What holds a train back** (`stretchTip`, :558, and the simulation's reason 0, "the trains' top speed"): its text names 160 or 320 only through figures, so it holds. Check that a metro on a fast stretch says "top".
7. **A new line's type** (map/lineTool.ts `autoFast`, `noteFast`): unchanged. It starts as Train, or High speed on high-speed track. No type is chosen for the player by stop spacing.
8. **The panel's summary names the line's own type**: "3 stops, 3.3 km, monorail", where it says "train" today. LineInspector.tsx:923 picks tram, fast or train by hand; it passes `st.type` instead, and the message (`lineInspector.sub`, `brokenSub`) has an option for each type, so a new type needs an option and no code. The test asks that every key of `TRAIN_TYPES` but train has one in en.json. The option `fast` becomes `highSpeed`, in the translations too.
   Lists, statistics and the Lines gear still call all four picks trains (hers, 12-24). A line's row in the Lines tab and its hover don't change.

## Not here

- **The offer to turn old lines into Metro on first load** (hers, 12-24, optional). It is for games made under the old rules, and those open under the new ones only when 0.6 is out. T-7985, beside the release.
- **Monorail cars' own count and price** in the schedule's hover and the Money tab: T-7991, which can go sooner.
- The new numbers for Train and High speed (landing 7). Until then Metro differs from Train by a lower top speed, quicker starts, 5 s less at a stop and dearer cars to run.

## Saves and derived state

Nothing new saved: landing 4's `LTY1` block holds the pick. Derived state: none. Edit time: one click is one edit, the same as today's switch.

## What a player sees

Published game: nothing, but a tram line's speed limit steps up to 75 km/h and no higher, which is all it ever did. Next rules: four icon buttons under Trains in the line panel, and the summary under a line's name says which it is.

Strings for her review: "Metro", "Intercity" (new), "Train", "High speed" (reused), the hover above, "Metro trains have up to 12 cars", and in the summary: "monorail", "metro", "intercity train" (new), "high-speed train", "tram", "train" (as now).

## Test and run

- `game/trainPicks.test.ts` (its top names docs/ui-inspectors.md "Schedule and trains"), under both channels: which picks a line is offered (today's rules, next rules, high speed turned off, a line that is high speed already), that the list holds exactly the `pickable` types, and that the summary names every type.
- In wasm/tests/fleet_tests.rs, one case in the row table's test: on 400 m platforms a line asked for 16 cars and one asked for the most that fits both run 12 as Metro, and 16 and 20 after an undo, and `fleet_needed` falls and rises with them.
- `agent_cargo.py test --full`, and once with `--next`; typecheck, one game run on `?channel=next`: a line switched through all four, its cars, speed and load bar following, then undone. One screenshot of the panel, and one of a monorail line's, whose summary says monorail.
- Budget row: App logic, plus Rust tests for step 4. No benchmark. Changelog: none, it is 0.6's text. Docs: docs/ui-inspectors.md on the line panel.

## Production files

- `trainworld/app/src/game/trainPicks.ts` (new)
- `trainworld/app/src/ui/inspector/LineInspector.tsx` (`TrainType`, `TrainLength`, `RailLineInspector`)
- `trainworld/app/src/ui/inspector/LineTopSpeed.tsx#*`
- `trainworld/app/src/game/trainPicks.test.ts` (new)
- `trainworld/app/src/map/icons.tsx` (two icons)
- `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`, and the 15 translations' two summary lines (`fast` to `highSpeed`)
- `trainworld/sim/src/track/service/build.rs#rail_line`
- `trainworld/sim/src/track/wasm.rs#line_cars_cap`
- `trainworld/sim/src/track/wasm/tests/fleet_tests.rs#*`
- `trainworld/docs/ui-inspectors.md`

About 150 lines plus translations, 50 minutes. Sonnet.

**Done when** each of the four can be picked and undone on a line under the next rules, a metro never has more than 12 cars, and published play shows Normal and High speed as before.

## Fixes from the second check (T-7984-check2.md, 12-27; they win over the text above)

1. The 15 other languages get the new options `monorail`, `metro` and `intercity` in `lineInspector.sub` and `lineInspector.brokenSub` too, beside the renamed `highSpeed`; checks/i18n.mjs refuses a language that lacks one. Run it.
2. "Metro trains have up to 12 cars" shows only where the type is the limit and the track kind would allow more: `typeCap < Math.floor(maxM / CAR_M) && platCap >= typeCap`. Else today's "The 400 m platform at X fits 20 cars" would go from ordinary lines. The offer of longer platforms stops at the smaller of the two.
3. The High speed button's hover needs a line for ordinary track as a string of its own, since today's `fastTip` is one sentence. Take today's words, with the speed from the type table, and list it for Anita.
4. Places on master moved a few lines: find them by name.
5. For Anita's review with the strings: in today's game a tram line's speed limit steps up to 75 km/h, where the buttons went to 160 (the trains never ran faster than 75).
6. If T-7930 (boats as rows of the type table) is in first: the three boat rows have no option in the summary string and no button; the step that expects an option for every key but `train` leaves them out.
