# T-7981: the gear in the track bar opens the Modes sheet, with a checkbox for each mode

**Changed after the review, 12-27 01:31 (orchestrator):** the modes a game has are also counted again after an undo or a redo, since track, stations or lines can come back that way; a locked box looks muted; the Select bar's type buttons only show when there is more than one. This wins over the text below.

Landing 15 of the new modes (notes/T-7581-plan.md), part 1, first half. The sheet's figures are a later task (they need T-7929's and T-7930's rows). Written 12-27 by reading, nothing run; checked 12-27 (notes/T-7981-check.md, pass with fixes), folded in. App only, touches no item of landing 4, waits for nothing; T-6597 (bring back the gear) closes with it.

Hers, 12-26: "i think we can probably have the choose modes panel and the table / modes sheet be the same thing? like so its just a gear, snug with all the other modes, as if it were an additional mode. and u click it and it opens the modes and u can see all the info and enable." On the sketch (artifacts/trainworld/scratch/t7581/mode-picker.png): "yep that looks great. we can have just bus and ferry enabled in new game as current. i think high speed can also be disableable also i think the check box can match normal game checkbox style when we build it".

Under the next rules only (`nextRules()`). Published play doesn't change.

## The rule

**A mode's build controls are offered while its box is ticked or the game already has some of it.** Metro, train and intercity have no box and are always offered.

What is there today (game/modes.ts, T-4479 to T-4481): the boxes' whole machinery, `modeShown`, `modeChecked`, `buildModes` saved in the browser, about 25 readers that already hide what is off. It is switched off by `SHOW_MODES_GEAR = false`, and its popover sits in the Build tab. This task turns it on under the next rules and moves its button.

## Steps

1. **game/modes.ts**: `SHOW_MODES_GEAR` goes; `modeShown` answers true for everything unless `nextRules()`. `GearMode` gains `hsr`, ticked by default (`savedModes` in ui.ts takes any id already).
   `modeShown(m) = no box || ticked || modesHeld has m`. **`modesHeld`** is a signal, a set worked out in one pass over the game's lines, track kinds, ports and stations by `noteModesHeld()`, called at three moments:
   - **a game has opened**: on the first world of a new game. `gameStamp` moves before that world is on the page (clockClient.ts:1258, then :1045), so a reader of the stamp alone would count the last game; and `gameReady` comes only with the first trips, minutes late on a big save. The way achievements.ts:662 does it: remember the world at the stamp, act on the first other one. In a new game/modesHeld.ts, so that modes.ts, which ui.ts and the diagram read, doesn't import the clock client;
   - **a copied network has been pasted in at the open** (game/clips.ts `pasteWaiting`, at its end);
   - **the sheet opens.**
   Never after an edit: a mode that is off can't be built, so it only comes with a game or a paste. If the player deletes the last tram, trams stay offered until the sheet is next opened, which nobody will mind.
   The comment on `modeShown` that says a game holding the mode does not keep it is replaced by this rule (T-4334 1.1, which the code never followed).
2. **ui/ToolBar.tsx `TrackBar`**: under `nextRules()` only, a gear button at the end of the track type group, inside the same group (no gap), hover "Choose modes" (`buildTab.modesGear`, there today). `ModeIcons` (ui/widgets.tsx:454) draws the group and gains a `children` slot after its last button. On a phone it is the last button in the type pop-up. It opens the sheet.
3. **ui/ModesSheet.tsx (new)**: a window like the game's others (`ui/Modal.tsx`), mounted beside them in ui/Dock.tsx:162, titled Modes. Rows in the sketch's order and groups: Trains (Train, High speed), Own track (Tram), Streets (Bus), Water (Ferry), each with its icon in its colour. The rows come from `MODES`, which gains `group`; a mode that doesn't exist yet has no row. Streets and Water have their one box on the group's line, as in the sketch.
   Boxes are the game's own (`class="check"`), as the old popover's were. A box of a mode the game has some of is ticked and can't be changed, with a hover that says why.
4. **Where High speed is off**: its track icon goes by `trackTypeShown` already. In the Select bar, game/rebuild.ts `tramOffered` becomes `kindOffered(kind)`, one rule for tram and high speed: shown as a mode, or the pick holds some. The effect that clears a chosen kind no longer offered asks it for both, and Blueprint.tsx:286 filters its buttons by it. The line panel's button is landing 5's, in T-7927's file; not touched here.
5. **ui/BuildTab.tsx**: `ModesGear`, its popover and its styles (`.modes-gear*` in style.css, style-main.css, style-screens.css) go.
6. T-7979's `next` rows: when monorail becomes a mode of its own (a later task) it gets a row and a box here, off by default. Until then its icon simply shows under the next rules. The two tasks touch the same lines of `TrackBar`, modes.ts, rebuild.ts and the Select bar's buttons in Blueprint.tsx, so they go one after the other, either first.

## Two gears in one bar

The track bar already ends in a gear: Advanced. With this one there are two, about 200 px apart. Asked for her morning (question 1 in notes/T-7581-state.md). Until she answers: both stay, with their own hovers. Changing Advanced's icon would be one line.

## Choices kept where

Ticks stay in the browser (`saved.build.modes`), as built in T-4479: a player who turned trams off finds them off in the next new game too. A browser that never touched the sheet has today's modes on. Nothing in saves. Derived state: `modesHeld`, refreshed at the three moments above and nowhere else.

Edit time: none. The pass runs at a load, where such passes already run, and on a click.

## What a player sees

Published game: nothing. Next rules: the gear in the bar and the Modes window with three groups of boxes.

Strings for her review: "Choose modes" (old, reused), "Modes" (old, reused), group names "Trains", "Own track", "Streets", "Water" (from the sketch), and the locked box's hover: "Your game already has some". 16 languages through `checks/l10n.mjs`.

## Test and run

- `game/modes.test.ts` (new; its top names docs/ui-building.md "The Build tab"), each case under its channel by `setChannel`: without the next rules every mode shows whatever is ticked; with them an unticked mode hides, and shows again when held; High speed off with Regular picked changes nothing, with High speed picked falls back to Regular. `npm run test:ts --prefix trainworld/app src/game/modes.test.ts`.
- Typecheck and one game run on `?channel=next`: untick Tram and Ferry, their buttons, station kinds and keys go; a save with trams opens with Tram ticked and locked, before its trips are in. One screenshot, light, of the bar and the window, set beside the sketch.
- Budget row: App logic. No benchmark. Changelog: none. Docs: docs/ui-building.md lines 15 to 24 (the gear) rewritten, and docs/ui-panels.md:648, which names `SHOW_MODES_GEAR` too.

## Production files

- `trainworld/app/src/game/modes.ts#*`
- `trainworld/app/src/game/modesHeld.ts` (new)
- `trainworld/app/src/game/modes.test.ts` (new)
- `trainworld/app/src/game/clips.ts#pasteWaiting`
- `trainworld/app/src/game/rebuild.ts#tramOffered`
- `trainworld/app/src/ui/ToolBar.tsx#TrackBar`
- `trainworld/app/src/ui/widgets.tsx#ModeIcons`
- `trainworld/app/src/ui/ModesSheet.tsx` (new)
- `trainworld/app/src/ui/Dock.tsx#*`
- `trainworld/app/src/ui/BuildTab.tsx#*`
- `trainworld/app/src/ui/Blueprint.tsx` (the Select bar's type buttons)
- `trainworld/app/src/ui/style.css#*`, `trainworld/app/src/ui/style-main.css#*`, `trainworld/app/src/ui/style-screens.css#*`
- `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-building.md`, `trainworld/docs/ui-panels.md`

About 160 lines plus translations, 50 minutes. Sonnet.

**Done when** the window turns each mode's controls on and off under the next rules, a mode the game has can't be turned off, and grep finds no `SHOW_MODES_GEAR` in app or docs.
