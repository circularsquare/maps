# T-7144 plan: settings sections regrouped, one line per station slider

**Call made mid-build, her 12-19:** "oh the Show all can just not take up space if it's hidden. and yeah it can move to the end." So: no empty row above the level buttons; "Show all" sits at the end of the mode buttons row, and takes no space while nothing is hidden. Also decided: the two station sliders line up with Size, Opacity and Detail. Her 12-19: "yes w e can move the language row into localization": the Language row moves into Localization.

**Call made mid-build, 12-19 11:01 (orchestrator, to t7144):** Orchestrator: t7114 also adds keys to app/src/i18n/messages/en.json and context.json and lands first. Keep your edits there to added and removed keys only (no reordering or reformatting), and say in your report which keys you added, renamed and dropped, so the rebase after t7114 lands is a plain merge. No need to stop.

**Call made mid-build, 12-19 11:14 (orchestrator, to t7144):** Thanks. For the visual review before landing: take screenshots of the settings panel on your Vite (scrolled to show Localization, the Demand bubbles section with the two station sliders, Show with Faces, Game with legacy time speed, and the track level buttons with one level hidden so Show all appears, plus one hover tag), save them to artifacts/trainworld/review/t7144-*.png, judge the gaps above and below what moved, and report the paths. No other changes unless a screenshot shows a fault.

**Call made mid-build, 12-19 11:19 (orchestrator, to t7144):** Visual review PASS (artifacts/trainworld/review/t7144-visual-review.md). Text review (t7144-text-review.md) asked for two wording fixes; use these: level 0 hover 'Hide ground-level track' / 'Show ground-level track' (matches 'Track at ground level'); with Any level, 'Hide track at +5 and up' / 'Show track at +5 and up' and the same for 'and down'. Change only those strings (en.json and context), rerun typecheck and i18n.mjs, and report the final strings old -> new.

Her words: notes/T-7144.md (12-19). Written against master 034b0ae41. Paths are under `trainworld/app/src/` unless they
start with `trainworld/`. Nothing here was run. Kind: UI, text, CSS. Builder: Astra.

The plan does what she asked, in the look she described. Two side effects she didn't ask about are under "Not asked
for", left as they fall until she answers.

## Simplest model and invariant
- **Invariant: each setting is drawn once, in the section her 12-19 list names, and every stored setting keeps its
  stored form.** Only where a row is drawn and what it says changes.
- `display.usUnits` stays a boolean. The Metric / US units pair is a `Segmented` over it, the same widget and stack
  as Light / Dark (`SettingsTab`, the Theme section), so no saved setting changes and nothing needs migrating.
- Nothing simpler works: the rows have to move, and the moved labels need new words. A changed English line on an
  old key would leave other languages showing the old word ("Größe" for Station size), so new words get new keys
  and the old keys are dropped (docs/localization.md "Writing a message").

## Layout after this task (sections in order; only changed ones described)
1. **Demand bubbles**: as now, then two rows under "Show transit by mode": `Slider` "Station size"
   (`stationDotSize`, 50-200%) and `Slider` "Station circle size" (`stationCircleSize`, 50-200%). The "Station dots"
   and "Station circles" headings go.
2. **Show**: the checks as now with "Faces" (`display.faces`) last, after "Attractions and airports". Then the
   level and mode buttons with no "Show" label: the `.level-head` row keeps only the "Show all" button and its kept
   space. Then Blueprints, as now.
3. **Game**: as now, minus "New station names", plus "Use legacy time speed controls" as the last of the player's
   own checks (`GameMode`'s `playerChecks`, which shows before a game is loaded too).
4. **Real network**: unchanged.
5. **Stations up close**: Sound and its Volume slider only (Faces moved out). T-7146 replaces this section.
6. **Map**: as now, minus the legacy time check.
7. **Theme**, **Panel and text size**: unchanged.
8. **Localization** (was Units): the Metric / US units pair, then Currency, then New station names (the same
   Auto / English / Local row and tip, moved out of `GameMode`).
9. **Performance** onward: unchanged.

## Changes
- **ui/SettingsTab.tsx `SettingsTab`**
  - Delete the two station headings and move their sliders under the transit-modes check, with the new labels.
  - Move the Faces `Check` from the up-close checks to the end of the Show checks.
  - Delete the `<span>` with `settingsTab.show` from `.level-head`. The Show all button and its `visibility`
    handling stay.
  - Move the legacy time `Check` out of the Map checks.
  - Units section: heading key `settingsTab.localization`. A `Segmented` with a new `UNIT_OPTIONS` table
    (`["metric", "settingsTab.metric"]`, `["us", "settingsTab.usUnits"]`), value `d.usUnits ? "us" : "metric"`,
    onChange `setDisplay("usUnits", v === "us")`, placed straight in the list as the Real network one is (it lines
    up left through `.settings-list > .group`). Then `CurrencyRow`, then the station name language row.
- **ui/SettingsTab.tsx `GameMode`**: the `stationNamesLang` row moves out to the Localization section (as its own
  small component, or inline in `SettingsTab`), and it leaves both returns. The legacy time `Check` joins
  `playerChecks` after the bus check.
- **ui/widgets.tsx `LevelToggles`**: every button gets `data-tip`. The text is `widgets.levelToggle` with
  `{ level, shown }`. With Any level, the +5 and −5 buttons use `widgets.levelToggleUp` / `widgets.levelToggleDown`
  instead (they stand for the levels past them too).
- **ui/widgets.tsx `ModeToggles`**: `data-tip` becomes `widgets.modeToggle` with `{ mode, shown }`. `aria-label`
  keeps the mode's name; `aria-pressed` already carries the state.
- **ui/SettingsSearch.tsx `ALIASES`**: the `settingsTab.units` row becomes `settingsTab.localization`, with the
  same `settingsSearch.aliasUnits`.
- **i18n**: new keys in `messages/en.json`, each with a `context.json` note. Old keys go with
  `node trainworld/checks/l10n.mjs drop` (never by hand). Notes updated for the moved keys `settingsTab.faces`,
  `settingsTab.legacyTime`, `settingsTab.stationNameLang`, `settingsTab.usUnits` (now an option beside Metric).
- **Docs**
  - trainworld/docs/ui-panels.md "Settings": the order paragraph (Station circles, Show's label and its "no hovers",
    Stations up close, Map's legacy check, Units) and the **Units** paragraph, renamed **Localization**.
  - ui-panels.md "Top bar": "Settings > Map" becomes "Settings > Game" for the legacy time check.
  - trainworld/docs/track-and-service.md: "Settings > Game > New station names" becomes "Settings > Localization > New
    station names".
- **Changelog**: one raw item, area other (the settings panel's sections regrouped, Metric / US units choice).

## Player strings (old -> new, exactly as shown)
- Heading "Units" -> "Localization" (`settingsTab.localization`, new; `settingsTab.units` dropped)
- Checkbox "US units" -> a pair of boxes "Metric" (`settingsTab.metric`, new) | "US units" (`settingsTab.usUnits`, reused)
- Heading "Station dots" + slider "Size" -> slider "Station size" (`settingsTab.stationSize`, new; `stationDots`, `dotSize` dropped)
- Heading "Station circles" + slider "Size" -> slider "Station circle size" (`settingsTab.stationCircleSize`, new; `stationCircles`, `circleSize` dropped)
- Label "Show" over the level buttons -> removed (`settingsTab.show` kept for the Show heading)
- Level button hover (none) -> "Hide +3 track" while shown, "Show +3 track" while hidden; "Hide 0 track" at level 0
  (`widgets.levelToggle`: `{shown, select, true {Hide {level} track} other {Show {level} track}}`)
- With Any level, +5 hover "+5 and up" -> "Hide +5 track and up" / "Show +5 track and up"; −5 likewise "and down"
  (`widgets.levelToggleUp`, `widgets.levelToggleDown`, new; `widgets.levelAndUp`, `widgets.levelAndDown` dropped)
- Mode button hover "Train" -> "Hide trains" / "Show trains"; likewise "Hide high-speed trains", "Hide trams",
  "Hide buses", "Hide ferries" (`widgets.modeToggle`, one message, whole sentences in a select per mode)
- Reused unchanged, only moved: "Faces", "Use legacy time speed controls", "New station names" and its tip

## Readers, from a search
- `settingsTab.units`: ui/SettingsSearch.tsx:34, ui/SettingsTab.tsx:234. Owner after: `settingsTab.localization`.
- `settingsTab.stationDots`/`dotSize`/`stationCircles`/`circleSize`: ui/SettingsTab.tsx:127-130 only.
- `settingsTab.show`: ui/SettingsTab.tsx:131 (heading, stays), :170 (level label, goes).
- `widgets.levelAndUp`/`levelAndDown`: ui/widgets.tsx:392 only. `LevelToggles`, `ModeToggles`: ui/SettingsTab.tsx:175-176 only.
- `display.usUnits` (unchanged, one owner `game/ui.ts`): game/format.ts:186, ui/inspector/LineProfile.tsx:136,
  ui/inspector/Speedometer.tsx:38, ui/SettingsTab.tsx:236.
- `display.legacyTime`: ui/TopBar.tsx:259, game/ui.ts:310, ui/SettingsTab.tsx:219. `display.faces`:
  map/stationLife.ts:266, :275, :284. `stationDotSize`: main.ts:375. `stationCircleSize`: map/stationCircles.ts:150,
  :185. All unchanged; only the Settings rows move.
- Checks: checks/t3768-panel-gaps.mjs:251 finds the "Game" heading by text (unchanged here).

## Deletes
- The "Station dots" and "Station circles" headings, and the "Show" label over the level buttons.
- The US units checkbox (replaced by the pair).
- Message keys `settingsTab.units`, `settingsTab.stationDots`, `settingsTab.dotSize`, `settingsTab.stationCircles`,
  `settingsTab.circleSize`, `widgets.levelAndUp`, `widgets.levelAndDown`, in every language, through `l10n.mjs drop`.

## What the player will see
The settings panel regrouped as her list says. The two station sliders are one line each at the end of Demand
bubbles. Faces is the last tick box in Show. Legacy time speed is in Game. The Units heading reads Localization,
with Metric | US units as two boxes like Light | Dark, then Currency and New station names. The level and mode
buttons have no Show label; hovering one says what a click does ("Hide +3 track", "Show trams"). Translated games
show the new labels in English until the release translation pass. Until T-7146 lands, "Stations up close" holds
Sound and Volume only.

## Not asked for
- With the Show label gone, its row above the level buttons is empty while nothing is hidden (it keeps the space
  for "Show all", so the buttons don't jump when one is clicked). Keep that gap, or put Show all at the end of the
  row of mode buttons instead?
- "Station size" and "Station circle size" are longer labels than Size, Opacity and Detail, so their bars start
  further right and the five bars don't line up. Line all five up, giving each slightly shorter bars?
- Should the Language row (now at the top, under the help and account buttons) move into Localization too? It was put
  at the top on purpose (T-2636) so a player in the wrong language finds it.

## Edit time and derived state
- Edit time: nothing. Settings rows only, no world or edit path.
- Derived state: none. `usUnits` stays the one stored boolean; the pair reads and writes it.

## Production files
- trainworld/app/src/ui/SettingsTab.tsx#SettingsTab#GameMode#UNIT_OPTIONS
- trainworld/app/src/ui/widgets.tsx#LevelToggles#ModeToggles
- trainworld/app/src/ui/SettingsSearch.tsx#ALIASES
- trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json (plus every `messages/<lang>.json` and
  `sources/<lang>.json`, touched only by `l10n.mjs drop`)
- trainworld/docs/ui-panels.md, trainworld/docs/track-and-service.md
- Read only: app/src/ui/style.css (`.settings-list > .group` already lines the pair up; `.level-head` unchanged).

## Done command and tests
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/i18n.mjs`
- One screenshot of the Settings tab on your own Vite (`node trainworld/checks/play.mjs start nyc --port <yours>`,
  then open the Settings tab and shoot it, scrolled to show Demand bubbles through Show, and Localization). It must
  show the layout above, and a hover on a level button reading "Hide +3 track".
- `node trainworld/checks/gates.mjs --change feature`
- No unit tests: rows moving in a panel won't quietly break again.
- Overlap: no open agent tree changes these files (t5900, a stale 0.4.7.4 release branch, is not live work).

## Estimate
- Similar: T-4712 (a settings check plus a dock layout, Sonnet) 9 min; Astra UI tasks this week 6-28 min
  (agent-tokens.jsonl). This one is more moves plus seven new keys, seven drops and two docs: **about 25 min**, Astra.

VERDICT: simplest
