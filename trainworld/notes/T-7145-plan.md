# T-7145 plan: settings sections over two rows fold with an arrow

**Call made mid-build, her 12-19:** "clicking a sections heading can fold it yes." The heading words fold and unfold the section as well as the arrow. The two ideas (double-click to fold all, Performance folded for new players) are not built. T-7146: "no mute key".

**Call made mid-build, 12-19 11:43 (orchestrator, to t7145):** Visual review needs more views (artifacts/trainworld/review/t7145-visual-review.md): take a top and a bottom screenshot of Settings (or one full height) with Demand bubbles and Map folded and Show or Game open with its down arrow, save them to artifacts/trainworld/review/t7145-top.png and t7145-bottom.png, check them yourself, and report the paths. No code changes unless a screenshot shows a fault.

Her words: notes/T-7144.md (12-19), "i'd like all the settings sections that have more than 2 rows to be collapsible
with a dropdown arrow on the top right of the section." Planned against the layout T-7144 leaves
(notes/T-7144-plan.md), {after:T-7144}. Written against master 034b0ae41. Paths are under `trainworld/app/src/`
unless they start with `trainworld/`. Nothing here was run. Kind: UI, text, CSS. Builder: Astra.

One look call differs from the word "dropdown": the arrow is the game's own chevron (Lines tab groups, the
changelog), pointing right while folded and down while open, so every fold in the game looks the same.

## Simplest model and invariant
- **A section is an element.** Today the Settings list is flat: a `.h` heading, then sibling rows until the next
  heading, and SettingsSearch rebuilds the sections from that order. A new `SettingsSection` component draws a
  `<section class="settings-sec">` holding its heading and its rows. Folding is then one attribute on one element.
- **Invariant: a section folds iff it holds more than two rows, and a folded section shows only its heading,
  except while the search box has text, when every section shows as the search left it.**
- **What a row is has one owner**: a new export `settingRows(el)` in ui/SettingsSearch.tsx, the walk the search
  already does. A child of `.checks`, `.stack`, `.shape-grid` or `[data-search-group]` is a row; any other child is
  one row; a `dialog` is none. The search and the fold count both use it, so "more than two rows" can't drift from
  what the search hides. One rule, no per-section list.
- **The count is taken from the drawn section** in `SettingsSection`, after each render and on a MutationObserver
  (child list, subtree), because rows come and go on their own: the bus check, Redraw old stations, the
  superholiday days, and a bullet-shape row per mode shown. Of today's sections only Default bullet shapes crosses
  the line: it folds once two modes have rows.
- **Fold state: `display.foldedSettings: string[]`**, the heading message keys of the folded sections, remembered
  per browser like every display setting. It is the same pattern as `display.foldedRows`, the map's folded view
  rows (T-1448). It persists across reloads because Settings is opened now and then: a fold that springs open on
  every reload would have to be redone each session. Keys are stable across languages. A stored value that is not
  an array of strings is dropped at load. No new store or signal.
- **Search overrides folds through CSS, not state**: `filterSettings` sets `data-searching` on the list while a
  query has words. The rule that hides a folded section's rows applies only without it. The stored folds are left
  alone, so clearing the box puts them back.
- Nothing simpler works. Hiding rows in a flat list means a second DOM walker setting attributes on siblings (rows
  Preact mounts later miss them), and CSS can't select "the siblings up to the next heading".

## Sections after T-7144, and whether they fold
Demand bubbles (9-11 rows), Show (12 checks, the level buttons, Blueprints), Game (4 or more), Map (6),
Localization (3), Performance (7): fold. Real network (2), Stations up close (2; T-7146 replaces it with the Volume
row), Theme (2), Panel and text size (2), Account (1): don't fold. Default bullet shapes: 2 rows with one mode, so
no arrow, and up to 5 with more. Outside any section, searched alone: the help and account row, Language, T-7146's
Volume row, and the feedback, donate and credits foot.

## Changes
- **New ui/SettingsSection.tsx `SettingsSection`** (its own file, since ui/AccountPanel.tsx uses it and
  SettingsTab imports AccountPanel):
  - props `title: MessageKey`, `children`. Draws `<section class="settings-sec" data-folded=...>`, then a `.h` with
    the title, then the arrow button at its right end, then the children.
  - Counts rows with `settingRows` in a layout effect and a MutationObserver. It keeps a `foldable` state, set only
    on change.
  - Arrow: `btn icon mini chevron` with `Icon.chevron` and `open` while unfolded, as LinesTab's group chevron.
    `aria-expanded`, `aria-label` from `settingsSection.toggle`. No hover (her rule: no interaction instructions on
    ordinary controls). A click adds or removes the key in `display.foldedSettings` with `setDisplay`. Not drawn
    while the section has two rows or fewer, and then the section never folds, even if its key is stored.
- **ui/SettingsTab.tsx `SettingsTab`, `GameMode`, `UiScale`**: each heading and its rows go inside one
  `SettingsSection`, with Side by side inside Panel and text size. Both of `GameMode`'s returns become one
  section. The foot keeps `data-search-group` and loses `data-search-alone`.
- **ui/AccountPanel.tsx `AccountSection`**: its heading and row become a `SettingsSection`.
- **ui/SettingsSearch.tsx**
  - New export `settingRows(el)`: the row walk out of `rows()`, the GROUP selector with it.
  - `filterSettings`: a `.settings-sec` child is one section (its `.h` the head, the rest its rows). Any other child
    of the list is a row with no heading. That replaces the `data-search-alone` case, which goes.
  - The first-shown walk goes into sections, so the first shown heading or row gets `data-search-first`.
  - Sets and clears `data-searching` on the list.
- **game/ui.ts `DisplaySettings`, `DEFAULT_DISPLAY`**: `foldedSettings: string[]`, default `[]`. The load step drops
  a stored one that isn't an array of strings.
- **ui/style.css**
  - `.settings-sec` joins the column and row gap rule.
  - The `.settings-list > .h`, `> :is(.group, .stepper)` and `> .day-super` rules become `.settings-sec > ...`.
  - The arrow sits at the heading's right end (`margin-left: auto`) and turns as the other chevrons do. Under
    `.settings-list:not([data-searching])`, a `.settings-sec[data-folded]`'s children other than its `.h` are
    `display: none`, and the arrow is hidden while searching. The RTL chevron rule in style-screens.css covers it.
- **i18n**: `settingsSection.toggle` in `messages/en.json` with a `context.json` note.
- **trainworld/checks/t3768-panel-gaps.mjs `settingsGaps`**: goes into `.settings-sec` too. The "Game" heading lookup
  (`.settings-list > .h`) becomes `.settings-list .h`. Setup only: no expected result changes.
- **trainworld/docs/ui-panels.md "Settings"**: one sentence, a section of more than two rows folds from its arrow,
  remembered in the browser, every section showing while searching.
- **Changelog**: one raw item, area other (settings sections fold).

## Player strings (old -> new, exactly as shown)
- New, read by screen readers only: the arrow's label "Collapse Demand bubbles" while open, "Expand Demand bubbles"
  while folded (`settingsSection.toggle`: `{open, select, true {Collapse {section}} other {Expand {section}}}`;
  section is the heading's text).
- No visible text added or changed.

## Readers, from a search
- The flat sections: ui/SettingsSearch.tsx:104-115 (the heading loop), :117-123 (first shown), :112
  (`data-search-alone`); ui/SettingsTab.tsx:267 (the foot's `data-search-alone`).
- `.h` in the list: ui/SettingsTab.tsx:83, :127-131, :184, :193, :203, :223, :234, :241, :255, :424, :427, :457;
  ui/AccountPanel.tsx:239. (T-7144 removes :127, :129.)
- CSS on direct children of the list: ui/style.css:761, :763, :764, :765, :767; ui/style.css:208-209 (search attributes).
- checks/t3768-panel-gaps.mjs:164-178 (`settingsGaps` walks `.settings-list`'s children), :251.
- `display.foldedRows` (the pattern followed, untouched): game/ui.ts:72, :194; ui/DemandSelector.tsx:130, :135-137.
- Owner of fold state: `display.foldedSettings`, set only from `SettingsSection`.

## Deletes
- The `data-search-alone` case in `filterSettings`, and the attribute on the foot.
- The `.settings-list > ...` CSS rules that assumed headings and rows were siblings (moved to `.settings-sec`).

## What the player will see
Each settings section with more than two rows has a small arrow at the right of its heading: Demand bubbles, Show,
Game, Map, Localization, Performance, and Default bullet shapes once two kinds of line have rows. A click folds the
section to its heading and the arrow turns; another click opens it. Folds stay through reloads, in this browser.
Typing in the settings search shows every match, folded or not, and clearing it folds them again. Sections of one or
two rows (Real network, Theme, Panel and text size, Account) have no arrow.

## Not asked for
- Should a click on the heading's words also fold the section, not only the arrow?
- An idea: double-click an arrow to fold or open every section at once, as the Lines tab's group arrows do. Want it?
- An idea: start new players with Performance folded, the section least needed at first?

## Edit time and derived state
- Edit time: nothing. Settings only.
- Derived state: `foldable` per section, worked out from the drawn rows by the one `settingRows` walk on every
  change (observer). It is never stored; the stored part is only which sections the player folded.

## Production files
- trainworld/app/src/ui/SettingsSection.tsx#* (new)
- trainworld/app/src/ui/SettingsTab.tsx#SettingsTab#GameMode#UiScale
- trainworld/app/src/ui/AccountPanel.tsx#AccountSection
- trainworld/app/src/ui/SettingsSearch.tsx#settingRows#filterSettings
- trainworld/app/src/game/ui.ts#DisplaySettings#DEFAULT_DISPLAY
- trainworld/app/src/ui/style.css
- trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json
- trainworld/checks/t3768-panel-gaps.mjs#settingsGaps
- trainworld/docs/ui-panels.md

## Done command and tests
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/i18n.mjs`
- One screenshot of the Settings tab on your own Vite (`play.mjs start nyc --port <yours>`, open Settings, fold
  Demand bubbles and Map with their arrows). It shows those two as headings with turned arrows, and no arrow on Real
  network or Theme. In the same session, read back through `play.mjs do` that typing "opacity" in the search box shows
  the Opacity row inside folded Demand bubbles, and that clearing it hides it again.
- `node --check trainworld/checks/t3768-panel-gaps.mjs` (no run: standing checks stay out of the tree).
- `node trainworld/checks/gates.mjs --change feature`
- No unit tests: one small walker, checked by the screenshot and the search probe.
- Overlap: T-7146 also edits ui/SettingsTab.tsx and ui/SettingsSearch.tsx. Whichever lands second rebases. After this
  task, T-7146's Volume row needs no `data-search-alone`, since a row outside any section is searched alone anyway.

## Estimate
- Similar: T-3681 (the settings search, Opus) 33 min; Astra UI tasks this week 6-28 min. Here: a new component, the
  section walk moved, CSS and a check's selectors: **about 30 min**, Astra.

VERDICT: simplest
