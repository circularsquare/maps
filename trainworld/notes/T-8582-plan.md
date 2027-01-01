# T-8582 plan: phone leftovers

**Now (orchestrator, 2026-12-31 19:15): landing B1**, in tree t8582b: only "Modes" under "Landing B: the two layouts" (Anita 19:09: "scrolling sideways fne"), plus three tutorial texts for phones (Anita 19:09: "sure why not"), made like `guide.splitTouch` in `app/src/game/guide.ts`: "Tap a red bubble to see where its trips go", "Tap one of its destinations to see that trip", "Tap Destinations to see where trips end". The bottom panel (landing B2) still waits for a-2026-12-31-42: leave it out.

**Plan check 12-31: PASS WITH FIXES (T-8582-check.md). These calls stand above the text below (orch14):**
- Item 2 goes in `buildAbove` in `app/src/main.ts` (`touchInput.peek() ||`), the one owner, not in demandHover.ts.
- Landing A is for 0.6. Landing B waits for Anita (a-2026-12-31-42, -43); with it: hide `.pane-resize` and `#inspector` when empty, and both phone-split mentions in ui-panels.md.


Planned 2026-12-31 by reading master and the pictures in `artifacts/trainworld/review/phone-0.6b/`. Nothing was run. Source: the last section of
`notes/T-8526.md`. Widths are screen pixels on a 390 x 844 phone at 90% UI size, measured on the pictures unless a line says otherwise.
Two landings: A can start now, B waits for Anita's yes on the two layouts.

## The model

**One invariant: on a phone, a name, figure or button gets a row wide enough for it before anything beside it does.**
Style rules in the phone block do that for the Cities row, the station's title, the bottom panel and Modes. Two small changes are in
code: where the real networks map opens, and which hover shows while building. The full width bottom panel (landing B) settles the most:
the empty right side, cut line names, tool icons without names and squeezed sliders, whenever nothing is selected.
No new control, setting or stored state.

## Decisions

| Item | Decision |
|---|---|
| Real networks map is a thin band | Fix (A) |
| Track figures lie over the "trips per day" box | Fix (A) |
| Tick, undo and cross cover the map's top rows | Close |
| "Click stations on the map..." stays after a tap | Close |
| Demand window's figure covers the next heading | Close |
| Cities tab's achievement count is cut | Fix (A) |
| + and - of 13 px | Close, done on master |
| Select bar runs off the right | Close |
| Station names broken inside a word | Fix (A) |
| Empty right side of the bottom panel | Fix, layout for Anita (B) |
| Modes scrolls sideways | Fix in part, layout for Anita (B) |

**Why these close:**
- **Tick, undo and cross.** `placeTouch` puts them on the side the track does not come from. Moved off the view buttons, they would lie on the track
  being drawn. They move with the next tap or a pan.
- **"Click stations on the map...".** Every button on a phone shows its hover for 3 seconds after a tap, or until the next touch
  (T-2862), because there is no other way to read it. This is that rule, not a fault of this button.
- **Demand figure.** The same rule: the figure stays so it can be read once the finger is off it. The next touch removes it.
- **+ and -.** The signs are still small to look at, but `.tp-controls .btn::before` (`style-main.css`) already gives them a larger touch area.
- **Select bar.** One row that scrolls was chosen in T-3746. A cut button at the edge shows there is more. A second row would cover more of a map
  whose lower third is already covered.

The three wordings for phones (Hold, Tap the red and green bar, Tap the dot) are not in this plan.

## Landing A

1. **Real networks map.** `map/regionMap.ts` `resize`. The first view fits the whole world's width, which is a thin band in a tall window. When the
   caller passes `openOn` and it is empty, open at the scale that fills the height, centred on the median longitude of the marked regions. Zooming out to
   the whole world still works, since `fit` is unchanged. On a wide window the height already decides, so nothing moves there. The
   goals map (`RegionGoals.tsx`) passes no `openOn` and stays as it is. By arithmetic a 350 x 600 window then holds about 100 degrees of longitude.
2. **Figures over each other.** `map/demandHover.ts` `startHover`. On touch, a tap with a build tool puts the tool's figures and the demand hover at the
   same point. No demand hover on touch while a build tool is on (`isBuildTool`, `touchInput`, both there). With the Select tool a tap shows it as now.
3. **Achievement count.** `achievements.css` `.ach-head` may wrap, so the count goes to a second row when the first is full.
4. **Station names.** On a phone the station's name takes the first row of the title with its dot, and the buttons go under it.
   Style only, in the phone block, for the title that has `.st-glyph` in the inspector; the schedule window's title uses the same dot and must not change.
   The title is sticky, so it gets about 30 px taller while scrolling.

## Landing B: the two layouts

**The bottom panel.**
- Nothing selected: the tab is 390 px wide. No divider and no empty side.
- Something selected: the tab is 156 px and the panel beside it 234 px, as today, or as the player dragged the divider.
- At 390 px the tab passes the width (200 px) below which tool names are hidden and rows are folded, so tools show their names and the lines
  list shows whole names.
- How: `#inspector` has no children when nothing is selected, so one rule in the phone block gives the tab's column the full width and hides the
  divider while it is empty. It has to set the columns themselves: a dragged divider writes `--pane-w` on the dock, which beats a style sheet.
- Side by side on a wide screen (Settings) stays as it is.

**Modes.**
- There are 12 figures in the first table, 13 in the second and 4 in the third. No shape fits 12 columns into 390 px, so it keeps
  scrolling sideways with the mode names held at the left, and shows more at once.
- Panel 374 px wide, 8 px from each edge (now 352). Table area 352 px (now about 326). Mode names 100 px (now 130), longer ones on two lines.
- Four full columns after that: Top speed 57, Acceleration 66, Stop dwell 58, Stop adds about 54 (estimated). That leaves about 17 px of the
  fifth, so it is clear the table goes on. Now three are whole.
- How: style only, in the phone block, for `.modes-panel` alone. The Demand and Effective time windows share its width rule and must not change.
- The other way, not planned: stacked tables of four columns, no sideways scrolling, but 8 tables with every mode in each.

## Readers

| Thing | Owner | Read at |
|---|---|---|
| `regionMap` | map/regionMap.ts | ui/RealNetworks.tsx:33 (with `openOn`), ui/RegionGoals.tsx:25 (without) |
| `.demand-tag` | map/demandHover.ts `startHover` | placed by map/labelLayout.ts:59 `placeMapTag` |
| `.st-glyph` | ui/style-inspector.css:31 | ui/inspector/StationInspector.tsx:343, ui/inspector/SchedulePanel.tsx:540 |
| `--pane-w` | ui/style-screens.css:33, 48 | written by ui/Dock.tsx:133 after a drag |
| `#inspector` empty | ui/inspector/Inspector.tsx `Inspector` | `PickedTracksInspector` fills it when several tracks are picked, and the split returns |

## Deletes

None.

## Edit time and derived state

No edit does any new work: item 2 skips work, item 1 runs when the window opens or changes size. Derived state: none.

## What the player will see

On a phone: the real networks map opens large enough to tell places apart; one set of figures at a time while drawing; the whole
achievement count; station names on one row with their buttons under them. After Anita's yes, the tab fills the bottom panel while nothing is selected,
and Modes shows four whole columns.

Controls: none new. Strings: none new or changed.

## To ask Anita

- **Bottom panel on a phone:** while nothing is selected, may the tab fill all 390 px? It goes back to 156 px, with the panel at 234 px beside it, when
  something is picked, so the list changes width under the finger when you tap a line in it. I'd do it.
- **Modes on a phone:** keep scrolling sideways with four whole columns in view where there are three now, or stack it into 8 tables with no
  sideways scrolling? I'd keep the scrolling.

## Landing A's files (landed)

Landing A:
- `trainworld/app/src/map/regionMap.ts#regionMap#resize`
- `trainworld/app/src/main.ts#buildAbove`
- `trainworld/app/src/ui/achievements.css`
- `trainworld/app/src/ui/style-inspector.css`

## Production files

Landing B1:
- `trainworld/app/src/ui/style-screens.css`
- `trainworld/app/src/game/guide.ts`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`

## Landing B2's files

- `trainworld/app/src/ui/style-screens.css`
- `trainworld/app/src/ui/style.css`
- `trainworld/docs/ui-panels.md` (the lines that say the inspector always stands beside the tab area on a phone)

Tests: none; `ui/rtlCss.test.ts` reads the style sheets and must still pass. Changelog: one raw item for the real networks map, one for
the bottom panel.

## Checks

- **A** (UI): typecheck and one screenshot run at 390 x 844 with touch: the real networks map just opened with nothing picked, a station with a long name
  selected, and the track tool after a tap on a demand dot.
- **B** (UI): typecheck and one screenshot run at 390 x 844: the Lines tab with nothing selected, then with a line selected after the divider was
  dragged, and Modes.
- Track rules: 0 rows added, 0 removed. Goals: none made less true.

## Estimate

A 50 minutes, B 35 minutes, 85 minutes of one agent. If Anita answers before A starts, do both as one landing, about 75 minutes. Builder: Sonnet.

VERDICT: simplest
