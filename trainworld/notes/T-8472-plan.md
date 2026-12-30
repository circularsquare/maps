# T-8472 plan: pick real networks on a map (the window)

**Call made mid-build, 12-30 15:19 (orchestrator, answering t8472's question 1):** Yes: run changelog.py add in your own tree. Items added in separate trees are merged at the landing. Question: "T-8472 plan calls for a changelog item but launch lists trainworld/changelog/next.json under t8460 files to leave alone. Should I use changelog.py add in my own tree or leave the item for you to add? I would use add if separate worktree additions are merged."

**Call made mid-build, 12-30 15:22 (orchestrator, answering t8472's question 2):** Confirmed: sideSwitch.ask is a known failure on master (it waits for T-8405's translation), not yours. Go on: remaining gates, Vite config, the one game check. Name that failure in one line of your report; it isn't something left of your task. Question: "T-8472 named i18n check failed solely on sideSwitch.ask {side} missing in English for all 15 translations. No change here to that key. Pipeline tests still finishing. Brief says stop and report on named failure, CLAUDE says go on for master failures. Can you confirm master result and whether I should run remaining gates, Vite config and planned one game check? I would run them and report the unrelated failures as left unless told otherwise."

**Call made mid-build, 12-30 15:25 (orchestrator, answering t8472's question 3):** Confirmed: it fails the same way on master (I just ran it there). Not yours. Leave it, name it in one line, and report done if your own checks pass. Question: "Pipeline suite 673 tests, one skipped, one error in test_freeze_app.FreezeAppTests.test_every_path_the_app_and_sim_reach_is_in_their_copy line 38 relative_to(TW) on maps/.tw-trees. No new paths outside app/src in my code. Is this also confirmed on master? I would leave unrelated paths alone and report done if confirmed, otherwise left."

**Call made mid-build, 12-30 16:09 (orchestrator, to t8472):** Opus's review: C:\Users\anita\projects\maps\artifacts\trainworld\review\t8472-T-8472-final-20261230154843910205-opus.md (FIX 1, 2, 3). Check each in the code first, then mend all three. 1 is also the cause of your Escape fault: when "All of Taiwan", Clear or a cross removes itself, the focus falls to the body and every key dies; put the focus back in the dialog in the one layout effect on regions, never on a marker. 2: the Space keyup listener in main.ts cancels a focused button's click; skip it while a modal dialog or the start menu is open, with the test main.ts:943 already uses, and check that Space in the game itself still works as before. 3: style-screens.css lost the right-to-left margin reset for .slider and .lang-row; end that rule properly. Then the game run you couldn't finish: pick All of Taiwan on the map, Escape closes the dialog, Start, and the sandbox reaches drawn with Taiwan's network (screenshot of each); also one marker picked with Space. The tree is rebased onto 7e4d02a28 and its gates pass: don't rebase. The localization failure on sideSwitch.ask and the test_freeze_app error are master's, leave them. Touch nothing else in pipeline/ and run no pipeline build. Then typecheck, the picker tests, gates, vite-config. Report with Fate; list any player text you changed.  Also from Anita, just now, on your picture: "region map looks fine. should be zoomable. also should show the base map water / land under the regions." So: (a) draw water and land from the game's own data under the regions, in light and dark theme, light enough that the regions and markers stay clear; share it with the region goals map if that is simplest; fetch nothing new from outside. (b) Zoom must really work: prove in the same game run that wheel, buttons or pinch goes far enough in to pick single cities in Japan and in eastern China, with a screenshot of each, and one of the whole map in each theme. The window's size is fine with her, leave it. If a new button needs a label or hover, reuse existing words and list them. Update your note and docs/ui-windows.md to match. t8478 landed since (80f770f32) and touches the language files; the landing settles that.

Written from master on 2026-12-30; nothing was run. One landing. Joining and cutting: `notes/real-network-join-design.md`.

Budget: logic

**Her calls, 12-30:** lines are cut at the edge of the picked regions, and any mix works: "people should be able to select all the built
cities in the world if they want". The window is built for that. This landing can start only one network, so for a while it does less than she asked.
**Track rules:** none added, none removed. **Goals:** none touched, no refusal added.

## Order of landings
1. This landing: the window, on master and 8800.
2. The joining landings. The last one swaps the click rule and shows the "Select all" button.

Both go into 0.6, and **no update is published between them**, so no player meets the one-network limit. Until 2 is in, clicking a second place
**replaces** the first: the first marker goes hollow, the new one fills, the list changes. No message. If 0.6 had to ship without 2, players could
still do all that today's list does.

## Model and invariant
**The picked regions are the only stored choice. Networks, start city and names are worked out from them.**
- `NewGameSheet` keeps `regions: CityId[]`, in click order, in place of `realId`. The first is the start city.
- Nothing simpler works: keeping `realId` and adding regions later gives two choices to keep in step.

### Which regions a network covers
- A city network without a country behind it (London and the others) covers its start region alone. Nothing is stored for it.
- A country network states `regions` in `pipeline/realauto.json`, and `write_app_list` copies it into `realNetworks.json`. Taiwan's:
  `tai kao tac tig yil zhb zhn taa eai huw`, the ten with stations in the shipped build. Magong and Jincheng have no rail and stay pale.

### The click rule (new `app/src/game/realStarts.ts`)
**Now:** a click takes the smallest network covering that region. If that network is the pick already, the click clears it.

| Click | Picked before | Picked after |
|---|---|---|
| Taipei or Kaohsiung | nothing, or anything else | that city's own network |
| Taichung or another Taiwan region | nothing, or anything else | all ten: Taiwan |
| Taichung | all of Taiwan | nothing |
| London | Taipei | London |
| a pale region, or the sea | anything | no change |

**With joining:** a click adds or removes that one region. Taipei then comes out of Taiwan's network, and the separate Taipei and Kaohsiung networks go.
Only `clickRegion` changes. Functions: `REAL_STARTS`, `networkOf(regions)`, `clickRegion(regions, id)`, `widerNetwork(regions)`, `pickNames(regions)`.

`pickNames` serves the list: a country network with all its regions picked is one row ("Taiwan"), any other region is a row of its own.

## The window
**`map/regionMap.ts` becomes a map of regions that knows nothing about goals.** Its caller gives the colour variables, a level per region, the hover
text, and optionally `tap`, `marked` regions and the regions to open on.
- `tier` and `shares` move to `ui/RegionGoals.tsx`, which looks the same as before.
- `tap` goes to `canvasGesture`, which has it already, with `CLICK_PX` from `map/dragBox.ts`.
- `marked`: regions with a network get a marker with a name at any zoom; the world view would otherwise show 2 px dots. A tap takes the nearest marker
  within 12 px (20 px for touch), else the region's outline.
- **Markers are buttons for the keyboard, and the pointer passes through them**, so drag, wheel and pinch work with a finger on one, and clicks have
  one path. They move with the picture while dragging.
- Names are placed as on the cities map. That placing (inside `place` in `map/cityPicks.ts`) moves to `placeNames` in `map/labelLayout.ts` and both
  use it. A name with no room is left out; the region's hover has it.

**`ui/RealNetworks.tsx` (new)** is the dialog: `Modal`, the picked list, the map.
- **The list** is above the map: one small button per `pickNames` row, a cross on each, pressing it removes that row. Then "All of Taiwan" (while only
  part of a country network is picked) and "Clear". It wraps, keeps at least one row's height so the map doesn't jump, and scrolls inside three rows
  (two on a phone), so 60 names leave the map its room. A newly picked name scrolls into view. Order: as clicked.
- Three looks: pale (no network), coloured (has one), accent (picked). Markers follow `.city-pick`: filled when picked, hollow when not.
- **Opening:** the whole world with no pick; with one, zoomed to the picked regions, however far apart.
- **Dark theme:** the three colours are set for light and for `data-shade="dark"`, as `--goal-*` are. A theme change redraws.
- **Phones:** the region goals dialog's width rule. Marker names stay 12 px.
- **Keyboard:** Tab goes through the list, then the markers in name order; focus brings an off-screen marker into view. Enter or Space clicks it. The
  marker layer uses `overflow: clip`, since the browser would scroll a hidden one to the focused button.
- **Closing:** the cross, Escape or a click outside. The pick is kept, since every click takes effect at once, so no Done or Cancel. Escape closes only
  this dialog, also when the sheet is in the saves dialog. Focus goes back to the button (`useModalDialog`).

**The sheet (`ui/NewGame.tsx`, only `NewGameSheet`)**
- The label and list become one button, lit when something is picked: "Real world network" before; "Real world network: Taipei" after one row;
  "Real world network: 12 regions" once `pickNames` has more than one row (reached only with joining).
- `pick` takes a place only and clears the regions, as today. New `pickRegions` sets them and does the rest of what `pick` did for a network: start
  city, search text (empty for a country), located place, error. Clearing the pick keeps the start city, as the blank row does today.
- `go` sends the same `realId` and `realName` as today, so slot names, downloads and old saves don't change.
- Switching to Normal with Taiwan picked still selects Taipei and clears the network. While a network downloads the button is disabled.

## What the player will see
In Sandbox a button "Real world network" stands where the list was. It opens a world map with a named marker on each region that has a real network. Click
one to pick it; it shows in the list above the map, and its cross or a second click takes it off. After closing, the button names the pick and Start works as before.

## Not asked for
None that needs a yes: "All of Taiwan" was in the design she was sent, and "Clear" replaces the list's blank row. "Select all" comes with joining.

## Strings
| Key | Where | Old | New | |
|---|---|---|---|---|
| `newGame.realNetwork` | button on the sheet; title of the window | Real world network | Real world network | reused, note rewritten |
| `newGame.realPicked` | the button after a pick | none | Real world network: {name} | new |
| `newGame.realPickedMany` | the button after several | none | Real world network: {count, plural, one {# region} other {# regions}} | new |
| `newGame.realWhole` | button in the window | none | All of {country} | new |
| `newGame.realClear` | button in the window | none | Clear | new key, wording reused |
| `newGame.realRemove` | screen reader name of a cross | none | Remove {name} | new, not drawn |
| `newGame.realTip` | hover on the button after a pick | Start with {city}'s real rail lines already built. | same | reused, note rewritten |

No instruction text and no empty-state text. Translations follow `docs/localization.md`. Changelog, area `other`: "real world networks are picked on a map".

## Readers (grep, master)
| Thing | Readers | Owner after |
|---|---|---|
| `realNetworks.json` | `ui/NewGame.tsx:21`, `game/runningSide.test.ts:3` (id, start), `checks/t3225-real-load.mjs:16` (id); written by `realauto.write_app_list` | `game/realStarts.ts` for the app |
| `regionMap()`, `shares` | `ui/RegionGoals.tsx:16` only | `map/regionMap.ts`; `shares` in `RegionGoals.tsx` |
| `canvasGesture()` | `diagram/view.ts:1373`, `map/regionMap.ts:200` | unchanged |
| name placing | `map/cityPicks.ts` `place` only | `map/labelLayout.ts` `placeNames` |
| `.new-game-real` | `NewGame.tsx:294`, `style-main.css:358-360`, `style-screens.css:554`, `t3225-real-load.mjs:32` | the new button |

Edit time: nothing runs in a game. Derived state: none stored; all of it is computed from `regions` on render.

## Deletes
- The list on the sheet, the `realId` state, and `RealNetwork` and `REAL_NETWORKS` in `NewGame.tsx`; its CSS (`.new-game-real .purpose-filter`, `select`).
- The goal colours and shares inside `regionMap.ts`, and the name placing inside `cityPicks.ts`.

## Checks
- `npm run check --prefix trainworld/app`, `node trainworld/checks/i18n.mjs`, gates.
- `realStarts.test.ts` (cites `docs/ui-windows.md`, the new game sheet): `networkOf` and `pickNames` for one city, part of Taiwan, all of Taiwan and 60 regions; the click table.
- `t3225-real-load.mjs` picks through the window: the marker of the row's start (`data-city`), or for a country the "All of" button (`data-network`) after it.
- **One game run:** `node trainworld/checks/t3225-real-load.mjs <url> tw` with `T3225_UNTIL=drawn`. Not run on master by me; run it there only if it fails.
- For the look agent: light and dark, 1400 px and 390 px, no pick, Taiwan, and a list of 60 names set in a probe; region goals and the cities map unchanged.
- `realNetworks.json` is edited to exactly what `write_app_list` would write; `ship` isn't run. World data gets a line: a country entry needs `regions`.

Docs: `ui-windows.md` new game sheet, `ui-panels.md` pinch list, `code-map.md`, `architecture.md` "Real networks" one sentence on `regions`.
Estimate: 40-50 minutes for Astra. Similar: T-8215's landing B took 21; this adds a window, markers and a list.

## Production files
- `trainworld/app/src/game/realStarts.ts` (new)
- `trainworld/app/src/game/realStarts.test.ts` (new)
- `trainworld/app/src/ui/RealNetworks.tsx` (new)
- `trainworld/app/src/ui/NewGame.tsx#NewGameSheet`
- `trainworld/app/src/ui/RegionGoals.tsx#RegionGoals`
- `trainworld/app/src/map/regionMap.ts#regionMap`
- `trainworld/app/src/map/labelLayout.ts#placeNames`
- `trainworld/app/src/map/cityPicks.ts#startCityPicks`
- `trainworld/app/src/ui/achievements.css`
- `trainworld/app/src/ui/style-main.css`
- `trainworld/app/src/ui/style-screens.css`
- `trainworld/app/src/game/realNetworks.json`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/pipeline/realauto.json`
- `trainworld/pipeline/realauto.py`
- `trainworld/checks/t3225-real-load.mjs`
- `trainworld/docs/ui-windows.md`
- `trainworld/docs/ui-panels.md`
- `trainworld/docs/code-map.md`
- `trainworld/docs/architecture.md`

VERDICT: simplest
