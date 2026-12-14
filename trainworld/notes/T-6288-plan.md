# T-6288 plan: R renames the picked bus stop

Written 12-14 against master c117a60e0. Paths are under `trainworld/`. Nothing was run.

Her words (12-14, ~11:30): "id like this change. and this 'Select the bus stop, click R to change the name'".

## What is wrong today, from the code

- **Picking works.** A click on a bus stop sets the same `selection` signal a station does (`{ kind: "busStop" }`, `map/pick.ts#busStopHit`), and opens its panel with the name box T-4080 added.
- **R does nothing there.** The R key lives in the name box (`ui/inspector/NameEdit.tsx`, prop `hotkey`). The station and line panels pass it. The bus stop panel, written the same day as the prop, never did. This is report 1797243276 (v0.5.0.1: "selecting a bus stop and pressing R can't rename it").
- **The busway report (1796707055) is already fixed.** It is from v0.4.7.2, where track under the pointer was picked before a bus stop, so the busway took the click. T-6167 (41992a12d, 12-11) moved bus stops into `badgeAt`, tested before trains, lines and track. It is in the v0.5.0.1 changelog. This task only confirms it.
- **The Ctrl+click report (1796985869) is probably a different thing.** See "Not asked for". No code for it here.

## Simplest model and invariant

**Invariant: `selection` is the one owner of what is picked, and while it is a station, a line or a bus stop, R opens that thing's name box.**

- No new state and no new key listener. The bus stop panel passes the same `RENAME_KEY` to the same `NameEdit` as the station panel.
- Nothing simpler works: the listener needs the open panel's `NameEdit`, and that is where it already is.
- Rejected: a central R handler in `main.ts` that switches on the selection kind. It would be a second owner beside `NameEdit`.
- Rejected: R on by default in `NameEdit`. It is neater, but it also gives R to line groups and to the building name inside the station panel, where two boxes would open at once.

## Changes

- **app/src/ui/inspector/BusStopInspector.tsx `BusStopInspector`**: give its `NameEdit` the `RENAME_KEY` hotkey, imported from `../toolKeys` as `StationInspector.tsx` does.
- **app/src/ui/toolKeys.ts `RENAME_KEY`**: its comment names the bus stop panel too.
- **app/src/i18n/messages/en.json `help.renameStation`**: new wording (below). English only; the other languages show as stale until the next translation batch, as T-4273 did. The `context.json` note still fits.
- **docs/ui-panels.md, the R row of the keys table**: "rename the open station, line or bus stop"; "a station's, line's or bus stop's panel open". The row is already out of date for lines (T-5174).
- **Changelog**: one item, through `tools/changelog.py add`, e.g. "R renames the selected bus stop", area the closest one, `--task T-6288`.

Strings for her, old -> new:
- Help panel, keys list, row R: "Rename the open station or line" -> "Rename the open station, bus stop or line"
- The pencil's hover in the bus stop panel: "Rename, or double click the name" -> "Rename (R), or double click the name" (reused, the station panel's)

## Readers, from a search

`hotkey` / `RENAME_KEY` (owner: `NameEdit` for the listener, `toolKeys.ts` for the key):
- app/src/ui/HelpPanel.tsx:14, :155
- app/src/ui/inspector/LineTitle.tsx:19, :122
- app/src/ui/inspector/StationInspector.tsx:42, :320
- app/src/ui/inspector/NameEdit.tsx:14, :25, :63, :65, :72, :119
- app/src/ui/toolKeys.ts:41

`NameEdit` users without the key: BusStopInspector.tsx:77 (this task), GroupInspector.tsx:212 and StationInspector.tsx:451, the building name (both left alone).

The `"busStop"` selection (owner: `selection` in `game/ui.ts`; nothing here changes, listed to show it is already shared):
- app/src/game/links.ts:64, :69, :107, :254
- app/src/game/types.ts:543; app/src/game/ui.ts:381; app/src/main.ts:366
- app/src/map/hoverRest.ts:100; app/src/map/pick.ts:589; app/src/map/trackHover.ts:204, :210
- app/src/ui/inspector/BusConnections.tsx:38; BusInspector.tsx:567, :596; BusStopInspector.tsx:43, :47; CrowdingPanel.tsx:370; GroupInspector.tsx:124; Inspector.tsx:27

`help.renameStation`: HelpPanel.tsx:155 only.

## Deletes

None. No path is replaced.

## What the player will see

Click a bus stop and press R: its name box opens with the name selected, as on a station. Type and press Enter to rename; Esc leaves it as it was. An emptied box takes the player's own name off, as today. The pencil's hover and the help panel's keys list say so. A bus stop at a train station still opens the station's panel, so R renames the station there, as today.

## Not asked for

None of this is in the build.

1. **Picking bus stops and stations together.** The task's Goal has "Ctrl-click selected together with stations", but her words only name R. No such pick exists to extend: Ctrl+click means "one track", and Shift+click adds stations to the track pick, whose bar disables, re-levels, copies and removes. None of those apply to a bus stop, which its line places. Question: do you want bus stops and stations picked together, and what would you do with the group?
   - The report probably asks for something else. In full: "Ctrl+clicking a bus stop only works with other bus stops, it doesn't work properly with stations", then it asks for a guide to Ctrl+drag for station buildings. Ctrl is the no-snapping key in both places (T-4069 "Ctrl+click to place without snapping"; `buildingDraw.ts` `noSnap`). So it likely means placing a manual bus stop near a station. That is my reading, not confirmed. The report has a picture (`tools/ops/feedback.py 1796985869-2938fca3 --shot`) that could settle it.
   - Suggested: take that part out of this task's Goal, and file the report under manual bus stops once the picture is read.
2. **R on a line group and on a station building's name.** Both have the same name box and no key. Question: should R rename the open line group too? With a yes, about 5 more minutes.

## Edit time

ok. One key listener while a bus stop's panel is open. No scan, no cache skipped, nothing per edit or preview. The rename is the existing `renameBusStop` edit.

## Derived state

None.

## Production files

- `trainworld/app/src/ui/inspector/BusStopInspector.tsx#BusStopInspector`
- `trainworld/app/src/ui/toolKeys.ts#RENAME_KEY`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/docs/ui-panels.md`

No wiki page mentions R or renaming. Open trees t6316 and t6362 also edit `en.json`, on other keys.

## Done command, tests, fixture

- `npm run check --prefix trainworld/app`
- `node trainworld/checks/i18n.mjs`
- `node trainworld/checks/gates.mjs --change feature`
- One game run with `checks/play.mjs` on the worker's own Vite, from `artifacts/trainworld/perfbench/saves/hongkong-tram-bus-day3-converted.save` (2 bus lines and 2 tram lines), changing nothing on disk. It must show:
  - a real click on a plain bus stop gives a `busStop` selection, and R opens the name box focused;
  - typing "r" in the box types the letter; Enter renames, and the panel and the map label show the new name;
  - R then Esc leaves the name as it was;
  - R still opens the name box of a station and of a line;
  - **the busway report:** draw a blueprint Busway across a plain bus stop, click the stop, and the selection is still `busStop`. The pick only depends on track lying under the pointer, so no bus line has to be rerouted onto it.
- Stop rule: if the click on the stop over the busway picks anything else, stop and report what was picked and the zoom. Don't change `pick.ts` in this task.
- No new unit test or standing check: it is one prop on a shared component. No benchmark.

## Estimate

- T-4273 (the same key, with the prop itself to write): 4.6 min, Sonnet.
- Recent Astra runs of this size: T-6510 (UI) 10.4 min, T-6511 (app logic) 11.8, T-6489 (app logic) 12.9.
- **About 12 min, Astra.** One landing.

VERDICT: simplest
