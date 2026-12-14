# T-6445 plan: ferry Edit route gets the stops list on top and Add a stop after

Written against master 9622367fe. Paths are under `trainworld/app/src/` unless they start with `trainworld/`. Nothing here was run.

Her words (12-13): "theres ilke no way to add an intermediate stop to a ferry it seems? we should maybe add the "add stop after" mechanism from train exact stops to the stops list when editing route. also editing route should move the stops list to the top, like it does for train editing." Buses already add stops by clicking the route (`busInspector.editStopsTip`), so buses are left alone.

## Simplest model and invariant
- **Invariant: one armed "add after" state (`stopRowAdd`, game/ui.ts) and one row control (`RowAddButton` + `RowAddingLine` + `useRowAdd`) serve every stops list; each map tool reads that same state, and its one place-a-stop function puts the next stop after the armed row instead of at its usual place, then clears it.**
  - Rail: `lineClick` (map/lineTool.ts) already does this with `addExactStopAfter`. Unchanged apart from the rename.
  - Ferry: `FerryDraw.add` is the only place a port joins the draft (its three callers are all in `press`). With the state armed for this line it splices the port in after the armed port, not at the active end.
- **Does "ferries reuse the train panel's stops list" hold?** For the control, yes. For the list, no.
  - Shared: the button, its hovers, the "+ Pick ..." line under the row, the armed state, and the rule that clears it when the rows change or editing ends. That is everything "Add a stop after" is.
  - Not shared: the rows. `ExactStops` lists rail visits (`exactRows`: two runs, platforms, Auto/Pinned numbers, a waypoint button, drop stop/via ops). `FerryPorts` lists ports (drag to reorder, stretch widths, dot to remove). Folding both into one list component means a generic row model carrying both feature sets: about +150 lines and a rewrite of the exact list, for nothing a player would see. So each mode keeps its own list and both mount the one control.
  - Cost of the share: lift about 30 lines out of `ExactStops` into three exports, and widen the signal's type to a union.
- **Why nothing simpler works.**
  - A ferry-only "+" with its own signal would be a second copy of the control (rule "One copy per rule").
  - Inserting through the panel's `setPorts` (the existing drag path) needs no map tool, but the new stop is picked on the map, which only the ferry tool can do (shore snap, new-port check and naming).
  - The list has to show the draft while the tool is open. Today it shows the saved ports, so after the first map click a row's index would point at the wrong port.

## Changes
- **game/ui.ts**
  - Rename `exactRowAdd` to `stopRowAdd`. Its type becomes common `{ line, index, n, kind }` plus either `{ mode: "rail", place, run, node, afterRun, afterHop, afterFrom, afterTo }` or `{ mode: "ferry", port }`. `port` is the running index in the draft that the new port follows.
  - The reset effect (tool or edited line changes) is unchanged.
- **ui/inspector/ExactStops.tsx**
  - Export `useRowAdd(line, n, editing)`: the two `useEffect`s now in `ExactStops`, which clear stale armed state. It returns the active armed row or null.
  - Export `RowAddButton({ kind, on, name, onClick })`: the `+` or waypoint mini button with its `exactStops.*` hovers and aria label.
  - Export `RowAddingLine({ text })`: the `li.adding` line.
  - `ExactStops` uses all three and arms `{ mode: "rail", ... }`. It renders as before.
- **map/ferryDraw.ts**
  - `ferryDraft` gains `ports: { name, lng, lat }[]`, the draft's ports in order.
  - New private `publish()` is the only writer. It assigns only when a key made of names and count changes, so waypoint drags don't re-render the panel. `changed()` calls it in place of its current assignment, and `press` calls it when a new port's naming resolves.
  - `add(p)`: when `stopRowAdd` is armed with mode "ferry" for `this.line`:
    - splice `p` in at `port + 1`;
    - split that leg's waypoints where the new berth adds the least straight distance, using `wayPlace` limited to that leg (new optional leg argument);
    - leave `head` and `tail` alone, clear the armed state, then `reunder()` and `changed(true)`.
    - Otherwise `add` works as today.
  - `press`: skip the `looped()` refusal while armed, since inserting into a loop's leg keeps it a loop. The existing "already on the line" return stays.
  - `key`: Escape while armed clears the armed state first, as `Tools.key` does for rail.
- **ui/inspector/BusInspector.tsx**
  - `BusInspector`: for a ferry while `drawing`, the Ports heading and list render straight after `.line-stop-actions`, as `stopsBlock` does in LineInspector (T-670). Otherwise they stay where they are.
  - `FerryPorts` takes an optional `draft` (from `ferryDraft.value.ports`). While drawing, it lists those rows in draft order, flipped by `drawnReversed` on the draft's first and last landing. Each row shows the port's name ("Port" until named) and, on every row but the last shown, `RowAddButton` kind "stop". Clicking it arms `{ mode: "ferry", port: flip ? i - 1 : i }`, so the port goes between this row and the row below. Then `RowAddingLine` with the new hint.
  - While drawing, a row has no time, bullets or boardings, because those belong to the saved ports' indices. No dot click and no drag, as today (`editable={!drawing}`).
- **map/lineTool.ts `lineClick`, map/stopMarkers.ts `hover`, map/tools.ts `key`, main.ts keydown handler:** rename, and narrow to `mode === "rail"` where rail fields are read.
- **ui/ToolNotes.tsx `Notice`:** `tl === "ferry"` with a ferry armed state shows `ferryDraw.addPortHint`. The rail branch narrows to mode "rail".
- **i18n:** `en.json` and `context.json` add `ferryDraw.addPortHint`. The `exactStops.addStop` and `exactStops.stopAdding` notes in `context.json` add that they also show on a ferry's port list in Edit route (docs/localization.md: every key gets a note).
- **Docs:**
  - trainworld/docs/ui-building.md "Drawing a ferry line", bullet "Ports as handles": new ports join at the active end, unless a row's Add a stop after is armed.
  - trainworld/docs/ui-inspectors.md, ferry panel paragraph: while the ferry tool has the line, Ports sits under the buttons and lists the draft, each row but the last with Add a stop after.

## Readers, from a search (one owner each)
- **`exactRowAdd` -> `stopRowAdd`** (owner game/ui.ts): ui.ts:406-407, :418; main.ts:26, :949, :957; map/lineTool.ts:7, :38-63; map/stopMarkers.ts:27, :1188-1189, :1217-1219; map/tools.ts:32, :632; ui/ToolNotes.tsx:4, :124, :127, :161; ui/inspector/ExactStops.tsx:9, :31-37, :47-53, :64-75, :87-91. No reader in checks/.
- **`ferryDraft`** (owner `FerryDraw.publish`): ferryDraw.ts:87, :280 (clear), :318-320 (write); ui/inspector/BusInspector.tsx:29, :426; ui/ToolNotes.tsx:12, :141 (reads `points`, unchanged); game/lineActions.ts:7, :169; main.ts:78, :583 (reads `line`, unchanged).
- **`FerryDraw.add`** (owner FerryDraw): ferryDraw.ts:785, :802, :810, all in `press`. `press` is called from `click` :636 and `tap` :1044, so mouse and touch both insert.
- **`FerryDraw.wayPlace`**: ferryDraw.ts:416 (def), :673 `placeWay`, :1246 `place`. Both keep today's call, with no leg argument.
- **`FerryPorts`**: BusInspector.tsx:149 (def), :522 (only caller); checks/t2899-loops.mjs:275 reads `.ferry-ports li .stop-hit` on the panel when not drawing, which is unchanged.
- **The `+` button and adding line moved out of ExactStops:** ExactStops.tsx:64-75, :87-91 only.

## Deletes
- `exactRowAdd` (the name; every reader moves to `stopRowAdd`).
- The inline waypoint and `+` buttons and the `li.adding` markup in `ExactStops` (ExactStops.tsx:64-75, :87-91), now `RowAddButton` and `RowAddingLine`.
- The two armed-state `useEffect`s in `ExactStops` (:33-37), now `useRowAdd`.
- The direct `ferryDraft.value = ...` in `changed()` (:318-320), now `publish()`.

## What the player will see
Open a ferry line's panel and press Edit route. The Ports list jumps up under the buttons, as a train line's stops do in Edit stops. While the tool is open, the list follows the map: a port added or taken out on the map shows in the list at once. Each port row except the bottom one has a small + button ("Add a stop after Red Hook"). Click it: the button lights up, a line "+ Pick a port or the shore on the map" appears under the row, and the hint at the bottom says the same. Click an existing port on the map, or the shore to place a new one. It joins the list right under that row, and the dashed route redraws through it. Escape, or the lit button again, cancels. Save route (click the active end, Enter or the bar's button) saves it as any route edit does: one undoable change, and a constructed line pays for a new port. While editing, the rows show names only. Times, bullets and boardings come back after Save. Trains and buses look the same as before.

## Not asked for (out of the build until she says yes)
- Should a ferry row also get "Add a waypoint after", as exact train rows have? Ferry waypoints today go on whichever leg they shorten least.
- Should each row get an × to take the port out while editing route, as train rows have in Edit stops? Today a click on the port on the map does it.
- Should the bottom row get a + too, to extend from that end from the list? Today Shift-click on that end does it.
- Should + also work on the panel when the route is not being edited, saving at once as dragging a row does now?

## Edit time
- No sim, worker or save change.
- An insert is a splice over the draft's ports and one leg's waypoints, then the same draft route search any port click starts (`reroute`, keyed on berths).
- `publish` builds a short key per change and skips unchanged ones, so a drag's frames don't re-render the panel.
- No whole-world scan, no skipped cache, no per-edit save work.

## Derived state
- `ferryDraft.ports` is a copy of `FerryDraw.ports`. It has one writer, `publish()`, called from `changed()` (which every draft edit already goes through) and from a new port's naming. `points` is set in the same assignment, so the two can't drift.
- `stopRowAdd` is cleared in these places:
  - by the consuming tool (`lineClick`, `FerryDraw.add`);
  - by Escape (`Tools.key`, `FerryDraw.key`);
  - when the tool changes (ui.ts effect);
  - by undo and redo (main.ts);
  - by `useRowAdd` when the row count changes or editing ends.
- Nothing is stored in the save.

## Production files
- app/src/game/ui.ts#stopRowAdd
- app/src/ui/inspector/ExactStops.tsx#ExactStops#useRowAdd#RowAddButton#RowAddingLine
- app/src/ui/inspector/BusInspector.tsx#FerryPorts#BusInspector
- app/src/map/ferryDraw.ts#ferryDraft#FerryDraw.changed#FerryDraw.publish#FerryDraw.add#FerryDraw.press#FerryDraw.wayPlace#FerryDraw.key
- app/src/map/lineTool.ts#lineClick
- app/src/map/stopMarkers.ts#StopMarkers.hover
- app/src/map/tools.ts#Tools.key
- app/src/main.ts#keydown handler (rename only)
- app/src/ui/ToolNotes.tsx#Notice
- app/src/i18n/messages/en.json, app/src/i18n/context.json
- trainworld/docs/ui-building.md, trainworld/docs/ui-inspectors.md

## Done command, tests, save
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/i18n.mjs`
- `node trainworld/checks/gates.mjs --change feature`
- **Budget: App logic.** Typecheck plus 1 game run showing the fix. No benchmarks, no unit tests (one call site per mode, quick to see in the game).
- **Game run:** a new game in New York (`?new=1`, never writes a slot), built the player's way as checks/t2194-ferry-tool.mjs does:
  1. Draw a ferry line through three ports and make it.
  2. Press Edit route; screenshot that Ports sits under the buttons.
  3. Press + on the first row, click a fourth shore spot or port, and read that the list now has it second.
  4. Save, and read the saved line's ports in that order.
  - One screenshot, to `artifacts/trainworld/T-6445/`.
- **Changelog:** one item, area lines: "A ferry's Edit route lists its ports at the top, with a button to add a stop after any port."

## Estimate
- Similar App logic landings with Astra: T-6305 (+207/-100, 53 min from launch to landing) and T-6427 (+166/-103, 41 min).
- This is about +150/-60 over nine files: **about 45-60 min**, builder Astra (codex_agent.py). One landing.

## Player text
- New: `ferryDraw.addPortHint`: "Pick a port or the shore on the map" (the line under the row, and the bottom hint while armed).
- Reused, shown in a new place: `exactStops.addStop` "Add a stop after {name}"; `exactStops.stopAdding` "Stop adding"; `busInspector.port` "Port".
- Nothing changed.

VERDICT: simplest
