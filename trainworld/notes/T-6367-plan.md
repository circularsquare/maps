# T-6367 plan: renamed bus stops' names gather in the map's corner

Written against master 981a32011, from the code and from `git diff v0.4.7.4 HEAD -- app/src/map/stationLabels.ts`.
Paths are under `trainworld/app/src/`. Nothing here was run.

## What the diagnosis missed: live has the bug, master already fixed the reported case
- The live game, v0.4.7.4, branches from 11-26 (merge base 6692949a3). It does not hold T-4378 (dbe7249d4, 11-29).
- In v0.4.7.4, `setBusNames` makes a new bus label visible, with no transform and no `hidden` flag, and `set()`
  does not call `place()` after it. `.stn-label` is `left:0; top:0`, so the label sits at the map's top left corner
  until the next full placement.
- A rename of a stop that already has a kept stop is name-only (`nameOnly`, clockDemand.ts:416): the network is not
  redrawn, so no map frame comes. With the game idle, every renamed name stays stacked at the corner until the
  player moves the map. That is the Discord report.
- Master (the 0.5 beta) creates bus labels hidden ("hidden until placed", stationLabels.ts:209-210) and calls
  `place()` when the bus names change (:221-222). By reading, the reported case cannot happen on master.
- **Ask Anita:** the fix for live players is already in the 0.5 beta. Should it wait for 0.5, or go out as a
  0.4.7.5 hotfix? The hotfix would be the two T-4378 lines on the v0.4.7.4 branch: create the label hidden, and
  call `place()` after `setBusNames`. That is her release call. This plan covers master only.

## Simplest model and invariant
- **Invariant: a DOM name label is visible only after a placement has written its transform, in the same call.**
  One helper creates a label hidden. One helper shows a label, writing its transform and its visibility together.
  One helper hides it. Nothing else writes `visibility` or `transform` on a label element, or the `hidden` and
  `transform` copies on `Label`.
- Master holds this for bus labels by a comment and one line. It breaks for station labels:
  - `labelFor` (stationLabels.ts:283-287) appends a visible element with no transform.
  - `take()` calls `place()` right after (:269), but `place()` writes no transform when it returns early:
    - `!show`;
    - no camera matrix yet;
    - the flat-pan early return (:387-396);
    - `follow()` while the camera moves and the throttle is not due (:398). `follow()` moves only `shownLabels`.
  - In those cases a new station name shows at the corner, or at the corner plus the pan, until the next full
    placement. It is short when the camera is moving, and stays put when no map frame comes.
  - `placeBuildings` (:568-573) creates its element visible too, but places it in the same call. It is safe today,
    only because of where it is called from.
- Why nothing simpler works: hiding new labels at each creation site is what T-4378 did for bus labels, and
  `labelFor` was missed. With one create helper and one show helper, nobody has to remember. Dropping the
  `hidden`/`transform` caches would cost the per-placement write savings (T-689), so they stay, but only the
  helpers write them.
- **Second fault, same task.** BusStopInspector.tsx:69 sends x=0, y=0 when `busStopsById(w).get(stop)` is undefined.
  A new keep at the world origin names nothing. `rename` should send no edit when `here` is undefined. Here
  "refuse" means no op is sent: there is no new text, and the field gets no new state.

## Changes
- **map/stationLabels.ts**
  - New module helpers beside `Spares`:
    - `newLabel(plane, cls, text)` returns an element appended to the plane with `visibility:hidden`, and a `Label`
      with `hidden: true`.
    - `showAt(l, rx, ry)` sets the visibility and the transform together, from the cached copies. If `rx` or `ry`
      is not finite it hides the label instead: a NaN or `1e+21px` transform is dropped by the browser, and the
      label keeps its old place (or the corner).
    - `hideLabel(l)`.
  - `labelFor`, `setBusNames` and `placeBuildings` create through `newLabel`. Remove the comment and the inline
    `visibility`/`hidden: true` in `setBusNames`.
  - `place` (station loop and bus loop), `placeBuildings` and `follow` use `showAt` and `hideLabel` in place of
    their inline writes. The two local `hide` closures (:411-414, :584) go.
  - `follow` also hides when `p[1]` is not finite (it checks `p[0]` only today). `showAt` covers this.
- **ui/inspector/BusStopInspector.tsx#BusStopInspector**: in `rename`, resolve `false` without an edit when `here` is
  undefined.

## Deletes
- The comment at stationLabels.ts:209 and the inline visibility and `hidden: true` in `setBusNames`.
- The `hide` closures in `place` and `placeBuildings`, and the six inline show blocks (:470-474, :490-493,
  :616-619, :652-657).

## Readers, from a search (one owner: stationLabels.ts)
- `l.hidden`: stationLabels.ts:412-413, :470-471, :490-491, :584, :616-617, :635 (`shownBoxes`, read only),
  :652-653. Only `shownBoxes` stays a reader. The others become `showAt` and `hideLabel`.
- `l.transform`: :474, :493, :619, :657, all moved into `showAt`.
- `el.style.visibility` / `el.style.transform` on labels: the same lines, plus :210. The plane's own transform
  (:394, :405, :645) is not a label's and stays.
- `renameBusStop` x, y: written only at BusStopInspector.tsx:69. Passed on at clockEdits.ts:294 and
  clockDemand.ts:381-383, used by `name_keep` (sim/src/track/wasm/keeps.rs:77) only when no kept stop exists.

## What the player will see
On master, a renamed bus stop's name shows beside its stop as soon as the rename lands, as it already does in the
0.5 beta. A new station's name no longer flashes in the top left corner when a station is added while the map is
moving. Renaming a bus stop whose position the panel can't find now does nothing, where before it made a name at
the world's origin. Players on live 0.4.7.4 keep the corner bug until 0.5 or a hotfix (her call, above). No new
player text. Changelog: none for this landing. The orchestrator checks that the 0.5 notes already list the T-4378
fix ("a renamed bus stop's name shows beside it"). If not, it adds one `--fix` item for the schematic/map area,
noted `fixes T-6367 report; code from T-4378`.

## Edit time
No new work per edit. The helpers replace inline writes one for one. No scan, no cache skipped.

## Derived state
None new. `Label.hidden` and `Label.transform` stay as copies of the DOM state, now with one writer, so they can't
drift.

## Production files (--files)
- `trainworld/app/src/map/stationLabels.ts#newLabel#showAt#hideLabel#setBusNames#labelFor#place#placeBuildings#follow`
- `trainworld/app/src/ui/inspector/BusStopInspector.tsx#BusStopInspector`

## Done command and check
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/gates.mjs --change fix`
- **One game run** (budget row "App logic": typecheck plus one game run), a scratch script on the builder's own
  Vite:
  - New NYC game (`?new=1`). Draw one bus line with the mouse, as `checks/t3084-bus-edit.mjs` does (its `ROUTE`).
  - Pause the game. Zoom to `BUS_NAME_ZOOM` or closer, centred on the line. Wait for the map to settle.
  - Rename three of its stops through the bus stop panel's name field, without moving the camera.
  - Then read every `.stn-label` element in the page. Stop rule: no element has computed visibility `visible` with
    an empty or `none` transform.
  - Also check that each bus label's box is within 30 px right of its stop's screen point, and save one screenshot
    to `artifacts/trainworld/t6367-renamed.png`.
  - Do the same once while a `map.panBy` is still animating, and add one station during it, to cover `labelFor`.
  - If the first part fails on master, stop and report the element styles: the reading above would be wrong.
- No unit test. The rule now has one owner, and a test would check a three-line helper.

## Estimate and builder
- Builder: Astra (`codex_agent.py`), kind "App logic", line small-fixes.
- Similar finished Astra runs: T-6364, App logic, 5.3 min agent time, landing +257/-45; T-6369, 2.2 min.
- About 60 changed lines plus the scratch game run: **about 15-20 min**.

VERDICT: simplest
edit time ok
derived state: none new (the two label caches get one writer)
visible: renamed bus names already right on master and the beta; station names stop flashing at the corner during a move; live needs her hotfix call
