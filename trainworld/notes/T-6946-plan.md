# T-6946 plan: the re-anchor when zooming into the network

Written 12-18 against master 195b11cd9 by p6999, from notes/T-6976-diagnosis.md (table 3: re-anchor 184-221 ms
St Petersburg, 473-707 ms Asia, about 0 Leeds) and notes/T-6946.md (cause 1, the per-anchor cost). T-6948 already
stopped anchor moves on pans (the 2^20 px reach). Paths are under `trainworld/app/src/` unless they start with
`trainworld/` or `artifacts/`. Nothing here was run.

## Goals check
No goal is made less true. Performance 2 (loading within 20% of 0.4.7): the load posts the same network once, at a
different anchor, so its cost is unchanged. No refusal, rollback or undo (Track 4, Track 9 untouched).

## What the stall is
- Every game starts with the draw anchor in New York (`HOME_ANCHOR`, map/geo.ts). The camera opens on the save's
  busiest zone at zoom 12 or less (ui/locate.ts `fitAhead`, `openAt`), where `anchorWanted`'s pixel reach (2^20 px)
  keeps the anchor in New York. The first zoom deep enough (about 13.5 for St Petersburg, 13 for Tokyo) moves it:
  the clock worker posts the whole network at the new anchor (workers/clockMain.ts `redrawNetwork`) and the page
  rebuilds everything drawn (`ClockClient.takeState` "redraw" -> `atAnchor` -> renderer `setNetwork`; strokes, train
  slots, station names, notes/T-6946.md cause 1). The diagnosis's zoom scenario ran first in each session, so the
  re-anchor it timed is this one, once per session on every save not near New York. It grows with the whole network.
- After it, the anchor moves again only between places more than 100 km apart, and only past the pixel reach: about
  zoom 16 for 1,150 km (Tokyo to Seoul), 17 for 575 km, 18 for 290 km.

## Simplest model and invariant
- **Invariant: a game's first network is posted at an anchor on its own built stations**, so the anchor is where
  the player looks from the start and the first deep zoom moves nothing. Place: the 1-degree grid point
  (`ANCHOR_GRID_DEG`) of the 1-degree cell holding the most built stations, from the stations `TrackApi.save_stations`
  already reads at the start of the load. That cell is in the zone the camera opens on (the zone with the most built
  stations) for any city-sized network; when it is not, the first deep zoom costs one re-anchor, as today.
- **Why not reuse the camera's rule:** `openAt` works on zones on the page, after the worker has started posting;
  the anchor only needs to be within 100 km of where the player looks, which the busiest cell is. No second copy of
  "where the game opens": that stays `openAt`'s.
- **The model that removes re-anchors entirely** is positions with no anchor (world units as two floats each in every
  shader: strokes, trains, stations, marks, buildings, demand discs). Many landings, and double the position
  memory. Not now: after this landing, a re-anchor needs a deep zoom in a city far from the busiest one. If her play
  still shows one (her freeze trace), the next step is the smaller "a redraw keeps what positions don't decide"
  (train slots, LOD simplification, guard, traffic marks), a task of its own.
- **Track rules:** none touched. Rows added 0, removed 0.

## Changes
- **workers/clockSaveOpen.ts `openSave`:** right after `TrackApi.save_stations`, before `openNetwork` (the first
  post, track ahead included), when the save has built stations: the busiest 1-degree cell (frame x, y to lng, lat
  with the frame the array names, as ui/locate.ts `fitAhead` does with `makeFrame`), snapped to the grid, becomes the
  worker's anchor with the next version (`setAnchor(makeAnchor(lng, lat, anchor().version + 1))`), unless it is the
  anchor already. A new game (no stations) keeps the anchor it has.
- **workers/clock.worker.ts, the `anchor` handler:** moves only to a newer version (`msg.version > anchor().version`),
  so a request the page made before the load's anchor reached it is dropped, never redrawn backwards.
- **workers/clockClient.ts**
  - `anchorOf`: one version names one place: if the map holds that version at another place (the page asked for a
    version the worker had given to the load), the spec's place replaces it.
  - `atAnchor`: when a state's anchor is newer than `wantedAnchor`, it becomes `wantedAnchor`, so `followView`
    measures from where the network is drawn.
- **trainworld/docs/world.md "One draw anchor, following the view":** "(`HOME_ANCHOR`, New York, until the first
  move)" becomes: a game's first network is posted at the grid point of its busiest degree of built stations
  (New York for a game with none), then the anchor follows the view as now.

## Readers, from a search
- **`anchor()` / `setAnchor`** in the worker (owner map/geo.ts, per thread): clock.worker.ts:1150-1152 (the handler);
  clockState.ts:353 `anchorSpec`, read by clockMain.ts:766 (state), :907 (redraw), :913 (track ahead); clockMain.ts:325,
  :371 and the local-unit writers (all read the current anchor when they post).
- **`wantedAnchor`** (owner `ClockClient`): clockClient.ts:397, :403-:408 (`followView`, called from main.ts:469).
- **`anchorOf`** (owner `ClockClient`): clockClient.ts:423, :928 (`stateKind`), :958 (`atAnchor`), :1090.
- **`atAnchor`**: clockClient.ts:940 (redraw), :971 (state), :1143 (track ahead).
- **`anchorVersion`** listeners rebuild on the first state's anchor as they do on any move (map/commuterView.ts:421,
  :513, :584, :1274; map/intercityView.ts:561; set at clockClient.ts:964).
- **`save_stations`**: clockSaveOpen.ts:328, read once (the `stationsAhead` post at :332 is unchanged).

## Deletes
- None.

## What the player will see
On a save away from New York, the first zoom into the network no longer freezes for a fifth to two thirds of a
second (St Petersburg 184-221 ms, her Asia save 473-707 ms). Nothing else changes. Changelog item (performance):
"Zooming into a big network the first time after loading no longer freezes the map for a moment."

## Not asked for
- Idea: the same freeze when zooming deep (16 and closer) into a second city far from the first; "a redraw keeps
  what positions don't decide" would shorten it. Only if her play shows it.

## Edit time
Nothing added to an edit or preview. One pass over the save's built stations per load (a map of cells), next to the
pass `stationsAhead` already makes.

## Derived state
None. The anchor is stored in one place per thread, as now; the page takes the worker's from the state, as now.

## Production files
- `trainworld/app/src/workers/clockSaveOpen.ts#openSave`
- `trainworld/app/src/workers/clock.worker.ts#anchor` (the handler in its message table)
- `trainworld/app/src/workers/clockClient.ts#anchorOf#atAnchor`
- `trainworld/docs/world.md`

## Done command, check, budget
- `npm run check --prefix trainworld/app`; `node trainworld/checks/boot-smoke.mjs --city nyc`;
  `node trainworld/checks/held-saves.mjs` (the load path); `node trainworld/checks/gates.mjs --change fix`.
- One game run (App logic): open the St Petersburg save, read `tw.anchor()` after the first state (near St
  Petersburg, not New York), zoom to 15 at the network: the anchor version does not change; pan to Moscow (about
  630 km) and zoom to 18: one re-anchor, and the network draws on its track (screenshot).
- No unit test (one rule, seen in the run).
- **Timing check (a Sonnet builder, after the build):** copy artifacts/trainworld/scratch/d6976/probe.mjs, run.mjs and
  analyze.mjs into its own scratch folder; hillshade off (the probe's `set` step). Scenario `zoom-in-out` first in the
  session, as in the diagnosis, on the three saves in artifacts/trainworld/scratch/d6976/saves/, master first, in one
  core hold (`bench_hold.ps1 -Cores 4`). Report per save: anchor moves (the probe's `anchors`), re-anchor frame ms,
  worst frame, frames over 50 ms, and the load's time to demand final (unchanged expected).
- **Done when (stop rule):** in the same run, `zoom-in-out` shows 0 anchor moves on all three saves where master shows
  1, and no worse worst frame or load time than master (single run; twice as bad goes to Anita at once). The
  diagnosis's re-anchor row is then gone; T-6946 stays open for its other causes (T-6953's guard), as now.

## Estimate and builder
- Builder: **Astra** (app code). Similar: T-6948 (the reach rule, same files) 33 min, T-6951 4 min (App logic,
  Astra). About **25 min**.
- Timing check: about **30 min** (one scenario, three saves, twice).
- Parallel with T-6999 and T-6963 plan 2: no shared files.

VERDICT: simplest (for the measured stall; no anchor at all is the store-once model, many landings, held)
