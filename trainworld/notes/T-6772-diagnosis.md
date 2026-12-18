# T-6772 diagnosis: street-snap ghost lags the pointer (read from code, 2026-12-18)

Not measured. "Snapping to a street" is the track tool's StreetSnap (tram with Snap to streets, or rail with Snap to roads);
the station tool has no street snap (a BRT station's kerb lookup is cached and cheap).

## One pointer move, segment started, street snap on

Main thread, every move (`map/tools.ts` `Tools.move`):
1. `streetSwitch()`; `snap()` (`map/pick.ts`: pick grid, built whole on the first move after a re-anchor: T-6949). Grows with the save.
2. `straight()`, then `streetMove` (`map/trackDraw.ts`) -> `StreetSnap.move` (`map/streetSnap.ts`). While the last spot is in
   `fit` or `preview` the move is only stored in `next` (T-3263) and nothing else happens for the street ghost.
3. `besideFor` (Snap beside; scans nearby track pieces, grows with the save), `requestPreview` (returns at once: `tk.snapped`).
4. `schedulePaint` -> next frame `tk.place()` (`map/toolMarks.ts` `placeMarks`: tag rows, curve labels; DOM only).

Per street spot, strictly one after another (the next spot starts only in `finish`, once the preview has landed):
5. `StreetSnap.ask` -> `BusRoads.tramLeg` (`map/busRoads.ts`): turn-cost search over the road graph from the segment start,
   on the main thread, recomputed from scratch for every spot (no cache). Grows with street density and leg length, not the save.
   The street line is drawn as a stand-in only before the first fitted route (`shown !== "route"`); after that the old
   route's ghost stays put until step 8.
6. `fit` -> router worker `trace_kind`/`trace_road` (`workers/realRoute.worker.ts`), up to 3 tolerances in turn, each a round trip.
   Independent of the save.
7. `client.preview(streetReq)` (`workers/clockClient.ts` `ask`) -> clock worker `handlePreviewTrack` -> `withMasks` ->
   sim `preview_route` (`sim/src/track/wasm/draw.rs`) -> `trial_drawn` -> `TrackWorld::trial_light` (apply, cost, roll back).
   Queued behind any edit step the clock worker is on. trial_light has whole-save work (`line_broken.clone()`, the checks
   T-6959 counts as three whole-save scans per trial), so this grows with the save.
8. T-4142 pacing in `clockClient` (`previewRestUntil`): while trips are calculating (`demandUpdating`), the next preview may not
   start until 2x this preview's time has passed, at least 50 ms and at most 250 ms. Then `display` -> `showPreview` ->
   `drawGhost` -> `renderer.setPreview` and only now does the ghost move; `finish` starts the next spot from `next`.

So the ghost steps once per (search + 1-3 fit trips + queued preview + rest), never faster.

## Suspected costs
- **T-4142 rest (strongest):** its comment says it keeps the worker at 33% duty "while the bent ghost stays at 0 px lag". The
  street (and real) snap has no page-laid ghost (`tangentTo` excludes `street.isOn`, `drawGhost` excludes `tk.snapped`), so for
  it the rest is pure lag. A 40 ms preview during trip calculation becomes a 120 ms step. Trips calculate often (every edit,
  zone loads re-submit demand), which fits "worse recently".
- **Preview cost on her save:** step 7 grows with the save and the sim's trial path has grown since 11-26 (commits below).
- **Serial pipeline (since T-3263, already in v0.4.7.4):** search and fit for the newest pointer never overlap the in-flight
  preview, so every cost above adds instead of overlapping. This is the "a little slow before too".
- Search per spot (step 5): modest, but on Port-au-Prince's dense grid with more candidates per end since ddb26f1f0.

## Commits since v0.4.7.4 that add per-step work
v0.4.7.4 branched from master on 11-26 (6692949a3), so the window is master from 11-26 on.
- 5f3edeb3c (11-30, T-4142): the preview rest above. Not in v0.4.7.4 (`git grep PREVIEW_CALC_REST v0.4.7.4` is empty).
- ddb26f1f0 (12-02): `tramLeg`'s `near()` keeps up to 12 cross streets per end instead of skipping touching pieces: more
  search sources and targets.
- trial_light growth (every preview): d083fe324 (12-05, T-5417 `line_broken` clone), c4a62519b (12-07, T-5603 joins under
  platforms on every edit), 0d3c0c090 (12-14), 4cc2cb6ee (12-15), 061bb1442 and 63022ae1c (12-17). Which of these costs
  what on her save is unmeasured.

## Other tasks
T-6938 does not cover this: it is tag rows and ghost SVG rebuilt per camera frame, not the street pipeline per pointer move.
T-6949 (pick grid) and T-6948 (anchor moves) touch step 1 only on the first move after a pan; T-6959 (trial_light scans) would
shorten step 7 but is scoped to the Rebuild quote.

## Confirm
On her save (newest Port-au-Prince save in Downloads, or her diagnostics), move with the street snap on and read
`window.tw.tools.street.last` (searchMs, fitMs, previewMs per route) plus `demandUpdating`; time the gap between ghost steps.
If previewMs x 3 roughly matches the gap while trips calculate, the rest is the cause.

## Fix plan (simplest first)
Rule: a preview whose ghost the page cannot lay itself is never paced, and the newest pointer's search and fit never wait
on an older preview.
1. Skip the T-4142 rest for street and real snap previews: `ask` takes a flag from `StreetSnap.fit`/`RealSnap` (~15 min).
2. Overlap: in `StreetSnap.move`, a spot in `preview` no longer holds the next one's search and fit; the next spot's preview
   joins the client's one-waiting slot (it already drops older waiters). Keep T-3263's point: the answered route still shows.
3. Only if `searchMs` turns out large: store the turn search tree once per segment start (one search from `from`), so each
   move is a walk back from the pointer's street instead of a new search.
Builder: Astra (app code), about 60 min for 1 and 2 with typecheck and one game run on her save; step 3 another 45 min.
