# T-6417 plan: the extension's start flickers at a platform-spread loose end

Read-only plan, 12-13, written against master 4746a0c52 (T-6422 landed after, 7c8aa718a; nothing here touches its
files). Nothing was run. Paths are under `trainworld/` unless they start with `sim/` (`trainworld/sim/src/track/`).
Her words 12-13: "the like start point of my extension flickers between its correct spot ... and where it would be if
the platform was not there"; "i think it happens on literally every time u draw a track from a spread loose end".

## Cause, from the code
Two ghosts take turns on screen, and only one of them knows about the station's spread.
- **Each pointer move draws the page's own laid ghost.** tools.ts:533-536 asks a new answer and, since the newest
  answer is not in yet, `drawGhost` (trackDraw.ts:652-658) draws `localAs` (trackDraw.ts:422-425): the tangent
  segment laid on the page by `ghost_tangent` from `laidFromStart` (trackDraw.ts:399-405).
- **That ghost starts on the route's line, not on the drawn rail.** Its start is `tk.leave`, from `leaveOf`
  (trackDraw.ts:361-363), which takes the answer's first *vertex*: "never the drawn points, which an eased or tapered
  start moves aside" (ghostLocal.ts:61-65). Those vertices sit on the route's shifted line (draw.rs:204-213), and the
  shift is the end's offset *without* the station's push (route.rs:1214; `end_target_offs` route.rs:1733-1735, :1748,
  :1753 read `unpushed_at`). The push reaches the new piece only in the worker's trial: the station re-spreads onto a
  track carrying on one to one (`opened_spreads`, ends.rs:290-293; `has_spread` in `preview_route_pieces`, draw.rs:655;
  pinned by spread_tests.rs:3440-3443). `ghost_tangent` says so itself: "Nothing of the network is read, so a start's
  ease or a station's push shows once the worker's answer replaces it" (stroke.rs:821).
- **The worker's answer then lands on the spread rail.** `showPreview` sets `previewKey = wantKey` and `drawGhost`
  draws the answer as it came (trackDraw.ts:657). Next move, the laid ghost again. That is the flicker: spread,
  unspread, spread, on every move.
- **The guard that should catch it compares centre lines.** `tk.localOff` turns the laid ghost off when it isn't the
  worker's route, but it compares vertices (`sameRoute(held, a.verts)`, trackDraw.ts:370). Both ghosts' vertices start
  on the same unpushed line, so they match and the laid ghost stays on.
- **The speed tag** reads `shownPreview` (tools.ts:120-123): the laid ghost's own speeds (ghostLocal.ts:145) on one
  frame, the answer's on the next. Hence 32 and 34 km/h in her two screenshots.
- **Ruled out (T-6417.md's guess):** the start's track pick is fixed at the click (trackDraw.ts:57) and sent with every
  request (`joinReq`, trackDraw.ts:292-296), so the worker's answer doesn't switch branch from frame to frame.

## Simplest model and invariant
- **Invariant:** the ghost's start is read from one place, the worker's drawn rails. The page's laid ghost is shown
  only where it is the worker's route, drawn rails included. Where something in the network moves the start off the
  route's line (a station's push, an end ramp), the answer says so, and until the next answer the page shows the
  newest answer as it came. That is the fallback ghostLocal.ts:3-6 already names for "a route the network changes";
  only the detection is missing. Rule rows: R5 (a new track and its ghost start exactly at the clicked end) and
  DECISIONS Track 12-13 (each track acts as if stored as a single track from its real start).
- **Why nothing simpler:** laying the push on the page needs the station's spread, whose S length depends on the new
  piece's curve speed (spread.rs:1145): a second model that drifts. Starting the laid ghost at the drawn rail point
  gives a different shape from the worker's (which eases back over the S), so the curve would jump at every answer.
  Comparing drawn points in `sameRoute` means splitting `pts` per track by the `-1` speed breaks, O(points squared) per
  answer; the worker knows exactly and cheaply. Dropping the laid ghost for every start on track loses T-5443's
  pointer-following where it is right (a single off a plain double end).

## Changes
- **sim/wasm/draw.rs**
  - New `drawn_off_line(net, pieces) -> bool`: true when any track of any of the route's own pieces is drawn off its
    own offset at a piece end by more than `MEET_M` (ends.rs:24, the 1 mm R5 uses). That is `Rail::off_at` at s = 0 and
    s = len against `Rail::own`, through `net.track_rail` as `preview_route_pieces` reads them. Values, not
    `Rail::plain`: a linked single with no jump sets `ends` and so isn't plain.
  - `preview_route`: clear the new field at the top beside `preview_member` (:143). The draw closure (:195) returns
    `(preview_route_pieces(..), drawn_off_line(net, &pieces))` over the route pieces only (not the flyover legs), so a
    refused ghost, which is sketched, gets it too. Set the field from it, and hand the first part to `put_drawn` as now.
- **sim/wasm.rs** `TrackApi`: field `preview_off_line: bool` beside `preview_member` (:204), false in `new` (:451).
- **sim/wasm/snapshot.rs**: getter `preview_off_line()` beside `preview_member` (:254), with a one-line doc saying the
  page's laid ghost is not this route.
- **sim/wasm/stroke.rs** `ghost_tangent` doc (:821): the page lays this only where the answer's rails lie on its line
  (`preview_off_line`); elsewhere it shows the answer.
- **app/src/workers/protocolState.ts** preview message: `offLine?: true`, doc beside `member` (:797-798).
- **app/src/workers/clock.worker.ts** preview send (:834, :858): `offLine` from `a.preview_off_line()` for
  `msg.kind === "preview"` only, spread in like `member`.
- **app/src/workers/clockClient.ts** :1373: copy `offLine`.
- **app/src/map/trackDraw.ts** `requestPreview`'s answer callback (:370): an answer with `offLine` sets
  `tk.localOff = from`, with or without `held`; otherwise `sameRoute` as now. Nothing else changes. `startLocal` then
  returns null, so `drawGhost`, `localAs`, `clickAhead` (:462) and `segmentClick`'s stand-in points (:128) all fall back
  to the answer as shown.
- **app/src/map/tools.ts** `localOff` doc (:112): add "or whose start the network moves off its line (`offLine`)".
  **app/src/map/ghostLocal.ts** header (:3-6): name a start a station's push or an end ramp moves.
- **docs/ui-building.md** "Following the pointer" (:433-440) still describes T-4136's bent answer. Rewrite it to what is
  true: the segment laid on the page for the pointer's spot, with the newest answer's figures; the newest answer as it
  came where the worker's route is another (an end on track, a real or street route, water, a start the network moves).
  Keep the stand-in sentence.
- **docs/track-rules.md** R5: the test column adds the new test.

## Test (fails on master first)
- **wasm/spread_tests.rs `t6417_a_laid_ghost_from_a_spread_end_is_the_preview_or_is_not_shown`.** Fixture:
  `t6115_tracks_carry_on_one_to_one_from_a_station_curve`'s (2, 1) case (:3409-3433): a double, an island station at
  its east end, slot 0 picked, one track drawn straight east 600 m. Use `preview_route` with `set_route_tangent(true)`,
  as clockEdits.ts:824 sets it, in place of `add_route`. Reach `ghost_tangent` as stroke_tests.rs does.
  - Take the answer's first vertex and its heading toward the second vertex, as `leaveOf` does. Lay `ghost_tangent`
    from there to the same target with the same settings (1 track, `TRACK_PITCH_M`, the design speed).
  - **Step 1, before any code:** assert the answer's first drawn point and the laid ghost's are within 1 mm. Run it on
    master. It must fail, with a gap near the station's push. Put the figure in the report. Also run the same assert
    with no station (a plain double end): it must pass on master. If the spread case passes or the plain case fails,
    stop and report: the cause is not this.
  - **After the fix**, the test shows: with the station, `preview_off_line()` is true; with no station it is false and
    the two starts still meet within 1 mm. So the flag is true exactly where the laid ghost would start somewhere else.
- **Stop rules:** stroke_tests.rs `the_ghost_tangent_is_the_previewed_route` and
  `t5858_the_ghost_tangent_lays_each_track_as_the_preview` pass untouched. A route from a plain start must never be
  flagged.

## Readers, from a search
- `localOff` (owner tools.ts:113): written trackDraw.ts:370; read trackDraw.ts:418 (`startLocal`). `startLocal`'s
  readers: trackDraw.ts:128, :424 (`localAs`, read by `drawGhost` :655), :431 (`drawStandIn`), :462 (`clickAhead`).
- `leaveOf` (owner ghostLocal.ts:66): trackDraw.ts:361; ghostLocal.test.ts:83, :140, :214 (unchanged).
- `sameRoute` (owner ghostLocal.ts:34): trackDraw.ts:370; ghostLocal.test.ts:146-201 (unchanged).
- `preview_member`, the pattern copied (owner wasm.rs:204): draw.rs:143, :499; edits.rs:476, :721, :785, :816;
  move_plan.rs:167, :236; snapshot.rs:254; clock.worker.ts:834, :1150. The new field is set only by `preview_route`.
  Other previews never send `offLine`, and only the route preview's callback reads it.
- The preview answer type (owner protocolState.ts:775-830, `PreviewAnswer` at clockClient.ts:179): built at
  clock.worker.ts:858 and clockClient.ts:1373. ghostLocal.ts:171 builds a laid answer, never `offLine`. trackDraw.ts:424
  spreads the laid answer, so `offLine` is never carried onto a laid ghost.
- `trial_drawn` (owner draw.rs:467): its other callers keep their own closures; only `preview_route`'s changes.

## Deletes
- docs/ui-building.md's T-4136 text "shown bent to it: turned and scaled about the start, eased in from the start".
- stroke.rs:821's sentence "so a start's ease or a station's push shows once the worker's answer replaces it".

## What the player will see
Drawing from a loose end that a station has spread apart, the new track starts on the spread track in every frame, and
its speed tag stays the same. While the pointer moves, the far end follows the pointer one worker answer behind (on her
saves, about one frame), as it already does when drawing to track. Starts with no push or ramp look as before.
Changelog: one raw item, area track, `--fix`: "Track drawn from a loose end a station spreads apart no longer
flickers between two start points." No new player text.

## Edit time and derived state
- Edit time ok: per preview, two `off_at` reads per track of the route's own pieces, beside the walk
  `preview_route_pieces` already does. No scan, no cache skipped, nothing per edit.
- Derived state: none. The flag is part of each answer. `localOff` already exists and is set again from every answer.

## Left as it is (worth her eye only if she sees it)
Before a start's first answer the stand-in still leaves from the node's centre (trackDraw.ts:403, :433); the first
answer moves it onto the spread rail: one jump, once, typically a frame (plain double ends do the same today). Fixing
it means moving `Placed`'s point, which the Ctrl straight line, the start mark, `onStart` and the street snap read
(trackDraw.ts:541, :549; toolMarks.ts:128; tools.ts:397, :594; trackSnap.ts:649, :788). Not a task unless she notices.

## Production files
- trainworld/sim/src/track/wasm/draw.rs#preview_route#drawn_off_line
- trainworld/sim/src/track/wasm.rs#TrackApi#new
- trainworld/sim/src/track/wasm/snapshot.rs#preview_off_line
- trainworld/sim/src/track/wasm/stroke.rs#ghost_tangent (doc only)
- trainworld/sim/src/track/wasm/spread_tests.rs#t6417_a_laid_ghost_from_a_spread_end_is_the_preview_or_is_not_shown
- trainworld/app/src/workers/protocolState.ts (preview message type)
- trainworld/app/src/workers/clock.worker.ts (preview send)
- trainworld/app/src/workers/clockClient.ts#receiveMessage (its "preview" case)
- trainworld/app/src/map/trackDraw.ts#requestPreview
- trainworld/app/src/map/tools.ts (localOff doc), trainworld/app/src/map/ghostLocal.ts (header doc)
- trainworld/docs/ui-building.md, trainworld/docs/track-rules.md

## Done command, budget, builder
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`. No `--full`: routes and capacity don't move.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` (the typecheck needs the new getter), then
  `npm run check --prefix trainworld/app`.
- `node trainworld/checks/gates.mjs --change fix`.
- Budget: Rust tests, typecheck, no game run, no benchmarks. No save on disk is known to have a spread loose end. The
  Rust test pins the contract; the app side is one condition. She tests on 8800 after landing.
- Overlap: t6121b (T-6121 L2) works in the spread code and T-6414 L1 follows it in routing. Neither is known to touch
  draw.rs `preview_route`, trackDraw.ts or the preview protocol; check the taking marks at launch. If T-6414 later
  routes new track from its real start, this flag goes false at most starts and the laid ghost comes back by itself.
- Builder: Gemini Neon (track work). Estimate **50-70 min**: about 35 lines of code, 50 of test, 15 of docs, plus one
  WASM build. Similar runs: t6401 32 min (+24/-18), t6418 71 min (+65/-33) (launches.jsonl and landings.jsonl, 12-13).

VERDICT: simplest
edit time ok
derived state: none
visible: the extension starts on the spread track every frame; near such starts the far end follows the pointer one answer behind
gaps: the stand-in before a start's first answer still leaves from the node centre (one jump, once); left unless she notices
