# T-6910 plan: hovering a stop or waypoint spot previews the line's path

Written 12-18 against master c5180ecfc. Paths are under `trainworld/` unless they start with `app/`, which means
`trainworld/app/src/`. Nothing here was run. Builder: Astra (app, plus one small WASM read).

## What is there today
- **Stops: the path is already computed on every hover, and nothing draws it.** `StopMarkers.hover` asks
  `hoverStop` (map/lineToolAhead.ts) over a station marker; that posts `clickPath` through `pointerRead`, and the
  worker's `click_path` (sim/src/track/wasm/lines.rs) runs the real `toggle_stop` dry (R36) and returns
  `[tier, a, b, edges...]`, the edges being every piece of the path and return the click leaves (`drawn_edges`),
  existing track only. The page keeps them in `read.edges`, but their only reader is `stopPath`, behind
  `LINE_PATH_AHEAD = false` (T-6075). So the tag uses the tier and the edges are thrown away.
  docs/ui-building.md "Making and editing lines" already says the hover "draws the existing edges of its path"; it
  doesn't. docs/architecture.md says it right ("still feeds the hover tag's insert tier").
- **Waypoints: no dry run.** Shift over track (or a row's armed "Add waypoint after") only shows the "Add
  waypoint" tag; `add_line_via` (wasm/vias.rs) runs only at the click.
- Bus routes (map/busDraw.ts) dim the leg to the pointer from the page's own road router; nothing rail can share.

## Simplest model and invariant
- **Invariant: the band drawn while hovering is the click's own dry-run path for exactly the target under the
  pointer, read since the last edit sent (`readFor`'s key), else nothing.** One answer feeds both the tag and the
  band; no second routing call for stops.
- Stops: draw `read.edges` when it lands. Zero extra worker work.
- Waypoints: one new read, `via_path`, the waypoint click dry, shaped like `click_path`, sharing its body.
- Why nothing simpler: the stop answer already exists, so drawing it is the floor. A page-side guess for
  waypoints (shortest path through the piece) would disagree with the worker's cycle-cost choice and its
  turnbacks, which is what R36 forbids; a dry run is the only preview that agrees.
- Why a band and not the line's own colour: T-6075 turned off drawing the line's strokes ahead because bands,
  track choices and turnbacks make an uncalculated stand-in look wrong. A neutral band over the pieces makes no
  claim about lanes, so that objection doesn't apply.
- **Track rules: 0 rows added, 0 removed.** Drawing the hovered click's path is part of "previews the click" in
  E25 and R36 already; no new case. R36's test cell gains the new parity test. E25's existing gap stays and is
  now visible: hover leaves out R77's re-order (her 12-12, "no dont need visible hover"), so on the rare click
  where the re-order wins, the line ends up off the band. Waypoint adds don't change the station set, so R77
  doesn't apply to them and their band is exact.
- **Goals: none made less true.** No refusal or rollback is added. Hovering isn't an edit (P1, P2). The waypoint
  read can make a click wait behind one dry waypoint add, inside `pointerRead`'s existing promise ("an edit waits
  behind at most one").

## Changes
- **sim/src/track/wasm/lines.rs**
  - New private `dry_path(line, edit, taken)`: the body of `click_path` after its bus/ferry guard. It runs `edit`
    in `self.dry(false, ..)`, maps a refusal's issue to the tier it maps today (3, 9, 11, 12 with its stations),
    and on success returns `taken`'s `(tier, a)` plus `drawn_edges`, filtered by `edge_ok` after the rollback.
  - `click_path` keeps its signature and output exactly; it passes `toggle_stop` and its `insert_tier` closure.
- **sim/src/track/wasm/vias.rs:** new `#[wasm_bindgen] via_path(line, edge, slot, at) -> Vec<f64>`, the same
  layout: `dry_path` with `add_line_via(line, edge, slot, at)` and taken = `(-1, -1)`. Empty for a bus or ferry
  line, as `click_path`.
- **app/src/workers/protocolEdits.ts:** query `{ what: "viaPath"; line; edge; slot; at }`.
  **clockQueries.ts** `QUERY_HANDLERS.viaPath`. **clockClient.ts** `STOP_READS` gains "viaPath" (it passes
  while a stop click is out, as `clickPath` does).
- **app/src/map/lineToolAhead.ts** (owner of the hover reads and the band)
  - `read` gains the target kind: a station, or a waypoint spot `(edge, slot)`. `readFor` compares it.
  - `hoverVia(line, at, landed)`, the twin of `hoverStop`: through `pointerRead` with owner "map", keyed by
    `(game, edits sent, line, edge, slot)`. `at` is sent but not in the key: moving along one piece's track asks
    once, using the first spot (the lie: within a piece the band is for the spot first hovered; the edges are the
    same unless a line passes that track twice).
  - `hoverPath(target | null)`: the one painter. It draws `read.edges` as a placement ghost (`setPreview`) when
    `readFor(target)` holds and the edges are non-empty, else clears what it drew. It keeps what it drew (key +
    network) so a repeat call with the same answer and network does nothing. Called when the target changes,
    when a read lands, and when the drawn network changes.
  - The strokes come from the shared `pieceStrokes` below, from `live.overlay.renderer.net`.
- **app/src/map/trackStrokes.ts:** new `pieceStrokes(n, edges, bad, placement)`: each piece as drawn
  (`drawnLines` of `edgeDraw`, else `edgePts`), the loop now inline in `drawXoPreview`.
  **app/src/map/xoDrop.ts** `drawXoPreview` calls it.
- **app/src/map/stopMarkers.ts**
  - `hover`: works out the target once. A station marker with no Shift held, a plain click possible and not just
    clicked: the station (`hoverStop` as now, its `landed` also calls `hoverPath`). Shift over track (the existing
    `shiftVia` test, `id === null`): the `viaTrack` hit, asked with `hoverVia`, called once and reused for the
    `onTrack` test. Anything else (platform circles, a waypoint dot, a row button armed, a drag): null.
  - Shift held over a marker gets no band: that click is `oneWayStop`, not the plain click `click_path` runs.
  - `activate`: records the clicked station; the band stays off until the pointer leaves that marker (otherwise the
    re-read behind the click, T-4097, would draw the *next* click's path right after this one).
- **app/src/map/tools.ts**
  - `move`, line branch: `hoverPath` is applied after the crossover decision, so `clearXoHover`'s
    `clearPreview` can't wipe a band drawn in the same move, and a crossover hover clears the band first.
    One preview slot, two writers, never both: the stop/track target wins, else the crossover.
  - The mouseleave handler, the tool effect (where `clearXoHover` runs on leaving the line tool), the editing-line
    effect and its world check clear the band with `hoverPath(null)`.
- **main.ts** `client.onState`'s `put` (beside `blueprintBox.refreshHighlight()`): `hoverPath` repaints the current
  target on the new network.
- **Docs:** docs/ui-building.md "Making and editing lines" (the hover sentence says what is drawn: a ghost band
  over the pieces of the path and return, existing track only, once the answer is in, gone at the click and
  while Shift is held) and its "Waypoints" paragraph (Shift over track draws the same band from a dry
  `add_line_via`); docs/architecture.md (the `pointerRead` sentence lists `viaPath`, and `clickPath` feeds the
  band too); docs/track-rules.md R36 test cell; the `pointerRead` comment in workers/oneRead.ts.

## Readers, from a search
| Thing | Owner | Readers |
|---|---|---|
| `click_path` (layout unchanged) | wasm/lines.rs | clockQueries.ts:19; edit_fuzz.rs:372; runs_tests.rs:139; buildings.rs:243; stop_edit_tests.rs:136, :264, :282, :284, :288; tests/reach_tests.rs:487; tests/route_tests.rs:47, :142, :174, :182 |
| `drawn_edges` | wasm/lines.rs | lines.rs:397; tests/route_tests.rs:50 |
| `read`, `readFor`, `hoverStop`, `hoverTier` | map/lineToolAhead.ts | stopMarkers.ts:1144, :1246, :1273, :1314; lineToolAhead.ts:50 (`stopPath`) |
| `pointerRead` | workers/oneRead.ts | lineToolAhead.ts:25; stopMarkers.ts:495, :545, :1193 |
| renderer `setPreview` in the line tool | map/renderer.ts | xoDrop.ts:88; `clearPreview` (trackDraw.ts:628) from xoDrop.ts:100, :123, tools.ts:724, toolTouch.ts:82 |
| `STOP_READS` | workers/clockClient.ts | clockClient.ts:90, :1382 |
| `viaTrack` | map/lineTool.ts | stopMarkers.ts:1403, :1406, :1432; lineTool.ts:34, :43, :73, :100; tools.ts:529, :778 |

## Deletes
- The dry-run body inside `click_path` (moves into `dry_path`).
- The stroke loop inside `drawXoPreview` (moves into `pieceStrokes`).
- docs/ui-building.md's claim that the hover already draws the path, replaced by the true sentence.

## What the player will see
In Edit stops on a rail or tram line, with a mouse: resting on a station marker draws a light ghost band along
every piece the line would run on after that click, there and back. Over a stop already on the line it is the path
with that stop taken out. Holding Shift over a track draws the band for a waypoint there. It appears when the
game's answer comes in (as quick as the hover tag's words are today; on a very big save it can take as long as a
click, which T-6934 is fixing), and goes when the pointer moves off, at the click, or while Shift is held over a
station. A refused click draws no band (the tag still says why). Tracks a click would newly lay, such as a new
crossover, aren't in the band. On a piece with several tracks the band covers the piece, not the one track. Touch
has no hover, so nothing changes there. No new text, no new control.

## Not asked for
- Should exact mode's platform circles and the stop list's "Add a stop after" and "Add a waypoint after" buttons
  preview too? Her "stops" covers them, but each uses another read (`platformReach`, a pinned hop), so it would be
  a second landing.
- Should dragging a waypoint show the band at the spot it would drop on?
- Should the band show only what changes: the new pieces in the ghost, and the pieces the line would leave in red?
- Should the band follow the line's own track on multi-track pieces rather than covering the whole piece?
- Should Shift over a track the line can't reach say why in the tag before the click ("No route passes this
  track."), now that the dry run knows?

## Edit time
- **Stops: nothing new in the worker.** The same `clickPath` read is already asked on every hover. Page cost: one
  stroke build per answer landed, linear in the pieces of the line's path.
- **Waypoints:** one dry `add_line_via` for each new (piece, track) hovered with Shift: the work of one waypoint
  click (`via_slot`'s cycle routing and turnbacks, and the crossover placer where the click would call it),
  rolled back. At most one is in the worker and only the newest waits (`pointerRead`); sweeping along a track asks
  once per piece crossed. No scan of the whole world inside a loop over stops, pairs or lines; no cache skipped.
- **While an answer is coming:** no band (the previous target's goes at once); the band appears when the answer
  lands if the pointer is still on that target. A click meanwhile is sent as today and waits behind that one read.
- A waypoint click redoes its hover's routing (stops reuse theirs via `stop_pick`); a task only if that proves slow.

## Derived state
- The band is drawn from `read`. It stays right because `hoverPath` draws only while `readFor` holds (game, edits
  sent, line, target), the same key the tag trusts, and repaints when the network changes. Nothing is stored in the
  worker.

## Production files
- trainworld/sim/src/track/wasm/lines.rs#click_path#dry_path
- trainworld/sim/src/track/wasm/vias.rs#via_path
- trainworld/sim/src/track/wasm/vias_tests.rs#t6910_via_path_is_the_click
- trainworld/sim/src/track/runs_tests.rs#t5475_previews_leave_the_game_as_it_was
- trainworld/app/src/map/lineToolAhead.ts#read#readFor#hoverStop#hoverVia#hoverPath
- trainworld/app/src/map/stopMarkers.ts#hover#activate
- trainworld/app/src/map/tools.ts#move#constructor
- trainworld/app/src/main.ts#onState (its `put`, beside `blueprintBox.refreshHighlight()`)
- trainworld/app/src/map/trackStrokes.ts#pieceStrokes
- trainworld/app/src/map/xoDrop.ts#drawXoPreview
- trainworld/app/src/workers/protocolEdits.ts#ToClock
- trainworld/app/src/workers/clockQueries.ts#QUERY_HANDLERS
- trainworld/app/src/workers/clockClient.ts#STOP_READS
- trainworld/app/src/workers/oneRead.ts#pointerRead
- trainworld/docs/ui-building.md, trainworld/docs/architecture.md, trainworld/docs/track-rules.md

## Tests, done command, budget
- **`t6910_via_path_is_the_click`** (wasm/vias_tests.rs, fixture `detour_line()`): `via_path(l, far, 0, 0.5)`
  returns edges that include `far`, the game is as before (no waypoint, same path), and the edges equal
  `drawn_edges` after the real `add_line_via` on the same spot. A spot `add_line_via` refuses (a piece laid
  apart from the line's track with `lay_piece`) returns its refusal tier and no edges.
- **t5475** (runs_tests.rs) also calls `via_path` on its piece and checks the game is unchanged, as it does for
  `click_path`.
- Existing `click_path` tests (t5685, t6283, route and reach tests) must pass unchanged: they prove the refactor
  kept the output.
- Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, then `agent_cargo.py wasm`;
  `npm run check --prefix trainworld/app`; one `node trainworld/checks/play.mjs` run on `T-007-real-nyc.save`:
  Edit stops on a line, rest on a station off it, screenshot the band; hold Shift over a track, screenshot again;
  `node trainworld/checks/gates.mjs --change feature`.
- Budget row: App logic (typecheck + 1 game run), plus the Rust suite for the sim change. No benchmarks.
- Changelog: one item, area lines: hovering a stop or a track with Shift in Edit stops shows the path the line would
  take. No new or changed strings.
- Overlap: t6901's plan edits stopMarkers.ts (`platsFrom`, `StopMarkers.place`), other functions than these;
  rebase only. T-6934 touches lines.rs read sites, not `click_path`.

## Estimate
- About 40 Rust lines with the test, about 110 app lines, a WASM build and one game run. Similar Astra landings:
  T-6953 61 min (+105/-60), T-6956 27 min (+146/-77), T-6618 35 min (+66/-5). **About 50-60 min**, Astra.

VERDICT: simplest
edit time ok: stops add no worker work; waypoints add one dry waypoint click per piece hovered with Shift, one at a time
derived state: the band, kept valid by the tag's own read key
visible: a ghost band of the would-be path on hover over a stop marker, or over track with Shift; no new text
gaps: E25's re-order gap now visible as a band the click may leave; band covers whole multi-track pieces
