# T-6069 plan: Direction view for track (L1), then clicks that set a track's way from it (L2)

Written 12-11 against master 92d3131f9, from reading only. Paths under `trainworld/app/src/` unless `sim/`
(`trainworld/sim/src/track/`). Rules: track-rules R55 (set or automatic), R12, D5 (an exact-stop click sets a track until T-6119).

## Simplest model and invariant
- **Store once, read through.** The sim already holds the only copy: a 2+ track's way (`TrackRec::way`, else
  `default_way`) and mark (`TrackRec::set`); a single's stored way (`way != 0` is its mark) and `edge_way`. The worker's
  edge rows already carry all of it (`ClockEdge.oneWay`, `setWay`, `ways`, `setSlots`; `stateRowsParts.ts#edgeRow`). The
  view adds no sim state and no new export: it draws from those rows through two app helpers.
- **Invariant (I-6069):** every mark the Direction view draws takes its way from `trackWay(e, slot)` and its pale look
  from `trackIsSet(e, slot)` (both in `game/trackShare.ts`, reading the edge row), and a click writes only through
  `set_tracks_way` / `set_edges_oneway`, the edits the track picture already uses. No direction is stored or guessed in the app.
- **Colour on the chevrons, not the stroke.** Track chevrons are already sampled per track with their own tangent
  (`sampleOneWayTracks`, every 300 m), so a chevron coloured by its own heading changes colour along a curve with no
  per-track data in the stroke shader. The track stroke is drawn plain, as Level and Speed draw it.
- **Why nothing simpler:** a per-track WASM row (T-6080 plan's `Tracks::is_set` export) would copy what the edge rows
  already carry. Colouring the strokes needs a per-edge ways texture plus per-lane colour in the stroke fragment shader, and
  a double is one stroke below about zoom 16.5 anyway. A second chevron buffer only for this view would be a second
  pipeline and cache.

## Split (by landing; about 150 min in all)
- **L1 = T-6069 "Direction view for track"** (about 70 min, Neon, app only): the view, its colours and pale marks.
- **L2 = new task "Set a track's direction from the Direction view" {after:T-6069}** (about 80 min, Neon, sim + app): right
  click, shift click, shift right click, and "agrees with its neighbours". Goal: one click sets a track's way in the view.

## L1 changes
- **game/ui.ts#DisplaySettings** `trackColour` gains `"direction"`; **ui/DemandSelector.tsx#TRACK_OPTIONS** a sixth button after Profit.
- **game/trackShare.ts:** new `trackWay(e, slot, rightHand)` (single: `oneWay` else both; 2+: `ways[slot]` else
  `defaultWayFor`) and `trackIsSet(e, slot)` (single: `setWay` non-zero; 2+: `setSlots` holds it). `oneTrack.ts#trackDir` reads `trackWay`.
- **map/rendererParts.ts#DrawOptions:** `byLevel`, `bySpeed`, `byProfit` become one `paint?: TrackPaint` (`"level" |
  "speed" | "profit" | "direction"`), defined here; busLayer's `BusPaintKind` goes and imports it. Adding a fourth boolean is
  the sync-two-flags shape; every reader becomes `!!opt.paint` or a compare.
  - **main.ts#overlay:** `paint` from `trackColour`; `showOneWayTrack` also in the Direction view. **StartLogo.tsx#OPTIONS** drops `byLevel`.
  - **map/rendererDraw.ts:** read `paint`, including the `u_by_level` / `u_by_speed` / `u_by_profit` uniforms (:147-149)
    and the stroke cache's `stale` key (:95, one number for the paint); direction sets no `u_by_*`, so strokes take the bare
    track colour at line width with no line strokes; `trackChevronStyle` takes mode 4 and the heading colours.
  - **map/busLayer.ts#draw#segColours:** direction fills bus and ferry routes with `trackRgb`, as speed does with no figure.
- **game/shadeTable.ts#SHADES:** heading colours light/dark: east, north, west, south, two-way (proposed: #d64545 / #ec6b6b,
  #8e44c6 / #b583e8, #3f7fd4 / #6aa2ea, #d9a520 / #edc54c, #b6b6b6 / #d6d6d6; red, blue and grey are the track picture's).
- **map/oneWayMarks.ts**
  - `CHEVRON_STRIDE` 11 to 12; the new last field `look`: low 3 bits the heading (0 east, 1 north, 2 west, 3 south by the
    larger of the chevron direction's x and y, local y running south; 4 two-way), plus 8 when set by the player. One
    helper `chevronLook(dx, dy, way, set)` fills it at every push: `trainChevrons`, `sampleOneWayTracks`,
    `oneWayTrackChevrons` (ghost: unset), `edgeMarkAt` (drawn ahead: set, since a player edit made it).
  - `OneWayTrack.way` takes 3 (two-way, sampled along a to b) and gains `set`.
  - `assignPeerClearance`: two-way chevrons rank in groups of their own, single two-way (`SINGLES_SCALES`) apart from
    bundle two-way (`BUNDLES_SCALES`), so other views keep today's one-way clearance exactly and a bundle's two-way marks
    (hidden until its tracks part) never push out a single's visible ones.
  - Shader (`VS`, `FS`, `OneWayChevrons#init#setNetwork#draw`, `TrackChevronStyle`): `a_more` becomes a vec4; `u_mode` 4
    takes `u_heading[look & 7]` and draws at 0.55 alpha when not set (the track picture's automatic-row opacity), with no
    `u_darken` (the light shade's heading colours are already tuned); modes 0-3 hide two-way chevrons. A two-way mark is
    two full-size heads pointing outward, `< >`: the FS draws the chevron's arm segment twice, shifted half a head
    either side of the mark's middle and mirrored, never the diamond a plain `abs(v_p.x)` would give.
- **map/networkMarks.ts#buildOneWayTrack:** `tracksForEdge` emits every track through `trackWay` and `trackIsSet`;
  `OneWayCache` gets `bothSingleGrid` and `bothBundleGrid`; the four `d[lo + 4] >= 1e6` group tests become one `groupOf(data, lo)`.
- **map/lineAhead.ts#aheadChevrons** stride only. **map/trackHover.ts#trackFacts:** in the view, one row, automatic or
  set, only where one track is under the pointer (single track, or `trackUnder` finds a slot); none on 2+ track drawn as one stroke.
- **i18n** en.json + context.json (+ sources per the i18n rule). **Docs:** ui-map.md "Track display" (six choices, a
  Direction bullet: colours, pale, two-way, the zooms chevrons show at); wiki/read/tracks.md a sentence in "Setting a way".

## L2 changes
- **sim/net/conns.rs:** new `Network::joined_ends(e, end, slot)`: every track end across the node that the node's
  `connector` joins to that end (no 1-to-1 test). A new reader of `connector`, which stays the one owner of the joins.
- **sim/ways.rs:** new `Network::agreed_way(e, slot) -> u8` (`WAY_AB` / `WAY_BA` in e's a-to-b sense): walk
  `track_trace` (the stretch `spread_ways` will set); at its two end nodes each one-way joined end (`slot_way`) says
  whether trains enter or leave the stretch there; two-way ones say nothing. All agreeing: that way. Else the track's
  automatic way if one way (single `edge_infer`, 2+ `default_way`), else a to b. One rule for every count.
- **sim/wasm/oneway.rs:** `TrackApi::agreed_ways(edges, slots) -> Vec<u8>` (read only), before any app caller.
- **workers/clockQueries.ts** `agreedWays`; **workers/protocolEdits.ts** its query type.
- **game/blueprintPick.ts:** `directTracks(target, action)` and `canMakeAuto(target)`, moved out of `TrackPicture`'s
  `direct` and `canAuto`. Rule: right click flips a one-way track; shift click makes it two-way; on a two-way track either
  sets `agreedWays`; shift right click makes a set track automatic (`autoTracks`, `setOneWays` dir 0). `oneWayPicked` and
  `oneWayTracks` ask `agreedWays` when turning two-way track one way. `setTracks` goes (no caller since T-6080).
- **ui/TrackPicture.tsx#TrackPicture:** calls `directTracks` / `canMakeAuto`; right click on a two-way row now acts too.
- **map/directionClicks.ts (new):** `directionClick(x, y, right, shift): boolean`: false unless the Direction view is on
  and the gesture is shift-left, right or shift-right on track; track by `pick.ts#trackAt`, slot by `trackPick.ts#trackUnder`.
  - **main.ts#selectAt** (shift path) and a `contextmenu` handler for the plain select tool call it first.
  - **map/blueprintBox.ts#onUp:** a right press that never left `CLICK_PX` and a shift click call it before panning or `shiftAdd`.
- **map/trackHover.ts#trackFacts:** in the view, the gesture rows for the track under the pointer (strings reused).
- **Docs:** track-rules.md new row R65 (the agreed-way rule; code `ways.rs` `agreed_way`; check the test below);
  ui-map.md Direction bullet gains the clicks; ui-building.md's track picture line (right click on two-way); wiki.

## Readers, from a search (owner in bold)
- **`CHEVRON_STRIDE`** (oneWayMarks.ts:43): oneWayMarks.ts:67, :130, :136, :314, :360 (pushers), :557, :565; lineAhead.ts:11,
  :189, :201-203; networkMarks.ts:13, :19, :230, :277, :314-324, :396; networkTypes.ts:82, :277 (docs); trackStrokes.ts:686
  (calls `oneWayTrackChevrons`); renderer.ts:675, :1034-1035 (`setNetwork`). checks/t3094-oneway.mjs:97 reads only `size`.
- **`byLevel` / `bySpeed` / `byProfit`** (rendererParts.ts:137-140): main.ts:338-340; rendererDraw.ts:95 (the
  `StrokeCache.stale` key, strokeCache.ts:49), :110, :147-149, :156, :161, :207, :278, :382, :384, :388, :438; StartLogo.tsx:17. `BusPaintKind` (busLayer.ts:500): :492, :908, :915, :988, :1000, :1218-1231.
- **`trackColour`** (game/ui.ts:48): ui.ts:179, :322-324, :333; guide.ts:137; main.ts:338-340, :381, :623, :718 (direction
  counts as a non-line view: one-track picks pass the line, as Level); demandViews.ts:75, :109; trackHover.ts:214, :240, :249,
  :332; DemandSelector.tsx:161-166; BusInspector.tsx:156; LineInspector.tsx:604 (traffic-only compares, unchanged).
- **A track's way in the app** (sim `slot_ways` via `stateRowsParts.ts#edgeRow` :477-481, `edgeOwn` :485-488): `trackDir`
  oneTrack.ts:28, read at blueprintPick.ts:439, oneTrack.ts:83, trackHover.ts:356, trackSnap.ts:701, :753, :772, :783,
  TrackInspector.tsx:122; networkMarks.ts:162-168 (inline copy, goes).
- **A track's mark in the app** (sim `TrackRec::set` tracks.rs:128 via `set_way_tracks` snapshot.rs:395; single `edge_oneway`
  oneway.rs:11): TrackPicture.tsx:78, :81; blueprintPick.ts:462 (goes); networkMarks (new).
- **L2:** `oneWayPicked` / `oneWayTracks` / `reverse*` / `autoTracks` callers: TrackPicture.tsx:90, :92-93 only.
  `connector` loops: conns.rs `track_partner_inner` (:764), `carried_partner`; both unchanged.

## Deletes
- `DrawOptions.byLevel`, `bySpeed`, `byProfit` and busLayer's `BusPaintKind` (one `paint`).
- `trackDir`'s and `tracksForEdge`'s own way rules (`trackWay`); the four inline chevron group tests (`groupOf`).
- L2: `TrackPicture`'s `direct` and `canAuto` (moved); `oneWayPicked`'s `autoWay ?? 1` and `oneWayTracks`'
  `w === 3 ? 1 : w` defaults (the sim's `agreed_way` owns the pick); `setTracks` (dead).

## What the player will see
Under the demand buttons, the track display has a sixth choice, Direction. In it the track is plain grey and every track
gets chevrons: red heading east, blue west, purple north, yellow south, each chevron its own colour, so a curve turns
colour along the way. Two-way track gets grey marks pointing both ways. A track the game set (automatic) is paler than one
the player set. Chevrons show from zoom 13 on single track; double and wider track shows each track's chevrons once its tracks
are drawn apart (about zoom 16.5), as the track tool shows them today. The track hover there says automatic or set.
Other views look as before. After L2, in that view with no tool or the Select tool: right click flips a track; shift
click makes it two-way; on a two-way track either click turns it one way, the way the one-way track at its ends agrees
on; shift right click makes it automatic again. These change the track out to the junctions, as the track picture does,
with the same confirmations. Shift click there no longer adds to the pick. The track picture's right click works on
two-way rows too, and its shift click picks the same agreeing way.

## Edit time
- No whole-world scan inside a loop over stops, pairs or lines; no cache skipped. Chevrons stay per edge and are re-sampled
  only for edges whose row changed (`eb.rowsNew`, which a way or mark change makes via `edgeSame`).
- The full build (load, anchor move) now samples two-way track too: linear in track length, once, not per edit. The
  per-edit `addClearDirty` loop covers more cached edges. L1 asks the orchestrator for **1 edit_bench NYC run against
  master in the same run**; a figure at least twice master's goes to Anita.
- L2: `agreed_way` runs per click (one trace plus two nodes), never per preview.

## Derived state
None new. The per-edge chevron cache (`OneWayCache`, owner `buildOneWayTrack`) is today's, refreshed from the edge rows
(owner `edgeRow` / `edgeSame`); it now also carries `look`.

## Production files (paths from `trainworld/`)
- **L1:** app/src/game/ui.ts#DisplaySettings · app/src/ui/DemandSelector.tsx#TRACK_OPTIONS#TrackDisplay ·
  app/src/game/trackShare.ts#trackWay#trackIsSet · app/src/game/oneTrack.ts#trackDir ·
  app/src/map/rendererParts.ts#DrawOptions#TrackPaint · app/src/main.ts#overlay ·
  app/src/map/rendererDraw.ts#beginStrokes#strokeUniforms#strokeDraws#strokesPass#ghostPass#trackChevronStyle ·
  app/src/map/busLayer.ts#BusPaintKind#BusStyle#draw#segColours · app/src/ui/StartLogo.tsx#OPTIONS ·
  app/src/game/shadeTable.ts#ShadeColours#SHADES ·
  app/src/map/oneWayMarks.ts#CHEVRON_STRIDE#chevronLook#trainChevrons#OneWayTrack#sampleOneWayTracks#assignPeerClearance#oneWayTrackChevrons#edgeMarkAt#VS#FS#TrackChevronStyle#OneWayChevrons ·
  app/src/map/networkMarks.ts#OneWayCache#groupOf#buildOneWayTrack · app/src/map/lineAhead.ts#aheadChevrons ·
  app/src/map/trackHover.ts#trackFacts · app/src/map/oneWayMarks.test.ts#* (new) · app/src/i18n/messages/en.json ·
  app/src/i18n/context.json · docs/ui-map.md · wiki/read/tracks.md
- **L2:** sim/src/track/net/conns.rs#joined_ends · sim/src/track/ways.rs#agreed_way ·
  sim/src/track/wasm/oneway.rs#agreed_ways · sim/src/track/wasm/oneway_tests.rs#t6069_two_way_track_takes_its_neighbours_way ·
  app/src/workers/clockQueries.ts#agreedWays · app/src/workers/protocolEdits.ts#ClockQuery ·
  app/src/game/blueprintPick.ts#directTracks#canMakeAuto#oneWayPicked#oneWayTracks#setTracks ·
  app/src/ui/TrackPicture.tsx#TrackPicture · app/src/map/directionClicks.ts#* (new) · app/src/main.ts#selectAt ·
  app/src/map/blueprintBox.ts#onUp · app/src/map/trackHover.ts#trackFacts · docs/track-rules.md · docs/ui-map.md ·
  docs/ui-building.md · wiki/read/tracks.md
- Open trees (12-11): t6070 and t6111c touch none of these; t5900 (stale since 12-05) touches main.ts and game/ui.ts.

## Done command, tests, fixture, budget
- **L1** (budget "App logic", plus the edit_bench above):
  - `npm run check --prefix trainworld/app`
  - `npm run test:ts --prefix trainworld/app -- src/map/oneWayMarks.test.ts`: `chevronLook` gives east, north, west,
    south for chevrons between two `toLocal` points (proving local y runs south), 4 for two-way, the set bit; a two-way
    track's chevrons do not move a one-way chevron's `peerM` from what it gets without them, and a bundle's two-way
    chevrons do not move a single two-way chevron's.
  - 1 game run (`checks/play.mjs`) on `T-007-real-nyc.save`: Direction view at z17 over a double and a single; one screenshot;
    the chevron count by look from `window.tw.renderer.net.oneWayTrack` (the buffer; `OneWayChevrons.data` is private;
    needs every heading present and both pale and set);
    then Reverse direction on one track in the track picture and that track's chevrons change colour (the per-edge path).
    Stop rule: no chevrons in the shot or a "one-way chevrons" compile error in the console (the shader compiles optional).
  - `node trainworld/checks/boot-smoke.mjs --city nyc`; `node trainworld/checks/gates.mjs --change feature`
- **L2** (budget "App logic"; sim read only, so `test` without `--full`):
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, then `agent_cargo.py wasm`, typecheck, boot-smoke, gates.
  - Test `t6069_two_way_track_takes_its_neighbours_way` on `double_line()` (docs/test-scenes.md): make `main`'s slot 0
    two-way (`set_tracks_way`); reverse slot 0 on the pieces past both scissors (looked up with `piece_near`); `agreed_ways`
    gives the reversed way, not `default_way` (it read the neighbours). Reverse one of them back: the ends disagree and it
    gives the automatic way. On `single_off_double(None)`, the two-way `single` meets both of the double's tracks: the
    automatic way. If the trace does not stop at the scissors as described, stop and report the shape.
  - 1 game run: in the view, right click flips a one-way track, shift click makes it grey, shift click again returns the
    agreed way, shift right click turns it pale.
- **Estimate:** T-6127 (+288/-79) landed 56 min after launch; T-5834 (+346/-150) 48 min; T-6080's arrows landing ran far
  longer with reviews. L1 about +270/-60 with one game run: **70 min**. L2 about +280/-40 with a WASM build: **80 min**.
  Builder: Gemini Neon for both. `npm run test:ts` runs vite-node through the npm script, which Gemini may run
  (worker_allowlist.py `ts_test_form`, shared by Gemini and Claude); no bare `npx vite-node`.

## Player strings
- L1 new: `demandSelector.trackDirection` "Direction"; `demandSelector.trackDirectionTip` "Show track direction colors"
  (as "Show track level colors"); `trackHover.wayAuto` "Automatic direction"; `trackHover.waySet` "Direction set manually".
- L2 reused word for word in the view's track hover: "Right-click to flip direction", "Shift-click to turn two-way",
  "Shift-click to turn one-way", "Shift-right-click to make automatic" (`trackPicture.*`). No new notices.
- Changelog: L1 one item (Direction track display); L2 one item (set a track's direction with a click in it).

## Calls for Anita (neither blocks L1)
- The colour is on the chevrons and the track stays grey (her "one colour per track if hard" fallback was about curves;
  stroke colour per track is the expensive part). Fine, or should the track itself be coloured?
- Double track shows its two ways only from about zoom 16.5, where its tracks part. Should this view part them sooner?
- A big design (adds a control): the orchestrator files the ack.

VERDICT: simplest
