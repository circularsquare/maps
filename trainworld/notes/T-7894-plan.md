# T-7894: a platform is drawn clear of the next track

**Calls made mid-build (orchestrator, 12-26):** two parts were added after the first review and reviewed later: the crowd gray uses the drawn platform's middle (`mid`), and T-7907 rode along (`anchors_at_end` compares ground meters, without `* k`).

Written 2026-12-26 by the track lead, against master 8b2fe4116, all by reading; second version, after its check (`notes/T-7894-check.md`: the rule stands, the cost, the freshness and the app side are redone here). The five fixes of its second check (`notes/T-7894-check2.md`) are in, each read in the code; no further check, the build's review asks about them. One landing, Claude Opus, about 2.5 to 3 h. P2, wanted in 0.5.2, but **0.5.2 doesn't wait for it**: it is a drawing fault, and near the equator an old one. T-7895 needs no work (last section).

## Why

T-7878 settled the room a platform gets, and its plan promised "Where 6 m doesn't fit, the platform is drawn narrower". Nothing in it changed the drawing: that part was missed in the plan, not in the build.

- **The drawn width is a fixed one.** A plain station's box is 11.25 px each way at zoom 15 (`boxHalfPxAtBoxZoom`), about 9 m past the outer track's center in New York and about 12 m at the equator (degrees squeeze the map less there). A box over chosen tracks (`PlatformSpan`) reaches as far on each open side (`openReachPx`).
- **It never looks at the next track.** `spanForRun` holds back only a side with no platform. A side with one is open, up to and over the next track (T-6770, 2026-12-16: the two inner platforms of a four-track station had come out narrower than the outer ones).
- **A placed station doesn't know of a track on another piece.** Its row holds the offsets of its own piece's tracks (`station_slot_offs`). Nor does the hover (`preview_station_pick`), unless the pick covers both pieces.

So this isn't only the 8 to 9 m case. Near the equator an ordinary 10 m gap has the platform drawn over the next track too.

## The rule

**A platform is drawn at its full width, or up to the edge of the next track on its level where that is nearer: 2 m short of that track's center** (half of `TRACK_PITCH_M`). Tracks 8 m apart then show 4 m of platform, 9 m show 5 m, 10 m show 6 m, which is the strip the sim counts. The black rim is inside that.

- Same for hover, blueprint, built, and boxes drawn ahead of an edit: one function, `spanForRun`.
- **An island between two doubles, or two platforms facing in one gap**: each box ends at the edge of the other's track, so together they still cover the gap as one shape. Nothing sticks out. The tapering island of `wedge.rs` has its own shape and stays.
- A side without a platform keeps its rule, half the gap and 4 m at most, and now holds it beside a track on another piece too. Today an island station on one of two close doubles is drawn over the other double.
- Tracks nearer than 8 m (old saves, or a neighbor the station could not push): never narrower than a side without a platform has there.
- No track rule row changes: this is drawing. No new strings.

**What a player sees:** the platform stops where the next track begins. A four-track station's inner platforms are about 1 m narrower than the outer ones in New York, more near the equator, and none lies on a track.

## Ways looked at

- **The app cuts the box from the track rows it draws.** No sim change, but not less: `buildStations` patches only the stations an edit names (`stDirty`) and has no list of what track is near a station. It would need its own index of track by place in the network worker, and its own answer to "which stations stand beside track that changed or went". The sim has both, and `kept_check` to prove them.
- **One narrower width for every platform.** Needs no neighbor at all, but 8 m past the track takes a quarter off every station's width at the equator, where the line drawn through it then no longer fits at zoom 15.
- **Drawn under the neighbor's track, no rim over it.** The platform still shows on both sides of that track, and near the equator nearly up to its second one.
- **Only the next track of the same piece** (known to the app already, about 45 min). Fixes four-track stations and leaves the case that was seen. Not worth a landing of its own.

## The change

**Sim**
1. **A tight look, one function for placed and hover** (`net/stations.rs`), not `lanes_around`: `beside_at(e, mid, platform, off) -> [Option<f64>; 2]`.
   - Three points: the platform's middle and both its ends, over the pieces it runs across (`corridor_span_skip`, as `lanes_around_in` finds its own ends; a piece walked backward turns its heading round).
   - At each: `grid.in_box` 40 m around (16 m, plus half the widest piece), then each piece that is not one of those the platform runs across, on the same level (`LANE_LEVEL_M`), parallel there, no busway, **and really abreast**. `geom::project` stops at a piece's ends, so a track that ended short of the platform's end, or the next piece in line past a short tram stop, still gives a point. It counts only if that point lies within 1 m of square across: `|(px - x) cos th + (py - y) sin th| <= 1.0 * k`.
   - Each of its tracks lies at the piece's place across plus `off(piece, key, s)`, turned round where the piece runs the other way.
   - The nearest track left and right within 16 m of the station's outer track. **A side counts only if all three points have one**; the narrowest is the gap, so a track that forks off at one end doesn't pinch the box. The value is the next track's offset in `station_slot_offs`'s frame.
   - `station_beside(n)` is this for a placed station, **only where `anchor_of(n)` is some**, with `off` the drawn offset (`track_off_at`, station pushes in). A station standing at a track's end has no such place, and its own track would squeeze it: none, full width as today.
2. **Worked out once, in `node_flags`** (`wasm/kept.rs`, two more numbers), for rail stations only. `nf` holds `u32` with 0 for empty, but an offset has a sign and 0 is a real one: store whole centimeters as `i32` cast to `u32`, and **`i32::MIN` for none**. The same value fills `node_flags`' gone node, the `resize` in `flags_named` and the default in `flags_differ`; the getters turn it into NaN. `node_flags_of` reads what is kept (`nf`) in place of working it out again. A list getter beside the other per-flag ones (`station_fares` and so on) serves the app's full read, from `nf` too.
3. **Fresh after an edit beside it**: `spread_readers` (`net/spread/readers.rs`) already finds every station by old and new track, then keeps only those with faces and only the first node of a station. It also returns the stations it found as they are (`platform_len > 0`), so old stations without faces and the second node of a station on two pieces are named as well.

**App**
4. `beside?: [number | null, number | null]` on `ClockNode` and `TrackNode`: `nodeSets`, `patchNodeSets`, `groupFields`' neighbors, `nodeSame`, `nodeRow`, and `nodeOf` in `clockSnapshot.ts`.
5. **`spanForRun` (`map/stationGeometry.ts`)** gets the next track on each side: the next slot, else `beside`. An open side that has less than the full reach becomes a closed one with its rim at `max(min(4, gap / 2), gap - 2)`; a side without a platform, `min(4, gap / 2)`. A closed side is already drawn at its true ground width, so **no shader change**. The full reach in meters is `boxHalfPxAtBoxZoom` of the fixed style at `BOX_WIDTH_ZOOM` (`rendererDraw.ts:78`), turned into meters at the station's latitude, minus 2 m (half the pitch); one exported helper, a tram's 0.7 included.
6. `anchorSpans` / `stationSpans` / `oneBox` pass `beside` and the latitude on. A standard single or double gets a span only where a side is held back, else the plain box as today. `end`'s mirroring swaps the two sides of the result, as now.
7. **Platform strips** (`networkStations.ts`, `each`): `each || !!spans?.length`, since mode 4 measures from the box's middle, which moves. That is the branch of a station inside a piece. The last branch (`flags & 16`, a station at the end of a double) draws mode 4 too, but no box of such a station moves by this task: it has no `beside`, and a double with both tracks taken has no next slot. Confirm that by reading.
8. **The hover** (`pickSpans`): `preview_station_pick` gives only the hovered piece's own tracks unless the pick covers several pieces, so it has to send the next track as well. Two more numbers in its header (`STATION_PICK_HEADER` 3 to 5, `PICK_HDR`), NaN for none, from `beside_at` in `station_pick_with`. Its `off` is the offset after the placement: `pushed_at_excluding` plus the trial's pushes, the sum the rows there already do (`post_push`), made one small closure for both. Where the pick covers several pieces, the next slot answers inside and these two outside. The hover is asked for on every move, so it adds one tight look each.
   **If this takes over 40 lines or changes an old test beyond the header's width, leave it out and say so in the report**: the ghost is then full width and snaps narrower once placed.

**Left out, each drawn full width until the real box comes:** the open ground ghost and a planned move's box. Rare, and the placed station is right. A station standing at a track's end stays full width.

## Tests

- **App, `stationWidth.test.ts`**: a double with `beside` 9 m from its outer track: that side ends 7 m past the track, the other as wide as today; the same mirrored; with nothing within reach, no span at all. A four-track station with 10 m in the middle, at the equator: inner sides end 8 m past their tracks.
- **Expected results that change, approved here:** facing slot 2 on `[4, 0, -4]` (the side ends at -2 and is closed, as the bare one); the rows and the `oneBox` loop in the same file where a side beside another slot was expected open or at `SPAN_RIM_M`. **Row widths only:** `kept_tests.rs` (11 numbers a node become 13), `stateRowsParts.test.ts`'s mock, and tests that read the pick's header by number. `lane_preview_tests.rs` stays as it is, since `preview_slot_offs` does.
- **Sim**, in `t6769_station_edits_keep_or_take_the_room` (`spread_tests.rs`), no new test function: a double 9 m beside a station gives 9 m; deleted, the station is in `peek_flag_nodes` and has none; undone, 9 m again; the same for the second node of a station on two doubles. None from: a track forking off at one platform end; a track that ends 20 m short of a platform end; the next piece in line past a 30 m tram stop. In the same scene, `preview_station_pick` before the click gives the same two numbers as the placed station.
- **Kept**: `kept_check` clean after each of those.
- **Cost, before the app side is built:** on the big save, instructions of the load and of the edits in `edit-work.mjs`, tree against master. Expected: next to nothing on both. **Over 1% on either, stop and report.**
- **Game run, zoomed in to about 18.5, New York and Singapore**, laid as `scratch/try0226b/a.js` lays them: two doubles with 9 m between inner tracks and a side station on one, as hover, blueprint and built; an island on one of them; a four-track station with side platforms. Save the pictures; I look at them before Anita tests. If a picture is still wrong after a second try, stop and report.

**Stop and report** if: a shader has to change; an old test's result changes that isn't named here; it goes past 3 hours or 280 lines without tests. Then 0.5.2 goes without it.

## T-7895: the hover beside a double

No fault, so I'd close it. On open ground a station takes two clicks: the first sets one end of its platform ("Click to start a station here"), the second sets which way it runs. The red ghost in `01b-hover-click-differ.png` is what the second click would place, still pointing along the double, 9 m from it. Nothing was refused at the first click: point away from the track and it goes in (by reading, `map/stationFree.ts` `freeStart`, `freeGhost`). Saying no at the first click would refuse starts that are fine in another direction.

## Production files

- trainworld/sim/src/track/net/stations.rs#station_beside#beside_at
- trainworld/sim/src/track/net/spread/readers.rs#spread_readers
- trainworld/sim/src/track/wasm/kept.rs#node_flags#flags_named#flags_differ#whole#station_besides
- trainworld/sim/src/track/wasm/across.rs#station_pick_with
- trainworld/sim/src/track/wasm/stations.rs#STATION_PICK_HEADER#preview_station_pick
- trainworld/sim/src/track/wasm/touched.rs#node_flags_of#station_besides
- trainworld/sim/src/track/wasm/spread_tests.rs#t6769_station_edits_keep_or_take_the_room
- trainworld/sim/src/track/wasm/kept_tests.rs#*
- trainworld/app/src/map/stationGeometry.ts#spanForRun#platformSpans#fullReachM
- trainworld/app/src/map/trackStrokes.ts#anchorSpans#stationSpans#oneBox#OneRow
- trainworld/app/src/map/networkStations.ts#buildStations
- trainworld/app/src/map/stationTool.ts#pickSpans#placedBox
- trainworld/app/src/map/stationAhead.ts#drawnBox
- trainworld/app/src/map/stationWidth.test.ts#*
- trainworld/app/src/workers/stateRowsParts.ts#nodeRow#nodeSame#nodeSets#patchNodeSets#groupFields
- trainworld/app/src/workers/stateRowsParts.test.ts#*
- trainworld/app/src/workers/protocolState.ts#ClockNode
- trainworld/app/src/workers/clockSnapshot.ts#nodeOf
- trainworld/app/src/workers/infoRows.ts#STATION_PICK_HEADER#PICK_HDR
- trainworld/app/src/game/types.ts#TrackNode
- trainworld/docs/ui-map.md
