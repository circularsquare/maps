# T-7894: a platform is drawn clear of the next track

Written 2026-12-26 by the track lead, against master 8b2fe4116, all by reading. One landing, Claude Opus, about 2 h. P2, for 0.5.2 with T-7878. T-7895 needs no work (last section).

## Why

T-7878 settled the room a platform gets, and its plan promised "Where 6 m doesn't fit, the platform is drawn narrower". Nothing in it changed the drawing: that part was missed in the plan, not in the build.

- **The drawn width is a fixed one.** A plain station's box is 11.25 px each way at zoom 15 (`boxHalfPxAtBoxZoom`), about 9 m past the outer track's center in New York and about 12 m at the equator (degrees squeeze the map less there). A box over chosen tracks (`PlatformSpan`) reaches as far on each open side (`openReachPx`).
- **It never looks at the next track.** `spanForRun` holds back only a side with no platform. A side with one is open, up to and over the next track (T-6770, 2026-12-16: the two inner platforms of a four-track station had come out narrower than the outer ones).
- **A placed station doesn't know of a track on another piece.** Its row holds the offsets of its own piece's tracks (`station_slot_offs`). The hover's rows do hold the neighbors (`preview_station_pick`).

So this isn't only the 8 to 9 m case. Near the equator an ordinary 10 m gap has the platform drawn over the next track too.

## The rule

**A platform is drawn at its full width, or up to the edge of the next track on its level where that is nearer: 2 m short of that track's center** (half of `TRACK_PITCH_M`). Tracks 8 m apart then show 4 m of platform, 9 m show 5 m, 10 m show 6 m, which is the strip the sim counts. The black rim is inside that.

- Same for hover, blueprint, built, a move's plan, and boxes drawn ahead of an edit: one function, `spanForRun`.
- **An island between two doubles, or two platforms facing in one gap**: each box ends at the edge of the other's track, so together they still cover the gap as one shape. Nothing sticks out. The tapering island of `wedge.rs` has its own shape and stays.
- A side without a platform stays as it is: half the gap, 4 m at most.
- Tracks nearer than 8 m (old saves, or a neighbor the station could not push): never narrower than a side without a platform has there.
- No track rule row changes: this is drawing. No new strings.

**What a player sees:** the platform stops where the next track begins. A four-track station's inner platforms are about 1 m narrower than the outer ones in New York, more near the equator, and none lies on a track.

## The change

**Sim**
1. `Network::station_beside(n) -> [f64; 2]`: the drawn offset, in `station_slot_offs`'s frame, of the nearest track past the piece's own on the left and right; NaN for none. From `slot_place` and `lanes_around` over the platform's length (level, parallel, no busway, as everywhere), including the nearest track past the run (`lanes_around`'s second value). As drawn, station pushes included: the sum the hover's rows already do in `wasm/across.rs` (`slot_offs_at` minus the base), moved to one helper both use. Where the neighbor comes nearer along the platform, the narrowest place counts.
2. It travels with the node flags: `node_flags` (`wasm/kept.rs`) and `node_flags_of`, rounded to 1 cm. **That is what keeps it fresh.** A neighbor drawn, moved or deleted changes nothing in the station's own row, but `Kept::sync` already names the stations beside old and new track (`spread_readers`), and `flag_nodes` sends the rows whose flags moved. Only stations on rails ask; every other node costs nothing. The full read fills the same field (`nodeSets`).
3. The hover: two numbers in `preview_station_pick`'s header (`PICK_HDR`) for the track past its rows, since the rows leave out track of another family (a tram beside a train). The open ground ghost (`preview_slot_offs`) and `move_plan.rs`'s rows get the same two.

**App**
4. `ClockNode.beside?: [number, number]` next to `slotOffs`.
5. `spanForRun` (`map/stationGeometry.ts`) takes the next track on each side: the next slot, else `beside`. With an open side whose next track leaves less than the full reach, the side becomes a closed one with its rim at `max(min(4, gap / 2), gap - 2)`. A closed side is already drawn at its true ground width in the shader and its twin, so **no shader change**. The full reach in meters comes from `boxHalfPxAtBoxZoom` at the station's latitude, one helper beside `openReachPx` (a tram's 0.7 included).
6. `anchorSpans`: a standard single or double (`standardLayout`) gets a span where a side is held back, else the plain box as today. `mirrorSpan`'s callers swap `beside` with it.
7. Everything else reads the span: crowds, picking, selection outline, buildings kept clear. Check by reading that none takes the plain width for a station that now has a span.

## Tests

- **App, `stationWidth.test.ts`**: a double with `beside` 9 m from its outer track: that side ends 7 m past the track, the other side as wide as today; the same mirrored; with 30 m, no span at all. A four-track station with 10 m in the middle: inner sides end 8 m past their tracks at the equator. **Expected results that change, approved here:** facing slot 2 on `[4, 0, -4]` (`open === 3` becomes 1, the side ending at -2, as the bare one), and the two pushed-apart rows where the inner side was as wide as the outer.
- **Sim**: into `t6769_station_edits_keep_or_take_the_room` (`spread_tests.rs`), no new test function: `station_beside` with a double 9 m away; after that double is deleted, the station is among `peek_flag_nodes` and has NaN; drawn back, 9 m again.
- **Kept**: `kept_check` stays clean.
- **Cost**: `edit-work.mjs --saves typical`, then `--saves big`; station rows sent per edit before and after. Loading: the count of `lanes_around` calls is one per rail station.
- **Game run, zoomed in to about 18.5, New York and Singapore:** two doubles with 9 m between inner tracks, a side station on one: hover, blueprint, built. Then an island between them, and a four-track station with side platforms. Save the pictures; I look at them before Anita tests.

**Stop and report** if: a shader has to change; an edit on the big save sends many more station rows than before; an old test's result changes that isn't named here.

**Known limit:** a track that runs beside only part of the platform isn't counted by `lanes_around`, so the box can still lie on it there, as today.

## T-7895: the hover beside a double

No fault, so I'd close it. On open ground a station takes two clicks: the first sets one end of its platform ("Click to start a station here"), the second sets which way it runs. The red ghost in `01b-hover-click-differ.png` is what the second click would place, still pointing along the double, 9 m from it. Nothing was refused at the first click: point away from the track and it goes in (by reading, `map/stationFree.ts` `freeStart`, `freeGhost`). Saying no at the first click would refuse starts that are fine in another direction.

## Production files

- trainworld/sim/src/track/net/stations.rs#station_beside
- trainworld/sim/src/track/wasm/across.rs#station_pick_with#lane_window
- trainworld/sim/src/track/wasm/kept.rs#node_flags#flags_named
- trainworld/sim/src/track/wasm/touched.rs#node_flags_of
- trainworld/sim/src/track/wasm/stations.rs#preview_station_pick#preview_free_station
- trainworld/sim/src/track/wasm/move_plan.rs#move_plan_rows
- trainworld/sim/src/track/wasm/spread_tests.rs#t6769_station_edits_keep_or_take_the_room
- trainworld/app/src/map/stationGeometry.ts#spanForRun#platformSpans#openReachPx
- trainworld/app/src/map/trackStrokes.ts#anchorSpans#stationSpans#oneBox
- trainworld/app/src/map/stationTool.ts#pickSpans#placedBox
- trainworld/app/src/map/stationFree.ts#piece
- trainworld/app/src/map/stationAhead.ts#drawnBox
- trainworld/app/src/map/movePlan.ts#buildMovePlanDraw
- trainworld/app/src/map/networkStations.ts#buildStations
- trainworld/app/src/map/stationWidth.test.ts#*
- trainworld/app/src/workers/stateRowsParts.ts#nodeRow#nodeSame#nodeSets#patchNodeSets#groupFields
- trainworld/app/src/workers/infoRows.ts#PICK_HDR
- trainworld/app/src/workers/protocolState.ts#ClockNode
- trainworld/docs/ui-map.md
