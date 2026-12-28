# T-7999: maglev (landing 12)

**Call made mid-build, 12-28 06:33 (orchestrator, to t7999):** Very good first round. Fix, all four of Neon's findings (artifacts/trainworld/review/t7999-T-7999-code-written-20261228062831160458-neon.md): 1 aims.rs, the speed bound comes from the join groups of 'to', the highest of them, never from from[0]; 2 LineMoney.tsx labels a maglev line's fare 'High speed 1.50x': give it its own option in all languages; 3 Blueprint.tsx's cost hover says 'High-speed track x 4.5' for maglev: name the track's own kind; 4 take out the changelog item t7999-1 (the plan: none for maglev now), t7999-2 stays. The look (plan, commit 5b4fd11e6 on master, read it there): each edge is at least one full device pixel in the track's own color; in rendererShaders.ts v_wire_hw for maglev = min(0.35 * width, 0.5 * width - 1 px); where that leaves under 1 px of middle, no middle, the track is solid; same in light and dark. New picture the same way, with zooms 14 to 18 and bare high speed right beside maglev, saved as C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7999/maglev2.png. Look for cousins of 2 and 3 once: any other place that takes 'not regular' or priceScale or a multiplier to mean high speed; list what you find. Then the plan's remaining checks (end to end in the game: draw, construct, run at 600, save, load; edit-work typical and big), rebase over master, hash. The two full suites run in the cloud, so no test --full. Report ends Fate: done.

**Call made mid-build, 12-28 07:14 (orchestrator, to t7999):** One more round, the look only. New modes judged maglev2.png: a bare maglev track still reads as regular track. The plan has the new rule (notes/T-7999-plan.md on master, commit cb7344f68, 'Where the two tracks stand apart, they are the two edges'); the mock-up is C:/Users/anita/AppData/Local/Temp/claude/s/077019123159/scratchpad/mockcmp.png, left half (35%), high speed above and maglev below. (1) Where the pair is drawn as two tracks, fill the space between them, edge to edge and never wider than the pair, with the track's own color at 35% over the ground, through the stripe high speed already draws there (lm == 1, striped), wide instead of thin: one rule with a width and an opacity per kind, no second path beside it. Crossovers over it as over high speed's. (2) Where the pair is one stroke (zoom 14 and 15) the hollow middle stays. Zoom 15 came out solid though about 1.5 px of middle should fit by the formula: find out why and say it; solid is fine there if it really doesn't fit. (3) A line over it: no change. rendererShaders.ts stays under its size limit; if it doesn't fit, move a whole piece out rather than squeezing lines. Look at a pair whose tracks spread apart or join another, a curve, a tunnel and a viaduct, blueprint maglev, and where a pair becomes a single track: the fill must not hang out or show seams (your mock-up tool had ground seams; the game shouldn't). Pictures: scratch/t7999/maglev3.png, the same sheet as maglev2.png, and maglev3-shapes.png with those cases, light and dark. High speed and all other kinds the same pixels as before. Neon's second look at the rest of the code is running: its findings, if any, reach you as an answer. Typecheck, gates, rebase over master, hash. Fate: done.

**Call made mid-build, 12-28 07:14 (orchestrator, to t7999):** Neon's second look passed (review/t7999-T-7999-second-look-neon.md). Two small things from it for this round. (1) trackPrice.ts shows regular track's wear (0.5) in the upkeep hover on maglev track instead of maglev's 0.1: read it from the table the sim charges by, check high speed and rubber-tired there too, and say what each hover shows. If the sim itself charges 0.5 for maglev, that is the fault: say so. (2) At 3 to 4 device pixels of width the middle's edge is softened over 1.5 px, so it is faint: this is probably why zoom 15 looks solid. Fix it if it is a plain change in that one shader line without touching rubber-tired; else leave it solid there.

**Call made mid-build, 12-28 07:29 (orchestrator, answering t7999's question 1):** Agreed: the fill goes exactly where high speed's middle stripe goes, on real pairs only, and ends flush where the tracks become independent (wider than 4 m, at platforms). No new geometry, nothing bridged across platforms. Show one station and one spread in maglev3-shapes.png beside high speed's, so the ends can be judged. Zoom 15: 0.08 px between the rails leaves no room, so solid is right there; say that in the note. Question: "T-7999 look: networkEdges.isApart and pairLane draw station pushes and pairs wider than 4 m as independent single strokes, with no paired lm 1 gap (so no high-speed stripe BETWEEN them). I propose keeping that rule: fill only actual paired strokes, ending flush as they become independent, no bridge across platforms. The alternative requires new geometry outside the shared stripe path. Agree? Zoom 15 is already parted in NYC (2.21 px spacing vs 2.13 px rail), leaving 0.08 px."

**Call made mid-build, 12-28 07:39 (orchestrator, answering t7999's question 2):** Keep it as shown: the band between the line's strokes is good, it says what track is under the line. Both sheets are looked at and accepted. One gap: 'Double to single' in maglev3-shapes.png shows only the double part, the change to one track is outside the picture; take that one again with the change in the middle (if the fill hangs past it, that is a fault to fix). Then the wear hover, typecheck, gates, rebase, hash, Fate: done. Question: "T-7999 maglev3.png is ready. Pixel comparison to maglev2: service strokes unchanged, but zoom 18 leaves 7 pixels of exposed track between the red service strokes where the new 35% middle shows through, as with a bare high speed stripe. I understand “A line over it: no change” as keeping the line strokes themselves unchanged as now. Hiding the track in this gap would need line coverage information outside the stripe shader. Keep it as shown?"

**Order, changed 12-27: after T-7795** (the switch goes, notes/T-7795-plan.md). There is one set of rules and one table, on 8800's ordinary page.

Written 12-27 by reading master dd9c3bbe2; nothing was run. Checked 12-27 (notes/T-7999-check.md): the simplest model; its fixes are folded in. Folds in T-2201. **After T-7998 and T-7997**, whose rows and columns it copies.

**Read again 12-28 on master e3a608b04; this wins where the text below differs.**
- **After the cable car's drawing** (notes/T-7883-draw-plan.md) as well: it adds a look in the same map files. That landing makes the two functions for the places that read the tram bit alone (`lookWidth`, `lineLook`). `lookWidth` answers right for maglev (full width). **`lineLook` doesn't** (seen on master a9364c9d2, 12-28): it passes on the tram bit, which is in maglev's look too, so a line over maglev would be drawn as a tram's until the clock answers. Let it compare the whole look: the cable's look for a cable, the tram bit for `F_TRAM` and `BUSWAY_LOOK`, else nothing. Their test (strokeWidth.test.ts near 676) gets maglev's row, width 1 and 0 for a line.
- **Names that changed since**: `MODE_OF_TYPE` is `LINE_TYPE_OF` (trainTypes.ts), and the mode list is `TRANSIT_TYPES`. `MODE_BIT` is 128; the cable car's own mode comes after and takes 256.
- **The fourth bit is needed**: the cable car took 7, so maglev is 8. encode.rs writes `(kind & 7) << 5 | (kind >> 3 & 1) << 11`; decode.rs reads both parts from a new body level, 19 (18 is `RAMPS_BODY_LEVEL`), and its check of bits 10 and 11 allows 11 from there; `sim/save-levels/T-7999.level`; pipeline/readsave.py twice: its `MAX_BODY_LEVEL` becomes a named constant for 19, as `RAMPS_BODY_LEVEL` is (a test holds it to the simulation's), and line 158's `kind` adds `((flags >> 11) & 1) << 3` from level 19 on, or it reads maglev as ordinary track. Checked 12-28 (notes/T-7999-check2.md): old saves load unchanged, older games refuse new ones. So save.rs, encode.rs, decode.rs are in. Train type 11, family 6, join group 5, fleet 11.
- **New columns** since: a track row's `ring` and `water_span_m` come from `..REGULAR`; the train row has `holds_track: true` and `min_gap_s: 0`.
- **T-8009 did part of it**: the target speed has no upper limit any more. The rows below for `DESIGN_SPEEDS` in params.rs, for ui.ts and for ToolBar.tsx fall away. Add nothing to `DESIGN_SPEEDS` in params.rs: only the flyover's 320 is still read from its end. A kind's own top speed is already where the target speed starts.
- One table and one run of the tests, after T-7795. The Lines tab's list of types (T-8068) takes maglev by itself, from its mode row.

**The rule:** maglev is one more row in each table rubber-tyred metro is in, and a kind's top speed is read from its row. Every place that stops at 320 km/h today gets the kind's own speed. No code asks "is it maglev" but the map's look and the fare's name.

No new track rule: R109 (any other kind of track joins only its own kind). No kind that exists today changes.

Hers (12-24): 600 km/h ("highly visible number"); 90 s stops; "i think the curvature being super restrictive / require super straight is probably fine?"; "start it really bad / really expensive and buff it later maybe"; running cost at world prices in every country ("special casing maglev is a bit awkward but sure"); a slightly dark periwinkle. Every number not marked hers below is my guess, and the comments beside them say so: the params.rs rows, `MAGLEV_CAR_PRICE` and `MAGLEV_FARE`.

## What a player gets

A Maglev track type and station kind after Rubber-tired metro. Trains reach 600 km/h. Track costs three times high speed's and needs curves of 25.3 km radius for full speed (7.2 km for 320). A stop costs a train about 5 minutes, so stops 100 km apart average about 400 km/h and stops 5 km apart 78. At most 10 trains an hour each way (348 s apart, by the spacing rule every kind follows).

## Rows

1. **Track**, `TrackKind::Maglev`, the next free number. The save has 3 bits for it: 6 and 7 are free, rubber-tyred takes 6. If the cable car (T-7883) has landed too, both are gone and this task adds the fourth bit, as written in notes/T-7883-track-design.md, "The kind's number": encode.rs:326 writes `(kind & 7) << 5 | (kind >> 3 & 1) << 11` (unmasked, 8 would overwrite bit 8, `joined`), `BODY_LEVEL` in save.rs goes up by one so an older build refuses the save as newer, and decode.rs:610 allows bit 11 from that level. Same row in both tables:

   | Field | Value | |
   |---|---|---|
   | family, join_group | 6, 5 | the next free ones after rubber-tyred (4, 3) and the cable car (5, 4). With T-7883 in, the track kind is 8 and the fleet 11, and `of_line` gets `6 => Maglev`; if T-7883 stopped, one less each |
   | v_cap_kmh | 600 | hers |
   | min_radius | 100 m | about 38 km/h |
   | level_mult | ground 2.25; +1 2.667, then +0.5 a level; below ground 4.5 times regular's | US$168.75M a km at ground and $337.5M at -1, three times high speed's; $200M at +1 |
   | terrain, water, price_scale | 4.5 | three times high speed's |
   | upkeep, upkeep_cut | 3.0, and T-7997's 200 | $85k a km a day at ground |
   | ramp_floor, ramp_aim | 120 m, 160 m | as trains (5%); a ramp for 600 km/h is 750 m a level |
   | platform | 40 to 320 | 16 cars |
   | stations, section, conflict | regular's (`..REGULAR`) | |
   | quote_rows | the next two free codes | |

2. **Train**, `TrainType::Maglev`, last in `ALL` and the table: 600 km/h, accel 1.4, dwell 90, turnaround the default, `riders_scale` 0.625 (100 a car, 150 full), 16 cars, `new_cars: None`, $10 a train-km and $5 a car-km, wear 0.1 ($10 a train-km in game money), the next free fleet, `pull` as the trains have it. `of_line` gets `6 => Maglev` (`5` if T-7883 isn't in). Not in `PICKS`.
3. **Pool**: $10M a car (`MAGLEV_CAR_PRICE`), `fleetMaglev` at the end of `FLEET_FIELDS`, `maglevCars` in game/fleets.ts after `rubberCars`. An absent field reads as zero.
4. **App lists**: every list in T-7998-plan.md's step 4 and its fixes, one row each (`maglev`, a mode of its own as T-7998's is: `MODES` after rubber-tyred, `gear: false`, `MODE_BIT` 128, `MODE_OF_TYPE`, `TRANSIT_COLOURS` `#7481d6` (if T-8068 and T-8070 are in first, also a row in the list of exact kinds they add; near-identical colors in the share bars are fine, hers 12-27); `snaps: "rail"`, `real: null`; saved platform `maglevPlatform`, start 200 m; colour `#7481d6`, hers). It takes high speed's default headways (`headwayKind`), so nothing new is saved.

Icon (the sheet's): `<path d="M1.5 9.3h9.6c2 0 3.4-.7 3.4-1.7 0-1.4-3-3.9-6.8-4.3H1.5zM9 3.6l1.6 2.6h2.8M2.5 11.6h2.2M6.9 11.6h2.2M11.3 11.6h2.2M1.5 14h13"/>`

## Running cost at world prices

A column on the train row, `run_world_prices` (true for maglev alone), generated into trackSpecs.ts. Three places work out a line's running cost factor today: `regionLines` (clockMoney.ts), `lineRunFactor` (regionMoney.ts), `coverLine` (pointsRules.ts). They get one function in income.ts, `lineRunFactorOf(type, shares, countryOf)`: 1 where the column is set, else `runFactorOf`. `lineRunFactor(num)` finds the line's type in `world.value`, so its callers don't change. Upkeep, wear included, still follows the country. The "running costs here" line in the line panel (LineInspector.tsx:427) goes by itself, since it shows only when the factor isn't 1.

## Fare

1.5 times the distance fare. `KIND_FARE_KEYS` gets `maglev`, with `MAGLEV_FARE = 1.5`, and `lineFareMul` a branch. High speed's flag `fast` goes to the trip workers on each line (clockDemand.ts, demandPack.ts, protocolDemand.ts, demandCache.ts): a second flag beside it would have to stay in step, so the flag becomes the fare key itself (`railFare?: "hsr" | "maglev"`). The key of saved trip figures (demandCache.ts:158) writes `fast: true` today and keeps writing exactly that for high speed, with `railFare` added for maglev alone, so a published game's saved figures still stand in while the trips are worked out. `DEMAND_KEY` changes with this code as with any release that touches it. The Fares row is `HsrFareRow` with the key as a prop, shown only when a maglev line exists.

## Everything that stops at 320 km/h

Must change:

| Place | Today | Becomes |
|---|---|---|
| params.rs `DESIGN_SPEEDS`, read by `design_kmh` (wasm/stroke.rs) and `set_flyover_speed` (wasm/draw.rs) | last value 320 is the most either takes | 600 at the end. The page still offers 320 off maglev |
| net/aims.rs `HopBounds::new`, `v_top` | the fastest track laid anywhere sets how soon every line's route search may stop | the fastest in the search's own `join_group`, since tracks of two groups never meet (R109). **Without this one piece of maglev makes every other line's search up to 3.75 times weaker** |
| ui.ts `DESIGN_SPEEDS`, `DESIGN_MAX`, `clampDesign` | steps to 320 | steps 400, 500 and 600 at the end; the most is the larger of 320 and the picked kind's top speed. With any other kind picked the dial still ends at 320. The saved speed is clamped after the saved track type is known |
| ToolBar.tsx `stepSpeed`, `SpeedStepper` | shared by the target speed and the flyover speed | both take the most as an argument: 320 for the flyover speed always |
| wasm/bridges.rs `stored_ramp` | a 200 m ramp off high-speed track is saved as 0, "no speed limit", harmless while the track itself stops at 160 | saved as 0 only where the kind's top speed is 160 or less. **Without this a maglev train takes a 200 m ramp at 600** |
| wasm/stroke.rs `edit_cap` | a moved corner is laid for the tool's speed unless exactly one of the two is high speed | the tool's speed when the tool lays this kind (the two tram kinds count as one), else the kind's own top speed. **Without this, moving a maglev corner with the train tool out lays it for 160**. The tool's kind isn't sent with a reshape today, so the simulation's `route_kind` is whatever was drawn last: `reshapeFor` gets it (`track`, set by `set_route_kind`), from edgeEdit.ts, nodeDrag.ts and tools.ts through protocolEdits.ts, clockClient.ts and clock.worker.ts, for the preview and the edit alike |
| params.rs `trace_radii` | other kinds stop at the 160 km/h radius | not used for maglev until real lines are (landing 16): leave, one line in the report |
| trackTagRows.ts `curveLabelled` | a wide curve is labelled between 160 and 320 km/h | up to the top speed of the track in hand (the fastest kind among dragged pieces), 320 at least. It is passed to `curveLabels` and `legCurveLabels` by blueprintBox.ts:152, edgeEdit.ts:224, nodeDrag.ts:249 and toolMarks.ts:196 |
| palette.ts `SPEED_STOPS` | colours end at 320, purple | one more stop, 600, `#d6409a` (pink). Colours up to 320 don't move |
| Speedometer.tsx `TOP` | the dial ends at the last colour's speed | the dial ends at 320, and at 600 for a train whose own top speed (`topKmh`, passed by TrainInspector.tsx) is over 320; the rim's colours and the round end cap (line 96) stop at the same speed. **Otherwise every published dial changes** |

`edit_cap`'s general rule goes into published play too (the orchestrator, 12-27): it is the fault T-4701 fixed for high speed. A corner added to regular track with the tram tool out is laid for 75 km/h today, and will be laid for 160. The other way round, one added to tram track or a busway with a train tool out is laid for the train tool's speed today, and will be laid for its own. Moved corners already keep the radius they had. It gets a changelog item (below).

Looked at, fine as it is: `trace_kind`, train spacing (70 s + speed / 0.6), braking, the pull bands (one band over 200 km/h), stored ramps (750 fits), piece and line speed limits (they read the kind's top), curve radii (no upper limit), `curve_speed` and `V_TOP` in geom.rs (used for crossovers, which have a lower speed limit of their own), the street snap's turn cost (already limited), the 300 km/h achievement, and the trip model, which takes minutes and fares. `V_HSR` is used by tests alone.

Places that ask "is it high speed" and give maglev the right answer by not matching: `node_price_kind`, `node_hsr`, `set_edges_kind`, passing.rs, crossings.rs.

## The look: hollow, two thin edges

Hers, 12-24: "ok looks fine to me" (artifacts/trainworld/scratch/t7581/map-looks.png), and never wider than regular track.

- Regular width in the track's own colour, with a middle of 0.7 of the stroke in the colour high speed's middle has. It is drawn on the path T-7998 made for its dark middle (one down the stroke while the pair is closed, one down each track once they part), with another width and colour. High speed's middle is far narrower, so the two are told apart; compare them side by side.
- **The edges never get thinner than one full pixel** (12-28, from the first picture: at zoom 18 a track is about 4 px wide, 0.15 of it blends away and light bare maglev nearly vanishes). The middle's half width is the smaller of 0.35 of the stroke and half the stroke minus 1 px. Where that leaves less than 1 px of middle, none is drawn and the track is solid. The edges are the track's own color, as regular track's. Light and dark alike.
- **Where the two tracks stand apart, they are the two edges** (12-28, from the second picture: a single bare track is about 3 px wide, so nothing hollow fits in it and maglev came out as regular track). The space between them is filled from track to track with the track's own color at 35%, over the ground. It shows wherever high speed's bare middle line shows (the `lm == 1` stripe, `striped`), wide instead of thin, crossovers over it as over that. Never wider than the pair. The hollow middle above stays for the zooms where the pair is one stroke. A single maglev track is drawn hollow only where that fits.
- With a line over it, maglev looks as regular track does: meant so, as for monorail and rubber-tired.
- `F_MAGLEV = F_HSR | F_TRAM`. Both free combinations hold the tram bit, so the three places that read that bit alone must read the whole look (`F_TRAM` or `BUSWAY_LOOK`): lineAhead.ts:150 (a line over maglev would be drawn as a tram until the clock answers), pick.ts:216 (a click would find it at a tram's width) and drawnJoins.ts:84 (its joins would be a tram's width). One helper for the three; busways keep today's. The shader and visibility.ts already compare the whole look.
- strokeWidth.test.ts: its list of names needs the new flag.
- **One picture of the looks together**, for the planning session (T-7581) to judge and show Anita: regular, high speed, monorail, rubber-tyred and maglev, bare and with a line over them, close in, at ordinary zoom and at zoom 15, light and dark. Rubber-tyred's faint dark middle is settled and stays (Anita, 12-27: "tbh it doesnt have to look that different. cuz in practice it like has most of the same properties as normal metros so its whatever."); the picture is for maglev against high speed and the rest.

## Traps

- The texts that fall back silently: `lineInspector.sub`, `lineInspector.brokenSub`, `trackInspector.kind`, `trackInspector.name`, `moneyTab.fleetName`, in all 16 message files.
- Expected lists that grow by one, as in T-7998; `kind_tests` in params.rs gets the row. No other expected result may change, `edit_cap`'s case aside.
- `trackSpecs.ts` is generated: the ignored test writes it.
- A curve for 600 km/h needs over 25 km of room. Drawn shorter, the track is laid at the speed that fits, as high speed's is. That is the design, not a fault.

## Strings for Anita's review

All new:
- Track type and its icon's name: `Maglev`
- Station kind: `Maglev station`
- Price hover: `{level}, maglev track`
- Blueprint row: `{distance} maglev track, {level}`
- Refusal: `Maglev track can only join other maglev track.`
- Vehicles list: `Maglev cars`; its hover: `A maglev car costs {price}. Running costs {rule}. Maglev lines use only these.`
- The mode's name: `Maglev`; its button's hover in the Show row: `Hide maglevs`, `Show maglevs`; in a station's timetable `{station} has 12 scheduled maglevs today` (`stationInspector.scheduledMode`, which falls back to "ferries")
- Under a line's name: `maglev`; a track view's title and line: `Maglev track`, `maglev track`
- Fares row: `Maglev`; its hover: `Multiplies only the distance fare above the base for rides on maglev lines.`; its label for screen readers: `maglev fare`

Changelog: none now for maglev; the new modes get their items with 0.6. One fix, in the area track: `corners added to train track with the tram tool selected are no longer laid for tram speeds`

## Production files

- `trainworld/sim/src/track/params.rs#*`
- `trainworld/sim/src/track/save.rs#*`
- `trainworld/sim/src/track/save/encode.rs#*`
- `trainworld/sim/src/track/save/decode.rs#*`
- `trainworld/pipeline/readsave.py#*`
- `trainworld/sim/save-levels/T-7999.level`
- `trainworld/sim/src/track/net/aims.rs#new#table`
- `trainworld/sim/src/track/wasm/stroke.rs#edit_cap#design_kmh`
- `trainworld/sim/src/track/wasm/edits.rs#*`
- `trainworld/sim/src/track/wasm/draw.rs#set_flyover_speed`
- `trainworld/sim/src/track/wasm/bridges.rs#stored_ramp`
- `trainworld/sim/src/track/wasm/money.rs#FleetRow`
- `trainworld/sim/src/track/wasm/tests/fleet_tests.rs#*`
- `trainworld/sim/src/track/wasm/ramp_speed_tests.rs#*`
- `trainworld/sim/src/app_tables.rs#*`
- `trainworld/app/src/game/trackSpecs.ts#*`
- `trainworld/app/src/game/trackKinds.ts#*`
- `trainworld/app/src/game/ui.ts#*`
- `trainworld/app/src/game/modes.ts#*`
- `trainworld/app/src/game/transitModes.ts#*`
- `trainworld/app/src/game/palette.ts#*`
- `trainworld/app/src/game/fleets.ts#*`
- `trainworld/app/src/game/issues.ts#*`
- `trainworld/app/src/game/trainTypes.ts#*`
- `trainworld/app/src/game/income.ts#*`
- `trainworld/app/src/game/regionMoney.ts#lineRunFactor`
- `trainworld/app/src/game/pointsRules.ts#coverLine`
- `trainworld/app/src/game/fareCurve.ts#*`
- `trainworld/app/src/game/moneyRules.ts#*`
- `trainworld/app/src/game/trackKinds.test.ts#*`
- `trainworld/app/src/game/stationKinds.test.ts#*`
- `trainworld/app/src/game/fleets.test.ts#*`
- `trainworld/app/src/workers/clockMoney.ts#regionLines`
- `trainworld/app/src/workers/clockDemand.ts#*`
- `trainworld/app/src/workers/demandPack.ts#*`
- `trainworld/app/src/workers/demandCache.ts#*`
- `trainworld/app/src/workers/demandClientCores.ts#*`
- `trainworld/app/src/workers/protocolDemand.ts#*`
- `trainworld/app/src/workers/demandProtocol.ts#*`
- `trainworld/app/src/workers/saveFile.ts#FLEET_FIELDS`
- `trainworld/app/src/workers/clockEdits.ts#reshapeFor`
- `trainworld/app/src/workers/clock.worker.ts#*`
- `trainworld/app/src/workers/clockClient.ts#*`
- `trainworld/app/src/workers/protocolEdits.ts#*`
- `trainworld/app/src/map/visibility.ts#*`
- `trainworld/app/src/map/networkTypes.ts#*`
- `trainworld/app/src/map/trackStrokes.ts#strokeLooks`
- `trainworld/app/src/map/rendererShaders.ts#*`
- `trainworld/app/src/map/lineAhead.ts#*`
- `trainworld/app/src/map/pick.ts#*`
- `trainworld/app/src/map/drawnJoins.ts#*`
- `trainworld/app/src/map/trackTagRows.ts#curveLabelled#curveLabels#legCurveLabels`
- `trainworld/app/src/map/blueprintBox.ts#*`
- `trainworld/app/src/map/edgeEdit.ts#*`
- `trainworld/app/src/map/nodeDrag.ts#*`
- `trainworld/app/src/map/tools.ts#*`
- `trainworld/app/src/map/toolMarks.ts#*`
- `trainworld/app/src/map/icons.tsx#*`
- `trainworld/app/src/map/strokeWidth.test.ts#*`
- `trainworld/app/src/ui/ToolBar.tsx#*`
- `trainworld/app/src/ui/Blueprint.tsx#LENGTH_ROW`
- `trainworld/app/src/ui/MoneyTab.tsx#*`
- `trainworld/app/src/ui/AdvancedFares.tsx#*`
- `trainworld/app/src/ui/inspector/LineMoney.tsx#*`
- `trainworld/app/src/ui/inspector/Speedometer.tsx#*`
- `trainworld/app/src/ui/inspector/TrainInspector.tsx#*`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/messages/ar.json`
- `trainworld/app/src/i18n/messages/ca.json`
- `trainworld/app/src/i18n/messages/de.json`
- `trainworld/app/src/i18n/messages/es.json`
- `trainworld/app/src/i18n/messages/fr.json`
- `trainworld/app/src/i18n/messages/id.json`
- `trainworld/app/src/i18n/messages/it.json`
- `trainworld/app/src/i18n/messages/ja.json`
- `trainworld/app/src/i18n/messages/ko.json`
- `trainworld/app/src/i18n/messages/pl.json`
- `trainworld/app/src/i18n/messages/pt.json`
- `trainworld/app/src/i18n/messages/ru.json`
- `trainworld/app/src/i18n/messages/tr.json`
- `trainworld/app/src/i18n/messages/zh-Hans.json`
- `trainworld/app/src/i18n/messages/zh-TW.json`
- `trainworld/app/src/i18n/sources/ar.json`
- `trainworld/app/src/i18n/sources/ca.json`
- `trainworld/app/src/i18n/sources/de.json`
- `trainworld/app/src/i18n/sources/es.json`
- `trainworld/app/src/i18n/sources/fr.json`
- `trainworld/app/src/i18n/sources/id.json`
- `trainworld/app/src/i18n/sources/it.json`
- `trainworld/app/src/i18n/sources/ja.json`
- `trainworld/app/src/i18n/sources/ko.json`
- `trainworld/app/src/i18n/sources/pl.json`
- `trainworld/app/src/i18n/sources/pt.json`
- `trainworld/app/src/i18n/sources/ru.json`
- `trainworld/app/src/i18n/sources/tr.json`
- `trainworld/app/src/i18n/sources/zh-Hans.json`
- `trainworld/app/src/i18n/sources/zh-TW.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/checks/lib/actions.mjs#*`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/ui-building.md`
- `trainworld/docs/ui-map.md`

## Size and order

Also (6 and 7 are both taken): `trainworld/sim/src/track/save.rs`, `trainworld/sim/src/track/save/encode.rs`, `trainworld/sim/src/track/save/decode.rs`
About 320 lines plus translations, 120 min. Opus: the 320 list crosses the simulation, the page and the trip workers.

## Test and run

- Rust tests (`--full`), and typecheck. A save with a maglev piece reads back the same. One row more in the fleet table test. Extend T-7998's two tests (joins its own kind only; a line's type follows its stops).
- `stored_ramp` keeps 200 for maglev and 0 for regular: extend `high_speed_track_at_320_gets_400_m_ramps_and_keeps_its_speed` (ramp_speed_tests.rs:29). `edit_cap`: extend an existing reshape test with maglev edited by the train tool, regular by the tram tool, and street tram by the tram tool.
- **A condition for the landing** (Performance 2): one piece of maglev costs other lines nothing. `edit-work.mjs` takes only the two player saves, so use a scratch copy of its steps on the big save, once as it is and once with one maglev piece laid far off before the counted edits: the same counts, but for the piece itself. Then the ordinary `edit-work.mjs <tree> --saves typical` and `--saves big` against master.
- `lineRunFactorOf` (its comment cites docs/track-and-service.md "Blueprint, trains and running costs"): 1 for a maglev line in a poorer country, `runFactorOf`'s figure for a train there.
- One game run: draw two stations 150 km apart with a wide bend and a 200 m ramp, a line, construct. Read its top speed (600 on the straight, under it on the bend and the ramp), the price and cars paid, and the fare. Move the bend with the train tool picked and read its speed again. Save, reload, read them again.
- Screenshots: maglev beside high speed, zoomed out and with the tracks parted, light and dark; the Speed display and the dial on a maglev train and on an ordinary one.
- With regular track picked: the same speed steps, dial, colours, fares and prices as master.
- Budget row: Edit speed, for the condition above, plus Rust tests. No timed run.

**Done when** a maglev line can be drawn, constructed, run at 600 km/h, saved and loaded, is told from high speed at a glance, and every other kind is as it was (`edit_cap`'s case aside).

Whether it is ever worth building beside high speed is landing 18's measurement. The trip model was fitted on trains at today's speeds, so trips at 600 km/h are outside what it was checked on; landing 18 says so with its figures.
