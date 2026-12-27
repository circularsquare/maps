# T-7302 build plan: one stored place per line, from round G

**Her answer 12-21 (a-2026-12-21-9):** the map stays in Line view the first time Traffic is opened, until Traffic is ready: "yeah". Whether to build the drawing (a-2026-12-21-7) is still open: no drawing code before her yes.

**Second check (notes/T-7302-check2.md, 12-21): PASS WITH FIXES.** Its three wiring items (two reader line ranges, protocolEdits.ts and clockClient.ts in landing 3, two helpers left dead after landing 6) and its scoping of the seven scans under "An edit" are part of this plan. No code before Anita's yes.

Planned 12-21, corrected the same night after landing 0's measurements and two reviews (`T-7302-check.md`, `artifacts/trainworld/review/t7302-fable.md`). App paths are under
`trainworld/app/src/`, Rust under `trainworld/sim/src/track/`. Scripts and logs: `artifacts/trainworld/scratch/t7302-landing0/` (`out/`). "Zoom" means the zoom at New York's latitude.
Every number is marked **measured** or **guess**.

## For Anita first
Three goals become less true. None may be written up as a rule; landing 6 files a task for each gap that is left. Picture: `artifacts/trainworld/review/line-mockup-g-stations.png`.
Measured on the mock-up, within 9 km of Midtown (1,004 km of line) and on all of Warsaw (324 km), today -> round G:
- **Lines 3**, "Lines get as close to covering their own track as they can, spreading out only where they would overlap." Mixed.
  - Truer in New York: line held off a track that is free, Line view: zoom 15 22.7 -> 4.9 km, zoom 16 19.6 -> 3.2 km. Lines covering each other: 200 -> 13 km at 15, 521 -> 24 km at 17.
  - Less true just before a swap, since a bundle holds all its lines until a fifth of its tracks have room: up to 51 px off a free track in Line view, 98 px in Traffic (today 38) at zoom 16.
  - Less true in Warsaw: Line 15 1.3 -> 62 km, Traffic 15 52 -> 84 km, by up to 9 px.
- **Lines 4**, "Trains are always drawn on the track they run on." Less true close in: trains follow the line as drawn. Over 10 px off the track: Line 15 189 -> 284 km, 16 119 -> 204 km,
  16.5 1 -> 185 km, 17 0 -> 171 km (at most 52 px, 23 m). Today's lines sit on their track there by covering each other.
- **Performance 2**, "Loading and editing are within 20% of 0.4.7, on players' big saves as well as the test saves." At risk until 1a and 1b are timed. **Performance 1**, "The wait after an edit
  grows with what the edit touches, not with the size of the save": holds if the scans named under "An edit" are scoped.
- Traffic at zoom 14 in Midtown stays one wide band, up to 69 px (250 m) off its street.

## Speed (measured in Node, one core, busy machine, the same evening)
| | New York | Asia day 568 |
|---|---|---|
| Line in the save | 4,494 km | 17,041 km |
| Today, `lines.bands` + `lines.slots`, packing on (8800) | 7.3-8.7 s | 9.2 s |
| Today, packing off (what players have) | 4.7 s | 7.7 s |
| Mock-up in JavaScript: layouts at 15, 14, 13, 12 | 15.6, 8.7, 5.6, 2.9 s | 62.9, 36.9, 19.8, 8.9 s |
| Mock-up: eight placings | 13.5 s | 59.2 s |
| All of it, and how much is garbage collection | 46 s, 28% | 188 s, 43% |

- **Rust is 4 times faster, not 10** (measured): the neighbour search, the largest step, copied to Rust and run as WASM, gave the same answer in 1.8 s against 7.0 (zoom 15), 0.45 against 1.9 (13).
- **A place every 10 m everywhere is too slow.** Garbage collection gone, a repeated whole-save scan (`strays`) scoped, the rest 4 times faster (guess: measured for the search only):
  New York about 8 s, **Asia about 22 s**, over twice today.
- **The fix: places where something changes.** A place every 10 m within 200 m of where a bundle's lines change or its tracks draw apart or together, every 100 m elsewhere. That needs 45-59% of the
  places in New York and 14-15% in Asia (measured). Expected: **New York 4-5 s, Asia 5-7 s (guess)**. So New York is about level with what players have and faster than 8800.
- What gains from Rust: garbage collection (all of it), the neighbour search (4 times). `beside`, a second search for line widths, 10-15% of the work, goes: the first search already has its answer.
  Order costs 3% and gains little. The smoothing and placing loops are plain arithmetic, expected 4 times or better (guess).
- **Stop rules.** 1a: neighbours and bundles alone, both saves, beside master in the same run; stop if over half of master's packing-off figure. 1b: the whole layout; stop if over it.

## The model
**Invariant: every point of a drawn line has one stored place at each of seven key zooms, and at any zoom it is drawn on the straight line between the two nearest. Nothing else moves a line sideways.**
- **Keys:** 13, 14, 15, just before its swap, just after its swap, 17.2, 18.5. Outside 13 and 18.5 the end key holds. The swap's length (0.2), the "fifth" and the 15.5 to 17 limits are four constants.
  - **Key 12 is dropped** (measured): holding 13's places at zoom 12 moves 95% of places by under 15 px, and lines cover each other on 61 km against 58 with a layout of its own.
- **Stored per point:** seven sideways moves (x, y, in line widths from its own track point), seven widths, one swap zoom: 44 bytes. A stroke gets extra points only where places are close.
- **Why between keys is safe:** two lines a full slot apart in the same order at both keys are a slot apart between them. Checked on the mock-up: zoomed out within 0.3 px for 95 of 100 places; zoomed in
  within 5 px. Traffic at 16.5 covers more (9.8 to 19.6 km), so Traffic may need one more key; landing 4 checks.
- **The swap zoom eases along the line** where one piece meets another, and along the stretch where a line leaves a bundle. **Needed** (measured, New York, zooms 15.5 to 16.5): with one swap zoom per piece,
  up to 84 places step by over 4 px at once, 40 px at worst; eased, 9 at most, 8 px at worst.
- **The joint easing** (a single meeting a double, T-7025's `railOff`) becomes part of the place, so a line has one shift, not three added together.
- **A bundle's order comes from its own lines only**, and from the next layout in. What lies beside a bundle is read whichever other bundle holds it (the mock-up skipped tracks already taken,
  which made the order depend on the turn bundles were made in). Woodside still has no crossings at 14, 15 and 16 (measured). The cost: of 1,092 pairs in New York that go on together from one bundle to
  the next, 262 cross on the way, against 167 when the order is solved over all bundles.

**Where: Rust, in the clock worker, inside the network build**, in place of `lineBands` + `ribbonSlots`. Another worker would need a second copy of the track, and edits would draw twice.
**Simpler, turned down:** two zooms (15 and 17) with a shader blend: same code, readers and deletes, up to 24 px off at 17, and a swap lasting 2 zooms.

## An edit
**Rule: an edit makes again the bundles its line was in and those it now overlaps. All others stay fixed, byte for byte. It never follows on from there**, so nothing can cascade.
- **Reach** (measured, New York, zoom 15, 12 whole lines from 154 km down, each taken out and added): 1 to 21 of about 190 bundles, 3 to 145 km of bundle. A station move should touch less (guess).
- **Following every change on until none is left** would make an edit equal a reload exactly, but it reaches up to 96 of 186 bundles (412 km), so no.
- **Edit against reload** (measured, own-lines order): Woodside's 3.5 km, all 12 edits agree on every pair of lines. All of New York: 0 to 27 of about 900 pairs lie the other way, on 0 to 40 km. Solved over all
  bundles it is 0 to 29 pairs on 0 to 199 km. So after a reload a few lines may still sit in another order.
- **Must be scoped to the bundles being made** (whole-save loops in the mock-up): `wander`, `strays`, `bridges`, `pieces`, `ease`, `widths`, and the strands pass. They are about 3.4 s of a 3 to 7 s edit in JavaScript.
- **Time:** today 50-330 ms (notes/T-6807-steps.md). Expected 0.1-0.4 s for most, about 1 s for a trunk line added whole (guess).
- `pieces` ties bundles together along the line; an edit gives a new piece its own swap zoom and leaves the swap zoom of fixed bundles alone.
- The table is derived, made with the network, dropped with it, never saved. The kept bundles and grid live only in Rust.

**While the player waits.** Load: the map waits for it, as today. Edit: the old picture stays until the new one is ready. Slices of about 30 ms keep clicks answered.
**Memory (guess):** the table about 11 MB in New York, and as much again while Traffic is open, against 59 MB of shifts today. **"Lines side by side" off:** the worker works out only the joint easing.

## Traffic
**One rider step flips bundles** (measured, Times Square, 177 km of line, 24 bundles): one line a tenth of a line width wider changes the members of 2 to 4 bundles (0.2-0.3 km) and the swap zoom of 2 to 4 (22 to 28 km, by up
to 0.5); lines move by up to 39 px at zoom 16. Five lines at once: 7 bundles, 11.5 km moved over 4 px. So:
- While trips are calculating the places hold, and only drawn widths change inside the slots. The layout is made again once, when trips are final.
- Members and swap zooms are worked out from widths rounded to half a line width, slots from tenths. **Not tried yet:** landing 4 must show one step flipping no bundle in most cases, or fit bundles once per network as today.

## One owner, and its readers (from a search; the check's list added)
**Owner:** the places table, made by `places/` in Rust, read only through `linePlace.ts#placeAt` and its GLSL twin (one test runs both). Posted as `NetworkBuffers.places`; Traffic swaps in its own table of the same shape.

| Reader | Today | Becomes |
|---|---|---|
| Line strokes | rendererShaders.ts:275-354, 464-513; rendererStrokes.ts:7-9 (`bindBands`, `strokeBends`) | `placeAt` per end |
| Stroke building | trackStrokes.ts:47, 81-234 (`band`, `bends`, `knot`, `F_EASE`, `writeRailOff`) | line strokes lose all five |
| Direction view on bare track | trackStrokes.ts:159-167 writes tangents into `Strokes.band`; `TRACK_TANGENT_GLSL` | keeps its own array, renamed `tangent`, on track strokes only |
| Trains | rendererShaders.ts:1530, 1545; rendererTrains.ts:66, 150-208; networkEval.ts:230-296 | place of the stroke the sample is on |
| Picking, hover | pick.ts:166-284, 501-558; trackHover.ts:235-239 | same |
| Tips, follow camera, train panel | networkTips.ts:78; cameraFollow.ts:36; TrainInspector.tsx:34; main.ts:1115 (through `tripAt`) | no change |
| One-way marks | oneWayMarks.ts:84-87, 416-477, 606-644 | same as picking |
| Joins | drawnJoins.ts:58-101; networkLines.ts:673, 1291; clockInvariants.ts:44 | compares two places at each key |
| Culling, reach | renderer.ts:233-262; rendererDraw.ts:1019 | largest stored move |
| Zoomed-out copies | strokeLod.ts:151, 186 | merges points whose places lie in line |
| Edits shown ahead | lineAhead.ts:75, 211-250 | copies places |
| Posting, patching | strokePost.ts:79-93, 232-238; strokeGather.ts:6-10; clockPost.ts:9 (`sameSlotTable`), 149, 209; network.ts:12-13, 65, 104, 306, 370-381; networkEval.ts:116 (`netDiff`) | one array fewer |
| Self-check and timing | clock.worker.ts:20, 261 (`setBandCheck`); clockMain.ts:9, 1011-1012 (`bandLaps`, `bandWork`) | the layout's own check and laps |
| Traffic widths | demandLayers.ts:271-299; rendererParts.ts:132-141 | widths go to the worker, a table comes back |
| Switches | rendererParts.ts:79-80 and perfFlags.ts:46, 57 (`bandGap`) | `bandGap` goes |
| Diagram | clockPost.ts:8, 80; graph.ts:8, 134, 203 (`besideSamples`) | imports `diagram/beside.ts` |
| Game checks | t4153-net.mjs (bands self-test, `trafficBands`, `lineShiftPx`), t3157-look.mjs:61, t3264-overlaps.mjs:110, 129, diagram-saves.mjs:12 | read `placeAt`; diagram-saves imports beside.ts |

Not readers: train curve bends (`NetworkBuffers.bends`, clockMain.ts, trainCull.ts:50, a different table), bus layer, station boxes, line-end marks, station names, stop markers, grade badges.

## Landings
All behind `?places=1` (off everywhere, 8800 too) until 6. With it on, the old code doesn't run. **Every landing that touches the old drawing's files (S, 2a, 2b, 3, 4) also compares pictures with the flag off** against master:
Woodside, Warsaw East and Times Square, Line and Traffic, 14 to 17, no pixel different.

| # | Landing | After | Minutes (guess) | Builder |
|---|---|---|---|---|
| S | Thin slice, Rust to drawn stroke: every real stroke point of New York gets one constant place | - | 120 | Astra |
| 1a | Rust: neighbours and bundles, trams and planned track included. **Timing stop** | - | 150 | Neon |
| 1b | Rust: order, seven places, widths, redo after an edit. **Timing stop** | 1a | 160 | Neon |
| 2a | App: joins, zoomed-out copies, posting | S | 80 | Astra |
| 2b | App: trains, picking, hover, one-way marks, culling, ahead | 2a | 120 | Astra |
| 3 | Worker calls the layout in slices, patches, setting off | 1b, 2a | 130 | Astra |
| 4 | Traffic from the same table | 3, 2b | 140 | Astra |
| 5 | The open pictures | 3 | 80 | Neon |
| 5b | The whole existing suite with the switch on | 4, 5 | 60 | Astra |
| 6 | Switch on, delete the old code | 5b, her yes | 140 | Astra |

**Total about 1,180 agent minutes** (20 h). Longest chain 1a, 1b, 3, 4, 5b, 6 = **780 minutes** (13 h), before reviews and landings. sim/ goes to Neon, app and mixed work to Astra (orchestrator.md "Current settings"); Opus reviews Neon's, Neon reviews Astra's.

**S.** Real rows from `polylines.rs` through `strokePost` to `strokeEnd`, no hand-made table: it proves Rust's points and the app's strokes line up, which 1b would otherwise meet first in 3. Owns `linePlace.ts` and the shader read. Tests: CPU and shader agree at
every key and between; width goes from full to bundled without a step; no table draws lines on their tracks. Drawn-gap check on New York.
**1a.** Ports `chainsOf`, `strands`, `bundles`, `strays`, `cluster` from `t7302-landing0/fast/f.mjs` with the flat grid and places by need. Tram width and planned track are inputs. Tests: tracks too close to fit are one bundle, the same at a wider
scale are not; a hook or gap inside a bundle stays in it; a line crossing at a right angle is never in it; the Prymasa shape gives two groups; places by need against every 10 m, under 1 px apart.
**1b.** Ports `orders` (with `OWN` and `PURE`), `solve`, `inLook`, `spread`, `swapZoom`, `pieces`, `ease`, and `edit`. Tests: neighbours in a bundle one slot apart at every key and at 0.2 steps between; the two sides of a joint have the same place at
every key; a line with nothing beside it has none; no turn over 1 in 2.5; the order of lines in the input changes nothing; **an edit against a whole pass**, a line added and one removed: Woodside no pair different, New York under 4% of pairs;
fixed bundles byte-identical. Pictures: Woodside, Times Square, Prymasa, Warsaw East, Warszawa Zachodnia, 14 to 18 every 0.2, beside G's sheets.
**2b.** Tests: a train, a click and a chevron at the same spot read the same place as the stroke, both ways along it, on a return run and on a loop. Game run: click each of Woodside's lines at 15 and 17.
**3.** Tests: a patched build equals the table the worker holds; an edit during a slice drops it cleanly; setting off calls no search. Pictures: the five places from the real game, stations and trains on, 14 to 18 every 0.2. Measure: one New York edit run.
**4.** See "Traffic". Tests: slots add up to the widths drawn; nothing is laid out while trips are calculating; Line's table is untouched. Pictures: Times Square and Woodside, 14 to 18 every 0.2.
**5b.** Every app test, Rust test and save check runs with `?places=1`. A test of the old model's inner numbers is listed as going in 6; any other failure is fixed before 6.
**6.** Deletes, docs, benchmarks (New York, Tokyo, Belgrade, Asia; load, edit, memory, beside the published build), held saves for drawn gaps.

## The open pictures
| Open | Rule | Landing |
|---|---|---|
| Traffic, Times Square 16 | A bundle that swaps after 16 is laid out again at 16, its order leaning on 15: crossings at 16 go 7 to 0, but at 16.4, mid-swap, 0 to 9 (measured). Adds one key; check 16.2 to 16.8 | 4 |
| Traffic avenues at 14 | Stay one band: 16 lines need 256 px. Only thinner Traffic lines would part them; not proposed | none |
| Herald Square | Lines change sides together at one place, where the tracks cross, if that adds no crossing | 5 |
| Trams (T-6568), planned track (T-6725) | In the bundles from 1a, at their own widths, planned as wide as built. Never drawn in a mock-up; first pictures in 1b | 1a, 1b |
| Station boxes | A line may get thinner in a box but no longer moves. At Woodside 15 and 16 the ribbon runs beside and across the box, not along its platforms; looked at in 3 | 5 |
| A blue line in loose pieces under the station, Woodside 16.3 and 17 | The plan as written would carry it over from the mock-up; master has no loose end there (artifacts/trainworld/review/t7302-blue-end.md). **Fix in 1b, not later:** ends that meet at a joint share one place and one swap zoom at every key, which replaces the `bridges` repair; test it at every joint on Woodside, mid-swap included. Anita 12-21: "it has some loose ends ... we of course wouldn't want this to be how it looks at any point". No loose end at any zoom, mid-swap included, is a condition of landing 1b | 1b |
| Nested pairs, middle zooms (T-6495) | Two groups when their tracks have room, by the swap rule | 5 |
| Buses beside rail | Stay on their street, as today | none |

## Deletes
All in landing 6. No old model, switch or fallback stays, and the packing-off path goes with it. Every caller outside these files is in the readers table.
- Whole files: `map/lineBands.ts` 1,239, `map/ribbonSlots.ts` 1,223, `map/trafficBands.ts` 245, `map/bandRuns.ts` 82, `map/ribbonSlots.test.ts` 1,266, `map/ribbonSlots.z15.json` 245.
- `map/corridors.ts` 1,154: `steadyBeside`, the pair sums and edit bookkeeping, about 500. `besideSamples` moves to `diagram/beside.ts` with its part of corridors.test.ts.
- `map/bandConstants.ts` 607: about 380. The stroke walk, across axis and track tangents stay. bandConstants.test.ts: about 250. The old model's cases in strokeWidth, strokePost, drawnJoins and lineAhead tests.
- Parts of networkLines.ts 200, demandLayers.ts 60, drawnJoins.ts 60, rendererTrains.ts 60, rendererShaders.ts 50, oneWayMarks.ts 40, strokePost.ts and lineAhead.ts 45.
- `checks/t1799-bands.mjs` and `checks/t2222-band-sweep.mjs`, with their INDEX.md lines. **One new check keeps all they guard:** no pair of lines crosses where they run on together; a click on each line of the busiest shared pieces
  picks it; trains within 1.5 px of their line (95 of 100); zoomed-out copies within 1 px of the full strokes from 10 to 15 by 0.25, Line and Traffic; no jump between joined segments (0.05 line widths, 0.2 in Traffic); no segment under
  `MIN_SEG_M` unless it is its whole piece; no page errors. It adds the invariant at 0.2 steps from 13 to 18.5.
- **About 6,250 lines out; about 2,100 in** (guess).

**notes/T-7302-thin-lines.md (older)** is void as a build, since it edits `ribbonSlots`. If this misses 0.5.1, its fix for a lone line's sudden thinning is the one to land in the old drawing.
**Track rules:** none added or removed. R39 reworded (27 words): "Zoomed out, lines that would overlap draw side by side as one bundle; zoomed in, each draws on its own track, moved only where strokes would overlap." R38's code column changes.

## Risks for the merge
| Who is annoyed | By what | Caught by |
|---|---|---|
| Anyone with a big network | slower load or edits | stop rules in 1a and 1b; 6's benchmarks |
| Players who know their network by its line order | lines swap order at the switch, and a few after a reload | 1b's edit test; place, undo and reload pictures |
| Players zoomed to 16-16.5 | stopping mid-swap | 0.2 zoom pictures; her playtest |
| Players with stations at busy junctions | a ribbon up to 117 px wide over or beside the box | landing 3's pictures |
| Traffic players | lines jumping as riders change; the first-open wait | landing 4's tests |
| Anyone | a train off its line, a wrong click, a gap; the old drawing breaking while the flag is off | 2b's tests; drawn-gap check; flag-off pictures |

**0.5.1 should not wait for this** (13 h with every landing right first time, about 13 trees waiting on shared files). Decide at 1b's timing stop.

## Production files
- S: `track/places/mod.rs` and `track/wasm/places.rs` (new), `track/wasm/polylines.rs#line_polylines_by`, `map/linePlace.ts` and test (new), `map/rendererShaders.ts#strokeEnd#main`, `map/rendererStrokes.ts`, `map/rendererParts.ts#viewStrokeSetup`, `map/trackStrokes.ts`, `map/strokePost.ts`, `map/networkTypes.ts`
- 1a, 1b: `track/places/{near,bundle,order,place}.rs`, `track/wasm/places_tests.rs` (new). 2a: `map/strokeLod.ts`, `map/drawnJoins.ts`, `map/rendererDraw.ts`, `map/strokeGather.ts`
- 2b: `map/rendererTrains.ts`, `map/networkEval.ts`, `map/pick.ts`, `map/oneWayMarks.ts`, `map/trackHover.ts`, `map/renderer.ts`, `map/lineAhead.ts`. 3: `map/networkLines.ts`, `map/network.ts`, `workers/{clockMain,clockPost,clock.worker}.ts`, `main.ts`
- 4: `map/demandLayers.ts`, `workers/{clock.worker,clockClient}.ts`. 5: `track/places/{order,place}.rs`. 6: the deletes, `diagram/beside.ts`, the four game checks, `checks/INDEX.md`, `docs/ui-map.md`, `docs/track-rules.md` R38 and R39, `docs/code-map.md`, DECISIONS.md, a changelog item
- **Done:** `npm run check --prefix trainworld/app`; each landing's tests; `agent_cargo.py test` for S, 1a, 1b, 5; `node trainworld/checks/gates.mjs --change feature` (6: `delete`).

## Not asked for
- **Traffic's first opening:** the map stays in Line view until Traffic's places are ready: perhaps 3-5 s on New York (guess). The other way is working them out quietly after every load.
- **An idea:** run the swap by time (about 0.2 s once its zoom is passed), so nobody can stop halfway. Not in the plan.

## What the player will see
Zoomed out, lines that would overlap run as one smooth ribbon of evenly spaced lines, with no spikes, sudden thin parts or weaving. Lines with room stay full width on their own track. Zooming in, each ribbon opens once, quickly: most between 15.5 and
16, the biggest (Woodside) between 16.2 and 16.4. Stop inside that and some lines lie on top of each other. After it, every line is on its own track, and only lines on the same track, or tracks too close for their widths, sit side by side. Traffic follows the
same rule with its wide lines. Trains, arrows and clicks follow the line as drawn, so in a wide ribbon a train can be beside its station's box. Some lines will be in a different order than before. No player text changes.

VERDICT: the design stands with places only where something changes; as first planned it would have been too slow on Asia.
