# T-8204: Drawing and sound read each line's stored mode

**Call made mid-build, 12-30 07:41 (orchestrator, to t8204):** Good, the shape is right. Now the checks you left: WASM of your tree, typecheck, the app tests of the files you changed, gates, the Rust tests of wasm/money.rs and tram_tests.rs (not --full: the landing runs it), and one game run on a save with trains, trams, buses, a ferry and a cable car (pick a held one, clock running for a minute): each is drawn at its size and color as on master, clicked, heard and on the timetable chart; two pictures. If your page says city packs are refused, set TW_PACKS to the freeze 20261230-041116 and go on. A Neon review runs beside you: its points come as a message. Then report done.

**Call made mid-build, 12-30 07:54 (orchestrator, answering t8204's question 1):** Yes, exactly that: held Helsinki with a bus and a cable line added in the temporary game. Buses, ferries and cable cars have arrival sounds of their own since T-8330: check with trainSound.ts that each is chosen by the stored mode, by ear isn't needed. Question: "None of the 42 held save headers has a cable fleet, and none has bus, tram and ferry fleets together. I propose opening held Helsinki and adding a bus and cable line by game edits in the temporary game only, checking all five own charts and train sounds only for rail and tram. Alternative is a supplied newer save with all five. Is the edited held save OK?"

**Call made mid-build, 12-30 08:16 (orchestrator, answering t8204's question 2):** One focused retry, yes: a bus between two stops, clear of stop markers, zoomed in enough that it is drawn at full size, and log what the click hits. If the bus still isn't picked, read how picking finds a bus on master and in your tree (pick.ts, trainCull.ts) and say whether your change did it: a bus that can't be clicked any more is a fault to mend, not a leftover. Then report. Question: "At the two-run limit I stopped the game checks. First run timed out waiting for all modes at once. Second on Helsinki day 121 with temporary bus 73 and cable 74 passed 60 records, all five own charts, 4 selections, 60 seconds, edit undo, sound checks and two screenshots. The probe failed 4 of 5 selections because neither bus centre returned a bus at the first active instant after service began, possibly under stop markers. I need a bus mid-block clear of stops. Should I report left now or do you authorize one focused retry waiting for a bus clear of stops and logging the hit?"

**Call made mid-build, 12-30 08:19 (orchestrator, answering t8204's question 3):** The review found no faults (notes/T-8204-review.md, PASS). Nothing outstanding: report done. Question: "The focused retry passed. At zoom 19, 1043 px from the closest marker, hit test and actual click both selected bus 73 profile 188928. All requested checks are green. No Neon findings have reached me. Are any outstanding before I report done?"

**After the check (T-8204-check.md):** `networkEval.test.ts` and `curvedTerminus.test.ts` build `NetworkBuffers` by hand and call `tripAt`: give both explicit vehicle records, and run both. The mixed game run uses a scene from docs/test-scenes.md. A raised street tram whose top speeds tie keeps today's answer (track lead, 12-28). If something doesn't reproduce in 2 runs, stop and report the shape you need.

Read-only review of master, 12-28. No builds or tests run. Plan after both T-8203 landings (`trainworld/notes/T-8203-plan.md:18,50,98-100`).

## The simplest model
One vehicle record per line, shared by the CPU and the shader. Four numbers in the existing cars texture suffice. No second classification, no repair after edits. Worth doing for Anita's rule (`trainworld/TASKS.md:239-241`).

## Now
- `buildLines` (`trainworld/app/src/map/networkLines.ts:827-832`) adds half a car for trams, gives boats negative lengths and buses and cabins fractions. Capacity already comes from `accountCars`.
- `trainsDrawn`, `carsOf` and `vehicleLengthM` (`trainworld/app/src/map/networkTypes.ts:14-29,95-100`) unpack those conventions. `Renderer.setNetwork` guesses missing capacity from length (`trainworld/app/src/map/renderer.ts:833-850`).
- `TRAIN_VS` decodes the same conventions for shape, visibility and count (`trainworld/app/src/map/rendererShaders.ts:1652-1668,1696-1704,1817-1820`).
- `TrainGuard` tests length and fraction (`trainworld/app/src/map/trainGuard.ts:262,318,387,404,635-639,850,1244`), as do `updateTrainSound` (`trainworld/app/src/map/trainSound.ts:391`) and `indexOf` (`trainworld/app/src/ui/inspector/mareyShare.ts:40`).
- `stretchTip` guesses street track from speed (`trainworld/app/src/ui/inspector/LineInspector.tsx:569-578`). The audit's raised-track example is doubtful. Off ground the cap is 75, also the tram's top (`trainworld/sim/src/track/params.rs:729-730`, `trainworld/app/src/game/trackSpecs.ts:13,42`). `line_stretch_speeds` awards a tie to top speed (`trainworld/sim/src/track/wasm/money.rs:397-400`).

## Rule and steps
1. Replace `lineCars` and `lineCapacity` with one required `Float32Array` of records `[lengthM, capacity, count, kind]`, indexed by line number. Define offsets and named accessors once in `networkTypes.ts`. Reuse the five `LineKind` codes (`trainworld/app/src/workers/demandProtocol.ts:16-17`).
2. In `buildLines`, read the stored mode through `ClockLine.bus.ferry`, `bus` and `type` (`trainworld/app/src/workers/stateRowsParts.ts:280,307-308,332`). Ferry, bus, cabin, tram, remaining track respectively become Ferry, Bus, Cable, Tram, Train. Use `type` for the tram stroke at `networkLines.ts:888` too.
3. Lengths in metres are boats 25/35/90, buses 12/18, cabin 3, other track `CAR_M * railCars`. Count is one for the first three, otherwise `railCars`. Keep `accountCars` unchanged. Delete the signs, marks, thresholds and capacity fallback.
4. Pass the array through `networkFromState` and `SAME_FIELDS` (`trainworld/app/src/map/network.ts:354-357`, `trainworld/app/src/workers/clockPost.ts:149,232-240`). Empty track preview gets an empty array (`network.ts:448-462`). Logo gets one 20 m train car and capacity 1 per line (`trainworld/app/src/map/logoNetwork.ts:275,320`).
5. Upload directly as `rgba32f`, with one empty texel for an empty network. Compute `maxCars` from count. Interpolate the named codes into GLSL. Keep shape, load and zoom rules, including the shader's special pass.
6. `tripAt`, culling, selected vehicles and picking read count and metres directly (`trainworld/app/src/map/networkEval.ts:240-244`, `trainworld/app/src/map/trainCull.ts:80-81,147-148,206-208`, `trainworld/app/src/map/rendererDraw.ts:1079,1086`, `trainworld/app/src/map/pick.ts:315`). `trainsDrawn` hides Cable alone outside detail.
7. One predicate admits Train and Tram to guard, sound and Marey. Use it for both old and new networks in the guard's incremental comparison. Only Tram yields at flat crossings. Keep existing conflict and visibility checks.
8. In `money.rs:368-405`, when the winning reason is the track cap, read `net.edge_kind[e as usize]`. Give StreetTram reason 6, Tram 7, other track 1. Keep top, piece limit, curve and ramp precedence. `stretchTip` selects existing street/tram/track strings by reason alone. Its vehicle name reads `st.type`.
9. **Track lead's call** if a raised street tram should name its track even when top speed ties. Preserve today's top-speed answer pending that decision. No speed or physics change.

## Tests and changed results
- Extend `trainworld/app/src/map/networkEval.test.ts:245-278`. Give the fixture explicit records. Equal 20 m train, bus and cabin differ in guard eligibility and distant visibility. A 25 m boat has one hull, a 12 m train remains guarded, a two-section tram is 40 m. Master's length decoding cannot satisfy these cases.
- Extend `trainworld/sim/src/track/wasm/tram_tests.rs:40-80` with a straight ground street stretch. Expect reason 6 instead of 1 at 60. Raised street and dedicated straight track at the 75 tie retain 0. Keep piece-limit coverage in `trainworld/sim/src/track/wasm/limits_tests.rs:67-96`.
- Current fleets should look, sound, hold and chart as before. Check one mixed game at both zooms, including selected boat, tram crossing, cabin load and an edit followed by undo.

## Done when
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` and `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
`npm run check --prefix trainworld/app` and `npm run test:ts --prefix trainworld/app src/map/networkEval.test.ts`
`node trainworld/checks/gates.mjs --change refactor`

## Production files
- `trainworld/app/src/map/networkTypes.ts#*`
- `trainworld/app/src/map/networkLines.ts#*`
- `trainworld/app/src/map/network.ts#*`
- `trainworld/app/src/map/logoNetwork.ts#logoNetwork`
- `trainworld/app/src/workers/clockPost.ts#*`
- `trainworld/app/src/map/renderer.ts#setNetwork`
- `trainworld/app/src/map/rendererShaders.ts#*`
- `trainworld/app/src/map/networkEval.ts#tripAt`
- `trainworld/app/src/map/trainCull.ts#*`
- `trainworld/app/src/map/rendererDraw.ts#*`
- `trainworld/app/src/map/pick.ts#*`
- `trainworld/app/src/map/trainGuard.ts#*`
- `trainworld/app/src/map/trainSound.ts#updateTrainSound`
- `trainworld/app/src/ui/inspector/mareyShare.ts#indexOf`
- `trainworld/app/src/ui/inspector/LineInspector.tsx#*`
- `trainworld/sim/src/track/wasm/money.rs#line_stretch_speeds`
- `trainworld/app/src/map/networkEval.test.ts#*`
- `trainworld/sim/src/track/wasm/tram_tests.rs#*`
- `trainworld/app/src/map/curvedTerminus.test.ts`

VERDICT: simplest
