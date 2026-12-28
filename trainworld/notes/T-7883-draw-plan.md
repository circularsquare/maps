# T-7883, next landing: cable cars drawn

Written 12-28 by reading master e3a608b04; nothing was run. Stage 1 is in (a2c502f43). Design: notes/T-7883-track-design.md. For stage 1's builder (Opus).

**After T-7302 landing 2**, which rewrites the same map files (37 of them in its tree). **It can run beside T-7795**: they share only docs/ui-map.md. **Before T-7999**, which adds a look in the same places.

## What became of stage 2 (towers and prices)

No landing of its own:

- **Price**: a tower is part of the km. US$10M a km on any ground, one number in place of 7.0 in `CABLE_TRACK`'s `level_mult`, with a tower every 300 m in it (7 + 0.8 / 0.3 = 9.7; ten real lines fit 11.6). It goes in with stage 4, where a player first sees it. Hers, 12-26: "yeah charging for towers would make sense". A count of towers would need a second price rule in every place that prices track by length (cost.rs, compile.rs `planned_cost`, addtrack.rs, costs.rs, both previews). What this gives up: towers clicked closer together cost nothing more. Asked 12-28; if she wants that charged, it is stage 4's.
- **Slow turns**: dropped. A cabin takes a bend as every vehicle does, by its radius: full speed from 33 m, 13 km/h at the smallest, 12 m. The 2 m/s rule was mine, from the ferry design.
- **Towers** are drawing only, here.

## The rule

A cable is drawn by what is there already: the monorail's narrow beam, the mark across a track, the train shader's small vehicles, ordinary stations. Every other kind is drawn exactly as before.

## 1. The cable

- `F_CABLE = F_HSR | F_TRAM | F_BUSWAY` in networkTypes.ts, one of the two free combinations of `F_LOOK` (maglev takes `F_HSR | F_TRAM`). `strokeLooks` gets it for `TRACK_SPECS.cable`.
- In the track shader it takes the monorail's `BEAM` path with a width of its own, `CABLE_K` 0.3 of the track's width (start there), and no pillars: `v_wire_dash` 0. So it is one thin line far out and two once a double's tracks part (about zoom 15), in the track's grey. The casing gets the same narrow width, or the cable reads as a white road.
- **Lines on it**: the line's own color, half a train line's width. Without color on the cable a line can't be found zoomed out. In the views without line colors it is the grey cable.
- **The trap**: `F_CABLE` holds the tram bit, and three places read that bit alone: lineAhead.ts (150), pick.ts (216), drawnJoins.ts (84). They get one function in networkTypes.ts, the line's or track's share of the full width from its whole look: tram and busway `TRAM_WIDTH` as today, cable 0.5, anything else 1. T-7999 then adds nothing there.
- visibility.ts `LOOK_MODES` stays without it: a cable counts as train track until stage 4 gives it a mode, as stage 1 left it.

## 2. Towers

- **Where** (simulation, one function beside `crossings_info` in wasm/snapshot.rs, `cable_towers`): for each cable piece, one at each corner the player laid (`edge_pis`), at the middle of its arc, also where the corner hardly turns; then in each stretch between two corners as few as keep them at most 300 m apart, evenly. A piece's end counts as halfway between two towers, so two pieces joined end to end keep the spacing. None within 15 m of a station's stop: the station holds the cable there. A row is x, y, the direction along the cable (at a corner the arc's middle, so the bar halves the angle), built or planned, level. Nothing is saved.
- `TrackSpec` gets no field for 300: one constant, `TOWER_GAP_M`, my guess (real ones stand 150 to 300 m apart).
- **To the page** the way flat crossings go: a list in the clock state (clockMain.ts, protocolState.ts), turned into marks in networkMarks.ts `buildMarks`, a new mark shape `M_TOWER`.
- **Shape** (gradeMarks.ts, beside `M_RAMPEND`, which is already a bar across the track at an angle): a grey bar from one cable to the other, each cable slightly thicker where the bar meets it, a small white dot in the middle (her mockup, `artifacts/trainworld/scratch/t7581/cable-mockup-2.png`: "maybe not a block per say but like a slight thickening of the cables"). Its width is the double track's drawn width, so it follows the cables as they part.
- **It keeps its place on the ground and fades** (hers; the rule in T-7941-plan.md): the monorail's fade, `PILLAR_FADE_WIDTHS`, on 300 m of ground against the bar's drawn width.
- Drawn over cables and lines, under cabins and stations. Hidden with its level and, for a planned one, with blueprints, as the other marks are. It is no "track issue": the setting that hides those doesn't hide it.

## 3. Cabins

- `CABIN_CAR = 0.15` in networkTypes.ts (3 m of a 20 m car), in `lineCars` for a line of type `cabin`. Below 1 already means: no train sound, no train diagram, one body.
- TRAIN_VS and pick.ts: under 0.3 it is a cabin, no longer a bus. Square, 3 m or 0.7 of a train's least width on screen, whichever is larger; corners rounded by a third of its side, which makes the squircle. Color, white rim, riders filling it, stripes while trips are worked out, the selection ring: as any train, no new code.
- **Drawn from zoom 14** (`STATION_BOX_ZOOM`, where trains become cars). At 12 s and 21.6 km/h they are 72 m apart, 10 px at zoom 14; further out they would be one smear.
- How full: `accountCars` reads the type's `ridersScale` already. Check that a full cabin holds 10.

## 4. Creeping through stations, going round at the ends

Hers, 12-26: "seeing the cable cars slow down at stations and turning around at the end stations would also be nice". Two or three cabins are inside a station at once (30 s at 12 s apart), five at an end (60 s). Standing at the stop they would lie on one spot.

**The timetable doesn't change; only the phases sent to the page do.** `LineSvc::drawn_phases(run, profile)`: for a line on `ring` track the list below, for every other line its profile's own list, borrowed, not copied. The three places that read phases for the page use it, so count, table and stamp agree: `push_phases` (wasm/service.rs), `meta_rows_of` (wasm/kept.rs), `stamp_phases` (wasm/touched.rs). Everything in the simulation keeps the real profile: eras.rs asks a stopped train by its speed.

With h = 10 m, half a cable platform:
- **At a stop between**: from h before it on arrival to h past it on departure, at one speed (20 m in 30 s, 0.67 m/s).
- **Between two stops**: the profile's own phases, with place, speed and pull scaled so they run from h past the one to h before the next. Times stay.
- **At the last stop**: from h before the end, on at one speed for the turn's 60 s to h *past* the end, then standing. The next trip starts h into its run, which is that same spot on the other cable.

**Past the end means coming back on the other cable.** The page folds it: where the place `s` is past the run's length, it is `2 * length - s`. One line in `trainDist` and one in its twin `profileS` (trainEval.ts), harmless for other lines, whose phases never pass their length. A cabin's distance to its rail then takes the other sign, and within 2 m of the end it goes as a half circle, so it swings round. Only a cabin does that: the shader knows by its `lineCars`.
- terminalBays.ts `terminalEnds` answers null for a cabin line: no bay, nothing past the end.
- main.ts and trainSound.ts read speed from the same phases: a cabin's tag says 2 km/h in a station. Between stops its speed reads up to a twentieth low on a 400 m hop. Left so.
- A cabin's fill changes as it passes the stop's middle, in one step. Left so.

## 5. Stations

No code. A cable's station is an ordinary station: a round dot far out, from zoom 14 a white box with a dark rim round both cables, grey riders filling it from the middle outwards. At 20 m its box is about as long as it is wide, close to her mockup. **If the picture shows it clearly oblong or sharp-cornered, say so in the report and change nothing.**

## Tests and run

- Rust: `t7883_cabins_go_round_at_both_ends` also asks `drawn_phases`: at each arrival and departure the cabin is h before and after the stop, times never go back, the last place is h past the end, and the next run starts h in. A rail line's list is its profile's own.
- Rust: towers of a 1,000 m piece with one corner at 400 m: the corner, and none more than 300 m from the next; two pieces joined end to end keep that; none at a station.
- networkEval.test.ts already holds the shader's text and the twin together: add a cabin going round. strokeWidth.test.ts: the new look in its list of names, and the width function gives today's answers for every look there is.
- `agent_cargo.py test --full`, typecheck, `test:ts`, `held-saves.mjs` against master (no line's phases may change). `edit-work.mjs --saves typical`, then `--saves big`: the towers' list walks every piece on each edit.
- One game run: no button makes a cable yet, so lay it with `edit` items (route kind 7), as stage 1's tests do: three stations, a bend of about 40 degrees, one stretch over 600 m, a line, constructed, beside a double train track and a monorail with a line each. Watch one cabin through the middle station and round an end.
- **Pictures, for the planning session to show Anita before stage 4**: zoom 13, 15, 17 and 19 in Line view, 17 in Track view, light and dark, the end station with cabins going round, and one planned cable.
- Budget row: Edit speed, plus Rust tests. No timed run.

## Strings, changelog, docs

No strings. No changelog item: no player can make one yet. docs/ui-map.md: "Widths and double track" (the cable and its towers), "Trains" (cabins). docs/code-map.md if a file is new.

## Production files

- `trainworld/sim/src/track/params.rs#TOWER_GAP_M`
- `trainworld/sim/src/track/service.rs#drawn_phases`
- `trainworld/sim/src/track/wasm/service.rs#push_phases`
- `trainworld/sim/src/track/wasm/kept.rs#meta_rows_of`
- `trainworld/sim/src/track/wasm/touched.rs#stamp_phases`
- `trainworld/sim/src/track/wasm/snapshot.rs#cable_towers`
- `trainworld/app/src/workers/clockMain.ts#*`
- `trainworld/app/src/workers/protocolState.ts#ClockState`
- `trainworld/app/src/map/networkTypes.ts#*`
- `trainworld/app/src/map/trackStrokes.ts#strokeLooks`
- `trainworld/app/src/map/strokeWidth.ts#*`
- `trainworld/app/src/map/strokeWidth.test.ts#*`
- `trainworld/app/src/map/rendererShaders.ts#*`
- `trainworld/app/src/map/rendererDraw.ts#*`
- `trainworld/app/src/map/lineAhead.ts#*`
- `trainworld/app/src/map/pick.ts#*`
- `trainworld/app/src/map/drawnJoins.ts#*`
- `trainworld/app/src/map/markData.ts#*`
- `trainworld/app/src/map/networkMarks.ts#buildMarks`
- `trainworld/app/src/map/gradeMarks.ts#*`
- `trainworld/app/src/map/networkLines.ts#*`
- `trainworld/app/src/map/trainEval.ts#*`
- `trainworld/app/src/map/terminalBays.ts#terminalEnds`
- `trainworld/app/src/map/networkEval.test.ts#*`
- `trainworld/docs/ui-map.md`

## Left after this

Stage 4 (the icon, starting at +3, a tower a click, key 2, the price, words; towers while drawing), 5 (trips), 6 (docs and wiki). Before stage 4 Anita words track goal 4.

**Done when** a cable laid by an edit looks like her mockup close in and like a thin line far out, its cabins never lie on one another in a station, and every other kind of track and train is drawn and timed as before.
