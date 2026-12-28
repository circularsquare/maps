# T-7883, next landing: cable cars drawn

**Call made mid-build, 12-28 11:31 (orchestrator, answering t7883b's question 1):** Yes to your recommendation: t7883b is your tree. Its Vite now runs at http://localhost:6150 from that tree (no file watching: POST /__fresh between games, while none is open). Put in a cable row and the planned tower rule, both as the plan has them so they can stay, build the WASM with agent_cargo.py wasm, and open an empty game with play.mjs start --port 6150. Take the one picture: clicks straight on, 30 degrees off and 90 degrees off, each with one tower. Save it as artifacts/trainworld/scratch/t7883b/towers.png and judge it yourself against section 1: if every click shows one tower and none stands visibly off its bend, tell me the path with question.py and carry on building without waiting for the answer. If not, stop and report. Question: "Stage 4 requires the click picture before implementation. No game is open per launch, t7883 does not exist here, and the assigned tree is t7883b. Can you host t7883b for the probe or authorize a different way to get the picture? I recommend a hosted game in t7883b with a temporary cable row and the planned tower rule for the picture, since master has no button and skips straight nodes. Please confirm the tree and how to proceed."

**Call made mid-build, 12-28 11:52 (orchestrator, answering t7883b's question 2):** The picture looks right: five towers, one on the curve at each bend. Go on with stage 4. New modes looks at it too and may write to you if something should change. Question: "Please judge C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7883b/towers.png. Five clicks at +3, continuing straight, then 30 degrees and 90 degrees off. I see five towers and both bends have one tower on the curve. Go on with stage 4? I will proceed as you directed unless you flag a problem."

**Call made mid-build, 12-28 11:53 (orchestrator, to t7883b):** New modes on towers.png: places and count are right, keep the tower rule as built. One change to the look, in app/src/map/gradeMarks.ts, the M_TOWER part of the fragment shader. At this zoom the two cables are about as far apart as a track is wide, so the two thick pieces touch and the tower reads as a solid block; Anita asked for 'little bar shapes', 'maybe not a block'. Shorten the pieces along the cable when the cables are close: in 'grip', use vec2(min(0.7 * track, 0.25 * u_tower.x), 0.35 * track) in place of vec2(0.7, 0.35) * track. At close zoom nothing changes. The 0.25 is my estimate, not run: at the zoom of towers.png the tower should look like a narrow bar across both cables with the white dot in it; adjust the number if it doesn't. No picture just for this: check it in the pictures stage 4 takes anyway, one at this zoom and one close up, both with a line on the cable, and list the change in your report.

**Call made mid-build, 12-28 11:54 (orchestrator, answering t7883b's question 3):** Yes to both. A planned branch mid-piece (nonempty blueprint_nodes) is refused with Branch, the same as a built one; Pair is for a wrong track count or way. If both are true, give Pair first only if fixing the count is what lets the player go on; otherwise Branch. Translations are deferred: English only, docs/text-style.md line 34 wins over the plan's 16 languages. List every new string in your report. Question: "check_edge combines wrong track count or way with nonempty blueprint_nodes (a branch planned mid-piece in t7883_what_a_cable_refuses). Plan says Pair for check_edge and Branch for check_node_with. Should a planned mid-piece branch get Branch too? I recommend Branch for blueprint_nodes and Pair for wrong count or way so the player gets the actual reason. Also confirm translations deferred per text-style until English review, since plan says all 16 languages."

**Call made mid-build, 12-28 11:59 (orchestrator, answering t7883b's question 4):** Right idea: flat-priced stations get their own row, no platform or water charge, price from the row's own cost and count. But don't let 0 tracks secretly mean flat: if the row is a named struct or JSON, give it an explicit field for the price kind (flat or by track), part of the grouping key, and let Blueprint.tsx read that. Only if the row is a fixed table of numbers, where a new column means touching every reader, use tracks 0 through one named constant on each side with a comment. Add one Rust check that a cable station and a train station at the same level stay two rows. Question: "Blueprint.tsx derives a station price breakdown using the train formula. net/costs.rs groups station rows by level, tracks and wet, without a kind. I propose tracks 0 for StationPrice::Flat on station rows only (never a track count for stations on track), wet false, and use the existing baseCostPer + stationsFactor from row cost and count. This avoids merging with train stations or inventing a platform or water charge. OK or prefer another shape?"

**Call made mid-build, 12-28 12:06 (orchestrator, answering t7883b's question 5):** Your recommendation: a cable station is always Side with two tracks, Auto too, at its flat price, and the bar hides the platform template and the count while it points at a cable. Enforce it in add_station_as (one rule by track kind, not only in the bar), so a paste or an old choice remembered by the browser can't bring another template in. If T-7883-bar-plan.md says something else about templates, the plan wins; tell me in the report. Question: "add_station_as has no ring restriction on templates. However island platforms can add spread_price above the flat station price, and single or outer templates can omit one side or ask for extra tracks. I recommend cable uses Side with 2 always, in Auto too, hide templates and count when over a cable, so it always costs 10M. Or keep templates and spread charges as for rail? The packed quote uses both named constants as directed."

**Call made mid-build, 12-28 12:07 (orchestrator, to t7883b):** New modes on cable station layouts: agreed with your question 5's answer, a cable station is always side platforms on its two tracks at the flat price, and the bar hides the layout and the count. The plan says nothing else. One thing about where: not only in add_station_as. preview_station_pick (the box under the pointer) builds its own Pick and never goes through station_at, so with an island remembered from rail the box could show, or refuse, something else than the click builds. Put the rule in one small helper that turns a Pick into the cable's own by the piece's track kind, and use it where a Pick meets its piece on both ways in: preview_station_pick and station_on_edge (before resolve_edge_pick and place_planned, which must get the same Pick). One case in t7883_what_a_cable_refuses: an island pick on a cable gives a side station at the flat price, and the preview shows the same two platforms. Read in master's code, not run.

**Call made mid-build, 12-28 12:28 (orchestrator, to t7883b):** Review passed (C:\Users\anita\projects\maps\artifacts\trainworld\review\t7883b-T-7883-code-written-20261228122417692214-neon.md). Finish the tests, notes and changelog.

**Call made mid-build, 12-28 12:29 (orchestrator, answering t7883b's question 1):** Leave it to New modes, as the plan says: no raw item. Say in the report that none was added and why, so the landing doesn't ask again. Question: "Resume says finish changelog, approved plan says no item beyond the new modes one. I see no collective new modes item mentioning cables in next.json. Should I add a raw track item for folding into the group, or leave it to New modes? I recommend leaving it to New modes as planned unless you want the raw item."

**Call made mid-build, 12-28 12:48 (orchestrator, answering t7883b's question 2):** Yes: fix the selector and rerun once to finish hide and level restoration. Then report with the full paths of the pictures (bar, drawing, running, close up of a tower, hidden); New modes judges them before anything lands. Question: "Closing game check: first probe missed selecting Cable car station after key 2 (defaults to Train). Retried with explicit choice and reached a running 3-stop line, 12 cabins each period, no issue, bar/drawing/running/close pictures saved. Probe selector for Settings then matched two ancestor sections before Hide. Per one setup retry rule may I rerun with the selector fixed to .settings-sec to finish hide and level restoration? I recommend yes."

**Call made mid-build, 12-28 12:50 (orchestrator, to t7883b):** New modes on the stage 4 pictures. Towers: right in all of them, a narrow bar at the drawing zoom and two pieces with a dot close up; keep them. The bar, the bends, the end stations: right. Two things before this lands.  1. The cable's upkeep, left out of the bar plan (my fault). drawing.png shows about 0.6 km of cable adding $40k a day: cable still pays a train viaduct's $50k a km, and its stations a train station's. The figures Anita saw and agreed 12-24 are $10k a km at every level, and $2k a station plus $10 a rider.  - Track: `upkeep: 0.2` in CABLE_TRACK. Every level from +1 up has the same $50k rate, so that is $10k; `upkeep_cut` stays 0.  - Station: a StationRate of its own that reads `upkeep_rates().port` (20, so $2k) and the ordinary `rider`. In the app `stationUpkeepOf` (game/regionRules.ts) picks by `tram` and `brt`; give it the cable's case from the station's kind, and check riderRate still gives a cable stop `rider`, the $10. No one-platform share: a cable station always has two.  - Tests: extend the ones that hold these rates today (t7883_what_a_cable_refuses or params.rs's price test in Rust, the station money test in the app): 1 km of cable $10k at +1, +3 and +5; a cable station $2k; trains, trams, ports unchanged to the bit. Regenerate trackSpecs.ts.  - Read in the code, not run. No new strings.  2. No cabin shows in running.png or close.png. I think the game had hardly run: the probe waits for clock.now() to rise by 500 and the clock in the picture still says 07:00. Let it run until the clock shows at least 07:10, then take both again: cabins on both cables, in the line's color, and in close.png one near the tower. If there are still none after ten minutes with 12 on the line, that is a fault: stop and report what you find.  Both in the same rerun as Hide. Put the day's upkeep of the finished cable, as the game shows it, in your report. checks/t7883b-probe.mjs goes before you finish.

**Call made mid-build, 12-28 13:18 (orchestrator, answering t7883b's question 3):** Keep these; no more shots. Report now, with every picture's full path, and spell out the upkeep sum in the report: kilometers, stations, riders and the 1.35, so that 19k and 957k a day can be checked by hand. The upkeep diff gets a second review after that. Question: "07:11 rerun passed. In scratch/t7883b running.png cabins show on both cables as dark gold squares with white edges, hidden.png leaves only ground rail. close.png shows both cabins and the tower, nearest cabin about 70 m before it. Day upkeep $19k fixed at 1.35x US and −$957k with riders. Keep these or take one more close shot to catch a cabin alongside the tower? I would take one more if you want it closer, waiting several game seconds and saving a sequence."

**Call made mid-build, 12-28 13:27 (orchestrator, to t7883b):** New modes passed all your pictures, and the upkeep sum is right. The second review of the upkeep (notes/T-7883-upkeep-review.md in the main checkout) found one thing: on a built cable car station's panel, the hover over Upkeep still gives the train station's text ( and  underground), because upkeepRule in StationInspector.tsx falls through for a cable. Add stationInspector.cableUpkeepRiders in the same words as portUpkeepRiders, with 'Cable car stations' as the subject, using m.upkeepPort and m.upkeepRider. Before that, look for any other text chosen by s.brt, s.port or s.tram that a cable station would fall through the same way, and fix those by the same rule. Typecheck, i18n and gates, no game run needed. Then report with Fate: done for stage 4 and list the new string; the task itself stays open for T-8151, T-8152 and T-8117.

**Call made mid-build, 12-28 13:30 (orchestrator, answering t7883b's question 1):** Leave it for the translation pass: i18n.mjs isn't a landing check, it runs at release. Name the seven keys in your report and in notes/T-7883.md so the pass picks them up, then report Fate: done for stage 4. Question: "The requested i18n.mjs fails on the seven English-only ICU select extensions in all 15 locales, not on cableUpkeepRiders. Earlier direction was English only, translations later. Should I leave this for the translation pass and report Fate done for stage 4, or complete the translation pass here? I recommend the assigned translation pass to avoid conflicting edits."

Written 12-28 by reading master e3a608b04; nothing was run. Checked the same night (notes/T-7883-draw-check.md): its fixes are in the text below, read against T-7302 landing 2's tree at 0da516b66, and line numbers are that tree's. Stage 1 is in (a2c502f43). Design: notes/T-7883-track-design.md. For stage 1's builder (Opus).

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
- **The trap**: `F_CABLE` holds the tram bit, and some places read that bit alone. Two functions in networkTypes.ts, beside `F_LOOK`, take their place:
  - `lookWidth(flags)`, the share of the full width, from the whole look: tram and busway `TRAM_WIDTH` as today, cable 0.5, anything else 1. Readers: pick.ts (209), drawnJoins.ts (80).
  - `lineLook(look)`, what a line takes from the track under it: all of a cable's look, the tram bit of a tram's or busway's as today, nothing of any other. Reader: lineAhead.ts (150).
  - The two places that go by the line's type each get a cabin's term beside the tram's: lineAhead.ts (97), and networkLines.ts `strokeFlags` (883), without which a line on a cable is drawn as wide as a train line.
  T-7999 then adds nothing in these places.
- visibility.ts `LOOK_MODES` stays without it: a cable counts as train track until stage 4 gives it a mode, as stage 1 left it.

## 2. Towers

- **Where** (simulation, one function beside `crossings_info` in wasm/snapshot.rs, `cable_towers`): for each cable piece, one at each corner the player laid (`edge_pis`), at the middle of its arc, also where the corner hardly turns; then in each stretch between two corners as few as keep them at most 300 m apart, evenly. A piece's end counts as halfway between two towers, so two pieces joined end to end keep the spacing. None within 15 m of a station's stop: the station holds the cable there. A row is x, y, the direction along the cable (at a corner the arc's middle, so the bar halves the angle), built or planned, level. Nothing is saved.
- `TrackSpec` gets no field for 300: one constant, `TOWER_GAP_M`, my guess (real ones stand 150 to 300 m apart).
- **What it costs on an edit**: one pass over `edge_kind`, a byte a piece, and an empty answer at once when no piece is a cable. For a cable piece, only its own corners and its own stations: `cuts_of(e)` and the nodes at its two ends. **Not `anchors_by_record`**, which walks every station of the map for each piece. No store of towers per piece: add one only if a measured edit says so.
- **To the page** the way flat crossings go: a list in the clock state (clockMain.ts, protocolState.ts), turned into marks in networkMarks.ts `buildMarks`, a new mark shape `M_TOWER`.
- **Shape** (gradeMarks.ts, beside `M_RAMPEND`, which is already a bar across the track at an angle): a grey bar from one cable to the other, each cable slightly thicker where the bar meets it, a small white dot in the middle (her mockup, `artifacts/trainworld/scratch/t7581/cable-mockup-2.png`: "maybe not a block per say but like a slight thickening of the cables"). Its width is the double track's drawn width, so it follows the cables as they part.
- **It keeps its place on the ground and fades** (hers; the rule in T-7941-plan.md): the monorail's fade, `PILLAR_FADE_WIDTHS`, on 300 m of ground against the bar's drawn width.
- Drawn over cables and lines, under cabins and stations. Hidden with its level and, for a planned one, with blueprints, as the other marks are. It is no "track issue": the setting that hides those doesn't hide it.
- **It answers no pointer and clears nothing**: `markRadius` in TypeScript returns 0 for it, as for `M_RAMPEND`, or hovering one says "Flat crossing"; and `clearFlat` (networkMarks.ts 199) skips it, or one-way arrows keep away from towers. Its size on screen is worked out in the shader; gradeMarks.test.ts compares the two radius functions shape by shape and needs its row.

## 3. Cabins

- `CABIN_CAR = 0.15` in networkTypes.ts (3 m of a 20 m car), in `lineCars` for a line of type `cabin`. Below 1 already means: no train sound, no train diagram, one body.
- TRAIN_VS and pick.ts: under 0.3 it is a cabin, no longer a bus. Square, 3 m or 0.7 of a train's least width on screen, whichever is larger; corners rounded by a third of its side, which makes the squircle (TRAIN_FS rounds a car by at most 2 px, so this is a branch there). `v_cab` is -1 for a cabin: under 0.5, so no driver's cab is drawn on it close in, and the sign tells TRAIN_FS it is a cabin. Color, white rim, riders filling it, stripes while trips are worked out, the selection ring: as any train, no new code.
- **Drawn from zoom 14** (`STATION_BOX_ZOOM`, where trains become cars). At 12 s and 21.6 km/h they are 72 m apart, 10 px at zoom 14; further out they would be one smear.
- How full: `accountCars` reads the type's `ridersScale` already. Check that a full cabin holds 10.

## 4. Creeping through stations, going round at the ends

Hers, 12-26: "seeing the cable cars slow down at stations and turning around at the end stations would also be nice". Two or three cabins are inside a station at once (30 s at 12 s apart), five at an end (60 s). Standing at the stop they would lie on one spot.

**The timetable doesn't change; only the phases sent to the page do.** `LineSvc::drawn_phases(run, profile)`: for a line on `ring` track the list below, for every other line its profile's own list, borrowed, not copied. The three places that read phases for the page use it, so count, table and stamp agree: `push_phases` (wasm/service.rs), `meta_rows_of` (wasm/kept.rs), `stamp_phases` (wasm/touched.rs). Everything in the simulation keeps the real profile: eras.rs asks a stopped train by its speed.

With h = 10 m, half a cable platform (a quarter of the line's shortest hop where that is less):
- **At a stop between**: from h before it on arrival to h past it on departure, at one speed (20 m in 30 s, 0.67 m/s).
- **Between two stops**: the profile's own phases, with place, speed and pull scaled so they run from h past the one to h before the next. Times stay.
- **At the last stop**: from h before the end, on at one speed for the turn's 60 s to h *past* the end, then standing. The next trip starts h into its run, which is that same spot on the other cable.

A **loop line** has no end: at its first and last stop it keeps the profile's own phases, and creeps only at the stops between.

**Past the end means coming back on the other cable.** `trainDist` and its twin `profileS` (trainEval.ts) ask it of the run itself: does its last phase lie past the run's length? Only a cabin's does, so neither needs to know the vehicle, and every other line is as today. Both stop clamping such a run at its length, and with e = length - s:
- Farther than E = 3.14 m from the end, the place is length - |e|. Nearer, it is length - (E/2 + e*e / 2E), so the cabin turns 1.6 m short of the platform's end at an even speed.
- **The turn number**, sin(90 degrees * e / E) held between -1 and 1, is what its distance to its own rail is multiplied by: 1 before, 0 at the very end, -1 on the way back. That is the half circle. `trainDist` leaves it in a global beside `g_own` and `g_stand`, 1 for every other train; TRAIN_VS and PROBE_VS both use it, and networkEval.ts `pointAt` on the page's side, so a click or the camera lands on the cabin's own cable.
- The code that keeps trains apart (trainGuard.ts) already skips every line with `lineCars` below 1, so it never sees a cabin go back along its run.
- terminalBays.ts `terminalEnds` answers null for a cabin line: no bay, nothing past the end.
- `arriveS` (when it is at its last stop) becomes the end of the turn, 60 s later. Its readers are the guard and the sounds, which skip cabins, the bays, which are null, and the speed in a cabin's tag.
- A cabin's tag says 2 km/h in a station and 1 while going round. Between stops its speed reads up to a twentieth low on a 400 m hop. Left so.
- A cabin's fill changes as it passes the stop's middle, in one step. Left so.

## 5. Stations

No code. A cable's station is an ordinary station: a round dot far out, from zoom 14 a white box with a dark rim round both cables, grey riders filling it from the middle outwards. At 20 m its box is about as long as it is wide, close to her mockup. **If the picture shows it clearly oblong or sharp-cornered, say so in the report and change nothing.**

## Tests and run

- Rust: `t7883_cabins_go_round_at_both_ends` also asks `drawn_phases`: at each arrival and departure the cabin is h before and after the stop, times never go back, the last place is h past the end, and the next run starts h in. A rail line's list is its profile's own.
- The same test (track rule R115's) asks for the towers, no new test: a 1,000 m piece with one corner at 400 m has one at the corner and none more than 300 m from the next; two pieces joined end to end keep that; none at a station; a map without a cable gives an empty list.
- networkEval.test.ts already holds the shader's text and the twin together: add a cabin going round, place and turn number, and a train whose run ends at its length: as today, turn 1. gradeMarks.test.ts: the tower's row. strokeWidth.test.ts: the new look in its list of names, and the width function gives today's answers for every look there is.
- `agent_cargo.py test --full`, `agent_cargo.py wasm`, typecheck, `test:ts`. No held-saves run: no save code changes, that check never reads phases, and `drawn_phases` hands every other line its own list. `edit-work.mjs --saves typical`, then `--saves big`, against master: neither has a cable, so they show the empty pass. In the game run below, also time `cable_towers` once and report it with the number of cable pieces.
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
- `trainworld/sim/src/track/wasm/polylines.rs#line_polylines_by`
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
- `trainworld/app/src/map/networkEval.ts#*`
- `trainworld/app/src/map/networkEval.test.ts#*`
- `trainworld/app/src/map/gradeMarks.test.ts#*`
- `trainworld/sim/src/track/wasm/tests/fleet_tests.rs#t7883_cabins_go_round_at_both_ends`
- `trainworld/docs/ui-map.md`

## The pictures, judged 12-28 (artifacts/trainworld/scratch/t7883-draw)

- **Towers: the wider ones**, as wide in every view as in the Level view. At the bare track's width the line hides them.
- **End station: the line stops where the cabins turn, on both cables.** The extra half platform on one cable comes from `line_polylines_by`'s "Terminal rows" (wasm/polylines.rs, part b), which adds the platform beyond the stop for the run that arrives. Skip it for a line on `ring` track: one condition. The grey cables still run on to the platform's end. The cabins use the near half of the box; left so.
- The rest is as planned: thin cables, cabins in the line's color with a white rim, creeping, going round.

## Left after this

Stage 4 (the icon, starting at +3, a tower a click, key 2, words; towers while drawing; its own mode in visibility.ts; **both prices**: US$10M a km, and **US$10M a station at any level**). Today a cable's station costs what a train's does, over US$90M raised. `station_flat` can't say "the same at every level" yet: without a share it still adds the train formula's step for the level (cost.rs `station_cost_k`), so it needs that one answer more. Then 5 (trips), 6 (docs and wiki). Before stage 4 Anita words track goal 4.

**Done when** a cable laid by an edit looks like her mockup close in and like a thin line far out, its cabins never lie on one another in a station, and every other kind of track and train is drawn and timed as before.
