# T-4484 plan: monorail at crossings and ramps (stage M2 of T-4335)

**Call made mid-build, 12-20 18:59 (orchestrator, to t4484):** FYI from the orchestrator, no action now: t7219 also changes net/derive.rs derive_with (3 lines). Keep your change there as small as the plan needs; whichever lands second rebases and merges both.

**Call made mid-build, 12-20 19:06 (orchestrator, to t4484):** Review PASS (artifacts/trainworld/review/t4484-review.md, Neon): no findings to fix. Run your full Rust tests (agent_cargo.py test --full), npm run check, gates.mjs --change feature, write your notes and changelog item, and report. As always: ask before changing any test's expected result, loosening a check or changing a rule.

**Call made mid-build, 12-21 02:11 (orchestrator, to t4484):** Your finished work is being landed: T-4483 is on master, and the rebase stopped on docs/track-and-service.md, docs/track-rules.md, notes/T-4335.md and sim/src/track/params.rs. Settle those four (master's text for anything T-4483 or another landing changed since, your additions on top; track rules stay within their word limits), then agent-tree.mjs continue t4484 until the rebase is done. Change nothing else. T-4485 (tree t4485) builds on yours, so say in the report which lines you settled by hand.

Written against the t4335 tree (T-4483 built, rebased on master after 1efda34de; join rule R109). Paths are under `trainworld/sim/src/track/` unless they start with `app/`, `docs/` or `wiki/`. Line numbers in the readers are from that tree. Nothing here was run.

**Differs from the task text, plainly:** the task names three facts to become row values (who gives way at a flat crossing, monorail's ramp length, street lead-ins). Two of them pick out the same kinds as the row's existing `road_crossings` flag (street tram, tram, busway: the kinds whose vehicles drive on sight like road traffic). So they become one field, `on_sight`, which replaces `road_crossings`, instead of two new booleans that would have to stay in step with it. The ramp lengths become two number fields.

## Her calls, built in
- 12-20 "lets allow monorail crossing other track flat. it just has a flat junction": monorail crosses any track on its level flat (R10, unchanged). No refusal, no forced ramp.
- "monorail below ground is a refusal ... should not be offered in the UI": built in T-4483 (`lowest_level`). Here it only means the ramp switch's "under" try is refused inside the sim and the route falls back to over or flat; no player meets it.
- "no snapping always fine"; "yeah" / "not now" on curve and slope extras: no extra rules here.

## Goals
- **Track 4** (a drawn track is refused only in the listed cases): kept. No new refusal; a crossing is never refused for being monorail.
- **Track 8** (fewer rules): rows added 0, removed 0, wording changed 0. R10 already covers any two kinds crossing flat. Giving way, ramp lengths and lead-ins are values in a kind's row (docs/track-and-service.md), like curves and prices, not rules on the rules page. The only row edit is R10's test column gaining the new crossing test; its wording stays.

## Simplest model and invariant
- **Invariant: every way monorail differs is a value in its `TRACK_SPECS` row; no code tests `family` to mean "tram".** After this landing no `family != 0` reader means "street-like" (derive.rs:602, capacity.rs:803-805, route.rs:1197, params.rs:614/619 all go).
- **`on_sight: bool`** (replaces `road_crossings`, opposite sense): true for street tram, tram and busway; false for rail, high speed and monorail. Its readers:
  - roads: an on-sight kind pays no road crossings (the five existing readers, flipped);
  - flat crossings: an on-sight track gives way to a track that is not (`push_crossing_tracks`), and `crossing_trams` counts on-sight tracks (the map's broken stroke, "Trams yield here");
  - drawing: an on-sight kind's routes take street lead-ins (`tram_ends`).
- **`ramp_floor` and `ramp_aim: f64`** in the row, read where `TrackKind::ramp_floor()` / `ramp_aim_floor()` are read today: rail and high speed 120 / 160 m, tram kinds and busway 80 / 100 m, monorail **100 / 135 m**.
  - 135 m aim: a 6% grade, the design's figure (notes/T-4334.md 2.1, JICA, Hitachi).
  - 100 m tight floor (8%): the length whose ramp speed is exactly monorail's 80 km/h (100 x 0.8), so even the tightest ramp never slows a monorail. The T-4335 plan left this to this plan; decided, no ask.
- **"Never under" needs no code.** With the ramp switch on, `shaped` (wasm/bridges.rs) tries up first from level 0 or above; the down try from ground puts monorail at -1, which `check_edge` refuses (T-4483), so `route_op_ramped` falls back to a shorter ramp and then a flat crossing. A kind test in `shaped` would be a second copy of `lowest_level`. Only a test is added.
- **Why nothing simpler works:** keeping `family != 0` makes monorail a tram in three places (it would give way to trains, take 80 m ramps and street lead-ins); a kind test per place is an if-chain per mode; two new booleans beside `road_crossings` would always hold the same kinds.

## Changes
- **params.rs**
  - `TrackSpec`: `road_crossings` becomes `on_sight` (doc: "Vehicles drive on sight like road traffic: no road crossings paid, they give way at flat crossings, and drawn routes turn onto streets"); new `ramp_floor`, `ramp_aim`; `ramps_over` goes (see Deletes).
  - `REGULAR` and the high-speed row: `on_sight` false, `RAMP_FLOOR`, `RAMP_AIM_FLOOR`. Street tram, tram, busway: `on_sight` true, `TRAM_RAMP_FLOOR`, `TRAM_RAMP_AIM_FLOOR`. Monorail: `MONORAIL_RAMP_FLOOR` 100 and `MONORAIL_RAMP_AIM_FLOOR` 135, new consts beside `MONORAIL_KMH`; the rest from `..REGULAR`.
  - The consts `RAMP_FLOOR` etc. stay: the wiki pages and the ramp tests read them. Their doc comment names monorail's pair too.
- **Readers of the floors**, now `kind.spec().ramp_floor` / `.ramp_aim`: geom.rs `Ramps::of`; net/validate.rs `crossing_issue`; wasm/bridges.rs `ramp_tries`; wasm/flyover.rs `lay_flyover`; wasm/rebuild.rs `plan_edges`.
- **Road readers**, `road_crossings` to `!on_sight`: net/costs.rs `pair_price`; net/derive.rs `derive_with`; net/edit.rs `add_roads`, `price_of_fit`; world/ops.rs `road_charge_of`.
- **net/derive.rs `crossing_trams`:** counts edges whose kind is on sight; doc says "tracks that give way (trams, busways)".
- **capacity.rs `push_crossing_tracks`:** the two family tests become on-sight tests: an own track not on sight crossed by an on-sight one gets no resource; `yields` when own is on sight and other is not. Comment and the `Tag::Crossing` doc (capacity.rs:89) say on-sight track. `build_crossings`' doc: "a train route crossed by an on-sight route".
- **wasm/route.rs `route_op_as`:** `is_tram` becomes `street_leads = self.route_kind.spec().on_sight && ...`; the T-2997 comment names on-sight kinds.
- **app/src/game/trackKinds.ts:** drop `roadCrossings` from `TrackSpec` and the five rows (no reader; T-4486 adds monorail's row without it). `family`'s doc gains "3 monorail".
- **docs/track-and-service.md:** the ramp floor paragraph (about :259-264) adds "100 m on monorail (8%, 80, its top speed)" and the aimed "135 m on monorail"; the flat-crossing paragraph (about :1321-1327) says "A tram or a bus on a busway (track run on sight)" yields to a train or monorail, and that monorail yields to no one. The road crossings paragraph (:2478) needs no change. **docs/track-rules.md:** R10's test column adds the new crossing test.

## Deletes
- `TrackSpec::ramps_over` and its six values: read by nothing but a test (params.rs:908). The ramp switch works for every kind; this flag was the design's "auto ramp" (notes/T-2921.md:147) and was never wired.
- `TrackKind::ramp_floor()` and `ramp_aim_floor()`: the row is the one way to read them.
- `road_crossings` (renamed), the `family != 0` tests listed above, `roadCrossings` in app/src/game/trackKinds.ts.

## Readers, from a search (owner: params.rs `TRACK_SPECS`)
- **`road_crossings` / `on_sight`:** net/costs.rs:297; net/derive.rs:133; net/edit.rs:766, :844; world/ops.rs:1055; params.rs:908, :932 (tests); app/src/game/trackKinds.ts:23, :33-38 (unread). New: net/derive.rs:602; capacity.rs:803-805; wasm/route.rs:1197.
- **`crossing_trams`** (owner: net/derive.rs): net/derive.rs:282, :593; capacity.rs:1026; wasm/kept.rs:1512, :1532; snapshot.rs:244, :256 (docs); net.rs:1104, world.rs:384 (docs). The app reads only the count: app/src/workers/clockMain.ts:326, :705, :710 (`packCross`), app/src/map/markData.ts:36-39, app/src/map/gradeMarks.ts:205. No app change: the hover "Trams yield here" stays right.
- **`push_crossing_tracks`** (owner: capacity.rs): capacity.rs:835 `build_crossings`, :1061 `build_crossover_diamonds` (diamonds lie within one crossover, so one kind). `yields` readers: capacity.rs:147, :156.
- **Ramp floors:** geom.rs:511; net/validate.rs:138; wasm/bridges.rs:289-291; wasm/flyover.rs:472, :474; wasm/rebuild.rs:1352, :1357; `ramp_tries` called at wasm/route.rs:76. Consts in tests: geom.rs:1046-1077; wasm/ramp_speed_tests.rs:62-91; wasm/water_gap_tests.rs:153. Wiki: wiki/levels-and-tunnels.md:31 and wiki/read/train-speed.md:24 (`RAMP_FLOOR`, kept). Player text: app/src/game/issues.ts:189-190 shows the floor from the issue (`Geom:RampTooShort:<m>`), so monorail's 100 m needs no new string.
- **Street lead-ins:** wasm/route.rs:1197, :1205-1206 (`tram_ends`, wasm/stroke.rs:753).
- **`ramps_over`:** params.rs:409, :451, :477, :501, :525, :550, :908.
- **Under/over:** wasm/bridges.rs:171 `shaped`; wasm/route.rs:1055-1086 `route_op_ramped`; net/validate.rs `check_edge` (T-4483's `lowest_level`).
- **Right as is:** wasm/draw.rs:413, :425 (the tool keeps monorail as its kind); wasm/stroke.rs:27, :879; wasm/flyover.rs:315, :371 (automatic flyovers rail only, design 2.2); upgrades.rs:66; wasm/links.rs:476-480 and wasm/rebuild.rs:1655-1660 (retype targets 1-3: monorail is alone in its join group, so never a retype target, R109).

## Edit time and derived state
- **Edit time ok.** Every change reads a row field where a family was read; no new scan. Monorail's refused "under" try costs one sketch where the "over" try failed, the same count as rail's under try today.
- **Derived state: none.**

## Tests (copy the fixtures named)
- params.rs `kind_tests`, `t4484_on_sight_and_ramps_are_row_values`: `on_sight` true for exactly street tram, tram and busway; floors and aims as listed above for all six kinds. The asserts at :908 and :932 read `on_sight` (same meaning, opposite sign: no expected result changes).
- wasm/ramp_speed_tests.rs `t4484_monorail_ramps_aim_for_135_m_down_to_100`: copy the tram part of `a_short_ramp_is_steeper_and_slower_down_to_the_floor` with `set_route_kind(5)`: 600 m of room keeps 135 m ramps at 80 km/h; 100 m builds at 80 km/h; 95 m is refused naming 100.
- wasm/ramp_tests.rs `t4484_monorail_ramps_over_rail_and_never_under`: give `cross` the drawn kind. Monorail at ground across rail with the switch on reaches +1 with no flat crossing; off, one flat crossing. Then a second rail line at +1 just beside the first (x 1520) blocks the over ramp: Regular drawn the same way goes down to -1 (shows the scene blocks "over"); monorail stays at ground with one flat crossing.
- wasm/tram_tests.rs `t4484_a_tram_gives_way_to_monorail_and_monorail_to_no_one`: give `tram_over_train` and `train_over_train` the kind of the vertical track. Tram over monorail: the asserts of `a_tram_yields_to_a_train_at_a_flat_crossing` hold, with monorail's passes at 150 s. Rail under monorail: `crossing_trams` of the crossing is 0 and both lines own a crossing resource, neither yielding.
- **Stop rules:** if `a_tram_yields_to_a_train_at_a_flat_crossing`, `a_short_ramp_is_steeper_and_slower_down_to_the_floor`, `at_grade_the_route_ramps_over_and_off_it_crosses_flat`, `rail_and_tram_track_join_and_cross_flat` or any road-crossing price test changes result, stop and report: rail, tram and busway must behave as today. If a train line can't be set on monorail track before T-4485, stop and report rather than add line support here.
- Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`; `npm run check --prefix trainworld/app`; `node trainworld/checks/track-rules.mjs`; `node trainworld/checks/gates.mjs --change feature`.
- Budget: "Trip figures, sim" without `--full` (no save holds monorail, so no route or capacity moves). No WASM build or game run.

## Production files
- trainworld/sim/src/track/params.rs#TrackSpec#REGULAR#TRACK_SPECS#MONORAIL_RAMP_FLOOR#MONORAIL_RAMP_AIM_FLOOR#RAMP_FLOOR#ramp_floor#ramp_aim_floor#kind_tests
- trainworld/sim/src/track/net/derive.rs#crossing_trams#derive_with
- trainworld/sim/src/track/capacity.rs#Tag#push_crossing_tracks#build_crossings
- trainworld/sim/src/track/wasm/route.rs#route_op_as
- trainworld/sim/src/track/net/costs.rs#pair_price
- trainworld/sim/src/track/net/edit.rs#add_roads#price_of_fit
- trainworld/sim/src/track/world/ops.rs#road_charge_of
- trainworld/sim/src/track/geom.rs#Ramps
- trainworld/sim/src/track/net/validate.rs#crossing_issue
- trainworld/sim/src/track/wasm/bridges.rs#ramp_tries
- trainworld/sim/src/track/wasm/flyover.rs#lay_flyover
- trainworld/sim/src/track/wasm/rebuild.rs#plan_edges
- trainworld/sim/src/track/wasm/ramp_speed_tests.rs#t4484_monorail_ramps_aim_for_135_m_down_to_100
- trainworld/sim/src/track/wasm/ramp_tests.rs#cross#t4484_monorail_ramps_over_rail_and_never_under
- trainworld/sim/src/track/wasm/tram_tests.rs#tram_over_train#train_over_train#t4484_a_tram_gives_way_to_monorail_and_monorail_to_no_one
- trainworld/app/src/game/trackKinds.ts#TrackSpec#TRACK_SPECS
- trainworld/docs/track-and-service.md (ramp floors, flat crossings)
- trainworld/docs/track-rules.md (R10 test column only)

## What the player will see
Nothing after this landing: no tool lays monorail until T-4486, and rail, tram and busway behave exactly as now (the same road prices, ramps, lead-ins and giving way). Once monorail can be drawn: monorail drawn across other track on its level crosses it flat; with the ramp switch on it ramps over instead, never under. A tram or busway crossing monorail gives way to it, as to a train; monorail gives way to no one. Monorail ramps are 135 m a level where there is room and as short as 100 m where there isn't, and even then a monorail keeps its 80 km/h. Drawn monorail leaves track with the ordinary lead-in curves, not the tram's tight turn onto a street.

## Not asked for
- Idea: monorail at a flat crossing with rail is a "flat junction" in her words. Real beams can't cross rail at grade at all. Should monorail give way to trains there (as trams do), so a busy railway isn't held up by it? I kept her plain reading: neither gives way, like two railways.

## Estimate
- About 130 lines: row fields and consts 30, readers 20, deletes 15, tests 55, docs 10. Similar: T-6484 (ramp floors by kind, +93/-55) took 89 min launch to landing; the T-4335 plan put this stage at 60-75 min.
- **60-75 min, Gemini Neon.**

VERDICT: simplest
