# Track test scenes

Ready-made track scenes for sim tests, in `sim/src/track/wasm/tests/scenes.rs` (`crate::track::wasm::test_util::scenes`).
A track test names the scene it starts from and varies it only by player edits after it is built, instead of building
its own setup.

## Rules every scene keeps

- Outside a scene, lay track with the player's tools or `test_util::lay_piece(&net, id, data)`.
  Reserve `test_util::from_old_save(id, data)` for an older save's shape or a deliberate break a rule check must catch.
  `checks/gates.mjs` refuses new raw track writes in sim tests.
- **Laid only with the player's tools**: the route tool at the final track count, the station tool (`add_station_as`
  with a template), lines, construct, upgrades bought as the player buys them. No raw `Op` edits, no retracking a laid
  piece.
- **Rule checks as it is built, and after**: every edit, the scene's and the test's own, runs with I3 (placed rails
  never move, nor does their height by over 5 cm) and I4 (preview equals edit) noted; when the scene is finished each scene line must run (not broken) and
  pass I1 (its cycle closes) and I2 (its stops are where its trains stand), with nothing noted (I0, I3, I4). The rules: `track/invariants.rs`. A scene the tools refuse, or that
  breaks a rule, fails naming the step.
- **Built, with money no object** (`api_rich`), right-hand running, auto crossovers on. `straight` and `chain` leave
  blueprints for the test to finish. `straight_on` and `chain` keep the API settings supplied by the caller.
- **Named handles**: each scene returns a struct with the api (`a`) and its stations, lines, joint nodes and pieces.
  Piece handles are looked up after building (a Terminal's scissors split the piece it lays on); a test that edits
  the scene looks pieces up again (`piece_near`, `station_named`, `node_near`).
- Coordinates are the sim plane, metres, along y = 0 unless named.

## Scenes

| Builder | Shape | Handles | For |
|---|---|---|---|
| `double_line()` | Double track 0..3000. West (300) and East (2700), 120 m, Terminals bought after the line so their scissors are laid; Mid (1500), 60 m (`PLATFORM_MIN`). Line L: West, Mid, East | `west`, `mid`, `east`, `line`, `main` (piece under Mid), `west_end`, `east_end` (open track ends) | The basic setup: a running two-way line with Terminals; minimum platform length |
| `single_loop()` | Single track 0..6000. West (300) and East (5700), one 60 m platform south of the track, trains reversing there; Loop (3000), two 60 m platforms on the passing loop the station tool lays. Line L: West, Loop, East | `west`, `loop_station`, `east`, `line`, `loop_piece` (the loop's double) | Single-track working: passing loops, turn-back at one-platform ends |
| `eased_joint()` | Double drawn at 12 m spacing 0..1500 meets a double at 4 m 1500..3000 (T-5418's 12 m meets 4 m joint); a single leaves the 4 m double's end into a 150 m curve to (3500, 400). Wide (600) and Narrow (2400), 120 m. Line L: Wide, Narrow | `wide`, `narrow`, `line`, `taper`, `single_joint` (inline nodes), `wide_piece`, `narrow_piece`, `single` | Lateral eases and stored offsets across joints, single meeting double, tight curves |
| `y_junction()` | Double trunk 0..5000; a double branch leaves it at 2500 for (4500, 2000). Trunk (600), Main (4400), Branch (4150, 1650), 120 m. Line M: Trunk, Main; line B: Trunk, Branch | `trunk`, `main`, `branch`, `main_line`, `branch_line`, `junction`, `trunk_piece`, `main_piece`, `branch_piece` | Junctions, two lines sharing a trunk, branch routing |
| `four_track()` | Four tracks 0..4000, one piece. A (500), B (2000), C (3500), 120 m, two island platforms across all four tracks. Line Local: A, B, C; line Express: A, C | `st_a`, `st_b`, `st_c`, `local`, `express`, `main` (piece under B) | Multi-track pieces, island platforms, two lines on one corridor. `four_track_in_pairs()`: the two tracks of each line side by side |
| `single_off_double(curve)` / `single_curve()` (a 150 m curve) | A single to `joint` (1500, 0), where a double drawn on from it runs to 0, its end eased onto the single. With a curve radius the single comes from (2180, 1040) through a curve (corner (1620, 0)); with `None` it runs straight from (2800, 0). Double (600, 120 m); Loop ((1900, 520), straight (2200, 0)), two 60 m platforms on the passing loop the station tool lays; End ((2124, 936), straight (2680, 0)), one 60 m platform, trains reversing. Line L: Double, Loop, End | `double`, `loop_station`, `end`, `line`, `joint`, `double_piece`, `single` (the single leaving `joint`, the curve on it), `loop_piece` | A two-way single meeting a double at an eased end, stations and loops near a joint, tight curves on single track |
| `joint_station()` | Doubles W (0) - X (2000) - M (4000) - Y (6000) - E (8000) and a single X - Y bowed 400 m north, so X and Y are junctions. West, Mid and East, 200 m, placed with the station tool on the nodes W, M and E (as anchors). Line L: West, Mid, East, keeping its return. Then Add a track on X - M - Y: Mid stands on a joint of three tracks, its platforms on its home piece's two southern tracks | `west`, `mid`, `east`, `line`, `x`, `y` (junctions), `xm`, `my` (the three-track pieces) | A station placed at a joint between pieces: its home piece, track keys and stop sides (T-5600); `piece_between` finds a piece by its nodes |
| `split_doubles(api)` | Double trunk 0..2000 splits into two double branches bowed 400 m north and south, rejoining at 4000; double trunk 4000..6000. W1 (500), W2 (1400), S1 and S2 (2350 and 3650, on the south branch), N (3000, 400), E (4800), 120 m. No line pre-built | `w`, `south`, `north`, `east` | One direction of a line down each of two double branches (T-7496) |
| `teardrop_tail()` / `teardrop_tail_len(stem_len)` / `teardrop(TeardropShape)` | A single tail 0..400 meets a double drawn on from it at `tail_joint`; the double runs `stem_len` (default 3600 m, `junction` at 4000) to `junction`, where two straight legs of `loop_tracks` (default 2) leave east by (+1000, ±400), joined by an arc around through K (`junction + 2000`, 0), all three scaled by `loop_scale` (default 1, about 5.3 km round). First (700), Mid (2400), K, 120 m (one platform on a single loop), no Terminal. No line pre-built; tests add the line they need (e.g. `First, Mid, K` or a balloon lap) | `first`, `mid`, `k`, `tail_end`, `tail_joint`, `junction`, `stem` (double under Mid), `loop_out`, `loop_back` (the legs) | Balloon loops: a lap turning on track behind its first stop, laps going around both ways, long-stem reversal at Mid, loop marker parity |
| `straight(tracks, len, stations)` / `straight_on(api, ..)` (another running side) | `tracks` west to east 0..`len`; a 120 m station at each `(x, name)`, side platforms on 1 or 2 tracks, islands across more. Not built, no line | `stations` (in the order given) | A plain corridor with the test's own stations, lines and crossovers |
| `double_ring()` | A plain closed double-track oval: four curved pieces meeting tangentially at west (-2000, 0), north (0, 1500), east (2000, 0) and south (0, -1500). A (-800, 1500), B (800, 1500), C (800, -1500) and D (-800, -1500), 120 m, side platforms placed partway along each piece. Built, no line | `a` (the api), `st_a`, `st_b`, `st_c`, `st_d` | Closed rings, loops that close at either end, stations in the middle of a piece |
| `chain(api, bypass_y)` / `chain_with_tracks(api, widths, bypass_y)` | W to X to M to Y to E in 2 km pieces, 200 m stations placed with the station tool at W and E. Each piece starts with two tracks by default. `widths` sets the four counts from west to east before station placement. `Some(y)` adds a single X to Y via (4000, y) | `nodes` in order, `stations` (W and E anchors), `xm`, `my` | Track directions, fans and platform choices |

A crossover on a straight double is drawn as the player draws it, `draw_xo` (`tests/util.rs`).

For a four-track piece with the two outer tracks loose, see `bundle_ways_tests::quad`. A temporary change of
track type limits Add a track to one piece of the chain. Add one track on each side, then restore the type.
When setting different directions across a plain joint, pick both pieces in one `set_tracks_way` edit so
neither pick spreads over the other.

Drawing order matters under R66 and R105. Carrying on from a wider loose end without a pick lays the new stretch at the
wider count and narrows at its far end. `single_off_double` draws the single first so the double itself narrows onto it.
A station on a single with
no other station and a bare end sees one-way track and gets one platform, so a loop station goes after the end one.

A test's empty world comes from the same file's start helpers (`api_bare`, `api_rich`, `api_rich_side`,
`api_no_auto`), never a private copy.

## Real places' trips

The Rust tests on real demand (`demand/intercity/tests.rs` `fixture_world`, and `t4720.rs`) read `trainworld/sim/fixtures/market/`: the market packs of tyo, gnm, osa, suo and mtn with
the market rule and the 29 rows they need, copied from data/packs and the game json of one day. The copy doesn't follow world runs. A change to what a market pack,
its row or the rule holds copies it again in the same tree, with `tools/market_fixture.py`.

## Her saves

- `artifacts/trainworld/scratch/her-pics-1222-places/helsinki-day-305.save` (hers, 12-22, copy of Downloads `trainsworld-helsinki-day-305.save`; T-7453): Helsinki and Tallinn. Red and blue jump sides on one track at Astangu, brown and gray break off at Betooni põik; the banner's 34 gaps are in `helsinki-banner.json` beside it.
- `artifacts/trainworld/perfbench/saves/sao-paulo-buses-day207.save` (a player's save she found, 12-21, copy of Downloads `trainsworld-sao-paulo-bus-coverage-playable-2026-11-sao-paulo-almost-100-day-207.save`; T-7355): São Paulo covered in bus lines, first calculation shows "About 145 min left". Counting and stress only, never a pass or fail.
- `artifacts/trainworld/scratch/t7350/fetched/new-york-2-0.4.save` and `new-york-2-converted.save` (hers, 12-21, copies of Downloads `trainsworld-new-york-2-day-1.save` and `trainsworld-trainsworld-new-york-2-day-1-day-1.save`; T-7350): single track turning into double, before and after converting. Before T-7350, 48th Av, Fresh Pond Road and Middle Village came out bent inside the station; the converted one still has them so (`passloop_tests.rs` `t7350_her_single_to_double_stations`).
- `artifacts/trainworld/scratch/t7261/fetched/sao-paulo-day-926.save` (her 12-20, copy of Downloads `trainsworld-1581360765879713963-1-trainsworld-sao-paulo-day-925-day-926.save`; T-7261): an 11-24 km/h hairpin near Palmeiras-Barra Funda that was drawn and constructed.
- `C:\Users\anita\Downloads\trainsworld-trainsworld-warsaw-day-356-day-378.save` (T-7205). Pin track reach on Line 3 approaching Legionowo to compare the western and eastern platforms.

Saves that checks and tests open by name are in `artifacts/trainworld/saves/`, which no repo tracks (git ignores `*.save` under `trainworld/`). The orchestrator copies a new test save there before it launches the task that needs it. Where the folder is absent (a cloud machine, the open-source copy) its tests skip; where it is there and the save is not, they fail.

Her-save tests load the save as stored without rewriting its tracks or ways through `mend_tests::load_fixture_save`, and are not `#[ignore]`d so every landing runs them.

- `artifacts/trainworld/saves/t7112-berlin-day-55.save` (her 12-19 08:34, Berlin Friesenstraße -> Golßener Straße): split two-way singles with manual crossover 294 (`mend_tests.rs` `t7112_her_day55_turns_back_at_friesenstrasse_kept_save`, `t7112_her_day55_turns_without_her_crossover_kept_save`; T-7112).
- `artifacts/trainworld/saves/t7112-berlin-day-56.save` (her 12-19, Berlin Friesenstraße -> Golßener Straße): crossover deleted, side tracks automatic one-way (`mend_tests.rs` `t7112_her_day56_gets_an_auto_crossover_kept_save`, `t7112_her_day56_crossover_changes_no_way_kept_save`; T-7112).
- `artifacts/trainworld/saves/t7253-sao-paulo-day-925.save` (Discord community save 12-20: Line 2 (line 17) serves Teleférico da Providência from the west over one-way branch chords E1745/E1743; `oneway_tests.rs` `t7253_sao_paulo_line2_reaches_its_middle_stop`; T-7253).
- `C:\Users\anita\Downloads\trainsworld-new-york-boblovespi-day-511.save` (her 12-11 21:38, re-downloaded; copy in artifacts/trainworld/scratch/t6238/fetched/): bundled lines narrow at mid zoom where their tracks part past a gap, e.g. near Secaucus (T-6238). Line 4 and Newark Heights test five drawn joins at nodes 4914, 4924 and 4925 (T-6431, `t6431_boblovespi_joins_meet`, override the path with `T6431_SAVE`).
- `C:\Users\anita\Downloads\trainsworld-leeds-day-26.save` (her 12-18 22:49, with diagnostics (37)): line 19, a train leaving the top platform drawn over the crossover from the bottom track, and the line not drawn on that crossover (T-7082).
- `C:\Users\anita\Downloads\trainsworld-leeds-day-8.save` (her 12-18 ~11:55 playtest; copy in artifacts/trainworld/scratch/t7002/): line 14, a tram line broken after an island stop was added between its two stops (T-7002).
- `C:\Users\anita\Downloads\trainsworld-leeds-day-2.save` (her 12-17 evening playtest; copy in artifacts/trainworld/scratch/t6904/): Line 3 at Regent St, an 'A' end whose Terminal second track nothing marks as used (T-6901); snap beside past Regent St's east end lands on the wrong side (T-6904).
- `C:\Users\anita\Downloads\trainsworld-a-realistic-united-korea-gloomilktea-day-1737.save` (community save, 12-11): a big 0.4 Korea network; on master sat at "Loading 0%" 20+ min in lay_old_passing's one-station fallback (559 stations; T-6243). ITX Maeum-Pyeongtaek from Hongseong is a two-way end loop with 11 stops (T-6544).

Saves Anita sent for a bug, newest first: start a reproduction here, and copy a fixture's shape from them (her 12-10:
no invented maps). Add each new one with what it shows. Under `artifacts/trainworld/`:

| Save | What it shows | Tasks |
|---|---|---|
| `feedback/discord/bug-reports/1581766209769054360-1-trainsworld-singapore-day-292_1.save` | Community save (weik, Discord 12-13): 0.4 Singapore/Malaysia save (level 41) with `LOS1` one-way marks on three balloon lines: 84 Laluan Utara-Selatan (5 player one-way stops: 7597, 7695, 7816, 7817, 7818) and 108/109 Laluan Canning-Pasir Putih CCW/CW (4 leg-stop stations on single-track loop ends) (`mend_tests.rs` `t7181_weik_one_way_marks_survive_play`, override with `T7181_SAVE`) | T-7181, T-6428 |
| `scratch/d-stops/tashkent-1126.save` | Her 12-19 11:26 Tashkent: Line 2's runs came apart after a turn-stop removal (`mend_tests.rs` `t7155_her_tashkent_line2_loads_joined`) | T-7155 |
| `scratch/cityload/na640.save` | North America, 12-14. On Auto the pool dropped from three workers to one just after loading and spent 131 seconds reopening packs and calculating trips again. | T-6595 |
| `scratch/orchestrator/berlin/trainsworld-berlin-day-2.save` | Her 12-14, Berlin Central: node 1 stored guessed fan pairs (6-vs-4) after deleting two tracks and drawing a double from the loose pair, creating diagonal fake crossovers and forcing Line 2 over automatic crossover 50 (`mend_tests.rs` `t6551_her_berlin_save_node1`) | T-6551 |
| `scratch/t6478/fetched/trainsworld-helsinki-day-121-branch.save` | Her 12-14, Tallinn near Nisu: a branch off a single past Nisu (`1062` at node `1218`), its two halves `1061` and `1057` 3 m apart | T-6478 |
| `scratch/t6416/fetched/trainsworld-niigata-day-5.save` | Her 12-13, near Nakanoyama 2-chome: four parallel singles between two quads (nodes 407-408, stored as two 2-track pieces `e331`, `e332`) marked with two flat junctions and a flat crossing; and the island station just west of node 400 (likely Higashinakanoyama 1-chome) whose two tracks (`e327`, `e328` off node 400) come close past the platform, marked with a flat crossing though they never cross (notes/T-6416.md) | T-6416, T-6414 |
| `feedback/discord/bug-reports/1581374730730999848-1-trainsworld-melbourne-sandbox-day-336.save` | Community save (noyaxae, Discord 12-12): a 0.4 Melbourne sandbox already converted and re-saved by the beta (level 90), so a load converts nothing; all 9 lines run. Player double track drawn as parallel singles, 233 pairs both two-way (Frankston at Caulfield, North Melbourne: double read as single); City Loop stations on one-way track; no one-way stop marks, no loop lines (notes/noyaxae-melbourne-2026-12-12.md) | T-6337, T-6419 |
| `scratch/t6364/fetched/trainsworld-niigata-day-1.save` | Niigata line 0, including pieces 74 and 75. The line color broke at 24 merges between passing loops and single track. | T-6364 |
| `scratch/t6211/fetched/trainsworld-shanghai-dalex-day-8.save` | Shanghai, node 1943: a wrong-way Y where a single splits onto both tracks of a one-way double (`1928`), lines 19 and 20 turning back by running the double the wrong way (`stubs.moves`) | T-6211, T-6251 |
| `scratch/t6215/fetched/trainsworld-helsinki-day-114.save` | Tallinn, Line 63 (id 71, teal, non-exact, 0 trains): 1171 Suur-Sõjamäe to 1170 Kesk-Sõjamäe (Terminal; quad, ways W W E E, islands on tracks 1-2 and 3-4). Arrives on track 2 (slot 1) over its own crossover 1031 from track 3; the Terminal's built X (1034, 1035, between nodes 1174 and 1175) joins tracks 1-2, and the station picture lists 63 on tracks 1 and 2. Her 12-11 "X" report, the save for it (notes/T-6215-plan.md) | T-6215 |
| `scratch/terminalx/fetched/trainsworld-helsinki-day-113.save` | The same day-113 file again (diagnostics (22) beside it as `diagnostics-22.json`), for her 12-11 "X" report: a non-exact line on the middle pair of a quad, made a Terminal, gets its scissors and its drawn second platform on an outer pair. The line she showed is not in this save (it predates it); the quads at 1127 Suurekivi põik / 1128 Vana-Tartu mnt (pieces 983, 985, ways [3,1,2,3]) are the nearest shape (notes/terminal-x-drawing-diagnosis.md) | |
| `scratch/t6206/fetched/trainsworld-helsinki-day-113.save` | The same day-113 file, copied for T-6206 (diagnostics (22) beside it): Tallinn near Pärnu mnt / Tondi, a quad crossed at grade by a single in an S-curve. Her 8800 0fd3d81e report: a quad station on the quad was refused "No room to spread out tracks here." until well clear of the crossing (`spread_clear` counts the crossing single as a neighbour). Piece ids not yet found (notes/T-6206-plan.md) | T-6206 |
| `scratch/exactstops/fetched/trainsworld-helsinki-day-113.save` | Tallinn, Line 36 (id 39, exact, 1 train): 1.6 km oval at Väike-Õismäe, a one-way loop reopened by taking its stops off and back. Lists 2 stops (Rocca al Mare 807, Väike-Õismäe 804). Kadaka (806) and Southwest Väike-Õismäe (805) are way-back stops drawn lit with no number: `one_way` is still set on the open line, so `line_visits` hides run 1 (notes/exact-stops-unnumbered-diagnosis.md). Her diagnostics: `Downloads/trainsworld-diagnostics (22).json` | |
| `scratch/line61/fetched/trainsworld-helsinki-day-112.save` | Tallinn, Line 61 (id 68, magenta tram, exact): bottom track of two quads, 1127 Suurekivi põik to 1128 Vana-Tartu mnt (Terminal). Drawn over the Terminal's X and second platform; run 1 reverses past 1127's platform (`runsOn` end, train drawn bending there). Saved with 0 trains on it: set 1 to see the flicker (notes/line61-tallinn-diagnosis.md) | T-6088 |
| `scratch/t6179/fetched/trainsworld-game-day-324.save`, `...-day-212.save` | Community saves she downloaded from live 12-11 (one is Asahikawa; the other came in the same minute): Asahikawa hangs on 8800 0fd3d81e inside TrackApi::load (old-save conversions); her diagnostics beside them | T-6179 |
| `scratch/t6170/fetched/trainsworld-sydney-day-3.save` | Victoria Cross island: a double branched 60 m past the platform was refused as No room to spread | T-6170 |
| `scratch/t6144/fetched/trainsworld-helsinki-day-108.save` | Tallinn, Line 51's quad loop, downloaded 12-11 14:39 for T-6144 (a stop per passed platform): the line should pass a quad platform without stopping there | T-6144 |
| `scratch/t6145/fetched/trainsworld-helsinki-day-107.save` | Tallinn, Mõigu: Line 51's stops on the quad `e882` (11 tangent arcs R≈1110 m, `a=998 b=999`); saved after the 12-11 banner edit and rejoins, with the wide corners already cut into 11 arcs, so it does not reproduce the 1.4 cm move; also branch singles (402, 458, 460, 623) and different-count tapers (504, 692, 693) | T-6145, T-6146, T-6150 |
| `scratch/t6141/fetched/her-helsinki-day-106.save` | 140 false unusable badges at crossovers and two-way tracks on 12-11's master; 3 real unfed one-way lanes (`mend_tests.rs` `t6141_her_tallinn_badges`) | T-6141 |
| `scratch/t6118/fetched/trainsworld-helsinki-day-106.save` | Lines 49 and 50 (Rohu to Tallinn Baltic station): the single 859-860-861 every train runs one way shows "single track at 93% of capacity"; the double's slot 0 at node 987 left two-way and set by a corrected exact-stop click | T-6118, T-6119 |
| `scratch/t6117/fetched/trainsworld-helsinki-day-105.save` | Line 19 runs out on single 540 and back on double 538; near Kaupmehe at z15 its ribbon swaps sides with its neighbour for 115 m (yellow/teal, and pink/blue likewise). Also the grey crossing links on lines 4, 2 and 17 | T-6117, T-6111 |
| `scratch/t6073/fetched/her-helsinki-day-99-lines46-47.save` | Line 46, a plain double oval with 4 stations (Vilja AU, Vatslaserva AU, Harku, Raja keskus): clicking three stops counterclockwise gives A C B over the top, crossovers laid past the end stations. Line 47: removing Maekula 2 makes a loop and a one-way stop at Southeast Harku | T-6073, T-6094 |
| `scratch/bastioni/fetched/bastioni-helsinki-day-97.save` (+ `bastioni-diagnostics.json`) | Red line split onto Bastioni's side tracks; an I5 banner after dropping and restoring three lines' last stops (`mend_tests.rs` `t6098_bastioni_last_stop_round_trips`) | T-6004, T-6077, T-6098 |
| `tallinn-repro-day77.save` | Kaubamaja loop in Traffic view, Pallasti to Ulemiste widths | T-6077 |
| `saves/T-6111-helsinki-day105.save` | X marks: doubles on lines 2, 4, 17 cross-paired at crossover and branch nodes after a track was made two-way; lines 2 and 17 change track there | T-6111 |
| `saves/T-007-real-nyc.save` | New York's real network, for the smoke check. Speed, memory and figures: `checks/player-saves.json` | |

## Not here yet

For a 16-track piece, see `t4024_side_and_refusals` in `wasm/addtrack_tests.rs`. It widens a double with Add a track, alternating sides to keep the original pair in the middle.
Most existing tests still build their own setups. See notes/T-5599.md for the list by file.
