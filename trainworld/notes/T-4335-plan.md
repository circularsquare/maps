# T-4335 plan: monorail as a mode; first landing T-4483, monorail track kind in the sim

Written against master f916fe6e9. Design and her answers: notes/T-4334.md section 2 (11-27). Paths are under `trainworld/sim/src/track/` unless they start with `app/`, `docs/` or `sim/`. Nothing here was run.

## Hold: goal conflict, to Anita before anything is built
- Goal Track 4: "A track you draw is refused only in these cases: it overlaps another track that is between 0 and 1 track level apart; it runs directly over an identical track; it intersects with a platform; it would put more than 16 tracks side by side; curve too tight, slope too steep, ground track over water, not enough money."
- The chain adds three refusals that list doesn't name, all from her 11-25 pad and 11-27 answers:
  - monorail below ground (this landing);
  - monorail meeting another kind of track at a node (this landing; busways have this refusal today, also unlisted);
  - monorail crossing other track on its level where no ramp fits (T-4484; her call 5, DECISIONS 2026-11-27).
- **Version that keeps the goal:** the sim keeps all three checks, and the tools never offer them (T-4486): levels below ground greyed with Monorail picked and in the Select bar for a pick holding monorail; monorail snaps only to monorail, other kinds never to monorail. A crossing where no ramp fits would then have to be allowed flat, which reverses her call 5.
- **Ask Anita:** add a line to Track 4 ("a busway or monorail meeting another kind of track; monorail below ground, or crossing other track on its level"), or keep the goal as above?

## Differs from the task text
- "Ground to +3": +3 was the top level on 11-27. Levels now go to +3, +5 or +30 by the level setting (T-4711). Here monorail goes from ground to any level other track may use, at three quarters of train track's price at every level above ground. A +3 cap would be a fourth unlisted refusal.

## Simplest model and invariant
- **Invariant: everything monorail differs in is a value in its one `TRACK_SPECS` row; no code asks "is this monorail".** The kind is stored once per edge (`edge_kind`; save flag bits 8-10, where 5 fits).
- Two per-kind facts that live in code today become row fields, so each rule is stated once:
  - `joins_own_only` (busway, monorail): a node with an end of such a kind holds only that kind's family. It replaces the busway count in `check_node_with`. Rail and tram still join (T-3889).
  - the kind's lowest level (`Lv::MIN` for every kind but monorail, `Lv::GROUND` there): `check_edge` reports the existing `GeomIssue::LevelRange` for a vertex under it. No new refusal type; the fit's own -30 to +30 check stays as it is.
- `Issue::BuswayJoin { node }` becomes `JoinsOwnOnly { node, kind }`, named `JoinsOwnOnly:Busway` or `:Monorail` by `issue_kind`, so the app words each kind (T-4486 adds monorail's). The name stays clear of the existing `JoinKind` (joining stations).
- **Why nothing simpler works:** a tool-only rule (greyed buttons, a snap filter) misses the Select bar, loads and every later tool, and is a second copy; testing families in code (`family >= 2` joins alone) hides a kind fact in a branch that grows by one per mode; a separate network as ferries have would redo stations, capacity, ramps and crossovers, which monorail shares with rail.
- **Track rules: adds 0 rows, removes 0.** Kind figures (curves, speeds, prices, what joins) live in docs/track-and-service.md 6.1 beside `TRACK_SPECS`, as busway's join rule does; track-rules.md has no row for them. T-4484 needs monorail in R10 (flat crossings): its plan should reword R10, not add a row.

## The monorail row (notes/T-4334.md 2.1)
- Family 3; 80 km/h; 30 m curves; conflict 150 s; platforms 40-120 m; rail's section, margins, dwell, turnaround, upkeep, water, road crossings and ramps over; train stations' price rule.
- Price by level: ground 0.6 (US$45M a km double, a fifth over rail's 37.5); three quarters of rail's at every other level (US$56.25M at +1, 84.4 at +2, 112.5 at +3). Below ground is refused, but the table keeps the same three quarters, so it is one rule.
- Terrain 0.5, half the hill surcharge (T-4484 tests it).
- Stand-ins until their stage: rail's car (T-4485 gives monorail its US$3M car and fleet); tram's ramp floors through `ramp_floor`'s `family != 0` (T-4484 makes floors fields, 135 m). Nothing can lay monorail before T-4486, so no player meets either.

## What the player will see
After this landing, nothing: no tool lays monorail yet, and the busway refusal reads as today. At the end of the chain (T-4489): a Monorail box in the Build tab's mode gear, unticked at first; ticked, the track bar has a Monorail type and the station bar a Monorail station kind. Monorail track is laid from ground level up and drawn as a light grey beam with no sleepers. It costs US$45M a km at ground and three quarters of train track's price higher up, bends down to 30 m and joins only monorail track; drawn across other track, it ramps over. Its stations take platforms of 40-120 m (2-6 cars). Monorail lines run trains of US$3M cars, a fleet of their own, at up to 80 km/h, with their own colour and icon in the Lines and Money tabs and the diagram. Riders treat them as trains. T-4490, later, puts the real-network starts' real monorails on monorail track.

## Not asked for
- Once monorail exists, should train track stop snapping to real monorails such as the Tokyo Monorail? (T-4488 does this.)
- In the real-network starts, real monorails move from train track to monorail track (T-4490), so their trains top out at 80 km/h instead of 160. OK?
- Idea: a hanging look for the same track (Chiba, Wuppertal), as a drawing choice only, no new rules?

## Changes, T-4483
- **params.rs:** `TrackKind::Monorail = 5`, `TRACK_KINDS` 6, `ALL`; monorail consts beside the busway ones; `TrackSpec` gains `joins_own_only` and the lowest level, set on every row; the monorail row; `family`'s doc names families 0-3 and drops "(the check comes with T-2926)".
- **net.rs `Issue`:** `JoinsOwnOnly { node, kind }` in place of `BuswayJoin`.
- **net/validate.rs:** `check_node_with` refuses a node whose ends' families differ when any end's kind joins its own only (the issue names that kind); `check_edge` reports `LevelRange` for a vertex under its kind's lowest level. `BuswayStation` keeps its own busway count.
- **geom.rs `GeomIssue::LevelRange`:** its doc says "outside the levels its kind may use", not "-3..+3".
- **wasm.rs `issue_kind`:** an arm naming `JoinsOwnOnly:<kind>`.
- **wasm/copy.rs `named`, world/history.rs `recheck_issues`, wasm/rebuild.rs `culprits`:** the pattern renamed.
- **app/src/game/issues.ts `TEXT`:** key `JoinsOwnOnly:Busway`, same string (`issues.buswayJoin`). No player text changes.
- **sim/save-levels/T-4483.level:** "edge kind 5, monorail track" (a new meaning of existing bytes, save.rs `LEVEL`'s rule; busway's kind 4 raised it too).
- **docs/track-and-service.md**, Busways paragraph: the issue's new name; "joins only busways" by `joins_own_only`.

## Deletes
- The busway-only join count and `Issue::BuswayJoin` (net/validate.rs, net.rs), and the `BuswayJoin` key in app/src/game/issues.ts.
- Two stale doc comments: `family`'s "(the check comes with T-2926)", `LevelRange`'s "-3..+3".

## Readers, from a search (owner: params.rs `TRACK_SPECS` unless named)
- **The new kind** (`TrackKind`, `TRACK_KINDS`, `ALL`): params.rs:332, :342, :425, :538, :544, tests :880-883; save.rs:527 `edge_kind_bits`; save/decode.rs:282-287, :459; save/encode.rs:343; save/blocks/mid.rs:1049, :1089; wasm/draw.rs:401, :513; wasm/stroke.rs:879; wasm/money.rs:108; net/costs.rs:127 `track` (rail's quote rows until T-4485); wasm/links.rs:477-481 and wasm/rebuild.rs:1658-1662 (the app's numbers 1-3, no monorail: T-4484); bin/realsave.rs:57-62 (`_` arm); app/src/game/trackKinds.ts (display copy, T-4486).
- **`family != 0` / `== 0`** (family 3 now exists):
  - params.rs:576, :581 ramp floors: tram's until T-4484.
  - net/derive.rs:602 `crossing_trams`; capacity.rs:789 `build_crossings`, :1049 `build_crossover_diamonds`; route.rs:1211 `route_op_as` (street lead-ins): T-4484.
  - upgrades.rs:66 `price` (monorail's own table), wasm/draw.rs:401, :413, stroke.rs:27 `edit_cap`, :879 (route kind kept): right as is.
  - net/edit.rs:98 `node_kind`, :102, :114, :123 `edge_barred`: monorail is neither rail nor tram, and refused joins keep train and tram paths off it (lines: T-4485).
  - wasm/flyover.rs:332, :413, :434, route.rs:2137 `bundle_ends`: rail only, so no automatic flyovers on monorail (design 2.2).
- **`BuswayJoin`** (owner: net/validate.rs `check_node_with`): net.rs:938; net/validate.rs:437; wasm/copy.rs:89; world/history.rs:484; wasm/rebuild.rs:951; wasm/bus_tests.rs:1197; app/src/game/issues.ts:103; docs/track-and-service.md:3314.
- **Level range** (owner: geom.rs `fit_capped` for -30 to +30, net/validate.rs `check_edge` for a kind's lowest): geom.rs:249, :298-299; wasm.rs:604; trace.rs:357; wasm/rebuild.rs:213; app/src/game/issues.ts:23 ("Levels go from −30 to +30."; T-4486 words monorail's).

## Edit time and derived state
- **Edit time ok.** No new scan: `check_node_with` already walks the node's ends and reads each row once; `check_edge` walks the edited edge's vertices only when its kind's lowest level is above `Lv::MIN`. Both run only on what each edit validates.
- **Derived state: none.** The kind is stored per edge; everything else is read from the row.

## Production files
- trainworld/sim/src/track/params.rs#TrackKind#TRACK_KINDS#TrackSpec#TRACK_SPECS#kind_tests
- trainworld/sim/src/track/net.rs#Issue
- trainworld/sim/src/track/net/validate.rs#check_node_with#check_edge
- trainworld/sim/src/track/geom.rs#GeomIssue
- trainworld/sim/src/track/wasm.rs#issue_kind
- trainworld/sim/src/track/wasm/copy.rs#named
- trainworld/sim/src/track/world/history.rs#recheck_issues
- trainworld/sim/src/track/wasm/rebuild.rs#culprits
- trainworld/sim/src/track/wasm/bus_tests.rs#a_busway_costs_runs_buses_at_its_speed_and_saves
- trainworld/app/src/game/issues.ts#TEXT
- trainworld/sim/save-levels/T-4483.level (new)
- trainworld/docs/track-and-service.md (Busways paragraph)
- Overlap: tree t5900 changes net.rs, bus_tests.rs and track-and-service.md in other places; merge only.

## Done command, tests, fixtures, budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`; `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change feature`.
- New tests in params.rs `kind_tests`:
  - prices: copy `tram_track_prices_by_its_own_table`; `track_cost` of 1 km double on flat ground is 45, and 56.25, 84.375, 112.5 at +1 to +3 (8, 16, 24 m); every level above ground is three quarters of Regular's.
  - joins: copy `line_net` and `rail_and_tram_track_meet_at_a_node`; monorail beside each other kind gives `JoinsOwnOnly` at the middle node; two monorail pieces give nothing; busway beside regular is still refused.
  - levels: `line_net` with a level for its nodes; monorail with every node at -1 gives `LevelRange`, at 0 or +1 nothing; regular at -1 nothing.
- `a_busway_costs_runs_buses_at_its_speed_and_saves` looks for `JoinsOwnOnly:Busway`; `a_kind_reads_back_from_its_number` covers kind 5; `every_written_block_is_listed_and_counted_in_the_level` covers the level file.
- **Stop rule:** if `rail_and_tram_track_meet_at_a_node` or the busway test fails, or any other test's expected result would change, stop and report: the general join check must leave rail, tram and busway as they are.
- **Budget:** "Trip figures, sim", without `--full` (no route or capacity moves). No WASM build, game run or figure diff: no save holds monorail.

## Later stages, in order (one landing each)
1. **T-4484 (M2), sim:** no flat crossing with monorail on either side (a row field), the ramp switch lifting monorail over, never under; ramp floors as row fields (aim 135 m; its plan settles the tight floor); the hill test; `route_op_as`'s street lead-ins for tram and busway only; `kind_ok` refusing retypes to or from monorail; R10 reworded. The goal conflict above applies.
2. **T-4485 (M3), sim:** the US$3M car as fleet 8 (`FLEETS` 8 to 9: `CAR_PRICES`, edits.rs `VEHICLE`), `fleetMonorail`, a quote row in net/costs.rs `track`, monorail lines; clockPanic.ts's eight fleets by name become WASM `fleets()` and `set_fleets()`; save level for `newHeadway.monorail`.
3. **T-4486 (M4), app:** trackKinds.ts row; Monorail track type (levels below ground greyed, their keys dead, a picked one moved to ground); station kind with its 40-120 m platform setting; Auto on monorail track; the gear's rows in game/modes.ts; texts for `JoinsOwnOnly:Monorail` and monorail's `Geom:LevelRange`.
4. **T-4487 (M5), app:** the `MODES` row (name, icon, colour by the T-3695 check, shown to her), Money tab rows, Lines tab, diagram, default headways; the train's line shape.
5. **T-4488 (M6), map:** beam and trains drawn; the `monorail` snap mode and its FOLLOW row (game/realFollow.ts), drawn under Passenger while snapping; train track stops following monorails. 1 screenshot.
6. **T-4489 (M7):** SPEC 6, track-and-service 6.1 and 6.4, ui-building, wiki `monorail`, DECISIONS (the facts, the road crossing lie), changelog. 1 game run.
7. **T-4490 (M8), later:** pipeline/realnet.py's OSM monorail routes on monorail track; the real-network saves rebuilt.

## Estimate
- About 130 lines (row and fields 50, validate 20, the rename 15, tests 50). Similar: T-6484 (ramp floors by kind, +93/-55) took 89 min from launch to landing; T-3378 stage 4 (the busway kind, larger, with app work) 78 min (Opus); 2026-12 features of 80-160 lines landed in a median of about 70 min.
- **T-4483: 60-75 min, Gemini Neon.** The chain: about 9-10 h, as notes/T-4334.md section 4 has it.

VERDICT: simplest
edit time ok
derived state: none
visible: nothing after T-4483; at the chain's end, monorail track, stations and lines behind the mode gear
