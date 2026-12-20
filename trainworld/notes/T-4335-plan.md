# T-4335 plan: monorail as a mode; first landing T-4483, monorail track kind in the sim

**Call made mid-build, 12-20 15:30 (orchestrator, to t4335):** Review findings: artifacts/trainworld/review/t4335-review.md (Neon, FAIL). Finding 1 (save level missing) is a false alarm: the review diff left out your untracked T-4483.level; keep it. Finding 2 is real: master's R108 is now T-7261's curve rule ('No track is drawn or built tighter than its kind's smallest radius'). Rebase onto master (agent-tree.mjs rebase t4335; resolve conflicts, then agent-tree.mjs continue t4335), keep master's R108 as it is, and give your join rule the next free id (R109) with its wording unchanged, renaming every reference to it in code, tests and docs. Then run agent_cargo.py test (the full suite, since joins and retyping changed), the gates, and report. The general rule still holds: ask before an expected result, a loosened check or a rule changes; fix everything else and carry on.

Written against master 636670f87 (revised 12-20 with her answers; first draft b46d18a40). Design and her earlier answers: notes/T-4334.md section 2 (11-27). Paths are under `trainworld/sim/src/track/` unless they start with `app/`, `docs/` or `sim/`. Nothing here was run.

## Her 12-20 answers, built in
- "lets allow monorail crossing other track flat. it just has a flat junction": monorail crosses other track on its own level as a flat crossing, like any track (R10). No refusal, no forced ramp. This reverses her 11-27 call 5 (DECISIONS 2026-11-27), so T-4484 changes (below).
- Joining kinds of track: "explicitly allowed between trams, high speed, and trains, but otherwise should not be allowed ... this isn't really track placement it's track joining. can write this as a rule". One rule covers busway and monorail (R108 below).
- Monorail below ground "is a refusal yeah / also should not be offered in the UI": the sim refuses it, and the level controls never offer it for monorail (T-4486).
- Train track never snaps to real monorails (T-4488). Real-network monorails move to monorail track at 80 km/h (T-4490). No hanging look for now.

## Goals
- **Track 4** ("A track you draw is refused only in these cases ..."): kept. A crossing is no refusal. Joining is not drawing, per her answer. Below ground is her 12-20 yes, and no tool offers it, so a drawn track never meets it. The ramp switch's "under" try meets it inside the sim and falls through to "over" or flat (`route_op_ramped`), which no player sees.
- **Track 8** (30% fewer rules, still complete): one row added, R108. Kind joining is a rule players meet today (busways) that no row states, so the list is incomplete without it; she offered it.

## Differs from the task text
- "Ground to +3": levels now go to +3, +5 or +30 by the level setting (T-4711). Monorail goes from ground to any level other track may use. A +3 cap would be an unlisted refusal.
- T-4484's text ("no flat crossing with other track") is out of date: see Later stages.

## Simplest model and invariant
- **Invariant: everything monorail differs in is a value in its one `TRACK_SPECS` row; no code asks "is this monorail".** The kind is stored once per edge (`edge_kind`; save flag bits 8-10, where 5 fits).
- Two per-kind facts that live in code today become row fields:
  - `join_group`: rail, high-speed, tram and street tram 0; busway 1; monorail 2. **A node's ends all share one join group.** It replaces the busway count in `check_node_with`, and `kind_ok` (the Select bar's retype) skips a piece whose join group differs from the target kind's, which covers busway's "never retyped" and monorail's alike. Rail and tram still join (T-3889).
  - `lowest_level` (`Lv::MIN` for every kind but monorail, `Lv::GROUND` there): `check_edge` reports the existing `GeomIssue::LevelRange` for a vertex under it. No new refusal type.
- `Issue::BuswayJoin { node }` becomes `JoinsOwnOnly { node, kind }`, naming the kind of the end with the highest join group (at a mixed node it is always the odd one out, with no kind test). `issue_kind` names it `JoinsOwnOnly:Busway` or `:Monorail`, so the app words each kind.
- Likewise `Issue::BuswayTrack { edge }`, which `unfit` returns for every piece `kind_ok` skips (the Select bar's "why this piece keeps its type"), becomes `KeepsKind { edge, kind }` with the piece's own kind, named `KeepsKind:Busway` or `:Monorail`. Without it a monorail piece in a retype would say "Trains and trams can't run on busways" (Neon's check, notes/T-4335-check.md).
- **Why nothing simpler works:** a tool-only rule (a snap filter, greyed levels) misses the Select bar, loads and later tools, and is a second copy; a boolean "joins its own only" beside `family` would need code to know that families 0 and 1 join, a branch that grows per mode; a separate network as ferries have would redo stations, capacity, ramps and crossovers, which monorail shares with rail.

## Track rules: adds 1 row, removes 0
- **R108** (her 12-20: "r108: fine"; Branches, crossings and levels, after R9; 18 words): "Train, high-speed and tram track join one another; any other kind of track joins only its own kind." Code: `params.rs` `TrackSpec::join_group`; `net/validate.rs` `check_node_with`; `wasm/rebuild.rs` `kind_ok`. Check: the new joins test below; `wasm/bus_tests.rs` `a_busway_costs_runs_buses_at_its_speed_and_saves`.
- R10 (flat crossings) already covers any two tracks on one level: no change. Below ground stays out of the rules page: it is a level range in the kind's row, like curves and prices (docs/track-and-service.md 6.1).

## The monorail row (notes/T-4334.md 2.1)
- Family 3; join group 2; lowest level ground; 80 km/h; 30 m curves; conflict 150 s; platforms 40-120 m; rail's section, margins, dwell, turnaround, upkeep, water, road crossings and ramps over; train stations' price rule.
- Price by level: ground 0.6 (US$45M a km double, a fifth over rail's 37.5); three quarters of rail's at every other level (US$56.25M at +1, 84.4 at +2, 112.5 at +3). Below ground keeps the same three quarters in the table, so it is one rule.
- Terrain 0.5, half the hill surcharge.
- Stand-ins until their stage, all through `family != 0` and met by no player before T-4486: rail's car (T-4485); tram's ramp floors, street lead-ins and giving way at flat crossings (T-4484).

## What the player will see
After this landing, nothing: no tool lays monorail yet, and the busway refusal reads as today. At the end of the chain (T-4489): a Monorail box in the Build tab's mode gear, unticked at first; ticked, the track bar has a Monorail type and the station bar a Monorail station kind. Monorail track is laid from ground level up (the level buttons below ground are not offered with Monorail picked) and drawn as a light grey beam with no sleepers. It costs US$45M a km at ground and three quarters of train track's price higher up, and bends down to 30 m. It snaps to and joins only monorail track. Drawn across other track on its level it crosses flat, like any track, or ramps over it with the ramp switch on; at a flat crossing it is treated as train track. Its stations take platforms of 40-120 m (2-6 cars). Monorail lines run trains of US$3M cars, a fleet of their own, at up to 80 km/h, with their own colour and icon in the Lines and Money tabs and the diagram. Riders treat them as trains. Train track no longer snaps to real monorails, and the real-network starts put their real monorails on monorail track (T-4490).

## Not asked for
- Idea: a monorail branch is slow to throw in real life (the beam moves, about 10-30 s). Monorail branches could cost trains extra time there, as a row value. Worth it, or leave branches as on rail?

## Changes, T-4483
- **params.rs:** `TrackKind::Monorail = 5`, `TRACK_KINDS` 6, `ALL`; monorail consts beside the busway ones; `TrackSpec` gains `join_group` and `lowest_level`, set on every row; the monorail row; `family`'s doc says who runs on it (0 rail, 1 tram, 2 bus, 3 monorail) and drops "Nodes join only within a family" and "(the check comes with T-2926)"; `Busway`'s doc drops "it joins no other kind of track".
- **net.rs `Issue`:** `JoinsOwnOnly { node, kind }` in place of `BuswayJoin`; `KeepsKind { edge, kind }` in place of `BuswayTrack`.
- **net/validate.rs:** `check_node_with` refuses a node whose ends' join groups differ; `check_edge` reports `LevelRange` for a vertex at or above `Lv::MIN` but under its kind's lowest level (below `Lv::MIN` the fit already reports it, so no vertex gets two). `BuswayStation` keeps its own busway count.
- **wasm/rebuild.rs `kind_ok`:** a piece is retyped only to a kind of its own join group; **`unfit`** returns `KeepsKind` with the piece's kind.
- **geom.rs `GeomIssue::LevelRange`:** its doc says "outside the levels its kind may use".
- **wasm.rs `issue_kind`:** arms naming `JoinsOwnOnly:<kind>` and `KeepsKind:<kind>`.
- **wasm/copy.rs `named`, world/history.rs `recheck_issues`, wasm/rebuild.rs `culprits`:** the patterns renamed.
- **app/src/game/issues.ts `TEXT`:** keys `JoinsOwnOnly:Busway` and `KeepsKind:Busway`, same strings (`issues.buswayJoin`, `issues.buswayTrack`). **app/src/game/rebuild.ts `REFUSALS`:** `KeepsKind:` for `BuswayTrack`. No player text changes; monorail's two texts come with T-4486.
- **sim/save-levels/T-4483.level:** "edge kind 5, monorail track" (save.rs `LEVEL`'s rule; busway's kind 4 raised it too).
- **docs/track-rules.md:** R108. **docs/track-and-service.md**, Busways paragraph: "its own family 2, so it joins only busways (`BuswayJoin` ...)" becomes join group 1 (R108) and the issues' new names (`JoinsOwnOnly`, `KeepsKind`).

## Deletes
- The busway-only join count and `Issue::BuswayJoin` (net/validate.rs, net.rs), `Issue::BuswayTrack` (net.rs), the `BuswayJoin` and `BuswayTrack` keys in app/src/game/issues.ts and rebuild.ts, and `kind_ok`'s busway test.
- Stale doc comments: `family`'s join sentence and "(the check comes with T-2926)", `Busway`'s "joins no other kind", `LevelRange`'s "-3..+3".

## Readers, from a search on 12-20 (owner: params.rs `TRACK_SPECS` unless named)
- **The new kind** (`TrackKind`, `TRACK_KINDS`, `ALL`, `from_u8`): params.rs:332, :342, :425, :538, tests :880-883; save.rs:526 `edge_kind_bits`; save/decode.rs:284, :459; save/encode.rs:205; save/blocks/mid.rs:1089; wasm/draw.rs:413, :520; wasm/stroke.rs:879; wasm/money.rs:108; net/costs.rs:127 `track` (rail's quote row until T-4485); wasm/links.rs:465 and wasm/rebuild.rs:1668 (the app's numbers 1-3, no monorail: T-4484); bin/realsave.rs (`_` arm); app/src/game/trackKinds.ts (hand copy of the rows, T-4486 adds monorail's with its lowest level and join group).
- **Join group** (owner: net/validate.rs `check_node_with`): `kind_ok` at wasm/rebuild.rs:453, called at :484 (`unfit`), :642, :836, :1037.
- **`BuswayTrack`** (owner: wasm/rebuild.rs `unfit`): rebuild.rs:485, :943; net.rs:942; wasm/copy.rs:85; app/src/game/issues.ts:104; app/src/game/rebuild.ts:64 `REFUSALS`; docs/track-and-service.md:3307.
- **`family != 0` / `== 0` / `== 1`** (family 3 now exists):
  - params.rs:576, :581 ramp floors; net/derive.rs:602 `crossing_trams`; capacity.rs:789 `build_crossings`, :1049 `build_crossover_diamonds` (who gives way); wasm/route.rs:1197 `is_tram` (street lead-ins): stand-ins, T-4484.
  - upgrades.rs:66 `price`, wasm/draw.rs:413, :425, stroke.rs:27 `edit_cap`, :879 (route kind kept): right as is.
  - net/edit.rs:98 `node_kind`, :102, :114, :123 `edge_barred`; rebuild.rs:639-655 `family_after` (`== 1`, tram only): right as is; refused joins keep train and tram paths off monorail.
  - wasm/flyover.rs:315, :371: rail only, so no automatic flyovers on monorail (design 2.2).
- **Same-family tests** (monorail matches only itself, right as is): net/corridor.rs:140-141; net/stations.rs:1662; perdir.rs:97-99; wasm/across.rs:140-141; wasm/crossovers.rs:797, :818; wasm/layout.rs:22-59; wasm/manual_crossover.rs:111-112; wasm/route.rs:684-795; wasm/stroke.rs:420; wasm/wedge.rs:254, :483, :578-584; capacity.rs:789, :1049 (above).
- **`BuswayJoin`** (owner: net/validate.rs `check_node_with`): net.rs:938; net/validate.rs:437; wasm/copy.rs:89; world/history.rs:484; wasm/rebuild.rs:951; wasm/bus_tests.rs:1197; app/src/game/issues.ts:102; docs/track-and-service.md:3306.
- **Level range** (owner: geom.rs `fit_capped` for -30 to +30, net/validate.rs `check_edge` for a kind's lowest): geom.rs:249, :299; wasm.rs:596; trace.rs:357; wasm/rebuild.rs:213; wasm/route.rs:1055 `route_op_ramped` (an "under" try refused, then "over" or flat); app/src/game/issues.ts:23 ("Levels go from −30 to +30."; T-4486 words monorail's).

## Edit time and derived state
- **Edit time ok.** No new scan: `check_node_with` already walks the node's ends and reads each row once; `check_edge` walks the edited edge's vertices only when its kind's lowest level is above `Lv::MIN`; `kind_ok` reads two rows. All run only on what each edit validates.
- **Derived state: none.** The kind is stored per edge; everything else is read from the row.

## Production files
- trainworld/sim/src/track/params.rs#TrackKind#TRACK_KINDS#TrackSpec#TRACK_SPECS#kind_tests
- trainworld/sim/src/track/net.rs#Issue
- trainworld/sim/src/track/net/validate.rs#check_node_with#check_edge
- trainworld/sim/src/track/geom.rs#GeomIssue
- trainworld/sim/src/track/wasm.rs#issue_kind
- trainworld/sim/src/track/wasm/copy.rs#named
- trainworld/sim/src/track/world/history.rs#recheck_issues
- trainworld/sim/src/track/wasm/rebuild.rs#kind_ok#unfit#culprits
- trainworld/sim/src/track/wasm/bus_tests.rs#a_busway_costs_runs_buses_at_its_speed_and_saves
- trainworld/app/src/game/issues.ts#TEXT
- trainworld/app/src/game/rebuild.ts#REFUSALS
- trainworld/sim/save-levels/T-4483.level (new)
- trainworld/docs/track-rules.md (R108)
- trainworld/docs/track-and-service.md (Busways paragraph)

## Done command, tests, fixtures, budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`; `npm run check --prefix trainworld/app`; `node trainworld/checks/track-rules.mjs`; `node trainworld/checks/gates.mjs --change feature`.
- New tests in params.rs `kind_tests`:
  - prices: copy `tram_track_prices_by_its_own_table`; `track_cost` of 1 km double on flat ground is 45, and 56.25, 84.375, 112.5 at +1 to +3; every level above ground is three quarters of Regular's; the hill surcharge is half Regular's.
  - joins (`t4483_only_train_tram_and_high_speed_track_join_other_kinds`): copy `line_net` and `rail_and_tram_track_meet_at_a_node`; monorail beside each other kind gives `JoinsOwnOnly` naming monorail at the middle node; busway beside monorail names monorail; two monorail pieces give nothing; busway beside regular still names busway; regular beside tram still gives nothing.
  - levels: `line_net` with a level for its nodes; monorail with every node at -1 gives `LevelRange`, at 0 or +1 nothing; regular at -1 nothing.
  - retype: a retype to Regular over a pick of monorail and regular track changes only the regular piece, and the quote names `KeepsKind:Monorail` for the monorail piece alone.
  - levels below -30 on monorail give one `LevelRange` per vertex, not two.
- `a_busway_costs_runs_buses_at_its_speed_and_saves` looks for `JoinsOwnOnly:Busway`; `a_kind_reads_back_from_its_number` covers kind 5; `every_written_block_is_listed_and_counted_in_the_level` covers the level file.
- **Stop rule:** if `rail_and_tram_track_meet_at_a_node`, the busway test or any retype test fails, or any other test's expected result would change, stop and report: join groups must leave rail, tram and busway as they are.
- **Budget:** "Trip figures, sim", without `--full` (no route or capacity moves). No WASM build, game run or figure diff: no save holds monorail.

## Later stages, in order (one landing each; new task text where it changed)
1. **T-4484 (M2), sim, "Monorail at crossings and ramps":** three facts now behind `family != 0` become row fields: who gives way at a flat crossing (tram, street tram and busway do; monorail does not), the ramp floors (monorail aims for 135 m; its plan settles the tight floor), and street lead-ins (tram and busway only). Goal: Rust tests that monorail crosses rail flat without giving way, ramps over it with the ramp switch on and never under, and keeps 135 m ramps. No new refusal and no rule row; R10 stands. About 60-75 min, Gemini Neon.
2. **T-4485 (M3), sim:** the US$3M car as fleet 8 (`FLEETS` 8 to 9: `CAR_PRICES`, edits.rs `VEHICLE`), `fleetMonorail`, a quote row in net/costs.rs `track`, monorail lines; clockPanic.ts's eight fleets by name become WASM `fleets()` and `set_fleets()`; save level for `newHeadway.monorail`.
3. **T-4486 (M4), app:** trackKinds.ts row (with lowest level and join group); Monorail track type, the level controls offering no level below ground with Monorail picked, in the track bar and in the Select bar for a pick holding monorail (a picked one moves to ground); snapping by join group, so monorail snaps only to monorail and nothing else to it; station kind with its 40-120 m platform setting; Auto on monorail track; the gear's rows in game/modes.ts; texts for `JoinsOwnOnly:Monorail`, `KeepsKind:Monorail` and monorail's `Geom:LevelRange`.
4. **T-4487 (M5), app:** the `MODES` row (name, icon, colour by the T-3695 check, shown to her), Money tab rows, Lines tab, diagram, default headways; the train's line shape.
5. **T-4488 (M6), map:** beam and trains drawn; the `monorail` snap mode and its FOLLOW row (game/realFollow.ts), drawn under Passenger while snapping; train track stops following real monorails (her 12-20 yes). 1 screenshot.
6. **T-4489 (M7):** SPEC 6, track-and-service 6.1 and 6.4, ui-building, wiki `monorail`, DECISIONS (the facts, the road crossing lie, 11-27 call 5 reversed on 12-20), changelog. Goal: 1 game run: track at +1 and at ground, a station, a line, trains running, a flat crossing with rail, and a crossing ramping over it with the ramp switch on.
7. **T-4490 (M8):** pipeline/realnet.py's OSM monorail routes on monorail track, topping out at 80 km/h (her 12-20 yes); the real-network saves rebuilt.

## Estimate
- About 140 lines (rows and fields 55, validate and `kind_ok` 25, the rename 15, tests 45, R108 and the docs paragraph). Similar: T-6484 (ramp floors by kind, +93/-55) took 89 min from launch to landing; T-3378 stage 4 (the busway kind, larger, with app work) 78 min; 2026-12 features of 80-160 lines landed in a median of about 70 min.
- **T-4483: 65-80 min, Gemini Neon.** T-4484 shrank (no crossing refusal, `kind_ok` moved here): 60-75 min. The chain: about 9 h.

VERDICT: simplest
edit time ok
derived state: none
visible: nothing after T-4483; at the chain's end, monorail track, stations and lines behind the mode gear, crossing other track flat
