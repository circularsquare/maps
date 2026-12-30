# T-8473 landing 3: a country network cut to the picked regions

Track lead's planner, 2026-12-30. Design: `real-network-join-design.md` "Cutting". Before it: landing 2. **Counted** = a script over the shipped
saves and the zones' boundary files, **read** = from the code, **guess** = neither. No game, build or test was run. Not reachable by a player until landing 4.

Only Taiwan is cut (568 stations, 53 lines, 10 regions). City networks were cut when built and are never cut again; Japan as one network (T-8425) would be.

## Where the design no longer fits
1. **The cut comes after the load, not before the join.** The design cut the country alone first. That would load Taiwan twice, and its file would come out
   at today's save level while the others are at 129, so Tokyo + Taipei would load Tokyo twice too. Cutting the open network takes one load.
   Lines of other networks touch nothing that is removed, so they keep their settled trains.
2. **Skipped stops (missed).** An express can pass a dropped region without stopping there. By "everything gets cut off at edge" it is cut as well: rule in step 1.
3. **Line names (missed).** "Hsinchu - Keelung" cut at Taoyuan would keep a false name. Step 7.
4. **Terminals (missed).** The builder gives every dead-end station a terminal (T-3233). A new end needs the same, or it turns one train at a time. Step 2.

## The model
**Invariant: after the cut no dropped station is left, each line runs only between kept stations, and every line left can turn round at both ends.**

`TrackApi::cut_regions(dropped: &[u32])`, new `sim/src/track/wasm/cut.rs`, for the game and `realsave`. On `TrackApi`, since it needs `line_without`, `delete_parts` and the
terminal's tools. Every edit is free (`EditMode::free`; `delete_parts` already is), as cash is only set after the load. `delete_parts` leaves work owed: `pay_owed`,
and clear undo at the end. In order:

1. **Lines.** A line is changed if its way out or its way back (`line_path`, `line_back`, and the stops of both runs) stops at **or passes** a dropped station;
   any other isn't looked at again. Take a changed line's stops in order. Two neighbors stay joined only if both are kept and neither run passes
   a dropped station between them. Each joined stretch of two or more stations is a line:
   - the first stretch keeps the line's id; each further one is a new line with the same name, color, symbol, train type, cars and settings;
   - `line_without` makes each stretch's stops, so exact platforms and one-way stops are treated as in any stop removal (R35);
   - no stretch of two: the line goes. A ring with a dropped station becomes a line there and back. No ring in Taiwan is cut (counted).
2. **Terminals.** A new end gets a terminal if no kept line runs on past it, stopping or not. Ports can't tell: a loaded station is a point on its piece
   (`built_ports` gives 0 there), and a turnback may lie past it. The terminal comes before the turning, with the line's second platform
   (`second_platforms`); otherwise trains use one platform only, the fault T-8486 mends in the builder. Use the order and
   function T-8486 settles. If step 3 moves the end, the terminal goes with it: a try is the line, its terminals and its turning together.
3. **Turning round.** `cycle_line`'s body, made a `TrackApi` method for both targets (its wrapper for `TrackWorld` stays native). It can't say which end failed
   (`NoWayBack` names none, and applying can fail too), so don't ask: try the line with 0, then 1, then 2... stops taken off its **new** ends in all, fewest first,
   the first end before the last. The first try that lays and applies wins. An old end is never moved. Fewer than two stops: the line goes. A line
   that didn't run before the cut is set once and left. Report each stop lost.
4. **Trains.** Before step 1, note each changed line's trains an hour per level. After one `rebuild_service` its trains = trains an hour x new round trip,
   rounded, at least 1 where it ran before, 0 where it didn't; in pairs where `paired()`. Then `set_auto`, and rebuild again. So waits stay as they were.
5. **Same line twice.** Changed lines with the same stops in the same order, same train type and cars become one: the lowest id stays, trains are added per
   level. (High speed patterns: eight of 2-4 stops in Taipei otherwise, design's count.)
6. **Track and stations, in one `delete_parts` call.** Work out what is in use **now**, not from a list made before step 1: laying a crossover splits
   pieces, so older piece and part numbers are wrong. In use = every kept line's way out, way back and the ways to its other platforms at
   an end (`EndTurn::alts`, `way_in` and `way_out`). Look only at track connected to a dropped station when the cut began, taken again by its kept stations.
   Remove the parts there that no line uses, the dropped stations, and kept stations that had a line and have none now (Hualien region: 1 of 6;
   Taipei: none, counted). `delete_parts` leaves 4 m at each kept platform and renumbers the rest itself.
   - A joined station goes or stays whole: a dropped place counts for all of its `nodes`.
   - Other networks and unconnected lines (a metro) aren't looked at, so nothing of theirs can go.
7. **Names.** A name that holds "A - B" or "B - A" with the line's old end stations gets the new ones in their place; any other ("Taitung Line") stays. The
   player's language is already applied, so it works in every language. Shared with `real_finish.rs` `ends`.

**Depots:** the game stores none; trains start on their line. **Trains:** those of a removed line go with it. The game's owned trains stay Taiwan's
total, as a sandbox pays nothing for them.
**Can a cut end turn trains?** Yes, by construction: a line that can't is shortened until it can, or goes. The builder's check below finds every such case
before shipping.
## Which region a station is in
- New `pipeline/real_regions.py`: writes `packs/real/tw.regions.json`, `{ "tai": [[x_mm, y_mm], ...], ... }`, every station of the save in exactly one row
  list. The places are those of the names file (568 rows for 568 stations, counted). About 14 KB (guess).
- The region is the one of the entry's `regions` whose outline (`outlines.py`, the boundary files) holds the station. Every one of the 568 lies in exactly
  one (counted). For later builds: outside all, the nearest; in two, the first in the list. Mercator here uses the game's radius, 6,371,008.8 m
  (with the usual 6,378,137 stations land 14 km off): take `real_names.py`'s way of reading places, not a formula of your own.
- `realnet.py ship` and `resave` write it with the names file, only for rows with `regions`. `freeze.py` and `vite.config.ts` copy it: each lists file endings.

## How the game asks
- `TrackApi::set_load_drop(xy_mm)`: the next `load` takes it at its start, like `set_load_names`, so it can't reach a later one. The places become station ids
  before the names are applied and before anything is worked out, by place alone (568 different places, counted). `load` calls `cut_regions` when
  `open_save` is done. A place that matches no station fails the load: the files don't belong together.
- `RealPart.drop?: number[]` (landing 2's spec part): the places outside the picked regions, filled by landing 4; `joinReal` puts those of all parts together.
- `openSave`, with places dropped: take those stations out of `save_stations`' list **first**, before `busiestAnchorCell` (Kaohsiung alone would start the map on
  Taipei) and `activeStations` (their zones aren't downloaded). **Skip `sendNetKey`:** its key is made from the uncut bytes, so the trips kept from a
  whole Taiwan game would show for Taipei. The water and terrain of the dropped part are still read: Taiwan only.
- Nothing dropped: the call isn't made, and whole Taiwan opens as today.
- Clock worker, loading card up. A loading step "cutting the network" is sent (failure reports only, not shown).

## Counted (again today, by the exact outlines; skipped stops and merging not included)
| Pick | Stations | Lines | Whole / shortened / gone | Split in two |
|---|---|---|---|---|
| Taipei | 252 | 31 | 18 / 13 / 1 | 0 |
| Kaohsiung | 118 | 9 | 4 / 5 / 8 | 0 |
| Taipei + Zhubei | 274 | 36 | 23 / 13 / 2 | 0 |
| Taipei + Kaohsiung | 370 | 40 | 22 / 15 / 2 | 3 |

The lines match the design; its station counts (209, 318) were different names, not stations. 53 possible end stations; a gap splits some
line in 807 of 1,022 picks. The skipped-stop rule can add both. **A rebuild with other train numbers** changes only the
trains in these, since step 4 keeps the waits of whatever the file holds. A rebuild that moves line **ends** changes the 53: run the check again.

## Edit time and state
No edit path changes. State: none saved. A cut is as many small edits as lines change (13 for Taipei), then one removal and one settle of the lines they touch.

## The builder's check
`realsave --cut <save> <regions.json>`: cuts for each region alone (10) and each pair (45). The 10 alone reach 43 of
the 53 possible ends, with the pairs all 53 (counted). Each result must have: no broken or stopped line, no dropped station, both ends turning, the file reads
back the same, no single-stop line. It prints each stop lost in step 3. It fails on a line that is lost only because it can't turn. The orchestrator runs
it at landing (a worker can't) and `real_regions.py` names it as the step after a Taiwan build; it isn't a standing check.

**Builder:** Astra, 100-140 min (guess). After landing 2 and **after T-8486**. Budget row: "Trip figures, sim". **Highest risk:** ends with no room
to turn, and step 6 taking track a return run or a second platform needs.
**Stop and ask** if more than 3 of the 10 single cuts lose a stop at one end, or any loses two in a row: then the rule needs another look.
**VERDICT: simplest that works** (`T-8473-check-L3.md` agrees). Rejected: files cut beforehand (1,022 picks); the game's rough outlines (a border station could fall on the other side).

## Tests
- Rust, `sim/src/real_join.rs` (`docs/architecture.md` "Real networks"), on a scene of two lines on one track over three regions plus an unconnected network:
  - `a_cut_line_turns_at_its_new_end`: runs both ways, same trains an hour within one train, a terminal with both platforms used, nothing past it but its turnback.
  - `a_gap_makes_two_lines`: a stop dropped mid-line, one only passed, and one passed only on the way back; same name and color, new id.
  - `an_end_without_room_moves_one_stop_in`, and `one_stop_left_removes_the_line`.
  - `same_stops_become_one_line`: trains added.
  - `the_other_network_is_untouched`: path, trains, phases and unused track equal.
- Python, `pipeline/test_real_regions.py` (same doc heading; the worker runs this, not `real_regions.py`): every station once, no two at one place; one outside all outlines goes to the nearest.
- At landing (orchestrator): the builder's check above, and the seconds of cutting to Taipei in the browser once landing 4 can start it.

## Production files
- `trainworld/sim/src/track/wasm/cut.rs`
- `trainworld/sim/src/real_join.rs`
- `trainworld/sim/src/real_finish.rs#ends`
- `trainworld/sim/src/track/wasm/mend.rs#cycle_line`
- `trainworld/sim/src/track/wasm/saves.rs#set_load_drop`
- `trainworld/sim/src/track/wasm/saves.rs#load`
- `trainworld/sim/src/track/wasm/saves.rs#open_save`
- `trainworld/sim/src/track/wasm.rs`
- `trainworld/sim/src/bin/realsave.rs#main`
- `trainworld/pipeline/real_regions.py`
- `trainworld/pipeline/realnet.py#cmd_ship`
- `trainworld/pipeline/realnet.py#cmd_resave`
- `trainworld/pipeline/freeze.py`
- `trainworld/app/vite.config.ts`
- `trainworld/app/src/workers/saveFile.ts#NewGameSpec`
- `trainworld/app/src/workers/realJoin.ts#joinReal`
- `trainworld/app/src/workers/clockGround.ts#openNetwork`
- `trainworld/app/src/workers/clockSaveOpen.ts#openSave`
- `trainworld/app/src/workers/clockSaveOpen.ts#activeStations`
- `trainworld/docs/architecture.md`
