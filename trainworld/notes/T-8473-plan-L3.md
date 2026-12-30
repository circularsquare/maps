# T-8473 landing 3: a country network cut to the picked regions

Track lead's planner, 2026-12-30. Design: `real-network-join-design.md` "Cutting". Before it: landing 2. **Counted** = a script over the shipped
saves and the zones' boundary files, **read** = from the code, **guess** = neither. No game, build or test was run. Not reachable by a player until landing 4.

Only Taiwan is cut (568 stations, 53 lines, 10 regions). City networks were cut when built and are never cut again; Japan as one network (T-8425) would be.

## Where the design no longer fits
1. **The cut comes after the load, not before the join.** The design cut the country alone first. That would load Taiwan twice, and its file would come out
   at today's save level while the others are at 129, so Tokyo + Taipei would load Tokyo twice too. Cutting the open network takes one load.
   Lines of other networks touch nothing that is removed, so they keep their settled trains.
2. **Skipped stops (missed).** An express can pass a dropped region without stopping there. By "everything gets cut off at edge" it is cut as well: rule in step 1.
3. **Line names (missed).** "Hsinchu - Keelung" cut at Taoyuan would keep a false name. Step 6.
4. **Terminals (missed).** The builder gives every dead-end station a terminal (T-3233). A new end needs the same, or it turns one train at a time.

## The model
**Invariant: after the cut no dropped station is left, each line runs only between kept stations, and every line left can turn round at both ends.**

`cut_regions(w: &mut TrackWorld, dropped: &[u32])` in `sim/src/real_join.rs` (landing 2's file), built for the game and for `realsave`. All edits are ordinary ops
through `TrackWorld::apply`, with undo cleared at the end. In order:

1. **Lines.** A line that touches no dropped station isn't looked at again. Otherwise take its stops in order. Two neighboring stops stay joined only
   if both are kept and the track between passes no dropped station, stopping or not. Each joined stretch of two or more stations is a line:
   - the first stretch keeps the line's id; each further one is a new line with the same name, color, symbol, train type, cars and settings;
   - `line_without` makes each stretch's stops, so exact platforms and one-way stops are treated as in any stop removal (R35);
   - no stretch of two: the line goes. A line with one stop left can't run, so it isn't kept.
   - a ring with a dropped station becomes a line there and back (`line_without` already does it). No ring in Taiwan is cut (counted).
2. **Turning round.** `cycle_line` for each changed line, laying the crossovers it needs. It returns the reason when an end can't turn: then that end's last
   stop goes and it is tried again, until it turns or one stop is left (then the line goes). Report each stop lost this way.
3. **Trains.** Before step 1, note each changed line's trains an hour per level. After step 2 its trains = trains an hour x new round trip, rounded, at
   least 1 where it ran before, 0 where it didn't; in pairs where `paired()`. Then `set_auto` and one `rebuild_service`. So waits stay as they were.
4. **Same line twice.** Changed lines with the same stops in the same order, same train type and cars become one: the lowest id stays, trains are added per
   level. (High speed patterns: eight of 2-4 stops in Taipei otherwise, design's count.)
5. **Track and stations.** Remove the dropped stations with their platforms. Remove each part of a piece that a line's run, return or turnback used
   before step 1 and none uses now (`path_edge`, `path_part`; the planner behind `delete_parts`). Then remove pieces from which no kept station can be
   reached. Track nothing used before the cut stays if a kept station reaches it, so no other network loses any.
   - A kept station that had a line and has none now goes too (Hualien region: 1 of 6; Taipei: none, counted).
   - A platform's station that has kept and dropped names (a joined station) counts as one station, by its region row.
   - No track sticks out past the last station but what trains turn on.
6. **Ends.** A new end with track on one side only gets a terminal. A name that holds "A - B" or "B - A" with the line's old end stations gets the new
   ones in their place; any other name ("Taitung Line") stays. It runs after the player's language is applied, so it works in every language. Shared with
   `real_finish.rs` `ends`.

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
- `TrackApi::set_load_drop(xy_mm)`: the next `load` turns the places into station ids where it applies `set_load_names`, before anything is
  worked out, and cuts at the end of the load. A place that matches no station fails the load: the files don't belong together.
- `RealPart.drop?: number[]` (landing 2's spec part): the places outside the picked regions, filled by landing 4. `openSave` passes them to `openNetwork` and
  leaves those stations out of `activeStations`, so their zones aren't downloaded. The water and terrain of the dropped part are still read: Taiwan only.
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
trains in these, since step 3 keeps the waits of whatever the file holds. A rebuild that moves line **ends** changes the 53: run the check again.

## Edit time and state
No edit path changes. State: none saved. A cut is as many small edits as lines change (13 for Taipei), then one removal and one settle of the lines they touch.

## The builder's check
`realsave --cut <save> <regions.json>`: cuts for each region alone (10) and each pair (45). The 10 alone reach 43 of
the 53 possible ends, with the pairs all 53 (counted). Each result must have: no broken or stopped line, no dropped station, both ends turning, the file reads
back the same, no single-stop line. It prints each stop lost in step 2. It fails on a line that is lost only because it can't turn. The orchestrator runs
it at landing and `real_regions.py` names it as the step after a Taiwan build; it isn't a standing check.

**Builder:** Astra, 90-130 min (guess). After landing 2. **Highest risk:** ends with no room to turn, and step 5 taking track a return run needs.
**Stop and ask** if more than 3 of the 10 single cuts lose a stop at one end, or any loses two in a row: then the rule needs another look.
**VERDICT: simplest that works.** Rejected: files cut beforehand (1,022 picks); the game's rough outlines (a border station could fall on the other side).

## Tests
- Rust, `sim/src/real_join.rs` (`docs/architecture.md` "Real networks"), on a scene of two lines on one track over three regions plus an unconnected network:
  - `a_cut_line_turns_at_its_new_end`: runs both ways, same trains an hour within one train, a terminal at the end, nothing past it but its turnback.
  - `a_gap_makes_two_lines`: a stop dropped mid-line, and one only passed; same name and color, new id.
  - `an_end_without_room_moves_one_stop_in`, and `one_stop_left_removes_the_line`.
  - `same_stops_become_one_line`: trains added.
  - `the_other_network_is_untouched`: path, trains, phases and unused track equal.
- Python, `pipeline/test_real_regions.py`: every station once; one outside all outlines goes to the nearest.
- At landing (orchestrator): the builder's check above, and the seconds of cutting to Taipei in the browser once landing 4 can start it.

## Production files
- `trainworld/sim/src/real_join.rs`
- `trainworld/sim/src/real_finish.rs#ends`
- `trainworld/sim/src/lib.rs`
- `trainworld/sim/src/track/wasm/mend.rs#cycle_line`
- `trainworld/sim/src/track/wasm/saves.rs#set_load_drop`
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
