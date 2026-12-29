# Cable cars: a second cable at a station that has one (plan, 12-28)

New modes planning session. No task id yet. From reading master on 12-28; nothing was run. [R] read in the code, [I] inferred, check first. App only.

**Anita, 12-28:** "if i do the natural thing of like clicking on an existing station to branch a new line, it assumes i want to branch the track. and refuses. when really what i'd want to do is like have
another station for a different line that goes into the same station point and just like reuses it. [...] and put a different line on that." Then: "yeah i guess like they'd have to be at different levels, stations at a point. since they can't intersect."

## Now [R]
- The track tool snaps to any cable station or cable piece (`snap`, `app/src/map/trackSnap.ts`) whatever level is picked, so the new cable joins the old one's node and `Cable:Branch` refuses it.
- It passes over track it can't join (`joins`), so a cable started over a metro station already begins on its own.
- A cable is one rope with one line (R116, `ring_shared`), and that stays.
- Stations with centers within 100 m are one complex whatever their levels (`complexes.rs` `MERGE_M`): riders change on foot, and new stations share its name by default.
- Tracks a full level apart may cross (R11). A cable goes from +1 to +5 at one price.

## The rule
**A cable can be joined only at an open end. Everywhere else a new cable is its own.**
1. `snap` leaves out what a cable can't join: a point where the cable already runs on both ways, and the middle of a cable piece. One test beside `joins`, reading the stored kind.
2. **Starting or ending on a cable station it can't join**, the new cable takes the station's own middle, at the nearest level to the picked one that no cable at that point uses: one up first, then one down, and so on within +1 to +5.
   It sets the level as the level key does, so the tag and the bar show it and the rest of the cable stays there. No level free: the refusal as now.
3. **At an end station a click still carries the cable on**, as today. Ctrl held (it already turns snapping off) starts a new cable there, by step 2.
4. The player then places a station on the new cable at that point, at its own US$10M, and gives it its own line. It stands over the first one, turned its own way, as two metro stations on two levels do.
No new kind of station, no shared platform, nothing in the save. `Cable:Branch` stays in the simulation for anything that still reaches it.
Waypoints: the same test, so a click on a cable's waypoint no longer branches either; step 2's middle and level are for stations only, since nobody changes cars at a waypoint.

## Check first, stop and report if one fails
- Two cable stations at one point a level apart are both accepted, and the station tool's click reaches the upper cable's end when the lower one lies under it [I].
- The line tool, clicked on that point, takes the station on the line's own cable [I].
- Riders change there [I].

## Tests
- Extend `t7883_what_a_cable_refuses` (`wasm/edit_table_tests.rs`), the allowed list: a cable at +2 through a cable station's middle at +1, with its own station and its own line.
- The choice of level is one small pure function with a test: up first, then down, within +1 to +5, none free.

## Done when
Budget row App logic: `npm run check --prefix trainworld/app`, `agent_cargo.py test --full` for the one test, `node trainworld/checks/gates.mjs --change feature`; one game run drawn the player's way: a cable of 3 stations with a line, then a second one clicked from its middle station,
with a station and a line of its own; pictures of the ghost with its tag, and of the finished pair at zoom 15 and 17. Docs: `ui-building.md` "Drawing track", `track-and-service.md` "A cable". No new strings.

## Production files
- `trainworld/app/src/map/trackSnap.ts#*`
- `trainworld/app/src/map/tools.ts#*`
- `trainworld/app/src/map/toolParts.ts#*`
- `trainworld/sim/src/track/wasm/edit_table_tests.rs#*`
- `trainworld/docs/ui-building.md`
- `trainworld/docs/track-and-service.md`
