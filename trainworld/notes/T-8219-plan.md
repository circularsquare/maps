# Cable cars: a second cable at a station that has one (plan, 12-28)

**Call made mid-build, 12-28 23:49 (orchestrator, to t8219):** Both reviews say the model is right, one place decides; around it are real faults: artifacts/trainworld/review/t8219-opus.md (six) and t8219-T-8219-code-written-20261228234437235652-neon.md (Neon's one is Opus's 1). Mend all six, each checked against the code first. My calls: (1) any station within its reach beats a loose end, no tie rule left; (2) the hover snaps again when the level or its range changes, best by one place that every tool with a level uses, not a cable branch; does a stop or waypoint tool have the same stale level? say so; (3) compare the snapped point with the start; (4) the cable that was hit always counts, drop the 20 m for it, for waypoints alike; (5) the ring shows wherever the click will land on something it takes, free point or not; (6) the tolerance the sim uses, from one constant if there is one. Add rows for 1, 4 and 6 to cableStart.test.ts. Then go on to the end: full tests, WASM, typecheck, gates, one game run with the third cable at one station, and the picture for Anita (two cables crossing at a station on two levels, seen from close by, artifacts/trainworld/scratch/t8219/second-cable.png). t8190 also adds rows to edit_table_tests.rs: keep yours apart at one place. Report, Fate: done.

**Call made mid-build, 12-29 00:11 (orchestrator, to t8219):** Opus's second look (artifacts/trainworld/review/t8219-opus2.md): three of the mends need one more step, each with its case and fix. (1) a station beats only the loose ends within 20 m of that station, use the figure openEnd already has; the sentence in ui-building.md too. (2) a click on the station where the last segment ended ends the run: compare the snapped point with the start's own position whatever kind of end it is. (3) the free level at +4.8 beside +5.8: round a sampled height to the fifth of a level it stands for, or a tolerance above the 32-bit error; one place, with +4.8 and +4.2 in cableStart.test.ts. Rows for 1 and 2 where the test can hold them. App files only, so no Rust run: typecheck, tests, gates, one short game look at (1) and (2). Fate: done.

New modes planning session. Task T-8219. From reading master on 12-28; nothing was run. [R] read in the code, [I] inferred. Its two checks (notes/T-8219-check.md, T-8219-check2.md) are worked in.

**Anita, 12-28:** "if i do the natural thing of like clicking on an existing station to branch a new line, it assumes i want to branch the track. and refuses. when really what i'd want to do is like have
another station for a different line that goes into the same station point and just like reuses it. [...] and put a different line on that." Then: "yeah i guess like they'd have to be at different levels, stations at a point. since they can't intersect."

## Now [R]
- The track tool snaps to any cable station or cable piece (`snap`, `app/src/map/trackSnap.ts`) whatever level is picked, so the new cable joins the old one and `Cable:Branch` refuses it.
- It passes over track it can't join (`joins`), so a cable started over a metro station already begins on its own.
- A cable is one rope with one line (R115, `ring_shared`), and that stays. Tracks a full level apart may cross (R11).
- Two stations at one point a level apart are accepted, and riders change there: stations within 100 m are one complex whatever their levels. The check read both in the code.
- A station placed at a cable's end stands 13 m back from the track's loose end, on the piece (`anchor`, `anchorM`). So the station itself is not the open end.

## The rule
**A cable is joined only at its open end. A point put anywhere else on a cable starts or ends a new one there, at the nearest free level.**

1. **The open end** is the loose end of its track (`ports === 1`), or its last station: one with a loose end of its own piece within 20 m of its middle
   (E14 puts it 13 m back) and no other station between the two. With a loose end that near on both sides, the nearer one. A click on the last station answers the loose end's node, so it carries the cable on, as today. No key or level changes that.
2. **Anywhere else on a cable** `snap` answers a free point with a level of its own. On a station (the pointer within its half platform of the middle, or the 12 px a node has) the point is the station's middle; on the wire, a waypoint included, it is the clicked point.
3. **The level** is the picked one if every cable within 20 m of the point is a full level or more from it; else one up, one down, two up and so on, within what the level bar offers (`levelReach`, 3 by default, and the kind's `lowestLevel`). At the default +3 over a cable at +3 that is +2.
   None free: the picked level, refused as now ("Cable cars can't cross other track on the same level.").
4. **The level belongs to that point, start or end. The level bar doesn't move**, on hover or on a click, so Undo has nothing to put back. `endOf`, `heightOf` and `tangentSpec` read the point's level before the bar's; the ghost and the tag's level row get it from there (`toolMarks.ts` hands the tag the bar's level today).
   `besideFor` and `straight` leave a point with its own level alone, checked inside each: they would move it beside the old cable and drop the level.
5. **The rest of the cable is at the picked level**, with the automatic ramp between, whichever way it is drawn. A ramp takes 20 to 27 m of cable. On a cable under about 44 m that leaves no flat for the end station, which is then refused as now ("The platform would be on a ramp.").
6. The player places a station on the new cable, at its own US$10M, and gives it its own line. **At a new cable's end it stands 13 m along its own cable from the old station's middle**, so the two boxes overlap and don't cover each other. A cable drawn through has it where clicked.

No new kind of station, no shared platform, nothing in the save.
Not covered: a second cable at a cable's **last** station, since a click there carries the cable on. Started a little beside it, the two still count as one station. Its own task if she misses it.

## Two tools must reach the right station
- **Station tool.** Over the far half of the old station the new cable's end is dropped (`snap`'s `under` leaves out a piece the pointer is past the end of). `danglingEndSnap` already finds such an end within E14's reach, but runs only with no track near.
  Where the track under the pointer is a cable, run it too, for cable ends only, and put them **after** the others in `tk.alts`: they are tried only when the cable under the pointer refuses.
  Other track stays as it is: a refused click there must not jump to an end up to 30 m away (R43; Anita: a click goes where you click).
- **Line tool, two gaps.**
  - A new line prefers stations no running line serves (`served`, `stopMarkers.ts`). A cable's station on any other line counts as served, running or not, since a cable takes one line.
    `servedFor` is kept per world only; it gets the line's number too, or switching lines gives the last one's answer.
  - With one stop every station is equally good (`wasm/lines.rs`, `stops.len() < 2`). With that stop on a cable, stations off its rope get 2.0, as track the line can't reach by its route does. The rope walk inside `ring_shared` (`net/validate.rs`) becomes a function both use.
    A station's piece is its anchor's, else its `node_ports`': an end station has no ports.
  With no stop yet and no line on either cable, the higher one is taken. Either is right then.

## Tests
- `t7883_what_a_cable_refuses` (`wasm/edit_table_tests.rs`, R115 and R116), the allowed list: a cable at +2 from a cable station's middle at +1, with its own station and its own line; with one stop on it, the old cable's station has tier 2.0.
- `app/src/map/cableStart.test.ts`, new, on two pure functions in `cableStart.ts`: the level (kept when free; up, then down; never over the reach or under the lowest; none free gives the picked one) and the open end (last station with its loose end 13 m on; a middle station; a station 25 m from the loose end, and one behind the last station, are none; two loose ends, the nearer).
  Its top comment cites `ui-building.md` "Drawing track".

## Done when
Budget row: App logic, with the Rust test; no benchmarks. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`; `npm --prefix trainworld/app run check`;
`npm run test:ts --prefix trainworld/app src/map/cableStart.test.ts`; `node trainworld/checks/gates.mjs --change feature`.
One game run on a new game, drawn the player's way: a cable of 3 stations with a line; a second one from its middle station, its station placed with the pointer over the far half of the old one, its own line made by clicking that point; a third one drawn back to that station; a click on the last station carrying the first cable on; and the second cable started with the beside snap on.
If it doesn't work in 2 runs, stop and report the shape you need. Pictures: the ghost with its tag, and the overlapping stations at zoom 15 and 17.
Docs: `ui-building.md` "Drawing track" and "Placing stations", `track-and-service.md` "Track settings", its item "A cable". No new strings.

## Production files
- `trainworld/app/src/map/cableStart.ts#*`
- `trainworld/app/src/map/cableStart.test.ts#*`
- `trainworld/app/src/map/trackSnap.ts#*`
- `trainworld/app/src/map/trackDraw.ts#*`
- `trainworld/app/src/map/toolParts.ts#*`
- `trainworld/app/src/map/toolMarks.ts#*`
- `trainworld/app/src/map/tools.ts#*`
- `trainworld/app/src/map/stopMarkers.ts#*`
- `trainworld/sim/src/track/net/validate.rs#ring_shared`
- `trainworld/sim/src/track/wasm/lines.rs#*`
- `trainworld/sim/src/track/wasm/edit_table_tests.rs#*`
- `trainworld/docs/ui-building.md`
- `trainworld/docs/track-and-service.md`

VERDICT: simplest
