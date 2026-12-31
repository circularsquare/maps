# T-8495 plan: only offer stops the line's trains can use

**Settled (orchestrator, 12-30): a line begun at a train station hides tram stops too**, as Anita's words say (a stop decides what the line is). A tram line that also uses train stations starts at a tram stop. She is told so.

Written 2026-12-30 by reading master 83a37c02d. Nothing was built or run. Paths are from `trainworld/`.
[R] = read in the code, [C] = counted, [G] = guessed, check it first.

Hers, 12-30: "its a bit annoying how i can click cable car stops when im assigning stop sfor a tram line. if we've already assigned any stops for the
line, can we not show any incompatible stops? like if i have a high speed stop assigned for a line, we should assume it's high speed and not allow
clicking on tram stops or cable car stops or ferries. we should allos clicking on normal train stops cuz high speed trains can go there theoretically."

## Rule
**Once a line has a stop, only stations and track its trains can run on can be clicked: track its own kind of track joins, except that trains can't run on tram track.**
Both halves are rules already: R109 (what joins what, `joinGroup`) and R26 (trains stay off tram track, trams may use train track). No rule row changes.
A line with no stops offers every station with track, as today.

## Today
- One round marker per station, drawn by `app/src/map/stopMarkers.ts` `place()` from `tiers`. The tiers come from the sim (`marker_tiers`), which knows on, on the route, joined by track, and
  "no track" (ferry ports, bus stations). It never looks at the kind of track. [R]
- The pointer goes through `aimAt` (`map/lineTool.ts`) to `StopMarkers.hit`, then to the station as drawn. `NO_CLICK_TIERS` stations are refused with a reason. [R]
- **Ports and bus stations never have a marker on a train or tram line**, stops or none; clicking one as drawn says why. So the ferry part of her ask is there already, and gives the pattern for the rest. [R]
- **A line's mode is its stops' and its pick's** (`TrainType::of_line`): with no stops it is the pick (Train, Metro, Intercity or High speed). With stops, the highest track family among them
  decides: any tram stop makes a tram line, any cable car stop a cable car line. The app has it as `lineStats[id].type`, `modeOf(st)`. [R]
- **Clicking a cable car stop on a tram line** is not refused. The sim adds it, finds no route, and stores the line broken; since the cable's family is higher, the tram line also becomes a cable car line. [R]
- **Clicking a tram stop on a train line** is not refused either: the line becomes a tram line, its pick goes back to Train and more than 4 cars become 2 (`fit_kind`). A high speed line loses its high speed pick. [R]
- **A waypoint (Shift+click)** on tram track for a train line is refused. One on a cable or monorail for a tram line is taken and breaks the line. Same fault. [R]

## Which stops each line offers, once it has one
| Line | Offered | Hidden |
|---|---|---|
| Train, Metro, Intercity, High speed | train stations, on regular or high speed track | tram, rubber-tired, monorail, maglev, cable car |
| Tram | tram stops and train stations, on regular or high speed track | rubber-tired, monorail, maglev, cable car |
| Rubber-tired metro | rubber-tired stations | all others |
| Monorail | monorail stations | all others |
| Maglev | maglev stations | all others |
| Cable car | cable car stations | all others |
| Bus | no change: its own tool, places along its route [G for the detail] | |
| Ferry | no change: its own tool, ports only | |

Ports and bus stations stay hidden for all six rail rows, as now. `wiki/picking-a-mode.md` "What can share track" says the same table.

## Cases settled
- **Mode set by hand**: the four picks all run on the same track, so a pick never changes what is offered. A high speed line keeps plain train stations.
- **All stops removed**: every station with track shows again, also where the pick is High speed. The next first stop decides.
- **A stop the line already has always shows**, also on an old broken line that mixes kinds, so it can be taken off. The rest goes by the line's stored type; once the odd stop is off, the type and the markers follow.
- **Right kind but not joined by track**: still shown and clickable, with "Unreachable stop" in red. She may lay the track later.
- **Stations with several kinds**: each kind is its own station node with its own marker, so a tram stop beside a train station hides alone. [R for nodes and markers; G that no complex shares a marker between kinds]
- **Hidden means no marker, no platform circles, no click.** The station as drawn still answers a hover or a click with the reason, as a port does. Same for the add-a-stop row in the stop list, which goes through the same check.
- **Waypoints: the same rule.** Track the line can't run on is passed over, so a rail track beside a tram track gets the click. With only wrong track under the pointer, the click says why.
- **Undo, a type change, track changed to another kind**: all give a new world, and the markers are worked out again with it.
- **A tram line that also uses train stations must start at a tram stop.** Begun at a train station it is a train line, and tram stops are gone. Today either order works. This follows from her
  words ("not allow clicking on tram stops") and from R26; stops are put in their quickest place whichever order they are clicked, so nothing else is lost. An existing train line becomes a tram line only by taking its stops off first.

## Steps
1. `game/trackKinds.ts`: `modeTrack(mode)`, the kind in `TRACK_TYPES` whose row has that mode, and `runsOn(own, at)`: `joins(own, at) && at.family <= own.family`. Within a join group the family order is
   train 0, tram 1, the same order `stops_family` uses in the sim. `TRACK_SPECS` is generated from `params.rs`, so the table stays there and nowhere else.
2. `map/stopMarkers.ts`:
   - a tier `otherKind`, put over the others in one function (`applyKinds`) called where `applyGuesses` is: at the first drawing and when the worker's tiers arrive. It skips the line's own stops and a line with none.
     In the carry-over from the last tiers, `otherKind` goes back to `reroute` first, or a station stays hidden after the type changes.
   - `NO_CLICK_TIERS`, `RANK` and `TIER_NAMES`' type get it. It has no number: the sim never sends it.
   - `place()`: `tier !== "noTrack"` becomes a check of a set `HIDDEN_TIERS` (`noTrack`, `otherKind`). `buttonsFor` and `isRefused` already ask `NO_CLICK_TIERS`.
   - `noTrackText` becomes `noStopText`, with the new line for `otherKind`; `activate` refuses `otherKind` where it refuses `noTrack`.
   - `canRun(piece)` for the line tool: true with no stops, else `runsOn`.
3. `map/lineTool.ts`: `trackPoint`'s `skipBusways` boolean becomes `can?: (e: TrackEdge) => boolean`. `viaTrack` passes `stops.canRun`; dragging a waypoint and the touch Waypoint button go through it too.
   In `aimAt`'s `waypoint`, where that finds nothing but there is track under the pointer, the hint is the new line in place of "Click a track to add a waypoint."
4. `map/trackReach.ts`: passes `(e) => e.kind !== 4`, as it means today.

**The sim is left alone.** Turning a train line into a tram line by its first tram stop is written down there as a rule (`fit_kind`, track-and-service.md "Tram track"), and refusing it would change that. What stays open: a second click on
a wrong stop before the first stop's edit is answered still goes through. Rare, since a first stop needs no route; not worth a second rule.

## Cost
One lookup per station each time the markers are worked out (after an edit, never on hover), beside a loop over the same stations that is there already. Each frame and each pointer move has fewer markers to go
through. The waypoint search asks one more thing per nearby track, and searches a second time only with Shift held and nothing usable under the pointer. No sim work, so no `edit-work.mjs`.

## Strings
New, `stopMarkers.otherTrack`, on the hover and click of a hidden station as drawn and on a waypoint click on wrong track:
"{mode, select, tram {Trams can't run here.} monorail {Monorails can't run here.} rubberTyred {Rubber-tired metros can't run here.} maglev {Maglevs can't run here.} cable {Cable cars can't run here.} other {Trains can't run here.}}"
Reused where they show today: `issues.tramTrack`, `issues.portStop`, `issues.brtStop`, `stopMarkers.unreachable`.

## Docs, wiki, changelog
- `docs/ui-building.md`: the marker paragraph ("A round toggle marker on every station with track", with the ports exception) gets the rule and the way to start a mixed tram line. "Waypoints" gets one sentence: wrong track is passed over.
- `docs/track-and-service.md` "Tram track", where a stop edit changes a line's kind: one clause, that the stop tool offers a line with train stops no tram stops.
- `wiki/picking-a-mode.md` "What can share track", at its end: "Once a line has a stop, you can only add stops its trains can run to. For a tram line that also uses train stations, add a tram stop first."
- Changelog: `changelog.py add "while adding stops to a line, stations its trains can't use are hidden" --area track --task T-8495`

## Tests and what a person looks at
- `app/src/game/trackKinds.test.ts`: the table above, line kinds against station kinds, from `runsOn`. No existing result changes.
- Typecheck, gates, then one game run (`checks/play.mjs`) with a tram stop, a train station and a cable car station in view, laid the game's way:
  no stops, three markers; tram stop clicked, the cable car marker goes and the train station stays; the cable car station as drawn clicked, the reason shows and the line keeps one stop;
  the stop taken off, three again; train station first, the tram marker goes. Then Shift+click on the cable with a two-stop tram line: no waypoint.
- One screenshot: a tram line with stops beside a cable car station.
- Anita looks at: a tram line near a cable car, and a high speed line in a city with trams. Does anything she wants to click go missing?

## Overlaps
- **T-8371** (`stopMarkers.ts` `platsFrom`, `buttonsFor`, `wholeStop`, `usersOf`, `guessPlat`, `settlePlatform`, `place`, `circleWords`) shares only `place()`, and there one condition. It waits for other tasks, so this goes first.
- **T-8497** (last stops as normal dots) has no plan yet. It will change `place()` and probably `buttonsFor`; this changes neither the look nor the choice of a stop's button. Same builder, one after the other, this one first.
- **T-8473**'s tree has one changed line in `place()` (half dots), 60 lines further down. A clean merge. [C: `git diff master...tw/t8473`]
- T-8471 and T-8484: no file in common but `en.json`.

## Size
About 50 lines of TypeScript and one string [G]. Sonnet: the cases are settled and a screenshot shows it. About 30 minutes with the game run [G].

## Production files
- `trainworld/app/src/game/trackKinds.ts#runsOn`
- `trainworld/app/src/game/trackKinds.ts#modeTrack`
- `trainworld/app/src/game/trackKinds.test.ts`
- `trainworld/app/src/map/stopMarkers.ts#StopMarkers`
- `trainworld/app/src/map/stopMarkers.ts#StopTier`
- `trainworld/app/src/map/lineTool.ts#aimAt`
- `trainworld/app/src/map/lineTool.ts#viaTrack`
- `trainworld/app/src/map/lineTool.ts#trackPoint`
- `trainworld/app/src/map/trackReach.ts#reachPointer`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-building.md`
- `trainworld/docs/track-and-service.md`
- `trainworld/wiki/picking-a-mode.md`
- `trainworld/changelog/next.json`
