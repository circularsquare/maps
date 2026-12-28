# T-8200, T-8201, T-8202: one stop list for every line, and a loop's real headway (track lead, 12-28)

Anita, 12-28: "2 direction loop lines are cool, but they do kinda feel a bit weird / like its obvious that its kinda just running the line twice. and it would be nice if we kinda hid that in 2 ways. first by making the headway halved, and seond by cleaning up the line diagram so that each stop shows only once and it looks how it actually looks in space, like as a line with a loop at the end rather than a line that self intersets everywhere. also people on discord asked for "use exact stops" mode to look better / to look like the non exact line diagram which looks a lot nicer. i agree this would be nice if we could get it working."

From two helpers' reading and my own look at `turnedLine.ts`, `schedule.tsx` and `service.rs`. Nothing was run. [R] read, [I] inferred. Each task gets its own check (`plan-check.md`) before its builder starts. App side unless said.

## The rule behind all three
**The stop list has one row per station, from one source of rows, whatever the line's shape and whether Exact stops is on.** A row knows every call the line makes there. Exact stops adds numbers and editing per call; it is not another list.

## How it is now
- [R] "Both ways" on a loop is two sets of trains, half each, each repeating its own way around (`paired`, `service.rs`). `LineStats` round trip is two laps, so round trip / trains is the gap within one set.
- [R] `turnedLine` (`app/src/game/turnedLine.ts`) already folds the shared part into one row per station and draws the loop as a bend, but returns null unless the line is one way. So a both-ways end loop lists its whole lap, and each repeated station counts as a transfer to itself, which draws the line crossing itself.
- [R] On the shared part the sim starts the second set half a headway after the first (`loop_meet_offset`), and riders' waits already use both sets together. Only the panel's figure is double.
- [R] A full ring run both ways lists each stop once already, and its headway is right: that is the gap in each direction, as on any line.

## T-8200: the loop's list (first, small)
1. `turnedLine` no longer asks for one way. No arrow on the bend when trains go around both ways.
2. A row carries all its calls. Boardings stay summed and removing takes all calls, as today. Waypoints and passed stations of the way back show too (today they are missing on one-way end loops as well: same fix).
3. Time beside a stop: from the first set's first call. On the loop the other way around differs; its time goes in the row's existing time hover if there is one, else nowhere.
4. The two directions both read "via" the same stop of the shared part; name the loop's first stop each way instead (panel and station timetable).
5. `CrowdingPanel`, the group panel and the timetable's chart: use the same rows if they repeat stations for the same reason; if one takes more than swapping the source, report it.
Done when: a line with 3 shared stops and a 4 stop loop shows 7 rows and one bend, one way and both ways; also closed at a shared stop, with a one-way stop on the loop, with the loop at the top, with a loop at both ends, planned and broken. One unit test on `turnedLine` for both ways; one picture for Anita.

## T-8201: the headway (after T-8200)
- **Shown and typed headway = the gap between trains on the shared part**, half the gap within one set. 8 trains and a 60 minute lap read 7.5 min, not 15.
- Only where the two sets share track in the same direction (the sim's `loop_meet`; send that as one flag on `LineStats`). Not a ring, and not a bus until its two sets are spaced that way (read whether they are; if not, report).
- One conversion, in one function, at the panel's edge: rows, steppers, hovers, weekends, periods, the least and the most, the track limit's text, copied and pasted schedules. Sim, saves, trains and riders unchanged for every existing line.
- **Switching a loop between One way and Both ways keeps the shown headway and the number of trains** (even, so one more at most). Today [I] a line set by headway would double its trains.
- On the loop itself a train comes that often counting both ways around, and half as often each way. The headway's hover says it on lines like this only. Draft: "On the loop, trains alternate direction". Goes on the string list for her.
- Exact schedules keep a count per set; say in the report what they show, change nothing.
Done when: the panel's figure equals the gap between departures in the station timetable at a shared stop, on one line set by trains and one by headway; `edit-work` not needed.

## T-8202: Exact stops in the same list (after both, and after the part of T-7911 that changes this list)
1. `exactRows` stays the source of the numbers, so the map's bubbles don't change.
2. One pure function after it folds the calls into station rows: match way out and way back in order; a station that can't be matched without putting a number out of order gets a second row. It produces the same row type as `turnedLine`, and normal lines too. Then `ExactStops`' own list goes.
3. The row is the normal row (line, dot, half dot for one way, time, bullets, boardings) with its numbers beside the name: "2 · 6". A dashed number still means the platform is the game's choice.
4. **Editing stays per call** (hers, 12-26: "every click in exact mode changes literally just one stop"; 12-02: "always allow manually removing any stop"). A row with one number has today's buttons. With two, clicking a number opens that call's buttons (add a stop after, waypoint, remove). The normal row's remove takes both ways: never in Exact.
5. The header counts stations, as on other lines, not numbers.
Known gaps, to settle in its check: times exist for the way out only; bullets at a stop only the way back makes may be missing (`notes/T-6961.md`); long separate ways out and back come out as one strip, as they do on normal lines.
Done when: a line looks the same with Exact on and off but for the numbers; unit tests on the fold for: same stops both ways, one-way stop, different order, same station twice one way, end loop one way and both ways, 0 and 1 stops. Two pictures for Anita before it lands.

## Production files
app/src/game/turnedLine.ts, app/src/ui/inspector/LineInspector.tsx, app/src/ui/inspector/RelatedStops.tsx, app/src/ui/inspector/StationTimetable.tsx, app/src/ui/inspector/schedule.tsx, app/src/ui/inspector/SchedulePanel.tsx, app/src/game/world.ts, app/src/game/exactRows.ts, app/src/ui/inspector/ExactStops.tsx, sim/src/track/wasm/lines.rs, docs/ui-inspectors.md, docs/ui-building.md

VERDICT: simplest (one row source instead of three; the headway converts in one place and the sim keeps its model)
edit time: same
derived state: none
visible: as asked; the header of an exact line counts stations; switching a loop's direction keeps its trains and shown headway
goals: none less true
