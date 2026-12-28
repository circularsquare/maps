# T-8200, T-8201, T-8202: one stop list for every line, and a loop's real headway (track lead, 12-28)

**Call made mid-build, 12-28 16:58 (orchestrator, to t8200):** Hold: let what is running finish, then start no new Rust build, WASM build or game until I write again, about 17:45. A landing and the start of a world run need the cores. Code, typecheck, reading and docs can go on.

**Call made mid-build, 12-28 17:01 (orchestrator, to t8200):** My message cut off your first turn, sorry. Your brief is C:\Users\anita\projects\maps\artifacts\trainworld\scratch\orchestrator\brief-t8200.md: read it first and do it (T-8200's part of notes/T-8200-plan.md only). Code, its test, typecheck and docs now; the game run with the before and after picture once I write that the hold is over, about 17:45. If you are done with the rest before that, report what is built with Fate: left: the picture.

Anita, 12-28: "2 direction loop lines are cool, but they do kinda feel a bit weird / like its obvious that its kinda just running the line twice. and it would be nice if we kinda hid that in 2 ways. first by making the headway halved, and seond by cleaning up the line diagram so that each stop shows only once and it looks how it actually looks in space, like as a line with a loop at the end rather than a line that self intersets everywhere. also people on discord asked for "use exact stops" mode to look better / to look like the non exact line diagram which looks a lot nicer. i agree this would be nice if we could get it working."

From two helpers' reading and my own look at `turnedLine.ts`, `schedule.tsx` and `service.rs`. Nothing was run. [R] read, [I] inferred. Each task gets its own check (`plan-check.md`) before its builder starts. App side unless said.

## The rule behind all three
**The stop list has one row per station, from one source of rows, whatever the line's shape and whether Exact stops is on.** A row knows every call the line makes there. Exact stops adds numbers and editing per call; it is not another list.

## How it is now
- [R] "Both ways" on a loop is two sets of trains, half each, each repeating its own way around (`paired`, `service.rs`). `LineStats` round trip is two laps, so round trip / trains is the gap within one set.
- [R] `turnedLine` (`app/src/game/turnedLine.ts`) already folds the shared part into one row per station and draws the loop as a bend, but returns null unless the line is one way. So a both-ways end loop lists its whole lap, and each repeated station counts as a transfer to itself, which draws the line crossing itself.
- [R] On the shared part the sim starts the second set half a headway after the first (`loop_meet_offset`), and riders' waits already use both sets together. Only the panel's figure is double.
- [R] A full ring run both ways lists each stop once already, and its headway is right: that is the gap in each direction, as on any line.

## T-8200: the loop's list (first, small; app only)
First check: pass with fixes (`T-8200-check1.md`), worked in.
1. `turnedLine` no longer asks for one way. No arrow on the bend when trains go around both ways.
2. **Rows run in the order of the line, times rising.** Where the loop closes at a stop of the shared part, the single-loop branch puts the last stops before the first today, so a row loses its time (`times[8]` above `times[0]`). Set the walk's start (`turned.start`, `row.lead`) as `loopsBothEnds` does.
3. **A loop at the line's top end is drawn at the top**, by the same `topFirst` order as an open line. Today a single loop always comes out at the bottom (`flip = false` when `turned` is set).
4. **A row knows all its calls** (`occ`), and what reads only the first one reads them all: waypoints and passed stations after a stop, its platform chip, junction marks, partway turns; also the hop that closes the loop, after the last row. This mends one-way end loops too. Boardings stay summed and removing takes all calls, as today.
5. Time beside a stop: the first set's first call, as on one-way loops.
6. **Direction names:** a departure heading for the loop is named by the loop's first stop that way around, so the two can be told apart. One heading away from the loop keeps its name.
Not in it: `CrowdingPanel`, `GroupInspector` and `MareyChart` list the shared part twice on one-way loops as well. The chart is right to; the other two are for T-8202, which has the one row source.
**Test:** new cases in `turnedLine`'s unit test (`docs/ui-inspectors.md` "Branches and loops"): both ways; closed at a shared stop; a one-way stop on the loop; loop at the top; a loop at both ends; a loop without a station. Then one game run on a line with 3 shared stops and a 4 stop loop, drawn the player's way, both ways: 7 rows and one bend; one picture. If it doesn't reproduce in 2 runs, stop and report. Budget row: app logic. Typecheck. Sonnet or Opus, about an hour.
**Production files:** app/src/game/turnedLine.ts, app/src/ui/inspector/LineInspector.tsx, app/src/ui/inspector/RelatedStops.tsx, app/src/ui/inspector/StationTimetable.tsx, docs/ui-inspectors.md

## T-8201: the headway (after T-8200; third version)
**A line's headway is the gap between its trains where they all run.** On a loop whose two sets share track in the same direction (`loop_meet`) that is the shared part, so 8 trains and a 60 minute lap read 7.5 min, not 15.
Version 1 converted in the panel (about ten places, `T-8200-check1.md`). Version 2 changed what divides the round trip in the sim (about as many, `T-8201-check1.md`). What both checks show: everything inside the sim works per set, and that is fine. So:
**The stored headway is the one shown; the sim reads it per set, through the one reader it already has.**
1. [R] Every read of a chosen headway inside the sim goes through `Network::auto_of` (`net/service.rs` ~191; `auto_at` calls it), or the weekend's reader (~245). Both give the per set headway: the stored one times 2 where the line's sets meet, else as stored. So `fleet_for`, `running_place`, `place_tph_in`, `snap_once`, `count_caps`, `pattern_tph`, `end_gap` and `round_trip_at` don't change.
2. Whether they meet is `LineSvc::loop_meet`, which `Network` can't see. One flag per line on `Network`, written where the service is built, before the counts are settled; not saved. A line that breaks keeps its last flag until it runs again.
3. **Writers** store what is shown: the player's edits as typed; `set_auto_of` halves what the sim settled per set (the snap to what the track allows).
4. **Out to the app**, in the sim's answer rows only: a rate used as a headway (`rows.tph`, `restTph`), the least headway the track allows (`row_limits`), and the trains first guessed for a typed headway (`row_headways`, `set_auto_headway`: use `fleet_for` with both ways around). One helper for the factor. Each reader of `rows.tph` in the app: say whether it wants the headway or the trains per direction (a tooltip "trains an hour each way" keeps the latter). The round trip, one lap's time and the average speed keep the real round trip; where the app itself divides the round trip by trains (`schedule.tsx`, `world.ts`) it takes the same factor from `LineStats`.
5. The nudge and the offset steps (`nudge.rs`, `OffsetCell`) stay per set: they shift one set's trains.
6. **Switching One way / Both ways** then keeps trains and headway on these lines, as a lap / headway is the count both times. A ring stays as today.
7. **Saves:** a new level. Below it, once after the services are built and before counts are settled (`rebuild_service`), every non-zero stored headway of a line whose sets meet is halved: day rows, extra periods, weekend ones, also on a line now set by trains. A broken line: an end loop run both ways by its stored kind. Pasting an old clip goes through the same step. An odd number of seconds: round to the side that keeps the line's trains; at least 1.
8. Held saves: trains the same before and after in every row of every line. **Stop and report** if more than rounding differs.
9. A new line, or one that gets such a loop later, keeps the headway it has: about half the trains it would get today.
10. On the loop itself trains come that often counting both ways around. The headway's hover says so on these lines only. Draft: "On the loop, trains alternate direction". On the string list for her.
Rings, buses, ferries: never meet, nothing changes. Exact schedules keep a count per set.
**First step:** list every direct use of `line_auto`, `line_x.auto` and `weekend_headways` that doesn't go through the two readers (saves, copy, undo, hashes are fine as stored). If one does arithmetic with it, move it to the reader.
**Test** (`docs/track-and-service.md` 6.3, headways): in `balloon_tests.rs`, extending the end loop test near 623: set by headway h, the gap at a shared stop is h; switched to one way and back, the same trains; a limit from the track shows as the shared gap; a ring as before. One game run on that shape drawn the player's way: the panel's figure against the station timetable's departures at a shared stop; if it doesn't reproduce in 2 runs, stop and report. `agent_cargo.py test --full`, typecheck. Budget row: sim. Opus, about two hours.
**Production files:** sim/src/track/net/service.rs, sim/src/track/net.rs, sim/src/track/net/store.rs, sim/src/track/service/build.rs, sim/src/track/world/settle.rs, sim/src/track/world/load.rs, sim/src/track/save.rs, sim/src/track/wasm/schedule.rs, sim/src/track/wasm/service.rs, sim/src/track/wasm/saves.rs, sim/src/track/wasm/snapshot.rs, app/src/game/types.ts, app/src/game/world.ts, app/src/workers/stateRows.ts, app/src/workers/stateRowsParts.ts, app/src/workers/protocolState.ts, app/src/ui/inspector/schedule.tsx, app/src/i18n/messages/en.json, app/src/i18n/context.json, docs/track-and-service.md, wiki/scheduling.md

## T-8202: Exact stops in the same list (after both, and after the part of T-7911 that changes this list)
1. `exactRows` stays the source of the numbers, so the map's bubbles don't change.
2. One pure function after it folds the calls into station rows: match way out and way back in order; a station that can't be matched without putting a number out of order gets a second row. It produces the same row type as `turnedLine`, and normal lines too. Then `ExactStops`' own list goes.
3. The row is the normal row (line, dot, half dot for one way, time, bullets, boardings) with its numbers beside the name: "2 · 6". A dashed number still means the platform is the game's choice.
4. **Editing stays per call** (hers, 12-26: "every click in exact mode changes literally just one stop"; 12-02: "always allow manually removing any stop"). A row with one number has today's buttons. With two, clicking a number opens that call's buttons (add a stop after, waypoint, remove). The normal row's remove takes both ways: never in Exact.
5. The header counts stations, as on other lines, not numbers.
Known gaps, to settle in its check: times exist for the way out only; bullets at a stop only the way back makes may be missing (`notes/T-6961.md`); long separate ways out and back come out as one strip, as they do on normal lines.
Done when: a line looks the same with Exact on and off but for the numbers; unit tests on the fold for: same stops both ways, one-way stop, different order, same station twice one way, end loop one way and both ways, 0 and 1 stops. Two pictures for Anita before it lands.

## Production files
The two lists above. T-8202, when it is planned further: app/src/game/exactRows.ts, app/src/ui/inspector/ExactStops.tsx, app/src/ui/inspector/LineInspector.tsx, docs/ui-building.md, docs/ui-inspectors.md

VERDICT: simplest (one row source instead of three; the headway means one thing everywhere, stored as shown and read per set through the sim's one reader)
edit time: same
derived state: one flag per line on `Network` (its two sets meet), written where the service is built
visible: as asked; the header of an exact line counts stations; switching a loop's direction keeps its trains and shown headway
goals: none less true
