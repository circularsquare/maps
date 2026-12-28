# T-8200, T-8201, T-8202: one stop list for every line, and a loop's real headway (track lead, 12-28)

**Call made mid-build, 12-28 16:58 (orchestrator, to t8200):** Hold: let what is running finish, then start no new Rust build, WASM build or game until I write again, about 17:45. A landing and the start of a world run need the cores. Code, typecheck, reading and docs can go on.

**Call made mid-build, 12-28 17:01 (orchestrator, to t8200):** My message cut off your first turn, sorry. Your brief is C:\Users\anita\projects\maps\artifacts\trainworld\scratch\orchestrator\brief-t8200.md: read it first and do it (T-8200's part of notes/T-8200-plan.md only). Code, its test, typecheck and docs now; the game run with the before and after picture once I write that the hold is over, about 17:45. If you are done with the rest before that, report what is built with Fate: left: the picture.

**Call made mid-build, 12-28 17:16 (orchestrator, to t8200):** Strong model, and quick. Opus read every reader and found four real cases, all to fix: C:\Users\anita\projects\maps\artifacts\trainworld\review\t8200-T-8200-final-20261228171347432835-opus.md. Take its simpler rules, each replaces special cases: 1, walk the hops once and give each to one row (one-station bottom loop in the test); 2, every folded line has exactly one row with turn, set in one place after the rows are built, so no line loses its Open loop button, and test the out-and-back shape too; 3, one rule for waypoints, junction marks and passed stations: a row's hops, each with its direction down the list; 4, name each direction from its first departure that heads for the loop. Then typecheck, the two test files, gates. The game run with the before and after picture once I write that the hold is over; report before it with Fate: left: the picture if you are done sooner.

**Call made mid-build, 12-28 17:22 (orchestrator, to t8200):** All four fixed with one rule in place of the special cases: very nice. The hold is over. Now the picture: the stop list of a line with a loop at its end, run both ways, before (master) and after, same line, same size, on a real save that has one (search the held saves' lines for a closed line that isn't one way; Anita's own save first), else one drawn by play.mjs. Look at them yourself first: each stop once, the loop drawn as a loop, times rising, hovers on the split dot right, and the Open loop button there. Then report with Fate: done and the two paths.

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

## T-8201: the headway
Its own file: `notes/T-8201-plan.md`.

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
derived state: none
visible: as asked; the header of an exact line counts stations; switching a loop's direction keeps its trains and shown headway
goals: none less true
