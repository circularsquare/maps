# T-8464 plan: stop time boxes on a loop name their direction

**Call made mid-build, 12-30 15:04 (orchestrator, answering t8464's question 1):** Option 1: build the plan as written, the closing row only. The boxes at the other stations of a loop are T-8471's, which is filed. The plan needs no check file: it was launched as a small task on my word. I am rewriting T-8464's Goal on master to match, so the close check reads the right one. Question: "T-8464-plan.md is a draft without a check file, and it explicitly differs from the task Goal (Each stop time box carries the same direction name as its tab, loops too). The plan fixes loopViaStop at the closing row (wrapping to stops[1] when closed) so the loops first station matches its tab and departures heading, while intermediate loop stations keep next-stop naming matching the departures column right under them; TASKS.md already has T-8471 filed for one name per direction across the whole schedule window on plain loops. Options: (1) build T-8464-plan.md as written (one expression in loopV"

Written 2026-12-30 by reading master 6a1cddf4c and `git -C .tw-trees/t8461 diff master`. Nothing was built or run. Paths are from `trainworld/`.

**Worth its code: yes.** It is one expression in one function. On every plain loop line in Exact, the station the window opens on has
two boxes that both read "via Station", so the player has to guess which direction they are changing.

**Differs from the task's Goal, on purpose.** The Goal says each box carries its tab's name. This plan makes that true at the loop's
first station, where the bug is. At a loop's other stations the box keeps the name of the departures column right under it ("via" the next
stop), which can differ from the tab. Giving the box alone the tab's name would be worse, because the column under it would disagree. In the
picture's line at Union Square, the tab "via Financial District" is the way out, but the departures column "via Financial District" is
the way back. One name per direction in the whole window changes the departures headings too, so it is a question below.

## Cause
- A loop's list of stops ends with its first stop again. The first station's box is that last row: `Visit.row` from `LineSvc::stop_times`
  (`sim/src/track/service.rs`) leaves out the run's first row.
- `StopTimes` gives that row to `depDirection`, which calls `loopViaStop`. That reads the stop after the row. There is none, so it returns
  "", and `stopLabel` turns "" into its fallback word, "Station".
- Tabs, and T-8461's two count boxes, call `depDirection` without a row, which uses `loopDirStop`. They are right.
- Departures never use the last row, so the board is right.

## Model
**Invariant: on a loop, every row has a next stop, and the one after the closing row is the loop's second stop.**

`loopViaStop` is the owner of "which stop names this departure". Fixing it there covers every caller. The box and T-8461's count boxes
already share one helper, `depDirection`, so nothing new is needed and nothing is copied.

Nothing simpler works:
- Dropping the row in `StopTimes` is as short, but brings the clash described above. On a loop at the end of a stem, a station called at
  twice in one direction would also get two boxes with the same name.
- A special case in `StopTimes` would leave the fault in the helper.

Track rules: 0 rows added, 0 removed. No refusal, rollback or goal is touched. Stops only: a waypoint has no stop time and no direction name.

## Change
- `app/src/game/turnedLine.ts`, `loopViaStop`: where there is no stop after row `k` and the list is closed (first stop is also the last),
  the next stop is the second in the list. The check for a loop ahead stays first, as now.
- `app/src/game/turnedLine.test.ts`, section 8 "Direction names": the cases under Tests.
- `SchedulePanel.tsx` and `StationTimetable.tsx` don't change, so this has no file in common with T-8461 and can land before or after it.

## What the player will see
In Exact, on a loop line, at the station the loop starts from, the two stop time boxes read "via Financial District" and "via Theater
District", like the tabs and the departures columns. Today both read "via Station". A one-way loop has one box, fixed the same way.
Nothing else changes, on loops or on other lines.

## Strings
No string is added, changed or removed. The reused `schedulePanel.via` ("via {station}") gets the right station:
- "via Station" -> "via Financial District" (first box in the picture)
- "via Station" -> "via Theater District" (second box)

No changelog item: the stop time boxes are not released yet.

## Readers
`loopViaStop` (owner `app/src/game/turnedLine.ts:183`):
- `app/src/ui/inspector/StationTimetable.tsx:166`, inside `depDirection`: its only app caller
- `app/src/game/turnedLine.test.ts:100-101, 176-202`

`depDirection` (owner `app/src/ui/inspector/StationTimetable.tsx:163`):
- with a row: `SchedulePanel.tsx:134` (departures board), `SchedulePanel.tsx:290` (stop time boxes, the one that is wrong),
  `StationTimetable.tsx:306, 307, 368` (station timetable). All but `:290` pass departures, which never have the last row.
- without a row: `TrainTable.tsx:805` (tabs), and in tree t8461 `ExactControls` (count boxes). They use `loopDirStop`, unchanged.

`LineInspector.tsx:727-728` calls `loopDirStop` directly, unchanged.

## Deletes
None. No old path is replaced.

## Edit time and derived state
- Edit time: nothing added. One array read when the panel draws.
- Derived state: none.

## Tests
Budget: ui

- Extend `turnedLine.test.ts` section 8, whose heading comment already cites `docs/ui-inspectors.md` "Stops". It must show:
  - the full ring A B C D A already used there: at the closing row, one direction names B and the other names D (master: "" for both)
  - a line with an end loop, its list starting at a station on the loop: the closing row names the list's second stop (master: "")
  - every result already in the file stays as it is
- Done commands:
  - `npm run test:ts --prefix trainworld/app src/game/turnedLine.test.ts`
  - `npm run check --prefix trainworld/app`
- One screenshot: the schedule window in Exact on a two-way loop line, on the station it opens with. The two boxes, the two departures
  headings and the two tabs show the same pair of names. "Before" is `artifacts/trainworld/review/8800-stop-time.png`. If two tries find
  no loop line in a save the builder has, stop and report the shape needed: a two-way line whose first stop is also its last.
- No WASM build, Rust test, benchmark or standing check. No docs change: `docs/ui-inspectors.md` "Stops" and `docs/ui-windows.md`
  "Departures" already state the rule the fix restores.

## Production files
- `trainworld/app/src/game/turnedLine.ts#loopViaStop`
- `trainworld/app/src/game/turnedLine.test.ts`

## Her question about a line with two stops
Hers, 12-30 14:31: "stop time: i still dont see a place to type time? im looking here. where is it?"

**Can the panel make it plain with no hint text, new control or clutter? No.** On a two-stop line both stations are ends where trains
turn back, so `StopTimes` has no visit to show and draws nothing. Anything that explained the gap would be new on screen. A line saying
why there is no box would also go against her 11-30 correction (no text about missing features). So nothing for this is in the build.

There is a second reason the box is hard to find. The station picker starts on the line's first stop, which on an ordinary line is
an end. So the box is missing on opening even when the stops in between have one.

## Not asked for (questions for her, none in the build)
1. **Open on a stop that has the box.** In Exact, on a line with stops in between, the window would open with the second stop picked beside
   "Departures". She would see that stop's departures, with "Stop time" and its boxes above them. Today it opens on the first stop, with no
   boxes. No new text or control. Simple stays as it is, and a two-stop line still shows no box. Recommended: yes.
2. **A box at the ends too.** At a station where trains turn back, she would see "Stop time" and one box, such as "to Yitian Rd [3min]"
   (the time is an example), for the shortest time a train stands there before going back. Recommended: no. In Exact a train already waits
   at the end until its next departure, and she sets those departures. The box would mostly add trains to the line. It would need its
   own track plan, since T-8314 decided that turning back keeps its own time.
3. **One name per direction on a loop.** On the picture's line at Union Square, the departures columns and stop time boxes now read
   "via Lenox Hill" and "via Financial District". They would read "via Financial District" and "via Theater District", at every station,
   like the tabs and the train counts. Recommended: yes, on plain loops. A station a train passes twice in one direction (a loop at the
   end of a stem) needs the next stop's name to tell its boxes apart. It would be a small task of its own after T-8461.

## Estimate
About 15 minutes for one worker, most of it the screenshot. About 2 lines of code and 6 of test. That is a guess from the size: the
landings log has no working times. Builder: Gemini Neon or Sonnet, since nothing is left to decide.

VERDICT: simplest
