# T-8471 plan: a loop's schedule names directions the same way everywhere

Written 2026-12-30 by reading master 26aa9e156. Nothing was built or run. Paths are from `trainworld/`.
## Cause
`depDirection` (`app/src/ui/inspector/StationTimetable.tsx`) answers two questions. Without a row it names the direction (`loopDirStop`);
with a row it names that departure's next stop (`loopViaStop`). The tabs and the two train counts ask the first. The departures
columns, the average wait line and the stop time boxes ask the second, though each stands for a direction too. Worse, on the stem of
an end loop one column holds a direction's trains both out and back, and its heading is the next stop of whichever leaves first.
## Rule
**In a line's schedule window a direction has one name at every station: `depDirection` without a row.** "to" the last stop on a plain line,
"via" one fixed stop on a loop: the first loop station that way around on an end loop, the list's second stop on a full loop.
**Where one direction calls twice at a station, each stop time box adds where that call goes next**, after " · " (the separator the stop
dots' hover uses), left out when it repeats the name.
## Where the difference is right
The station's own timetable (another window) mixes lines and answers "where does this train go from here". It keeps the next stop, and
becomes the one caller of `depDirection` with a row. In the line's window only the second call in one direction needs the next stop.
## What the player sees (names per direction, before -> after)
| Line | Tabs, train counts (no change) | Departures columns, wait line | Stop time boxes |
|---|---|---|---|
| Plain A B C D | to D / to A | to D / to A, no change | to D / to A, no change |
| Full loop A B C D A, at A | via B / via D | via B / via D, no change | via B / via D, no change |
| the same, at B | via B / via D | via C / via A -> via B / via D | via C / via A -> via B / via D |
| End loop D E F G C B A B C D, at D | via D / via G | via E / via C -> via D / via G | via E / via C -> via D / via G |
| the same, at B (on the stem) | via D / via G | via D or via A, via G or via A -> via D / via G | via A, via D, via A, via G -> via D · via A, via D, via G · via A, via G |

At the station a direction is named by, its own name shows (at B, "via B"). That is the cost of one name; it matches the tab.
## Steps
1. `turnedLine.ts`: add `passStop(lStops, stops, st, k)`: null unless the station at row `k` comes up twice in the run (a closed list's last
   row counted as its first), else `loopViaStop(...)`. `loopViaStop` and `loopDirStop` don't change.
2. `StationTimetable.tsx`: add `callDirection(w, l, st, run, row)` beside `depDirection`: the direction's name, plus " · " and
   `schedulePanel.via` with `passStop`'s station when there is one and its text differs from the name. Fix `depDirection`'s comment.
3. `SchedulePanel.tsx`: `Board`'s `label` takes the run only, so `heads` and `waitRows` stop looking up a departure's `k`; `StopTimes` uses
   `callDirection`. `ExactControls` and `TrainTable.tsx` don't change.
4. `BusInspector.tsx`, the same fault: `dirLabels` on a loop names stops 1 and n-2, which are one stop on a bus line with a stem and an
   end loop, so both halves' hovers read alike. Use `depDirection(w, l, st, run)` for the loop case.
5. `context.json`: `schedulePanel.via` is "the stop that names that direction", no longer "the next stop that way".
6. Docs: `ui-windows.md` "Departures" (its "the next stop that way") and `ui-inspectors.md` "Stops" (its last sentence on the stem is
   now the station timetable's) state the rule. One raw changelog item: the departures headings are released.

`LineInspector.tsx` `dirLabels` spells out the same rule by hand and is right; T-8473 has that file open, so it stays.
Stops and waypoints: waypoints don't matter here, they have no departure, stop time or direction name.
Strings: none new. `schedulePanel.via` and `.to` are reused; the joined form "via D · via A" goes on the review list.
Left alone: a two-way loop with no station of its own (A B C B A) lists the same stops both ways, so both tabs read "via B".
## Tests
Budget: ui
- `app/src/game/turnedLine.test.ts` section 8, no existing result changes. Add: `passStop` null on the ring at every row and at the end loop's D;
  on `endLoop` at B, run 0 gives D then A, run 1 gives G then A; `loopDirStop` on `loopStart` gives D (run 0) and G (run 1).
- `npm run test:ts --prefix trainworld/app src/game/turnedLine.test.ts`, then `npm run check --prefix trainworld/app`.
- One screenshot: `t7112-berlin-day-55.save`, Line 4 in Exact, a station other than its first: tabs, counts, columns and boxes show one pair.

## Production files
- `trainworld/app/src/game/turnedLine.ts#passStop`
- `trainworld/app/src/game/turnedLine.test.ts`
- `trainworld/app/src/ui/inspector/StationTimetable.tsx#callDirection`
- `trainworld/app/src/ui/inspector/SchedulePanel.tsx#Board`
- `trainworld/app/src/ui/inspector/SchedulePanel.tsx#StopTimes`
- `trainworld/app/src/ui/inspector/BusInspector.tsx#BusInspector`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-windows.md`
- `trainworld/docs/ui-inspectors.md`
