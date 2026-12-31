# T-8496 plan: Exact's schedule window opens on a stop with a Stop time box

Written 2026-12-30 by reading master 83a37c02d. Nothing was built or run. Paths are from `trainworld/`.
[R] = read in the code, [G] = guessed.

Her yes, 12-30: in Exact the window opens on the second stop, on lines with stops in between; lines with only two stops keep opening on the first.

## Rule
**Until the player picks a station, an Exact line's window shows its first stop that isn't an end of the line; a line with none, and every line in Simple, shows its first stop.**
On nearly every line that is the second stop.

## Today
- `Board` in `app/src/ui/inspector/SchedulePanel.tsx` holds the station: `useState(stops[0])`, where `stops` is the line's stations, each once. If the picked one leaves the line it falls back to `stops[0]`. [R]
- The boxes come from `line_stop_times`. A run's first stop has none, nor its last where trains turn back, nor a stop where they reverse partway. [R: `LineSvc::stop_times`]
- `Board` has `key={l.num}` and stays mounted when the mode changes, so its state outlives Simple to Exact. It goes when the window closes. [R]
- The window learns `daily.isDaily` from a question to the worker, so its first drawing is always Simple. `st.daily` is in the line's own figures and is right at once. [R: `types.ts`]

## Change
In `Board`:
- the state holds the player's pick, null until there is one;
- the default is `(st.daily && stops.find((s) => s !== l.stops[0] && s !== l.stops[l.stops.length - 1])) || stops[0]`;
- the station shown is the pick if the line still stops there, else the default.

Reading `st.daily` and not the worker's answer keeps the board from opening on the first stop and jumping, and saves asking for two stations' departures.
"Not an end" in place of "the second in the list": where the list is A C B because trains stop at B only on the way back, the second is C, the far end, which has no box either.

## Cases settled
| Case | Opens on |
|---|---|
| A B C D | B |
| A B | A |
| Loop A B C D A | B (A has boxes too; one rule is simpler) |
| End loop D E F G C B A B C D | E |
| End loop A B C D E C B A | B |
| Stop at B only on the way back | B |
| Two-station loop A B A | B, which has boxes |
| Trains reverse partway at B | B, without a box. Rare, and the picker is right there; left alone |
| Simple, bus, ferry, cable car | the first, as now (`st.daily` is only there in Exact) |

- **Simple to Exact while it's open**: with no pick it moves to the new default, so the boxes show as she switches. Back to Simple, or undo, it goes back to the first.
- **A stop she picked stays**, in both modes and through a switch, also when she picks the first one. If that stop is taken off the line, the default shows.
- **Reopening**: a pick is forgotten when the window closes, as today, so it opens on the default again.
- **Another line** starts fresh (`key`).
- Opening from a train, the crowding window or a station's timetable all go through the same `Board`. A station's timetable does not pass its station on today; that stays.
- Waypoints: none here, they have no departures.

## Docs, wiki, changelog, strings
- `docs/ui-windows.md` "Departures": "(the line's stops in order, each station once, the first stop to start)" becomes "(the line's stops in order, each station once; it starts on the first stop, or in Exact on the first
  that isn't an end of the line, which has Stop time boxes)".
- `wiki/scheduling.md` "Stop time", after its first sentence: "The window opens on a stop that has one." One sentence, no more.
- No changelog item: the boxes themselves are unreleased (T-8314's item is still in `changelog/next.json`).
- No strings.

## Tests and what a person looks at
- Typecheck, gates and one screenshot, by the UI row of the budget. No unit test: one expression.
- In the same run, with `checks/play.mjs` on a rail line with stops in between: open in Simple (first stop), switch to Exact (second, boxes there), pick the last stop, switch to Simple and back (still the last), close and open (second).
  A two-stop line in Exact opens on the first.
- Anita looks at: opening an Exact line's schedule. The Stop time boxes should be there without touching the station picker.

## Overlaps
- **T-8471** changes `Board`'s `label`, `heads` and `waitRows` and `StopTimes`, some lines below. Different lines of one function: either order, not at the same time. This one is smaller, so first. T-8471 also edits the "Departures"
  paragraph in `ui-windows.md`, another sentence.
- **T-8484**'s landing 2 is in `schedule.tsx` and `widgets.tsx` (headway boxes); none of its landings names `SchedulePanel.tsx`.
- T-8371, T-8497 and T-8495: nothing in common.

## Size
Four lines of code [G]. Sonnet, 15 minutes with the screenshot [G].

## Production files
- `trainworld/app/src/ui/inspector/SchedulePanel.tsx#Board`
- `trainworld/docs/ui-windows.md`
- `trainworld/wiki/scheduling.md`
