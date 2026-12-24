# T-7663 plan: a timetable says where its trams go on to

Written 2026-12-24 from the code; nothing was run.

**The claim holds.** `lineRows` (`ttRows.ts:38`) makes one table per run. On the player's tram, run 0 (stops 1-7) carries on into run 1
(stops 7-16) without turning, and nothing in the table says so. T-7661's fix is only about making a line a loop; it leaves this as
it is. One correction to notes/T-7661.md: the app already has what it needs (`LineStats.runsOn`, read by `runCarry` in `game/lineRuns.ts`).

## Recommendation: the line of text

| | One table of 16 stops | One line of text |
|---|---|---|
| Size | 80-120 lines, more than the note's guess | about 10 |
| The player sees | All stops in one table | Stops 1-7, then where the trams go; the other button has the rest |
| Risk | Picking, moving, adding and removing trains | None |

Why the joined table costs more than it looks:

- A column is one trip, and its line, run and departure name it. The picked train, the arrows that move it, "remove train" and the
  chart's hover all find it by that name (`Col`, `pickedOf`, `trainKey`). A joined column is two trips, so each needs a second name.
- The second direction can't go away. On a line with exact times the player adds trains per direction (`onAddAt(dir, ...)`), and the
  first trams of the day may start on the way back. So stops 7-16 would be in both tables, and both buttons would say "to Hakata Port".

The player read the table as the line stopping halfway. The text answers that. It doesn't fully meet the goal as filed, so close
the task with the goal reworded: "Where trams carry on without turning, the timetable says where they go". File nothing
more unless another player asks.

## Rule

If the trams of the direction shown carry on into the other direction without turning, the timetable says where they go.
Exceptions:
- A loop has no such line (keep): its trams carry on into the same direction, and its buttons already say "via".
- A group's timetable has none (keep): its lines can differ.

## What the player sees

Under the table and above the chart, in grey: "Continues to Hakata Port". It shows only for the direction that carries on. With
the other button on, nothing shows, since those trams turn at the end.

New string, in `en.json`; other languages show the English until they are translated:

| Key | Old -> new |
|---|---|
| `schedulePanel.continues` | new: "Continues to {station}" |

`context.json`: "Grey line under a line's timetable when its trains don't turn at the end of the direction shown and carry on as the other
direction. station: where they go, \"Gum\"."

## Model

Nothing is stored. The table reads `runsOn` as it is drawn.

## Steps

1. `TrainTable.tsx`: `const on = others.length || st.loop || !runCarry(st, n, dir).ridesOn ? -1 : st.runsOn![dir]`. When `on` is `1 - dir`,
   the station is the last of `runStops(axis.stops, st.backRun, on)`, named with `stopLabel`.
2. Between `.tt-scroll` and `.tt-chart`: `<p class="note muted">` with the string. Check in the picture that it doesn't crowd the chart.
3. The string and its context note.
4. `docs/ui-panels.md`, schedule panel: one sentence.

About 12 lines to come, none to go.

## Tests

No unit test: `runCarry` is already used and this only shows its answer. Typecheck and one screenshot (the UI row of the budget).
The scene is the script that built the player's tram, `artifacts/trainworld/scratch/t7661/racket.mjs`. Before: no text. After: the text with
the first button on, none with the second. If it doesn't reproduce in 2 runs, stop and report the shape you need.

## Risks

- The text also shows on a line whose far end goes around a loop without exact stops. That is true there too: riders stay on.
- `runCarry` checks that the run's stop lists fit, so a line being rebuilt shows no text for a moment.

## Landing

After T-7653, which changes `TrainTable.tsx` (three small places, none of them here). It doesn't need T-7661.
Changelog: one fix, area scheduling, "a line's timetable says where its trains continue to when they don't turn at the end".

## Production files

- trainworld/app/src/ui/inspector/TrainTable.tsx
- trainworld/app/src/i18n/messages/en.json
- trainworld/app/src/i18n/context.json
- trainworld/docs/ui-panels.md
