# T-8686 plan: a stop nobody can use says so

Plan, 2027-01-01, by reading only. [R] = read in the code, [M] = measured for `notes/T-8677.md`, [E] = estimate. For after 0.6, **after T-8689**: until then a platform's own mark can also shut a stop, and the app can't see it.
## Rule
**A line's panel names each stop set to boarding only or disembarking only where, in that direction, nobody can board and ride on to a later stop, and nobody can arrive from an earlier one.**
## Cases it covers
- The last stop, arriving, set to boarding only: trains end there. In the test 15,556 riders leaving at Newton became 1, with no message [M].
- The first stop, leaving, set to disembarking only. A player's save had both at four ends (T-8157's plan); game-day-9's line 5 at Xinzhuang keeps it after T-8689.
- Boarding only where every later stop is boarding only too, and the same turned round for disembarking only.

Not named: the usual last stop (arriving disembarking only, leaving boarding only), an airport express, circles (riders stay on past the closing stop), and a stop with no setting that others' settings leave useless (the alert names those others).
## The smallest change
1. `game/stopUse.ts` (new), one function, `uselessStops(stops, st)`, like `repeatedEdge` in `game/repeatTrack.ts`. For each direction it takes the stops in order (`runStops`), keeps those its trains stop at (`stopRuns`), and reads each one's setting (`onlyFor` on `stopOnly`). Where trains carry on past the end (`ridesOn` in `lineRuns.ts`), the stops of the run they go into count as later ones, and the other way as earlier ones. A station passed twice is fine if either pass is. It returns station and directions. With no `stopOnly` it returns at once.
2. `StopUseAlert` in `stopOnly.tsx`: one `Alert` per stop, used by `LineInspector.tsx` (beside "Runs the same track twice") and `BusInspector.tsx` (under its summary, which has no alerts today). Not on a broken line.

No sim change, no new data to the app, no save change [R: `LineStats` has `stopOnly`, `stopRuns`, `backRun`, `runsOn`].

The setting is still accepted. Leaving "boarding only" out of the click cycle at a last stop would need no string, but the ends move when the line is edited, so the alert is needed anyway.

Not in the Issues list: it is a setting the player made, and the panel is open when they make it. Waypoints: nothing, nobody boards there. Ferries have no setting.
## Strings
| Key | Where | Old | Proposed | Why |
|---|---|---|---|---|
| `stopOnly.useless` | alert in a line's panel, every direction that stops there | none | Nobody can board or disembark at {station} | word list: disembark |
| `stopOnly.uselessWay` | the same, one direction of two | none | Nobody can board or disembark at {station} · {direction} | the setting's own hover joins them this way ("Boarding only · to Newton") |

{direction} reuses `schedulePanel.to` "to {station}" and `schedulePanel.via`, the panel's `dirLabels`. Example: "Nobody can board or disembark at Newton · to Newton". The direction is needed: in the test riders could still board at Newton the other way.

Changelog, one item: "a line's panel says when nobody can board or disembark at a stop". Wiki: none.
## How it is proven
- `stopUse.test.ts`, short lists: last stop boarding only arriving; first stop disembarking only leaving; both at one end (one alert, no direction); the usual last stop (none); express with three boarding only stops, then a normal one (none); all later stops boarding only; circle, and one way circle (none); return-only stop of an Exact line; a stop passed twice.
- Typecheck, and one game run on T-8677's Boston line: set Newton arriving to boarding only, picture, undo, alert gone. A bus line is the same component: one look, no second run.
- Done when that picture shows the one line, and the usual last stop shows none.
## Time
About 50 minutes [E]: function and test 20, panels 15, game run and docs 15.
## Shared with other plans
No function of T-8689's or T-8690's. Same files as T-8689 in places it doesn't edit: `en.json`, `context.json`, `ui-inspectors.md` (its part is "Platforms with edges", this one's "Boarding only and disembarking only"). T-8687 none.

## Production files
trainworld/app/src/game/stopUse.ts (new)
trainworld/app/src/game/stopUse.test.ts (new)
trainworld/app/src/ui/inspector/stopOnly.tsx
trainworld/app/src/ui/inspector/LineInspector.tsx
trainworld/app/src/ui/inspector/BusInspector.tsx
trainworld/app/src/i18n/context.json
trainworld/app/src/i18n/messages/en.json
trainworld/docs/ui-inspectors.md
trainworld/changelog/next.json
