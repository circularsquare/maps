# T-8340: the play recorder says what was on the screen

**Call made mid-build, 12-29 17:59 (orchestrator, to t8340):** The computer is full and will stay so for hours. If all your code is written and you are only waiting for cores: leave the queue and report now, with 'Left:' naming each check that hasn't run and its exact command. The landing agent runs the full Rust run, WASM and edit-work once for the round, our look agent does the game looks. If a small check has already begun, let it finish first.

**Calls after the check (orchestrator, 12-29; notes/T-8340-check.md, PASS WITH FIXES). They come before the text below:**
- The wrapper around `map.fire` takes both forms (`typeof ev === "string" ? ev : ev?.type`), keeps `this` and returns what `fire` returned. It is there only while recording, and stopping puts the real one back.
- The game run opens the typical save of checks/player-saves.json. If a recording doesn't show the new fields in two runs, stop and report.
- If `node trainworld/tools/diag_report.mjs` is refused, leave that run to the orchestrator and say so.
- The tests extend the mock in frameTrace.test.ts with a window and `hasFocus`.

12-29, from reading master; no run. Shares no file with T-8339.

## What exists

- `startFrameTrace` (game/frameTrace.ts) writes `frame-gap`, `frame-slow` and `frame-minute`, each with the `context()` that main.ts gives (zoom, tool, panel and more). Coloring, globe or flat, and focus are missing. Hiding the page ends a minute; losing focus leaves no trace.
- `tracePhase` (game/freezeTrace.ts) already times the overlay's draw (`map-overlay`) and the work after a map frame (`map-frame-hook-N`), but the recorder keeps only those over 100 ms, and tied to no frame. Nothing times what our code does when the map moves or stops: T-8335 hid there.

## Rule

A long gap names what was on the screen and which part of the frame took the time. All of it only while recording; a player who doesn't record runs the same code as now.

## Steps

1. main.ts, `context()`: `colour` ("reach" when the travel-time answer is shown, else `trackColour`), `globe` (`overlay.globe`: drawn as a globe now, false from zoom 12), `globeOn` (the setting), `focus` (`document.hasFocus()`).
2. game/frameTrace.ts: events `page-focus` with `{focus, visible}` on window `focus` and `blur` and on `visibilitychange`, and one at the start. They count in the log's "other" share.
3. game/freezeTrace.ts: `tracePhase` also adds `{name, at, ms}` to a list, and new `framePart(name, run)` does only that, without a message to the recorder. `takeParts(before)` gives the sums by name of the parts begun before that time, and removes them.
4. main.ts, only when `tracing()`: put `map.fire` through `framePart` for `move`, `zoom`, `moveend` and `mousemove` (as `map-on-move` and so on), so all our listeners are timed without touching each one. Stopping the recording puts the old `fire` back.
5. game/frameTrace.ts, `sample(now)`: every frame takes the parts begun before `now`; a gap over 50 ms carries them as `parts: {name: [ms, times]}`. By start time, since the recorder's frame callback can run before or after the map's in one frame.
6. tools/diag_report.mjs: coloring, globe and focus on the minute and gap lines; `parts` on the gap lines; a table of gap time by coloring, by globe or flat, and by part ("rest" is what no part names); time without focus, and the gaps in it. Files without these fields print "not recorded".

A part inside another counts in both. MapLibre's own work is in "rest".

## What is kept, and what drops it

Only the list of parts since the last frame. Each frame empties it up to its own time; hiding the page and stopping the recording clear it; it holds at most 200, then the oldest go. Coloring, globe and focus are read anew at each event and never kept, so they can't go stale. No game state is kept, so `?patch=check` has nothing to compare.

## What could break, as a player would see it

- Not recording: nothing. `tracePhase` returns first, `map.fire` is untouched.
- Recording: an error thrown in a listener must pass through unchanged, and `fire` must return the map.
- Privacy: no place, player or save names in the new fields.

## Tests

- `trainworld/app/src/game/frameTrace.test.ts`, extended (docs/architecture.md "Freeze diagnostics"): a part begun before the frame counts in that gap and one begun after it in the next; short gaps empty the list; more than 200 parts drop the oldest; hiding clears it; `page-focus` on blur and focus; `framePart` passes on the result and the error, and keeps nothing when not recording.
- The same file's report test: the new table from a made-up recording, and an old recording without the fields still reads.
- `npm run test:ts --prefix trainworld/app src/game/frameTrace.test.ts`, `npm run check --prefix trainworld/app`.
- One game run with `?diagnostics=1`: Profit and the globe on, drag the map with the track tool, focus another page and come back, download, run the report: it names all four. Then stop recording and drag: no new part.

## Docs

docs/architecture.md "Freeze diagnostics": the new fields, the parts and the focus events.

## Production files

- `trainworld/app/src/game/frameTrace.ts`
- `trainworld/app/src/game/freezeTrace.ts`
- `trainworld/app/src/main.ts`
- `trainworld/tools/diag_report.mjs`
