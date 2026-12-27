# T-8015 (landing 4 of T-7903): look up one line or station, and take a picture of a place, in one call each

**Aim:** the two things agents still write by hand most, finding one line in `state.lines()` and moving the camera before a picture, each become
one call. This replaces "Landing 4" in `notes/T-7903-plan.md`, which was three times the size; the count below doesn't support the rest of it.

## What agents wrote by hand
Scripts in `artifacts/trainworld/scratch` that play the game, by file time (`artifacts/trainworld/scratch/plan7903l4/count.py`, a text search, so
a rough count). One folder is about one agent.
| Pattern | since 12-25 (709 files, 72 folders) | since landing 2, 12-26 17:00 (133, 27) |
|---|---|---|
| camera, then a picture within 4 lines | 119 files, 27 folders | 26 files, 8 folders |
| one line looked up (`.find`, `[0]`) | 95 files, 24 folders | 22 files, 6 folders |
| one station looked up | 29 files, 9 folders | 9 files, 3 folders |

A third of the line lookups and a quarter of the pictures are one agent's (t7836). Off the line they read trains needed, status, stops, waypoints,
then cars, type and issue. Dropped from the old sketch, with the reason:
- fitting the camera to a whole line: nobody did it (`fitBounds`, `cameraForBounds`: 0 files)
- riders, riders on board, demand per line: 16 files, 8 folders, and `state.trips({ byLine })` has them
- stop names: 15 files, but 2 folders, and 50 stops with names would pass the 3,000 character cut of an answer
- filters on `state.lines`, clipping to the map: few did either, and `box`, `clip` and `element` exist
- opening a panel by setting `tw.selection`: 27 files, 9 folders. Many are cities, countries or null, which `act.openLine` can't open. Not this landing.

Fixed waits are still the most common hand-written thing (477 files since 12-25, 65 since landing 2). Landings 2 and 3 are the answer to those, and
the count after a week says whether agents found them.

## What is true today
- `checks/lib/reads.mjs` `STATE.lines` gives num, id, name, stops, status, trains, exact, vias for every line. It takes no argument.
  `STATE.stations` gives id (the number), name, lng, lat, built, length, upgrades.
- `checks/lib/actions.mjs` has the `state` list that both `do` and the standing checks use. A name in it wins over the raw read (`callTable`).
- `checks/play.mjs#runDo` `shot(name, { now, ...opts })` waits for settled, then takes the picture. It moves no camera.
- A line's and a station's id is its number as text (`workers/clockSnapshot.ts` 441, 535), so a number and an id never disagree.

## Steps
1. **`pickOne(rows, which, kind, selected)`** in actions.mjs, not exported, pure:
   - a number, or text of digits only: the row with that number; other text: the row with exactly that name
   - nothing (undefined, null): the selected one; none selected, and the world has only one: that one (small test scenes are the common case)
   - no match, or a name held by several: throws, naming what was asked and up to 10 of the numbers and names it could be
2. **`state.line(which)`** = `pickOne` over `state('lines', { detail: true })`. **`state.station(which)`** = `pickOne` over `state('stations')`, plus
   `at: [lng, lat]`, ready for `act.press` and `shot`. The selected one comes from `state('selection')`: `{ kind: 'line', line }`, `{ kind: 'station', station }`.
3. **`STATE.lines(arg)`**: with `detail`, each row also has `kind` (bus, ferry, tram, or the train type), `cars`, `issue`, `km`, all from `lineStats`.
   Without it the answer is what it is today, so `state.lines()` stays as short.
4. **`shot(name, { at, zoom })`** in `runDo`: with `at`, `await g.act.camera(at, zoom)` first, then today's path. `at` is [lng, lat]. No `zoom` keeps
   the present one (the driver drops undefined). The camera stays there. `box`, `clip`, `element` and `now` work as before, after the move.
5. **How-to at the top of play.mjs**: add `state.line(which)` and `state.station(which)` and the `at` form of `shot`, one line each, with an example. Take
   `state.lines()` out of the long list of calls and say there that it is for all lines.

## What goes away
Nothing in the repo. The old "Landing 4" section of `notes/T-7903-plan.md` becomes one line pointing here.

## Traps
- Reads run in the page as text: `STATE.lines` can't call a helper from its module. That is why `pickOne` lives in actions.mjs.
- `newLine` and `openLine` poll `state('lines')` with no argument, which can reach the page as null: read `arg?.detail`, no destructured default.
- A line may be named "28": digits mean the number. Say so in the how-to.
- `state("line")`, the raw form, stays unknown: only the dotted form works. Don't add a second read to `STATE` for it.
- `shot` with `zoom` and no `at` throws "zoom needs at", so it isn't silently ignored.
- Everything read is on `window.tw`, so it works on 8800's build too. Import no source module.
- Stops and waypoints: `state.line` returns both as `lines` does today.

## Proof
`node --test trainworld/checks/play-calls.test.mjs`, with its stub driver, no game. Three new tests:
- line and station by number, digits as text, name; selected; the only one; unknown and doubled names throw with the list
- `STATE.lines` run on a small made-up `window.tw` (as the settle test does): no argument, null and `{}` give today's fields exactly; `detail` adds the four
- `shot("x", { at: [1, 2], zoom: 15 })`: camera, settle, picture, in that order; without `at` no camera; `zoom` alone throws

Then one `play.mjs do` in an open game: `state.line()`, `state.station(...)` and a `shot` with `at`, answers pasted in the report. The `t3556-play` run is the
landing agent's. No game code, no player text, no changelog item.
**A week after landing:** `count.py <landing time>` again. Good is the first two rows at half their share of files or less (20% and 17% since landing 2).
If agents don't use the calls, the how-to is at fault: fix that, add no more calls.

## Production files
- `trainworld/checks/lib/actions.mjs`
- `trainworld/checks/lib/reads.mjs`
- `trainworld/checks/play.mjs`
- `trainworld/checks/play-calls.test.mjs`

## Estimate
About 35 lines of code, 45 of tests. 35 to 45 min, Helium. Safe stop: after step 3; `shot` is separate.

VERDICT: simplest
