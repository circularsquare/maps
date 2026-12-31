# T-8500: six app tests fail on master in today.ts

## Cause
- `today.ts` subscribes to `world` as the module loads; with a world set it reads `clock.held`. `clock.ts` has
  `export let clock`, assigned only by `startClock()`. These six tests never call it, and passed because they never
  loaded `today.ts`.
- 639b39920 (12-30 18:28, T-8483) added `cityBubbles.ts` -> `map/intercityView.ts` (`cityOverview`, `zoomedOut`, for
  `inactiveInView`). That closed the circle
  `cityBubbles > intercityView > demandHover > hoverRest > placeLineOrder > today > demand > ... > demandTrace > cityBubbles`
  and put `today.ts` in every test's graph that reaches `demandTrace`.
- Test chains: entry > (`world`, `clockClient`, or `clockSaves > memoryCheck`) > ... > `demandClient > demandTrace >
  cityBubbles > intercityView > demandHover > hoverRest > placeLineOrder > today`. The throw comes later, when the test
  sets `world.value`. `clock` is undefined because nothing started it, not because `clock.ts` was half loaded.
- Static import graph: before the commit `today.ts` was in no circle; after it, in one of 82 modules.
  `cityBubbles` and `clock` were already in an older circle of 50, which this task leaves alone.

## Why the app and typecheck don't show it
- `main.ts` calls `startClock` (line 189) after its imports load and before any worker can set `world`. The load-time
  call of the subscriber has `world.value` null, so `w && clock.held...` stops short.
- TypeScript allows import circles and does not check that an imported `let` has been assigned.
- The game at start: not hit (read from the code, game not run). That the bundle's load order stays safe inside the
  larger circle is a guess from the typecheck and the code, not tried.

## Mend
Take the new edge out. Move `inactiveInView` (3 lines and its comment) from `game/cityBubbles.ts` to
`map/intercityView.ts`, where `cityOverview` and `zoomedOut` live; it already imports `isInactive` and `display`
(add `viewedZone` to its `../game/cities` import). `ui/StatusTag.tsx` imports it from there. `cityBubbles.ts` goes
back to importing `isActive` only, `selection, display` from `./ui`, and nothing from `map/`. In
`cityBubbles.test.ts`, the T-8483 block takes `inactiveInView` from `../map/intercityView`.

Not chosen: `clock?.held` or starting a clock in six tests (the circle stays); a new leaf file for the two signals
(more churn for the same cut).

Tried without changing files (vite-node transform that drops the edge and `inactiveInView`): all six pass, and by the
import graph `today.ts` is in no circle again. `cityBubbles.test.ts` passes on master today and needs the import
change above.

## Why landings missed it
`landing-checks.mjs` has no app test row (gates, rust, Vite config, typecheck, ruff, pipeline tests, held saves).
`app-tests.mjs` runs only in the nightly standing run (and joint trees rerun theirs); the commit came after the last
night. The fix is one row in `landingChecks`, after typecheck:

    row('app tests', 'app/ changed', app, ['node trainworld/checks/app-tests.mjs'], process.execPath, ['trainworld/checks/app-tests.mjs']),

Cost: 138 files. Nightly timings: 169 s (12-27), 187-190 s (12-28), in lanes (`TW_CORES`, I take it to be 3). The row
as written has no `TW_CORES` unless the landing sets it, so it would run one at a time: about 8-9 minutes (estimate),
more on a full CPU (single files took 6-9 s today). Give it 3 cores if adopted. It adds a real wait to every app
landing, so it is the orchestrator's call; the mend does not depend on it.

## Production files
- `trainworld/app/src/game/cityBubbles.ts#inactiveInView`
- `trainworld/app/src/map/intercityView.ts#inactiveInView`
- `trainworld/app/src/ui/StatusTag.tsx#StatusTag`
- `trainworld/checks/landing-checks.mjs#landingChecks` (only if the row is adopted)

## Check
- `node trainworld/checks/ts-test.mjs` on, one at a time: `app/src/game/{blueprintPick,lineFigures,modes,money,points,cityBubbles}.test.ts`,
  `app/src/map/clickMap.test.ts`.
- `npm run check --prefix trainworld/app`.
- All app tests once (`node trainworld/checks/app-tests.mjs`, with cores): others were not run for this plan.
- With the row: `node --test trainworld/checks/landing-checks.test.mjs`.
