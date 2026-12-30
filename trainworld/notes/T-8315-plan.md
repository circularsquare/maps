# T-8315 — Random rider portrait

**Call made mid-build, 12-29 17:46 (orchestrator, answering t8315's question 1):** Don't wait: the queue won't clear soon. Leave the queue, finish typecheck, nearest tests and gates, and report with 'Left: the two pictures', Fate: done otherwise. Our look agent takes the pictures and tells you what is off. Question: "T-8315 hosted game :6123 still waiting at place 6 for 3 cores after repeated timeouts. Brief says --min 2 and close page but only play do/reload/status allowed. Should I wait for hosted queue or report left for pictures? I prefer waiting if the queue will clear soon."

**Call made mid-build, 12-29 18:01 (orchestrator, to t8315):** The review passes but for one point (artifacts/trainworld/review/t8315-T-8315-final-20261229175027729067-neon.md in the main checkout): when the dock is hidden as a new rider is drawn (UI hidden, or the cities bar on a narrow screen), the measured width is 0, the portrait is drawn at size 0 and stays blank until the next rider. Fix it at the cause: don't measure the element; take the size from the one constant the CSS uses times the pixel ratio, or draw at the larger of the two known sizes, whichever is fewer lines. No game run: our look agent takes the pictures. Typecheck, nearest test, gates, report.

## Calls after the check (12-29, these win over the text below)

- `faces.ts` moved with T-5266: line numbers below are old, go by names. `SPRITE` is 84 with `FACE_Y` 55, and `sprite(look, c)` already takes a canvas second: the size becomes its third argument, `size = SPRITE`, and the panel renders a canvas with a ref, the way `AchievementsView.tsx` does.
- Pass the bought hats to `pickLook` (`moneyState.peek()?.bought`), so a hat a player bought shows here too.
- The box shows for riders of every vehicle, buses, ferries and cable cars too: take the boarding stop's country the same way for a bus stop as for a station.
- Tests: typecheck, the nearest TS tests, gates; one game look on a phone-wide panel with a hatted rider and long station names, one picture light and one dark. No sweep of languages.

## Simplest model

Store one `Look` alongside the sampled rider. The rider already has exactly the lifetime the portrait needs. No separate state, identity key, cache or synchronization effect. `trainworld/app/src/ui/inspector/OneRider.tsx:23–27,41–54,63–75,91–95`

## Build

1. Add `look: Look` to `Rider`. Call `pickLook` once when constructing the rider at `trainworld/app/src/ui/inspector/OneRider.tsx:52`. Use the boarding station's country via `stationsById` and `countryAt`, falling back to null. Preserve the look through the purpose correction at line 65.
2. Use the existing `happy` base and keep the picker's random expressions. There is no plain mood, and trip times arrive asynchronously. The existing comparison also includes ties. Skip mood matching. `trainworld/app/src/map/faces.ts:78–95,122–139`, `trainworld/app/src/ui/inspector/OneRider.tsx:56–85`
3. Keep accessory selection entirely in `pickLook`, including future shop hats. No panel-specific odds or ownership checks. `trainworld/app/src/map/faces.ts:122–139,486–501`, `trainworld/notes/T-5266-plan.md:91`
4. Give `sprite` an optional output pixel size, defaulting to its current 64. Scale the drawing context from its existing coordinates. Mount the returned canvas in an `aria-hidden="true"` portrait slot, drawing once per look at the displayed size × device pixel ratio. Transparent background, existing colours, no bubble or body. `trainworld/app/src/map/faces.ts:35–36,161–192,580–585`
5. Put the first three rows in a grid beside the portrait, `minmax(0,1fr) min(72px,25%)`, with an 8px gap and a vertically centred square. Keep the two time rows in a full-width list underneath. Leave the heading and buttons alone. `trainworld/app/src/ui/inspector/OneRider.tsx:109–137`
6. Keep values aligned to the new text column's right edge. Retain name ellipsis and full-name tips. Allow translated labels to wrap and shrink, keep the purpose marker visible, and wrap long purpose text. Scope styles to this block. `trainworld/app/src/ui/style.css:457–462,858–861`
7. With `display.value.faces` off, omit the portrait and reclaim its column. Turning it back on restores the same look. Keep the existing no-rider guard and show the portrait immediately while minutes read `…`. `trainworld/app/src/game/ui.ts:81,382`, `trainworld/app/src/ui/inspector/TrainInspector.tsx:151`, `trainworld/app/src/ui/inspector/OneRider.tsx:77–90`

## Tests

- Run `npm run check` and `npm run test:ts` from `trainworld/app` (`trainworld/app/package.json:14–15`).
- Browser-check another rider, automatic replacement, retries, purpose correction, clock ticks, recalculation, Faces toggling and an empty train. Verify one fresh roll per draw, including identical trips.
- Check all locales at narrow phone width with long names, both themes and 1×/2× screens. Check hats and hair for clipping, station sprites for regressions and the accessibility tree for silence.

## Done when

One screenshot of a narrow phone inspector with a hatted rider, long station names and both full-width time rows demonstrates the layout. All checks above pass.

## Docs

Update `trainworld/docs/ui-inspectors.md:792–802` with portrait lifetime and Faces behavior. No new translation strings.

## Changelog

- added a portrait of the random rider in the train panel

`trainworld/docs/changelog-style.md:8–13,20–22`

## Production files

- `trainworld/app/src/ui/inspector/OneRider.tsx`
- `trainworld/app/src/ui/style.css`
- `trainworld/app/src/map/faces.ts`
