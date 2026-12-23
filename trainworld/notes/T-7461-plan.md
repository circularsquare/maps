# T-7433 (was T-7461): Traffic in the new line drawing

**Settled (orchestrator, 12-23), after notes/T-7461-check.md. Build this as T-7433; T-7461 is closed unbuilt.**
- **When it sends widths:** also when the purpose filter changes and when the day shown changes (weekday, weekend). Both keep the old widths until the new layout is in, then change once. Anita is asked in the morning; it is behind `?places=1`, so build it.
- **After a stop edit, before the new layout:** `demandLayers.ts` makes widths for the new network's segments from the held widths per line and stretch, never by reusing the old array.
- **`look`:** optional on `PlaceLook`, 0 when missing, so `networkEval.test.ts` stays. `u_place_look` goes into the line and the train uniform lists in renderer.ts's constructor.
- **`strokeWidth.test.ts`:** the cases at 194-199 and 1003-1004 follow the station box rule in step 3; name each changed result in the report. Any new Traffic branch carries its `// view:` tag.
- **`trafficHold.test.ts`** opens with its pointer: docs/ui-demand-views.md "Line width by riders".
- **The sender** is `app/src/workers/clockClient.ts`.
- **The first count comes before any code.** Stop and report if zoom 14 is clearly over 83 km or zoom 15 over 43.
- **`places_tests.rs` is T-7509's until it lands.** Put the real-riders reader in for the first count, take it out again, and add it back after the rebase on T-7509.
- **Not yours:** removing tree `t7461` and the `perf_bench` run. Take the real-riders reader from the parked tree with `git show` or Read; its scratch `riders.txt` stays.

## Context

T-7461 was going to store each line's width in Traffic's table, so that place and width change together. Since then its own count came in, "own tracks" was dropped, and Anita set new aims (12-22). This is a plan only. I ran nothing, and the counts are from T-7461's parked notes.

## Answer first

**No, the stored width isn't needed. Close T-7461 unbuilt.**

New York with real riders, km of line covered by another line by more than 4 px:

| Zoom | Players now | New places, width not stored | New places, width stored |
|---|---|---|---|
| 14 | 338.5 | 83.3 | 83.3 |
| 15 | 363.6 | 43.1 | 43.0 |
| 16 | 389.2 | 32.9 | 32.0 |

- The gain comes from Traffic's own slots, which master already makes (`places/table.rs#View::traffic`, `slots.rs#by_width`).
- Storing the width adds almost nothing. At zoom 15 it makes line swaps worse (25.6 to 27.7 km).
- **Sources disagree:** `notes/T-7433-plan.md` says storing the width removes this overlap. The count says it doesn't.

**The simplest model of all fails zoomed out.** That is Line view's drawing at every zoom, with riders shown only by a faded ribbon.
- **Riders vanish.** The middle real width is 0.79 of a line width and the solid line is 1.24. On more than half the stretches the ribbon would be hidden.
- **Trunks stop adding up.** Ribbons centred on slots 0.8 wide cover each other. Times Square's five busiest lines need about 87 px and would get 34.
- **It goes against her words:**
  - "i think traffic bundles keeping their own width is fine"
  - "the most used line should be a fixed width like 3x what it is now and the least used lines should be like 0.5x normal width"
- Her faded ribbon was for "fully zoomed in", and that is already how Traffic draws there.

**Next simplest, and my pick:** Traffic uses the same bundles and order as Line view, with the second set of places master already makes for it. The page keeps setting the width from riders, changing at stations as now. No layout or stored-table change.

## What she sees in Traffic

Zooms are New York's. Warsaw's are about 0.3 lower.

| | Players now | After |
|---|---|---|
| Zoomed out (below 15.9) | Solid lines as wide as their riders, in bundles that often cover each other | Same widths, side by side in the new bundles. A trunk is as wide as its lines together |
| Middle (15.9 to 17.2) | Lines leave the old bundles | Each line slides to its own track by 16.7. By 17.2 the solid line is one width and the faded ribbon has come in |
| Zoomed in (17.2 up) | One width per line, faded ribbon behind | The same. Lines sharing a track show just one |

Some overlap stays, mostly where lines swap sides or a width changes at a station.

## The one landing: T-7433

App only, plus one test reader. **About 150 minutes, Opus.** The old plan said 85, but T-7478 took 162 and T-7513 took 180.

1. **Turn places on in Traffic.** `rendererParts.ts:143` switches them off there. Allow them once the network carries `placeFigures`.
2. **Read Traffic's places everywhere.** `u_place_look` is declared in `linePlace.ts:89` but never set.
   - Set it for lines and trains.
   - Pass the same `look` to every `placeAt` reader: `pick.ts`, `networkEval.ts`, `bandConstants.ts#placeAlong`.
   - Keep one getter for it on the renderer.
   - `drawnJoins.ts` checks Line view's joins and stays as it is.
3. **Keep the station box limit in Traffic.** `lineCapPx` drops it for any placed line, so a wide Traffic line would run through the box and hide the crowd. Drop it for Line view only.
4. **Clicks match the drawing.** `pick.ts:216-217` picks its width scale by `trafficBands`, which will be null. Use `trafficWidths`. The width loss at line 267 is 0 in Traffic.
5. **Skip the old packing.** With places on, `demandLayers.ts#buildLayers` doesn't call `trafficBands`.
6. **Send widths and change once** (new `trafficHold.ts`). The worker side exists (`linePlaces.ts#setTrafficWidths`), but nothing on the page sends to it.
   - **Rule:** the widths drawn are always the ones the places on screen were laid out for.
   - **When it sends:** Traffic is first opened, final trips arrive (`demandUpdating` false), a line's stops change, or a save loads. The first opening also waits for final trips.
   - **When it swaps:** a network arrives whose `placeFigures` matches what was sent. Rail and bus widths change in that same frame.
   - **First opening:** the map stays in Line view until ready.
   - **Failed layout:** the old widths and places stay together, and the next send tries again. A failed first layout leaves Line view up until then.
   - **No rail lines:** no wait.

**Memory:** Traffic's places add about 13 MB per copy on New York and 28 MB on Asia. That is arithmetic from T-7374's measurement. They exist only once Traffic is opened. Confirm the bytes with one `perf_bench` run.

## What goes

- **Now:** T-7461's width in the table, T-7433's landings 1 and 3, and the Traffic exception in `viewStrokeSetup`.
- **At T-7302:** `trafficBands.ts`, `trafficReach` and the sideways part of `a_wmul`. Players still use them until then.
- **Parked tree `t7461`:** drop all its production code. Keep the real-riders reader for the test and `artifacts/trainworld/scratch/t7461/riders.txt`. Then remove the tree through `checks/agent-tree.mjs`.

## Tasks

| Task | Change |
|---|---|
| T-7461 | Close unbuilt, with the table above as the reason |
| T-7433 | Becomes the landing above. No longer waits for T-7461. Shares no production file with T-7509 |
| T-7450 | Stays. Also edits `pick.ts#topSeg`, so do it after T-7433 and count a Traffic pick too. Lines hidden on a shared track need nothing extra |
| T-7376 | Stays after T-7433. Drop its stored-width cases, keep the failed-first-layout case |
| T-7399 | Stays. New final trips still lay out every line for Traffic |

## Proof

- **The one count, run first:** `places_real_save_traffic_covers_less_in_its_own_slots` on master with real riders. The old counts predate T-7477, T-7478 and T-7513. Expect about 83 km at zoom 14 and 43 at zoom 15. **If either is clearly higher, stop and report before building.**
- **Tests:**
  - `npm run check --prefix trainworld/app`
  - `trafficHold.test.ts`, `strokeWidth.test.ts` and `crossoverPick.test.ts`
  - One expected result changes: `strokeWidth.test.ts:158` has Traffic never using stored places. It should match Line view.
- **One game run:** open Traffic, edit a line, let trips finish, load a save. Widths and places must change in the same frame.
- **Pictures:** Times Square, Woodside, Penn Station and Warsaw at zooms 13, 14, 15, 16.3, 17.2 and 18.
  - Set each beside players' Traffic and the new Line view.
  - Add a station where a width changes, and a station box with a wide line.
  - With the switch off, pictures must be unchanged.
- **Gates:** `node trainworld/checks/gates.mjs --change feature`

## For Anita

The look follows what she has already said, so it needs no question. The timing of one change does:

Ask Anita: In the new line drawing, Traffic draws each line as wide as its riders, with lines side by side. If you switch Traffic to only work trips, or the day changes from weekday to weekend, every width changes and the lines have to be laid out again. On New York that takes roughly 3 seconds (a guess, not timed). Is it OK if the map keeps the old widths for those seconds, then changes everything at once? I recommend yes: changing widths straight away would make lines cover each other until the layout catches up.

Everything can be built before she answers. New trips after an edit need the same wait, and it is all behind `?places=1`, which players don't have.

## Production files

- `trainworld/app/src/map/trafficHold.ts` (new)
- `trainworld/app/src/map/demandViews.ts`
- `trainworld/app/src/map/demandLayers.ts#buildLayers#busWidths`
- `trainworld/app/src/map/rendererParts.ts#viewStrokeSetup`
- `trainworld/app/src/map/renderer.ts#place#trainLook#setLayers`
- `trainworld/app/src/map/rendererDraw.ts`
- `trainworld/app/src/map/strokeWidth.ts#lineCapPx`
- `trainworld/app/src/map/pick.ts#topSeg`
- `trainworld/app/src/map/networkEval.ts#PlaceLook#placeOf`
- `trainworld/app/src/map/bandConstants.ts#placeAlong`
- `trainworld/app/src/workers/clockClient.ts` (posts `trafficWidths`)

Tests and docs:
- `trainworld/app/src/map/trafficHold.test.ts` (new)
- `trainworld/app/src/map/strokeWidth.test.ts`
- `trainworld/app/src/map/crossoverPick.test.ts`
- `trainworld/docs/ui-map.md`
- `trainworld/docs/ui-demand-views.md`
- `trainworld/notes/T-7433.md` (new)

**On the edge:** Traffic's second set of places costs memory and a new layout whenever trips change. I think it is needed, because Line view's slots can't hold riders' widths. The counts behind this are from an older master, so the rerun comes first.

VERDICT: PASS - simplest: Traffic draws riders' widths in the slots master already makes for it; no width is stored, and T-7461 closes unbuilt
