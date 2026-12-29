# T-8261 and T-8262 — Which way buses and ferries run

**Call made mid-build, 12-29 10:47 (orchestrator, to t8261):** Good stop, and thank you for the measurements. Decision: the 2.5 m rule stands, whatever the level. Two ways within 2.5 m are one line on the screen, so no arrows there; the pairs you found on a bridge and in a tunnel lose theirs for 53 and 71 m, which nobody can tell. Same-level roads start at 3.4 m and keep them. Read no level. It is call 5 in the plan on master. Build landing 1 now, with the picture of Waterloo Road and of a divided street, then report.

**Call made mid-build, 12-29 10:55 (orchestrator, to t8261):** The failing row is your own new test, not an existing expected result, so go on: find out why the code misses the Waterloo Road retrace and mend the code. The row states Anita's rule (the bus goes back and forth on literally the same road: no arrows), so it stays as it is. Say in the report what the cause was. Then the game run: your own Vite in the tree, a loop bus on Waterloo Road and one on a divided street, real screenshots rather than diagrams, in scratch/t8261. Then report; landing 2 follows after the review.

**Call made mid-build, 12-29 11:22 (orchestrator, answering t8261's question 1):** Yes: use your probe with lib/play.mjs openGame against your own Vite on 6188, cores claimed by the checks runner. Keep the probe in your scratch folder, not in checks/. Good find on the roundoff; say in the report how large it was and why 2.5 m still holds. Question: "The unchanged Waterloo row now passes after fixing projection roundoff, as does typecheck. The hosted game on 6188 timed out claiming cores and play status says failed, reload returns no core from the ledger. Can you restart the game for me and tell me the port, or authorize my one-off checks/t8261-probe.mjs to use lib/play.mjs openGame against the existing Vite on 6188 with cores claimed by the checks runner? I prefer the latter to avoid another hosted game claim expiring."

**Call made mid-build, 12-29 11:24 (orchestrator, answering t8261's question 2):** Neither: the probe stays out of checks/, since that would only be a way round your sandbox. My earlier answer was wrong, I hadn't thought of the lock file. Leave the probe in scratch/t8261, finish without the pictures and report: the cause and size of the roundoff, tests and gates, and exactly what each of the two pictures should show (place, line, zoom). A helper here takes them. Question: "The authorized command node C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8261/t8261-probe.mjs ran but openGame could not create cores.json.lock from inside the sandbox, so no browser launched. I stopped. Can you allow the scratch command with a runner claim, or authorize putting the probe back in checks/ temporarily for the trusted checks entry point and deleting it after? I prefer the latter to run the two screenshots and keep the source only in scratch."

Two landings, in order. Read-only review, 12-29. Paths below are relative to trainworld unless stated otherwise.

## Calls of 12-29 (orchestrator; they win over the text below)

1. **The tolerance is 2.5 ground metres**, for this reason: the router simplifies each leg within 2.5 m (`busRoads.ts:58-59`), so that is how far a drawn road may lie from the real one, and the saves show the same road up to 1.03 m from itself. Two carriageways are drawn along their middles, so even narrow ones lie further apart than that; the closest pair measured is 12 m. Use the router's constant itself, not a second number.
2. **Step 1 checks it on road data**, not only saves: Waterloo Road between Boundary Street and Prince Edward Road West, and the closest parallel carriageways in the tiles of Hong Kong and one more dense city. A real pair of carriageways under 2.5 m apart for more than 50 m: stop and report it.
3. T-8261 is built first, T-8262 on top in the same tree, each its own commit. The picture from Anita: a line going down and up Waterloo Road with arrows pointing both ways on one stroke.

4. From the check (notes/T-8261-check.md): export `THIN_M` from `busRoads.ts` and use it; keep the intervals per route array (a WeakMap on `l.route`), so an edit elsewhere computes nothing again; for the Direction view put the two-way boundaries into `cuts(l)` always, so switching the view rebuilds nothing, and landings stay plain grey. Wherever the text below says "1 ground metre", read 2.5 m.

5. **Roads above each other (12-29, after the road data):** the 2.5 m rule stands, level or not. A bridge or tunnel within 2.5 m of the other way for some tens of metres is one line on the screen, and arrows both ways on one line is what Anita wants gone. Nothing reads the level. Same-level pairs begin at 3.4 m (Hong Kong), so the rule separates them as she asked.

## Simplest model

VERDICT: simplest

**Rule.** A bus line has arrows only where it runs one way. In Direction, each part of its route takes the colour of the way it runs there.

**Exceptions.** Keep separate carriageways separate, however close they look at the current zoom. Keep ferry landings plain because no boat runs along them.

Use the route the game already stores and one calculation of which parts the line travels both ways. No new saved road identity, simulation rule, edit repair or second route.

The saved bus route contains points and their kinds [sim/src/track/save/blocks/early.rs:104-129]. The road graph belongs to the drawing tool and grows as tiles arrive [app/src/map/roadGraph.ts:1-5,66-67]. Requiring its edge IDs would make existing routes depend on loading those tiles again.

## Landing 1 — T-8261. Arrows only where the way back is elsewhere

**Today.** [TASKS.md:263-265] [docs/ui-map.md:524-530]

- [app/src/map/busLayer.ts:536,842-859] takes `loop && oneWay` for the entire line, then places an arrow every 125 m, starting halfway through a step. Its heading spans 12 m either side.
- [app/src/map/oneWayMarks.ts:20-38] supplies the spacing and zoom constants. [app/src/map/busLayer.ts:117-118,425-426,1039-1056] thins the arrows on screen and clears stops. Actual bus settings are zoom 12 and a 50 px gap before the spread multiplier. Correct the stale figures in the doc.
- There is no return-path check. Even an exact retrace gets arrows. Comparing vertex pairs would also miss a return with extra vertices, different stop cuts or slight offsets [app/src/map/busLayer.ts:742-775].
- Rail and tram already count uses of each undirected edge and skip repeated edges [app/src/map/networkMarks.ts:424-432] [app/src/map/oneWayMarks.ts:65-85]. Leave their balloon tails alone.

**One tolerance.** Provisionally **1 ground metre**, independent of zoom and stroke width.

I decoded the saved bus polylines using [sim/src/track/save.rs:643-647,671-673,722-725] and compared opposing runs in ground metres. Save references below are from the repository root, with zero-based saved line and vertex indices.

| Saved geometry | Measured separation |
|---|---:|
| [artifacts/trainworld/perfbench/saves/sao-paulo-buses-day207.save] line 118, vertices 0–1 against 115–117, same ends | 0.062 m maximum |
| Same save, line 140, 0–1 against 157–159, same ends | 0.896 m maximum |
| [artifacts/trainworld/perfbench/saves/belgrade-df9whrkk-r1-converted.save] line 237, segments 28 and 245, parallel for at least 50 m | 1.024–1.025 m |
| [artifacts/trainworld/review/detour-tour/saves/3-hong-kong.save] line 25, segments 25 and 43 | 11.952–12.004 m |

**On the edge.** These measurements establish real offsets, but the saves do not identify which close pairs are distinct carriageways. I cannot certify the narrowest carriageway or reproduce Waterloo Road from these saves. Other same-end paths diverge by more than 1 m. The router simplifies each leg within 2.5 m [app/src/map/busRoads.ts:58-59,469-473]. Its 4 m minimum carriageway hop [app/src/map/roadGraph.ts:16-20] is a routing choice, not a measured minimum.

**Do.** First check the proposed metre against the actual Waterloo Road passes and the closest separately drawn carriageways in the road tiles. Record both measurements. If their ranges overlap, report that a distance alone cannot establish road identity. Do not add another threshold to disguise it.

For each one-way loop, find portions followed in reverse by that same line. Compare overlapping lengths of opposing segments in ground metres, projecting onto the other path so extra vertices do not matter. Require the paths to follow one another within the metre throughout the common portion. A crossing, touching end or repeated pass in the same direction does not count.

Return the two-way intervals along the existing cumulative route distance. Test each existing arrow's centre against them before emitting it. Keep its original ordinal, clearance, spacing and heading. Include a retrace across the loop's closing point. Apply the same rule to BRT and ferries.

**Done when.** One Hong Kong game run, a one-way loop retracing Waterloo Road between Boundary Street and Prince Edward Road West. No arrows on the shared stem, arrows on the separate return and around the loop. If it doesn't reproduce in 2 runs, stop and report the shape you need.

## Landing 2 — T-8262. Direction shows buses and ferries

**Today.** [TASKS.md:266-268] [docs/ui-map.md:394-417] [app/src/map/busLayer.ts:1254-1265] give every built route plain track grey in Direction.

**Do.** Use landing 1's intervals. A normal return service is two-way throughout. Split the displayed stroke at a change of direction status, using the existing route-cut machinery. Colour each resulting portion through `directionRgb` [app/src/map/directionColour.ts:49-64], with full-strength colours because the route determines the service.

| What runs there | Direction |
|---|---|
| Both ways on the same road | Two-way grey, `dirBoth` |
| One way | Red east, purple north, blue west, yellow south, blended around bends |
| Separate carriageways | Each takes its own heading colour |
| Several lines sharing a road | Each keeps its own direction. Selecting a line brings its colour to the front |
| Ferry | Same rule on the dashed sailing route, plain landings |

Keep the existing selected-line redraw and click cycle [app/src/map/busLayer.ts:1016-1027] [docs/ui-map.md:1221]. Never combine unrelated lines into a two-way service. Preserve widths, casing, blueprints, stops, transfers, BRT markings and other displays. Keep Line-view arrows out of Direction.

Include the current shades in Direction's existing colour key [app/src/map/busLayer.ts:948-954]. Ferries already use this layer [app/src/map/busLayer.ts:16-24,536], so include them.

**Done when.** One game run showing the five rows above, including switching the selected overlapping line and changing theme. Check while trips calculate too [CLAUDE.md:147-150].

## Player text

| Key | Where | Old | New | Why |
|---|---|---|---|---|
| `demandSelector.trackDirection` | Display button | Direction | Direction | Reused |
| `demandSelector.trackDirectionTip` | Hover | Show track direction colors | Show direction colors for tracks, buses and ferries | Names what the display now covers |
| T-8261 | Changelog, schematic, fix | new | Fixed arrows on bus and ferry routes that run both ways along part of a loop. | Describes the fix |
| T-8262 | Changelog, schematic | new | Added buses and ferries to the Direction view. | Describes the addition |

[app/src/i18n/messages/en.json:848-849] [app/src/i18n/context.json:857] [docs/text-style.md:9-25] [docs/changelog-style.md:9-13,21]

## Production files

- `trainworld/app/src/map/busLayer.ts`
- `trainworld/app/src/map/busWay.ts` (new)
- `trainworld/app/src/map/busRoads.ts`
- `trainworld/docs/ui-map.md`

## Also for T-8262

- `trainworld/app/src/i18n/messages/en.json`
- Test: `trainworld/app/src/map/busWay.test.ts` (new)

## Plan check

- **Edit time risk.** Restrict comparisons to the same loop with a temporary spatial index, built only when its route geometry changes. No all-lines comparisons or per-frame searches. The Belgrade save contains 34,097 bus segments. Avoid rebuilding every loop when one changes [app/src/map/busLayer.ts:617,688].
- **Derived state.** One set of intervals belonging to the route geometry, consumed by both displays. No independent refresh or repair.
- **Visible:** as asked. **Limits:** unchanged. No track rules or simulation tests change.
- **Checks.** Typecheck, gates and the new TypeScript test each landing. Cover exact and offset retraces, extra vertices, partial overlap, crossing, same-direction repeat, separate roads and loop closure. Cite “Bus lines” and “Track display” in the test. App logic budget [CLAUDE.md:114-119]. The allowlist accepted the check, gates, test and play command forms for both trees.
- **Goals:** none further away [GOALS.md:3-58]. Neither task carries a numbered goal.
- **Gaps:** the measured carriageway boundary and Waterloo reproduction remain unverified. I ran no game or existing game check and changed no files.

Settled by call 1 above.
