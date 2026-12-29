# T-7791 — Timetables on single track

**Start with one departure time.** The player moves a train to meet another at a station. Save the departure exactly as the game does today. A meeting follows from the two trains’ times and tracks. There is nothing else to save, preserve or repair after an edit.

Anita approved this first step on December 29, including leaving rider calculations alone. `trainworld/notes/asks-log.jsonl:3576,3608`. The original task is `trainworld/TASKS.md:381–384`. The approved design is `artifacts/trainworld/review/timetables-with-passing-design.md:3–50`.

## Calls of 12-29 (orchestrator, after notes/T-7791-check.md)

- No new Rust test in sim/src/track outside a rule row: extend `daily.rs`'s, or name it in row R61.
- App tests cite `docs/ui-inspectors.md` "The timetable chart" and `docs/track-and-service.md` "Exact daily trains".
- Commands: `npm run typecheck`, `npm run test:ts --prefix trainworld/app <test file>`, `agent_cargo.py test`, `agent_cargo.py wasm`, `checks/play.mjs`.
- Starts after T-8179 is on master, as it reads the same stand and section code.

## What happens today

- In Exact, the player drags a train horizontally on the timetable chart in 15-second steps. Other lines can be shown, but the chart offers no help finding a passing time. `trainworld/app/src/ui/inspector/MareyChart.tsx:166–186,225–228,406–455`.
- On the map, opposing trains take single track in turn. One waits until five seconds after the other clears it. That wait affects only the drawing. `trainworld/docs/ui-map.md:778–792`.
- Capacity counts a line’s two directions together as though its trains were timetabled to meet. Consequently a line alone can have no calculated delay even when its drawn trains wait. This was deliberate. `trainworld/DECISIONS.md:285`, `trainworld/sim/src/track/capacity.rs:1450–1454,1477–1479`.
- The wiki describes the assumption as an accomplished meeting. Clarify that distinction. `trainworld/wiki/read/line-capacity.md:7`.

## General rule

**When you drag a train in Exact, it can snap to a departure that lets it meet an opposing train at a station where both can pass without waiting for each other.**

Keep free dragging. Never move another departure. Never offer a snap that puts the moved train in another opposing train’s way elsewhere on its journey.

## Simplest model

1. Use the running trains’ actual routes, stops and single-track sections. Read the existing map guard’s section directions and entry and clearance times. Give the chart a read-only way to ask for them. `trainworld/app/src/map/trainGuard.ts:503–541,1455–1483,1560–1590`.
2. Find stations where the two routes use separate built tracks between the opposing stretches. Use their actual stands and scheduled arrivals and departures, including boarding time. A crossing of two lines on the chart proves nothing by itself.
3. For each such station, find the range of departure times that clears both approaches with the existing five seconds to spare. Intersect it with the legal 15-second times. Choose the nearest to the pointer within a small screen distance.
4. Check the moved train’s other single-track stretches against opposing trips. Show unresolved conflicts on the chart. Outside the snap distance, or without a valid meeting, keep today’s drag.
5. Commit through the existing undoable departure edit. `trainworld/app/src/ui/inspector/TrainTable.tsx:889–893`, `trainworld/app/src/ui/inspector/SchedulePanel.tsx:340–343`, `trainworld/sim/src/track/wasm/schedule.rs:664–692`.

No saved meeting pairs, station assignments, new schedule mode, automatic retiming, new capacity penalty or repair after construction. No new world-wide work on an ordinary edit.

**On the edge:** the current section export contains edge lists alone. It cannot establish which trains stand on different tracks. `trainworld/sim/src/track/wasm/service.rs:605–620`. Verify what the existing route and stop data supplies first. If insufficient, expose the missing facts from the simulation when the chart asks. Do not reconstruct station connections from drawn geometry.

## Cases that matter

- **Passing loops.** Two built tracks at a station can work. A one-track stop, extra platform face, unconstructed loop or junction alone cannot. A section ends at a junction too. `trainworld/wiki/read/tracks.md:19`, `trainworld/sim/src/track/capacity/sections.rs:127–132`.
- **Passing tracks.** The upgrade for a faster train overtaking a slower one is a separate rule. Use the tracks the trains actually take. Leave existing overtaking waits alone. `trainworld/wiki/read/station-upgrades.md:9`, `trainworld/docs/track-and-service.md:1565–1573`.
- **Several lines.** Include opposing trains on every shared stretch, even with other lines hidden. Today that switch filters the chart’s requests. Use the section’s direction, since two lines’ outward runs can oppose each other. `trainworld/app/src/ui/inspector/MareyChart.tsx:166–179,258–260`.
- **Period changes.** A moved train can acquire a different journey time. Use the destination departure’s period and profile before offering the snap. Never just slide its old path across a period boundary. `trainworld/sim/src/track/service/lattice.rs:429–449`, `trainworld/sim/src/track/daily.rs:204–206`.
- **Midnight and weekends.** Include trains already travelling from the preceding day and those starting on the next. Preserve the day list being edited, separate weekend departures and duplicate-time refusal. Check the final rounded local second, including departures originally saved off the 15-second grid.
- **Later edits and old saves.** Removing the loop leaves departures alone and can bring the conflict back. Undo restores the opportunity. Existing Simple and Exact saves need no conversion or new block. `trainworld/docs/track-and-service.md:2478–2503`.
- **Reversals.** Keep the guard’s existing protection through a reversal. Withhold an uncertain suggestion there without refusing the player’s move. The earlier design depended on T-8234, but that plan failed review and now awaits a real save. `trainworld/TASKS.md:220`. Do not make it a prerequisite.

## Track rules and goals

Read existing rows R61 for shared single track, R18 and R44 for runs and stops, R40 for the actual stand, R33 for built routes and R117 for passing-track assignments. `trainworld/docs/track-rules.md:78,103,111,140,161,184`.

R82 governs whether another passing-track upgrade is available, not whether these trains can meet. `trainworld/docs/track-rules.md:97`. Waypoints guide a route but have no scheduled station dwell (R25, line 115).

No track row changes, new refusals or exceptions. No goal moves further away, especially Track 6 and 8, Lines 4 and Saves 1. `trainworld/GOALS.md:20–22,41,48–50`. T-7791 has no goal tag.

## Riders and money

- Opening the chart, showing conflicts and previewing a snap change no figures on any network.
- Committing the same departure manually or by snapping must give identical figures. Uneven gaps can change rider waits, route choices and fares on the edited line and connected or competing services. Shared corridors are particularly exposed. `trainworld/sim/src/track/span/gaps.rs:57–89,120–159,212–250`.
- Crossing a period boundary can change trains per hour, available capacity and the timing of running costs. A train that cannot return in time can require another train and a purchase. The existing fleet calculation decides. `trainworld/docs/track-and-service.md:2496–2503,2824–2838`.
- Moving a departure adds no track cost or fare change of its own. Unedited networks keep their figures. Unresolved meeting waits remain missing from calculated ride times, especially on busy single track.

## Production files

Expected changes, with the existing owner or insertion point.

- `trainworld/app/src/map/trainGuard.ts:503–541,1455–1520,1560–1590` — share scheduled section use and clearance.
- `trainworld/app/src/ui/inspector/MareyChart.tsx:157–186,215–283,406–455` — conflict marks, preview, snap and free drag.
- `trainworld/app/src/ui/inspector/mareyMeet.ts` — new, the small calculation of eligible departure ranges.
- `trainworld/app/src/ui/inspector/TrainTable.tsx:889–893` — share the final local-time rounding with the preview.
- `trainworld/sim/src/track/wasm/service.rs:170,605–620` — chart query for route facts and candidate profiles unavailable in existing buffers.
- `trainworld/app/src/workers/protocolEdits.ts:633`, `trainworld/app/src/workers/clockQueries.ts:95–96`, `trainworld/app/src/workers/clockClient.ts:121` — carry that query if needed.
- `trainworld/app/src/i18n/messages/en.json:1709`, `trainworld/app/src/i18n/context.json` — new chart messages and their uses.

Leave the departure writer, save format, capacity, demand and fleet code unchanged.

## Size and landings

Estimate **400–650 production lines and 150–250 test lines, three landings**. The query is the largest uncertainty.

1. Share existing section times and establish actual passing stations and destination profiles. Verify the missing data before committing to a new query.
2. Calculate eligible departures and conflicts across lines. Request only affected trips for the chart’s time window, extended for overlapping journeys. Group by section once per chart answer. No world scan per pointer move.
3. Connect drag, preview, commit, text and documentation. Publish with the previous work together.

Update `trainworld/docs/track-and-service.md:1492–1506,2478–2503`, `trainworld/docs/ui-inspectors.md:553–566`, `trainworld/wiki/scheduling.md:19–27` and `trainworld/wiki/line-capacity.md:7`.

## Tests

- Copy `single_loop()` from `trainworld/docs/test-scenes.md:31`. West and East have one platform each, Loop has two. Confirm the opposing trains meet at Loop without either drawing a single-track wait.
- Extend the guard checks in `trainworld/app/src/map/networkEval.test.ts:258–328`. Test five seconds exactly, just short, a one-track stop, a junction, same-direction trains and a third opposing train on the next stretch.
- Exercise hidden other lines, the nearest valid 15-second departure, duplicate times, changed period, midnight, weekend, loop removal, undo and reload. Compare the preview with the committed journey.
- Extend existing Exact checks where needed in `trainworld/sim/src/track/daily.rs:521–557`. Compare manual and snapped departures for identical fleet and rider figures. Preserve the no-self-queue test in `trainworld/sim/src/track/capacity/tests.rs:201–225`.
- Typecheck, focused app tests, Rust tests for any new simulation query, and one game run following the player’s path. No new standing check or benchmark. The landing checks figures. `trainworld/CLAUDE.md:114–128`.
- I did not run the game or tests. Master’s behaviour above is from reading the code. The preview across period changes remains the main point to prove.

## Exact player text

Keep “Drag to move” elsewhere. `trainworld/app/src/i18n/messages/en.json:1709`. Follow `trainworld/docs/text-style.md:23–30,89–91,139`.

| Where | New text |
|---|---|
| Eligible train hover | Drag to meet another train at a station |
| Snapped preview | Trains meet at {station} at {time}. |
| Conflict hover | These trains meet on single track. |
| Changelog, scheduling | In Exact, drag a train on the timetable chart to meet another train at a station on single track. |

## Waiting work

- **T-8179** touches clock transport and planned drawing. Its second landing lists `clockMain.ts` and `clockSnapshot.ts` in `trainworld/notes/T-8179-plan2.md:109–112`. No direct overlap expected with a separate chart query.
- **T-7911** changes terminal platform choices and English messages. Coordinate the stand data and `en.json`. `trainworld/notes/T-7911-plan.md:104,171–178`.
- **T-8181** changes `clockMain.ts` and the service documentation. `trainworld/notes/T-8181-plan.md:89–102`. Keep cable cars outside this work. Neither it nor T-8179 needs to block the chart calculation.

No further decision from Anita is needed for the approved first step. All review work was read-only.

VERDICT: worth building — snap one Exact departure using existing train times and tracks, with no saved meetings or automatic timetable repair.
